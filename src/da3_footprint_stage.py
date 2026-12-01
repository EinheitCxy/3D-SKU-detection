"""Auditable DA3/SAM3 ground-support footprint measurement stage."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np
import shapely
from matplotlib import pyplot as plt
from PIL import Image
from shapely import set_precision
from shapely.geometry import mapping
from shapely.ops import unary_union

from src.surfel_export import grid_tangents

from utils.da3_cache_validation import (
    integer_scalar,
    unicode_scalar,
    validate_affine_linear_parts,
)
from utils.config import default_sam3_mask_cache_root
from utils.scene_backend import (
    get_scene_backend,
    promptda_processed_size,
    resize_pixel_center_affine,
    validate_scene_cache_metadata,
)
from utils.detection_objects import flatten_detection_objects
from utils.footprint_evidence import (
    EvidenceObservation,
    FormalSnapshot,
    build_shadow_evidence,
)
from utils.ground_stack_footprint import (
    FootprintError,
    SupportPlaneSelectionError,
    carton_footprint_polygon_from_projected,
    project_to_plane,
    select_support_plane_with_direction,
    union_footprints,
    voxel_balance_projected,
)
from utils.sam3_mask_cache import (
    FrameMaskCacheRequest,
    FrameMaskCacheError,
    ProcessedDetectionPrompt,
    PVS_INFERENCE_CONTRACT,
    SCHEMA as SAM3_MASK_CACHE_SCHEMA,
    load_complete_frame_masks,
    map_source_bbox_to_processed,
)
from utils.scene_orientation import get_scene_orientation

_CACHE_FIELDS = {
    "world_points",
    "world_points_conf",
    "extrinsic",
    "image_ids",
    "source_image_sizes",
    "source_to_processed_affine",
    "cache_schema_version",
    "source_model",
    "source_image_sha256",
    "affine_convention",
    "preprocess_resolution",
    "preprocess_method",
    "is_metric",
    "scale_factor",
}
_MODEL_ID = re.compile(r"^[A-Za-z0-9._/-]+$")
_PATCH_SIZE = 14
_GENERATION_ARTIFACTS = {
    "measurement_report": "measurement_report.json",
    "footprints_geojson": "footprints.geojson",
    "top_down_footprint_png": "top_down_footprint.png",
}
_GENERATION_FILES = frozenset({*_GENERATION_ARTIFACTS.values(), "manifest.json"})
_LOGGER = logging.getLogger(__name__)


class FootprintStageError(ValueError):
    """Raised for a strict input or measurement contract violation."""


def run_da3_footprint(
    dataset_path: str,
    save_root: Path,
    *,
    sam3_mask_cache_root: Path | str | None = None,
    backend: str = "da3",
    cache_path: Path | str | None = None,
    video_frame_map: Path | str | None = None,
) -> dict[str, object]:
    """Measure the union of every mapped carton's support-plane OBB footprint."""
    measurement_started_at = time.monotonic()
    backend_spec = get_scene_backend(backend)
    backend = backend_spec.name
    dataset = Path(dataset_path)
    output_dir = Path(save_root) / dataset.name / "ground_stack_footprint"
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_cache_root = (
        Path(sam3_mask_cache_root)
        if sam3_mask_cache_root is not None
        else default_sam3_mask_cache_root(Path(save_root) / dataset.name, backend=backend)
    )
    report: dict[str, Any] = {
        "schema_version": "2.0.0",
        "metric": f"{backend}_pvs_ground_footprint_union",
        "unit": "m2",
        "status": "rejected",
        "value_m2": None,
        "global_mapping_sha256": None,
        "cache": {},
        "mask_contract": {
            "source": "sam3_pvs",
            "coordinate_space": f"{backend}_processed_pixels",
            "cache_schema": SAM3_MASK_CACHE_SCHEMA,
        },
        "sam3_mask_cache": {
            "cache_root": str(mask_cache_root),
            "schema": SAM3_MASK_CACHE_SCHEMA,
            "producer": "sku_matching",
            "frames": [],
        },
        "plane": {"candidates": [], "selected": None},
        "orientation": {},
        "per_global_id": {},
        "union": {},
        "performance": {
            "clock": "time.monotonic",
            "stages_seconds": {
                "validation_and_io": None,
                "load_pvs_masks": None,
                "scene_orientation": None,
                "surface_geometry": None,
                "select_support_plane": None,
                "per_id_obb_union": None,
                "shadow_evidence": None,
                "artifact_creation": None,
            },
            "total_seconds_pre_publication": None,
        },
        "library_versions": {"numpy": np.__version__, "shapely": shapely.__version__},
    }
    polygons: dict[str, Any] = {}
    union = None
    plane = None
    cache_path = (
        Path(cache_path) if cache_path is not None
        else Path(save_root) / dataset.name / f"{backend}_cache" / "predictions.npz"
    )
    cache_frame_ids = np.empty(0, dtype=np.int64)
    evidence_observations: tuple[EvidenceObservation, ...] = ()
    evidence_arrays = None
    surface_tangents = None
    stages_seconds = report["performance"]["stages_seconds"]
    active_stage = "validation_and_io"
    active_stage_started_at = measurement_started_at
    try:
        mapping_path = (
            Path(save_root) / dataset.name / "dedup_detections" / "global_mapping.json"
        )
        cache_stat = cache_path.stat()
        cache = _load_cache(cache_path, backend=backend)
        cache_frame_ids = cache["image_ids"]
        image_paths = _image_paths(dataset / "images")
        detection_paths = _detection_paths(dataset / "detections_results")
        _validate_complete_source_ids(cache["image_ids"], image_paths, detection_paths)
        report["cache"] = _validate_cache(cache, image_paths, backend=backend)
        detections = _load_detections(detection_paths)
        global_mapping, global_mapping_sha256 = _load_mapping(mapping_path, detections)
        report["global_mapping_sha256"] = global_mapping_sha256
        stages_seconds[active_stage] = time.monotonic() - active_stage_started_at
        active_stage = "scene_orientation"
        active_stage_started_at = time.monotonic()
        orientation, orientation_event = get_scene_orientation(cache_path)
        report["orientation"] = {
            "source": "shared_scene_orientation",
            "cache_event": orientation_event,
            "cache_path": str(cache_path.resolve().with_name("scene_orientation.json")),
            "status": orientation.status,
            "normal_world": (
                orientation.normal_world.tolist()
                if orientation.normal_world is not None else None
            ),
            "reference_plane_offset_m": orientation.plane_offset_m,
            "diagnostics": orientation.diagnostics,
        }
        if orientation.status != "fitted":
            raise FootprintStageError("shared scene orientation has no fitted up direction")
        stages_seconds[active_stage] = time.monotonic() - active_stage_started_at
        active_stage = "surface_geometry"
        active_stage_started_at = time.monotonic()
        with np.load(cache_path, allow_pickle=False) as archive:
            missing = sorted({"images", "intrinsic"} - set(archive.files))
            if not missing:
                intrinsic = archive["intrinsic"]
        if missing:
            report["geometry_source"] = {
                "source": "legacy_metric_grid", "missing_surface_inputs": missing,
            }
        else:
            from src.web_viewer_export import prepare_footprint_surfaces

            frame_map = Path(video_frame_map) if video_frame_map is not None else dataset / "video_frames.json"
            if video_frame_map is None and not frame_map.is_file():
                frame_map = None
            # The shared solver reloads its canonical grid. Release the old point array
            # before allocating the corrected scene on a long scan.
            del cache["world_points"]
            surfaces = prepare_footprint_surfaces(
                cache_path, global_mapping, dataset / "images", mask_cache_root,
                backend_spec.label, frame_map, level_rotation=(orientation.rotation, True),
            )
            cache["world_points"] = surfaces.points
            cache["extrinsic"] = surfaces.extrinsic
            surface_tangents = surfaces.geometry[:2]
            evidence_arrays = {
                "world_points": surfaces.points, "world_points_conf": cache["world_points_conf"],
                "intrinsic": intrinsic, "extrinsic": surfaces.extrinsic, "depth": surfaces.geometry[2][..., None],
            }
            report["geometry_source"] = {
                "source": "surfel_dense_grid", "video_frame_map": str(frame_map) if frame_map else None,
                "row_count": len(surfaces.report["shelf_rows"]["rows"]),
                "pose_segments_accepted": sum(bool(s["accepted"]) for s in surfaces.report["segments"]),
            }
            del surfaces
        stages_seconds[active_stage] = time.monotonic() - active_stage_started_at
        active_stage = "load_pvs_masks"
        active_stage_started_at = time.monotonic()
        (
            masked_observations,
            background_points,
            background_frames,
            evidence_observations,
            background_normals,
        ) = _masked_observations(
            cache,
            image_paths,
            detections,
            global_mapping,
            report["per_global_id"],
            mask_cache_root,
            report["sam3_mask_cache"]["frames"],
            surface_tangents,
        )
        del surface_tangents
        all_object_points = [
            points
            for observations in masked_observations.values()
            for points in observations
            if len(points)
        ]
        if not all_object_points:
            raise FootprintStageError(
                "no mapped observations produced valid object points"
            )
        current_stat = cache_path.stat()
        if any(
            getattr(cache_stat, field) != getattr(current_stat, field)
            for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ):
            raise FootprintStageError("DA3 cache changed while preparing area geometry")
        stages_seconds[active_stage] = time.monotonic() - active_stage_started_at
        active_stage = "select_support_plane"
        active_stage_started_at = time.monotonic()
        try:
            plane, plane_diagnostics = select_support_plane_with_direction(
                background_points, background_frames, all_object_points,
                up_direction=orientation.normal_world,
                background_normals=background_normals,
            )
        except SupportPlaneSelectionError as error:
            report["plane"] = {"selected": None, **error.diagnostics}
            raise
        report["plane"] = {
            "selected": {
                "point": plane.point.tolist(),
                "normal": plane.normal.tolist(),
                "u_axis": plane.u_axis.tolist(),
                "v_axis": plane.v_axis.tolist(),
                "inlier_count": plane.inlier_count,
                "inlier_fraction": plane.inlier_fraction,
                "p95_residual_m": plane.p95_residual_m,
            },
            **plane_diagnostics,
        }
        stages_seconds[active_stage] = time.monotonic() - active_stage_started_at
        active_stage = "per_id_obb_union"
        active_stage_started_at = time.monotonic()
        for global_id, observation_points in masked_observations.items():
            per_id = report["per_global_id"][global_id]
            accepted = [points for points in observation_points if len(points) >= 32]
            if len(accepted) != len(observation_points):
                per_id["rejection"] = (
                    "observation has fewer than 32 valid masked points"
                )
                continue
            fused = np.concatenate(accepted)
            heights = (fused - plane.point) @ plane.normal
            elevated = fused[heights > 0.015]
            if len(elevated) < 64:
                per_id["rejection"] = "fused global id has fewer than 64 valid points"
                continue
            projected = project_to_plane(elevated, plane)
            balanced_projected = voxel_balance_projected(projected, voxel_size_m=0.005)
            per_id["projected_voxel_point_count"] = int(len(balanced_projected))
            if len(balanced_projected) < 64:
                per_id["rejection"] = (
                    "fused global id has fewer than 64 projected voxel points"
                )
                continue
            try:
                polygon, metrics = carton_footprint_polygon_from_projected(
                    balanced_projected
                )
            except FootprintError as error:
                per_id["rejection"] = str(error)
                per_id["component_diagnostics"] = error.diagnostics
                continue
            per_id.update(metrics)
            per_id["height_median_m"] = float(np.median(heights))
            per_id["observations_used"] = len(accepted)
            polygons[global_id] = polygon
        missing = sorted(set(masked_observations) - set(polygons), key=_global_id_key)
        if missing:
            raise FootprintStageError(
                "one or more global ids were rejected: " + ", ".join(missing)
            )
        precise_polygons = {
            key: set_precision(polygon, 0.0001) for key, polygon in polygons.items()
        }
        union = union_footprints(list(precise_polygons.values()))
        coarse_union = unary_union(
            [set_precision(polygon, 0.001) for polygon in polygons.values()]
        )
        accepted_area = float(union.area)
        coarse_area = float(coarse_union.area)
        sensitivity = abs(accepted_area - coarse_area)
        tolerance = max(0.005 * accepted_area, 1e-4)
        report["union"] = {
            "polygon_count": len(precise_polygons),
            "precision_grid_m": 0.0001,
            "sensitivity_grid_m": 0.001,
            "area_0_1mm_m2": accepted_area,
            "area_1mm_m2": coarse_area,
            "sensitivity_abs_m2": sensitivity,
            "sensitivity_tolerance_m2": tolerance,
        }
        if sensitivity > tolerance:
            raise FootprintStageError(
                "footprint union precision sensitivity exceeds tolerance"
            )
        polygons = precise_polygons
        report["status"] = "accepted"
        report["value_m2"] = accepted_area
    except (
        FootprintStageError,
        FootprintError,
        OSError,
        ValueError,
        KeyError,
    ) as error:
        if active_stage is not None and stages_seconds[active_stage] is None:
            stages_seconds[active_stage] = time.monotonic() - active_stage_started_at
        report["rejection_reason"] = str(error)
        polygons = {}
        union = None
    else:
        if active_stage is not None and stages_seconds[active_stage] is None:
            stages_seconds[active_stage] = time.monotonic() - active_stage_started_at
    formal_snapshot = FormalSnapshot(
        status=report["status"],
        value_m2=report["value_m2"],
        plane=plane,
        polygons=dict(polygons),
        union=union,
        rejection_reason=report.get("rejection_reason"),
    )
    shadow_started_at = time.monotonic()
    try:
        report["evidence"] = _attach_shadow_evidence(
            cache_path,
            cache_frame_ids,
            evidence_observations,
            formal_snapshot,
            evidence_arrays,
        )
    finally:
        stages_seconds["shadow_evidence"] = time.monotonic() - shadow_started_at
    artifact_paths = _publish_generation(
        output_dir,
        report,
        polygons,
        union,
        measurement_started_at=measurement_started_at,
    )
    report_path = Path(artifact_paths["measurement_report"])
    return {
        "success": report["status"] == "accepted",
        "status": report["status"],
        "report_path": str(report_path),
    }


def _load_cache(path: Path, *, backend: str = "da3") -> dict[str, np.ndarray]:
    spec = get_scene_backend(backend)
    if not path.is_file():
        raise FootprintStageError(f"{spec.label} cache is missing: {path}")
    with np.load(path, allow_pickle=False) as loaded:
        fields = _CACHE_FIELDS | ({"confidence_kind"} if spec.name == "promptda" else set())
        if spec.name == "promptda" and "network_image_sizes" in loaded.files:
            fields |= {"network_image_sizes"}
        missing = sorted(fields - set(loaded.files))
        if missing:
            raise FootprintStageError(
                f"{spec.label} cache missing required schema-v3 fields: " + ", ".join(missing)
            )
        return {key: loaded[key].copy() for key in fields}


def _validate_cache(
    cache: dict[str, np.ndarray], images: dict[int, Path], *, backend: str = "da3",
) -> dict[str, object]:
    spec = get_scene_backend(backend)
    if spec.name == "promptda":
        validate_scene_cache_metadata(cache, backend, error=FootprintStageError)
    schema = cache["cache_schema_version"]
    if schema.shape != () or int(schema) != 3:
        raise FootprintStageError("DA3 cache schema version must be exactly 3")
    is_metric = integer_scalar(
        cache["is_metric"], "is_metric", error=FootprintStageError
    )
    if is_metric != 1:
        raise FootprintStageError(
            f"DA3 cache is_metric must be 1 (metric model), got {is_metric}"
        )
    scale_factor = cache["scale_factor"]
    if scale_factor.shape != () or scale_factor.dtype.kind != "f":
        raise FootprintStageError("DA3 cache scale_factor must be a float scalar")
    if not np.isnan(float(scale_factor)) and float(scale_factor) <= 0:
        raise FootprintStageError("DA3 cache scale_factor must be positive")
    model = unicode_scalar(
        cache["source_model"], "source_model", error=FootprintStageError
    )
    convention = unicode_scalar(
        cache["affine_convention"], "affine_convention", error=FootprintStageError
    )
    preprocess_resolution = integer_scalar(
        cache["preprocess_resolution"],
        "preprocess_resolution",
        error=FootprintStageError,
    )
    preprocess_method = unicode_scalar(
        cache["preprocess_method"], "preprocess_method", error=FootprintStageError
    )
    if not _MODEL_ID.fullmatch(model):
        raise FootprintStageError("DA3 cache source_model is unsafe")
    if convention != "pixel_center_v1":
        raise FootprintStageError("DA3 cache affine convention must be pixel_center_v1")
    if preprocess_resolution <= 0:
        raise FootprintStageError("DA3 cache preprocess_resolution must be positive")
    if spec.name != "promptda" and preprocess_method != spec.preprocess_method:
        raise FootprintStageError(f"{spec.label} cache preprocess_method is unsupported")
    points = cache["world_points"]
    confidence = cache["world_points_conf"]
    image_ids = cache["image_ids"]
    sizes = cache["source_image_sizes"]
    affine = cache["source_to_processed_affine"]
    hashes = cache["source_image_sha256"]
    if (
        points.ndim != 4
        or points.shape[-1] != 3
        or confidence.shape != points.shape[:3]
    ):
        raise FootprintStageError(
            "DA3 world point/cache confidence shapes are inconsistent"
        )
    extrinsic = cache["extrinsic"]
    if extrinsic.shape != (len(points), 3, 4) or not np.isfinite(extrinsic).all():
        raise FootprintStageError("DA3 extrinsic must be finite per-frame 3x4 matrices")
    frame_count, height, width, _ = points.shape
    if image_ids.shape != (frame_count,) or image_ids.dtype.kind not in "iu":
        raise FootprintStageError("DA3 cache image_ids must be an integer vector")
    if len(set(int(value) for value in image_ids)) != frame_count:
        raise FootprintStageError("DA3 cache image_ids must be unique")
    if sizes.shape != (frame_count, 2) or affine.shape != (frame_count, 2, 3):
        raise FootprintStageError("DA3 cache source size or affine shape is invalid")
    if affine.dtype.kind not in "fiu":
        raise FootprintStageError(
            "DA3 cache source_to_processed_affine dtype must be numeric"
        )
    if sizes.dtype.kind not in "iu":
        raise FootprintStageError("DA3 cache source_image_sizes dtype must be integer")
    if hashes.shape != (frame_count,) or hashes.dtype.kind != "U":
        raise FootprintStageError("DA3 cache source_image_sha256 must be safe unicode")
    if not np.isfinite(affine).all() or np.any(sizes <= 0):
        raise FootprintStageError("DA3 cache source sizes or affine values are invalid")
    validate_affine_linear_parts(affine, error=FootprintStageError)
    for index, image_id in enumerate(image_ids):
        image_id = int(image_id)
        if image_id not in images:
            raise FootprintStageError(
                f"image {image_id} is absent from current dataset"
            )
        with Image.open(images[image_id]) as image:
            if tuple(sizes[index].tolist()) != image.size:
                raise FootprintStageError(
                    f"source image size mismatch for image {image_id}"
                )
        current_hash = _sha256(images[image_id])
        if str(hashes[index]) != current_hash:
            raise FootprintStageError(
                f"source image SHA256 mismatch for image {image_id}"
            )
        if spec.name == "promptda":
            expected_size = (
                image.size if preprocess_method == "promptda_native_pad14"
                else promptda_processed_size(image.width, image.height, preprocess_resolution)
            )
            if expected_size != (width, height):
                raise FootprintStageError("PromptDA cache processed grid differs from the selected RGB policy")
            expected_affine = resize_pixel_center_affine(image.width, image.height, width, height)
        else:
            expected_affine = _expected_pixel_center_affine(
                image.width, image.height, preprocess_resolution, height, width
            )
        if not np.allclose(affine[index], expected_affine, rtol=0.0, atol=1e-6):
            raise FootprintStageError(
                f"{spec.label} cache affine provenance mismatch for image {image_id}"
            )
    return {
        "schema_version": int(schema.item()),
        "source_model": model,
        "affine_convention": convention,
        "preprocess_resolution": preprocess_resolution,
        "preprocess_method": preprocess_method,
        "frame_count": int(frame_count),
        "processed_size": [int(width), int(height)],
        "image_ids": [int(value) for value in image_ids],
        "source_image_sha256": [str(value) for value in hashes],
    }


def _image_paths(images_dir: Path) -> dict[int, Path]:
    if not images_dir.is_dir():
        raise FootprintStageError(f"images directory is missing: {images_dir}")
    paths: dict[int, Path] = {}
    for path in images_dir.iterdir():
        if (
            path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            and path.stem.isdigit()
        ):
            image_id = int(path.stem)
            if image_id in paths:
                raise FootprintStageError(f"multiple source images have id {image_id}")
            paths[image_id] = path
    return paths


def _detection_paths(detections_dir: Path) -> dict[int, Path]:
    if not detections_dir.is_dir():
        raise FootprintStageError(f"detections directory is missing: {detections_dir}")
    paths: dict[int, Path] = {}
    for path in detections_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".json" and path.stem.isdigit():
            image_id = int(path.stem)
            if image_id in paths:
                raise FootprintStageError(
                    f"multiple detection JSON files have id {image_id}"
                )
            paths[image_id] = path
    return paths


def _validate_complete_source_ids(
    cache_ids: np.ndarray,
    image_paths: dict[int, Path],
    detection_paths: dict[int, Path],
) -> None:
    numeric_cache_ids = {int(value) for value in cache_ids}
    numeric_image_ids = set(image_paths)
    numeric_detection_ids = set(detection_paths)
    if numeric_cache_ids != numeric_image_ids:
        raise FootprintStageError(
            "numeric source image ids must exactly equal cache image ids "
            f"(cache={sorted(numeric_cache_ids)}, images={sorted(numeric_image_ids)})"
        )
    if numeric_cache_ids != numeric_detection_ids:
        raise FootprintStageError(
            "numeric detection JSON ids must exactly equal cache image ids "
            f"(cache={sorted(numeric_cache_ids)}, detections={sorted(numeric_detection_ids)})"
        )


def _load_detections(
    detection_paths: dict[int, Path],
) -> dict[int, list[dict[str, Any]]]:
    detections: dict[int, list[dict[str, Any]]] = {}
    for image_id, path in sorted(detection_paths.items()):
        try:
            objects = flatten_detection_objects(json.loads(path.read_text()))
        except (json.JSONDecodeError, ValueError) as error:
            raise FootprintStageError(
                f"invalid detection JSON for image {image_id}: {error}"
            ) from error
        checked: list[dict[str, Any]] = []
        for object_id, obj in enumerate(objects):
            bbox = _bbox(obj.get("position", obj.get("bbox")), image_id, object_id)
            checked.append({"image_id": image_id, "object_id": object_id, "bbox": bbox})
        detections[image_id] = checked
    return detections


def _load_mapping(
    path: Path, detections: dict[int, list[dict[str, Any]]]
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    if not path.is_file():
        raise FootprintStageError(f"global_mapping.json is missing: {path}")
    try:
        raw_bytes = path.read_bytes()
        raw = json.loads(raw_bytes)
    except json.JSONDecodeError as error:
        raise FootprintStageError(f"invalid global_mapping.json: {error}") from error
    if not isinstance(raw, dict) or not raw:
        raise FootprintStageError("global_mapping.json must be a nonempty object")
    expected = {
        (image_id, item["object_id"]): item
        for image_id, items in detections.items()
        for item in items
    }
    seen: set[tuple[int, int]] = set()
    mapping_by_id: dict[str, list[dict[str, Any]]] = {}
    for global_id, entries in raw.items():
        if not isinstance(entries, list) or not entries:
            raise FootprintStageError(f"global id {global_id!r} has no observations")
        string_id = str(global_id)
        checked: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise FootprintStageError(
                    f"global id {string_id} has invalid observation"
                )
            key = (entry.get("image_id"), entry.get("object_id"))
            if (
                not all(isinstance(value, int) for value in key)
                or key not in expected
                or key in seen
            ):
                raise FootprintStageError(
                    "mapping must contain each detection (frame, object_id) exactly once"
                )
            bbox = _bbox(entry.get("bbox"), key[0], key[1])
            if not np.allclose(bbox, expected[key]["bbox"], rtol=0.0, atol=0.0):
                raise FootprintStageError(
                    f"mapping bbox mismatch for image {key[0]} object {key[1]}"
                )
            seen.add(key)
            checked.append({**expected[key], "global_id": string_id})
        mapping_by_id[string_id] = checked
    if seen != set(expected):
        raise FootprintStageError(
            "mapping observations do not exactly equal the full detection collection"
        )
    return mapping_by_id, hashlib.sha256(raw_bytes).hexdigest()


def _masked_observations(
    cache: dict[str, np.ndarray],
    image_paths: dict[int, Path],
    detections: dict[int, list[dict[str, Any]]],
    mapping_by_id: dict[str, list[dict[str, Any]]],
    per_global_id: dict[str, Any],
    mask_cache_root: Path,
    mask_cache_frames: list[dict[str, object]],
    surface_tangents: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[
    dict[str, list[np.ndarray]],
    np.ndarray,
    np.ndarray,
    tuple[EvidenceObservation, ...],
    np.ndarray,
]:
    point_clouds = cache["world_points"]
    confidence = cache["world_points_conf"]
    frame_for_id = {
        int(image_id): index for index, image_id in enumerate(cache["image_ids"])
    }
    observations = {global_id: [] for global_id in mapping_by_id}
    evidence_observations: list[EvidenceObservation] = []
    background_points: list[np.ndarray] = []
    background_frames: list[np.ndarray] = []
    background_normals: list[np.ndarray] = []
    lookup = {
        (item["image_id"], item["object_id"]): item["global_id"]
        for entries in mapping_by_id.values()
        for item in entries
    }
    for image_id, frame_detections in detections.items():
        frame_index = frame_for_id[image_id]
        height, width = point_clouds.shape[1:3]
        affine = np.asarray(
            cache["source_to_processed_affine"][frame_index], dtype=np.float64
        )
        source_size_wh = tuple(
            int(value) for value in cache["source_image_sizes"][frame_index]
        )
        prompts = tuple(
            ProcessedDetectionPrompt(
                object_id=int(item["object_id"]),
                source_bbox_xyxy=tuple(float(value) for value in item["bbox"]),
                processed_bbox_xyxy=_map_bbox_affine(
                    item["bbox"], affine, (height, width)
                ),
            )
            for item in frame_detections
        )
        request = FrameMaskCacheRequest(
            cache_root=mask_cache_root,
            image_id=image_id,
            image_path=image_paths[image_id],
            source_size_wh=source_size_wh,
            processed_shape_hw=(height, width),
            source_to_processed_affine=affine,
            detections=prompts,
            inference_contract=PVS_INFERENCE_CONTRACT.copy(),
        )
        try:
            cache_result = load_complete_frame_masks(request)
        except FrameMaskCacheError as error:
            raise FootprintStageError(
                "canonical PVS mask cache is incomplete; "
                "run SKU matching first"
            ) from error
        masks_by_object_id = cache_result.masks_by_object_id
        expected_object_ids = {int(item["object_id"]) for item in frame_detections}
        if set(masks_by_object_id) != expected_object_ids:
            raise FootprintStageError(
                "canonical PVS mask cache is incomplete; "
                "run SKU matching first"
            )
        mask_cache_frames.append(
            {
                "image_id": image_id,
                "cache_event": cache_result.cache_event,
                "schema": cache_result.schema,
            }
        )
        all_masks = np.zeros((height, width), dtype=bool)
        valid_grid = _valid_points(point_clouds[frame_index], confidence[frame_index])
        for item in frame_detections:
            object_id = int(item["object_id"])
            processed_mask = np.asarray(masks_by_object_id[object_id], dtype=bool)
            if processed_mask.shape != (height, width):
                raise FootprintStageError(
                    "canonical PVS mask cache is incomplete; "
                    "run SKU matching first"
                )
            global_id = lookup[(image_id, item["object_id"])]
            diagnostic = {
                "image_id": image_id,
                "object_id": object_id,
                "valid_point_count": 0,
            }
            per_global_id.setdefault(global_id, {"observations": []})[
                "observations"
            ].append(diagnostic)
            evidence_observations.append(
                EvidenceObservation(
                    global_id=global_id,
                    image_id=image_id,
                    object_id=object_id,
                    processed_mask=processed_mask.copy(),
                    valid_mask=valid_grid.copy(),
                )
            )
            if not processed_mask.any():
                diagnostic["rejection"] = "processed PVS mask is empty"
                observations[global_id].append(np.empty((0, 3), dtype=float))
            else:
                valid = valid_grid & processed_mask
                points = point_clouds[frame_index][valid]
                diagnostic["valid_point_count"] = int(len(points))
                if len(points) < 32:
                    diagnostic["rejection"] = "mask has fewer than 32 valid DA3 points"
                observations[global_id].append(points)
            all_masks |= cv2.dilate(
                processed_mask.astype(np.uint8),
                np.ones((5, 5), dtype=np.uint8),
                iterations=1,
            ).astype(bool)
        valid_background = valid_grid & ~all_masks
        frame_background = point_clouds[frame_index][valid_background]
        background_points.append(frame_background)
        # Reuse the Surfel grid derivatives before selecting a height band;
        # slicing a wall by height must not turn it into horizontal evidence.
        if surface_tangents is None:
            u, v, _ = grid_tangents(
                point_clouds[frame_index : frame_index + 1],
                cache["extrinsic"][frame_index : frame_index + 1],
            )
            tangent_u, tangent_v = u[0], v[0]
        else:
            tangent_u, tangent_v = (t[frame_index] for t in surface_tangents)
        normals = np.cross(tangent_u, tangent_v)[valid_background]
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
        background_normals.append(normals)
        background_frames.append(
            np.full(len(frame_background), image_id, dtype=np.int32)
        )
    return (
        observations,
        np.concatenate(background_points),
        np.concatenate(background_frames),
        tuple(evidence_observations),
        np.concatenate(background_normals),
    )


def _map_bbox_affine(
    bbox_xyxy: list[float] | tuple[float, ...],
    affine: np.ndarray,
    processed_shape_hw: tuple[int, int],
) -> tuple[float, float, float, float]:
    return map_source_bbox_to_processed(bbox_xyxy, affine, processed_shape_hw)


def _attach_shadow_evidence(
    cache_path: Path,
    cache_frame_ids: np.ndarray,
    observations: tuple[EvidenceObservation, ...],
    formal_snapshot: FormalSnapshot,
    evidence_arrays: dict[str, np.ndarray] | None,
) -> dict[str, object]:
    try:
        return build_shadow_evidence(
            cache_path=cache_path,
            cache_frame_ids=cache_frame_ids,
            observations=observations,
            formal_snapshot=formal_snapshot,
            **({"geometry_arrays": evidence_arrays} if evidence_arrays is not None else {}),
        )
    except Exception as error:
        return {
            "mode": "shadow",
            "status": "failed_evidence",
            "reason": str(error),
            "mask_robustness": {"status": "failed_evidence", "reason": str(error)},
        }


def _valid_points(points: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(points).all(axis=-1)
        & (np.linalg.norm(points, axis=-1) > 0)
        & np.isfinite(confidence)
        & (confidence >= 1.0)
    )


def _write_artifacts(
    output_dir: Path, report: dict[str, Any], polygons: dict[str, Any], union: Any
) -> None:
    geojson_path = output_dir / "footprints.geojson"
    figure_path = output_dir / "top_down_footprint.png"
    accepted = report["status"] == "accepted"
    features: list[dict[str, Any]] = []
    if accepted:
        for global_id, polygon in polygons.items():
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(polygon),
                    "properties": {
                        "coordinate_space": "local_support_plane_meters",
                        "global_id": global_id,
                        "area_m2": float(polygon.area),
                        "observations_used": report["per_global_id"][global_id].get(
                            "observations_used", 0
                        ),
                    },
                }
            )
        if union is not None:
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(union),
                    "properties": {
                        "coordinate_space": "local_support_plane_meters",
                        "global_id": "union",
                        "area_m2": float(union.area),
                    },
                }
            )
    geojson_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "coordinate_space": "local_support_plane_meters",
                "status": report["status"],
                "measurement_complete": accepted,
                "features": features,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    figure, axis = plt.subplots(figsize=(6, 6))
    if accepted:
        for global_id, polygon in polygons.items():
            x_values, y_values = polygon.exterior.xy
            axis.plot(x_values, y_values, label=f"global id {global_id}")
        if union is not None:
            geometries = getattr(union, "geoms", [union])
            for geometry in geometries:
                x_values, y_values = geometry.exterior.xy
                axis.fill(x_values, y_values, alpha=0.2, color="black", label="union")
    else:
        axis.text(
            0.5,
            0.5,
            "REJECTED\nmeasurement incomplete",
            ha="center",
            va="center",
            color="firebrick",
            transform=axis.transAxes,
            fontsize=16,
        )
    axis.set_xlabel("support-plane u (m)")
    axis.set_ylabel("support-plane v (m)")
    axis.set_aspect("equal", adjustable="box")
    if accepted and polygons:
        axis.legend()
    figure.tight_layout()
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_fsynced_generation(
    runs_root: Path,
    run_id: str,
    report: dict[str, Any],
    polygons: dict[str, Any],
    union: Any,
    *,
    measurement_started_at: float | None = None,
    artifact_started_at: float | None = None,
) -> Path:
    runs_root.mkdir(parents=True, exist_ok=True)
    _fsync_directory(runs_root.parent)
    generation = runs_root / run_id
    if generation.exists():
        raise FileExistsError(f"artifact generation already exists: {generation}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=runs_root))
    try:
        _write_artifacts(temporary, report, polygons, union)
        performance = report.get("performance")
        if isinstance(performance, dict):
            stages = performance.get("stages_seconds")
            if isinstance(stages, dict) and artifact_started_at is not None:
                stages["artifact_creation"] = time.monotonic() - artifact_started_at
            if measurement_started_at is not None:
                performance["total_seconds_pre_publication"] = (
                    time.monotonic() - measurement_started_at
                )
        report_path = temporary / "measurement_report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        artifact_names = tuple(_GENERATION_ARTIFACTS.values())
        for name in artifact_names:
            _fsync_file(temporary / name)
        manifest = {
            "complete": True,
            "run_id": run_id,
            "sha256": {name: _sha256(temporary / name) for name in artifact_names},
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _fsync_file(manifest_path)
        _fsync_directory(temporary)
        os.rename(temporary, generation)
        _fsync_directory(runs_root)
        return generation
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def _atomic_replace_current(current_path: Path, pointer: dict[str, object]) -> None:
    payload = (
        json.dumps(pointer, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".CURRENT.", dir=current_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, current_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    try:
        _fsync_directory(current_path.parent)
    except OSError as error:
        _LOGGER.warning(
            "CURRENT was replaced with a complete generation, but directory durability "
            "could not be confirmed: %s",
            error,
        )


@contextlib.contextmanager
def _publication_lock(output_root: Path, *, exclusive: bool):
    locks_root = output_root / "locks"
    locks_root.mkdir(parents=True, exist_ok=True)
    lock_path = locks_root / "publication.lock"
    with lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _current_run_id_unlocked(output_root: Path) -> str:
    try:
        pointer = json.loads((output_root / "CURRENT").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise OSError(
            f"cannot resolve ground-stack artifact CURRENT: {error}"
        ) from error
    run_id = pointer.get("run_id") if isinstance(pointer, dict) else None
    if (
        not isinstance(pointer, dict)
        or pointer.get("complete") is not True
        or not isinstance(run_id, str)
        or re.fullmatch(r"[0-9a-f]{32}", run_id) is None
    ):
        raise OSError("ground-stack artifact CURRENT is invalid")
    return run_id


def _artifact_paths_from_current_unlocked(
    output_root: Path, *, expected_run_id: str
) -> dict[str, str]:
    run_id = _current_run_id_unlocked(output_root)
    if run_id != expected_run_id:
        raise OSError(
            "ground-stack artifact CURRENT does not match expected run "
            f"{expected_run_id}"
        )
    generation = output_root / "runs" / run_id
    if (
        not generation.is_dir()
        or {path.name for path in generation.iterdir()} != _GENERATION_FILES
    ):
        raise OSError("ground-stack artifact generation is incomplete")
    try:
        manifest = json.loads(
            (generation / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise OSError(f"cannot read ground-stack artifact manifest: {error}") from error
    expected_sha256 = {
        name: _sha256(generation / name) for name in _GENERATION_ARTIFACTS.values()
    }
    if (
        not isinstance(manifest, dict)
        or manifest.get("complete") is not True
        or manifest.get("run_id") != run_id
        or manifest.get("sha256") != expected_sha256
    ):
        raise OSError("ground-stack artifact manifest validation failed")
    return {
        key: str(generation / relative_path)
        for key, relative_path in _GENERATION_ARTIFACTS.items()
    }


def _artifact_paths_from_current(output_root: Path) -> dict[str, str]:
    with _publication_lock(output_root, exclusive=False):
        run_id = _current_run_id_unlocked(output_root)
        return _artifact_paths_from_current_unlocked(
            output_root, expected_run_id=run_id
        )


def resolve_current_footprint_artifacts(output_root: Path) -> dict[str, str]:
    """Return the verified artifact paths for the currently published generation."""
    return _artifact_paths_from_current(Path(output_root))


def _publish_generation(
    output_root: Path,
    report: dict[str, Any],
    polygons: dict[str, Any],
    union: Any,
    *,
    measurement_started_at: float | None = None,
) -> dict[str, str]:
    run_id = uuid.uuid4().hex
    report["artifacts"] = dict(_GENERATION_ARTIFACTS)
    artifact_started_at = time.monotonic()
    _write_fsynced_generation(
        output_root / "runs",
        run_id,
        report,
        polygons,
        union,
        measurement_started_at=measurement_started_at,
        artifact_started_at=artifact_started_at,
    )
    with _publication_lock(output_root, exclusive=True):
        _atomic_replace_current(
            output_root / "CURRENT", {"run_id": run_id, "complete": True}
        )
        return _artifact_paths_from_current_unlocked(
            output_root, expected_run_id=run_id
        )


def _bbox(value: Any, image_id: int, object_id: int) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or not all(isinstance(item, (int, float)) for item in value)
    ):
        raise FootprintStageError(
            f"invalid bbox for image {image_id} object {object_id}"
        )
    x1, y1, x2, y2 = (float(item) for item in value)
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        raise FootprintStageError(
            f"nonpositive bbox for image {image_id} object {object_id}"
        )
    return [x1, y1, x2, y2]


def _nearest_patch_multiple(value: int) -> int:
    down = (value // _PATCH_SIZE) * _PATCH_SIZE
    up = down + _PATCH_SIZE
    return max(1, up if abs(up - value) <= abs(value - down) else down)


def _expected_pixel_center_affine(
    original_width: int,
    original_height: int,
    preprocess_resolution: int,
    output_height: int,
    output_width: int,
) -> np.ndarray:
    scale = preprocess_resolution / float(max(original_width, original_height))
    resized_width = max(1, int(round(original_width * scale)))
    resized_height = max(1, int(round(original_height * scale)))
    processed_width = _nearest_patch_multiple(resized_width)
    processed_height = _nearest_patch_multiple(resized_height)
    if processed_width < output_width or processed_height < output_height:
        raise FootprintStageError(
            "DA3 cache preprocess dimensions are smaller than the final world grid"
        )
    crop_left = (processed_width - output_width) // 2
    crop_top = (processed_height - output_height) // 2
    scale_x = processed_width / float(original_width)
    scale_y = processed_height / float(original_height)
    return np.asarray(
        [
            [scale_x, 0.0, (scale_x - 1.0) / 2.0 - crop_left],
            [0.0, scale_y, (scale_y - 1.0) / 2.0 - crop_top],
        ],
        dtype=np.float64,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _global_id_key(value: str) -> tuple[int, str]:
    return (0, f"{int(value):020d}") if value.isdigit() else (1, value)
