"""Minimal schema-3 DA3 static web-viewer bundle exporter."""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from src.sku_masterdata import load_sku_masterdata_csv
from src.viewer_export_tuning import ViewerExportTuning
from utils.da3_cache_validation import validate_affine_linear_parts
from utils.global_id_mapper import GlobalIDMapper
from utils.global_object_index import build_global_object_index
from utils.matching_box_roles import nested_box_contents
from utils.scene_backend import is_scanner_cache
from utils.scene_orientation import fit_scene_orientation, get_scene_orientation
from utils.pointcloud_filter import (
    PointCloudFilterConfig, PreparedSceneFilter, filter_scene_points, prepare_scene_filter,
)
from utils.sam3_mask_cache import (
    FrameMaskCacheError,
    FrameMaskCacheRequest,
    ProcessedDetectionPrompt,
    PVS_INFERENCE_CONTRACT,
    SCHEMA as SAM3_MASK_CACHE_SCHEMA,
    load_complete_frame_masks,
    map_source_bbox_to_processed,
)

if TYPE_CHECKING:
    from src.display_footprint import DisplayTarget
    from src.viewer_surface_repair import RepairedSurfaces

_REQUIRED_CACHE_FIELDS = frozenset(
    {
        "cache_schema_version",
        "image_ids",
        "world_points",
        "world_points_conf",
        "images",
        "extrinsic",
        "source_image_sizes",
        "source_to_processed_affine",
    }
)
_GLOBAL_ID = re.compile(r"^(0|[1-9][0-9]*)$")
_IMAGE_ID_STEM = re.compile(r"(\d+)")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_THUMB_DIR = "thumbs"
_THUMB_SIZE = 128
_THUMB_PADDING = 0.10
_THUMB_JPEG_QUALITY = 85
_THUMB_BACKGROUND = (16, 31, 39)
MAX_BACKGROUND_POINTS = 500_000
MAX_PRODUCT_POINTS = 2_000_000
logger = logging.getLogger(__name__)


class WebViewerExportError(ValueError):
    """Raised when an input cannot produce a safe minimal viewer bundle."""


_CACHE_STAT_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")


def _cache_identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return tuple(getattr(stat, field) for field in _CACHE_STAT_FIELDS)


def _processed_intrinsics(path: Path, frame_count: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as scene:
        if "intrinsic" not in scene:
            raise WebViewerExportError("Display footprint and surface repair require processed camera intrinsics")
        intrinsic = scene["intrinsic"]
    if (
        intrinsic.shape != (frame_count, 3, 3)
        or not np.isfinite(intrinsic).all()
        or not np.allclose(intrinsic[:, 2], [0, 0, 1])
        or np.any(intrinsic[:, (0, 1), (0, 1)] <= 0)
    ):
        raise WebViewerExportError("Processed camera intrinsics are invalid")
    return intrinsic


def _product_regions(shape, valid_indices, labels, label_keys):
    gids = list(dict.fromkeys(gid for gid, _ in label_keys))
    lookup = {gid: i for i, gid in enumerate(gids)}
    region_for_label = np.asarray([lookup[gid] for gid, _ in label_keys], dtype=np.int32)
    regions = np.full(shape, -2, dtype=np.int32)
    regions.ravel()[valid_indices] = -1
    product = labels >= 0
    regions.ravel()[valid_indices[product]] = region_for_label[labels[product]]
    return regions, gids


def _repair_labeled_scene(cache, geometry, intrinsic, regions, gids, sources, frame_map, level_rotation):
    from src.viewer_surface_repair import repair_viewer_surfaces

    up = level_rotation[0][1] if level_rotation[1] else None
    if up is None and cache.get("scanner_geometry"):
        up = np.array([0., 1., 0.])
    return repair_viewer_surfaces(
        cache, geometry[2], intrinsic, regions, gids, frame_map,
        up=up,
        refine_poses=frame_map is not None and cache["predicted_poses"],
        source_images=sources, native_geometry=geometry,
    )


def prepare_footprint_surfaces(
    cache_path: Path, global_mapping: dict, source_images_dir: Path, mask_cache_root: Path,
    backend: str, video_frame_map: Path | None = None, *, level_rotation=None,
) -> RepairedSurfaces:
    """Run the same dense correction as the textured export, without sampling or encoding."""
    from src.surfel_export import grid_tangents
    from utils.scene_backend import get_scene_backend

    cache = _load_da3_cache(cache_path, backend=get_scene_backend(backend).label)
    intrinsic = _processed_intrinsics(cache_path, len(cache["image_ids"]))
    geometry = grid_tangents(cache["points"], cache["extrinsic"])
    valid_indices = np.flatnonzero(_viewer_valid_mask(cache, geometry[2]))
    objects = {gid: {"instances": [dict(obs) for obs in observations]}
               for gid, observations in global_mapping.items()}
    labels, keys = _instance_labels_v2(cache, objects, valid_indices, geometry[2].size, mask_cache_root)
    regions, gids = _product_regions(geometry[2].shape, valid_indices, labels, keys)
    sources = _resolve_source_images(source_images_dir)
    if level_rotation is None:
        orientation, _ = get_scene_orientation(cache_path)
        level_rotation = orientation.rotation, orientation.status == "fitted"
    return _repair_labeled_scene(cache, geometry, intrinsic, regions, gids,
                                [sources[int(i)] for i in cache["image_ids"]], video_frame_map, level_rotation)


@dataclass(frozen=True)
class PreparedViewerGeometry:
    """Task-local metric grid prepared before matching; never publishes a bundle."""

    cache_path: Path
    cache_identity: tuple[int, ...]
    source_images_dir: Path
    texture_edge: int
    tuning: ViewerExportTuning
    cache: dict[str, Any]
    geometry: tuple[np.ndarray, np.ndarray, np.ndarray]
    textures: Any
    frame_sharpness: np.ndarray | None
    filter_config: PointCloudFilterConfig
    valid_indices: np.ndarray
    scene_filter: PreparedSceneFilter | None
    backend: str = "DA3"


def prepare_web_viewer_geometry(
    *, da3_cache_path: Path, source_images_dir: Path,
    surfel_texture_edge: int = 1920, tuning: ViewerExportTuning | None = None,
    filter_config: PointCloudFilterConfig | None = None,
    prepare_filter: bool = True,
    backend: str = "DA3",
) -> PreparedViewerGeometry:
    """Prepare full grids/textures; the thread path shares one NN/SOR query."""
    from src.surfel_export import grid_tangents, prepare_surfel_textures
    from utils.scene_backend import get_scene_backend

    backend = get_scene_backend(backend).label

    tuning = tuning or ViewerExportTuning()
    filter_config = replace(filter_config or PointCloudFilterConfig())
    cache_path = Path(da3_cache_path).resolve()
    images_dir = Path(source_images_dir).resolve()
    identity = _cache_identity(cache_path)
    cache = _load_da3_cache(cache_path, backend=backend)
    geometry = grid_tangents(cache["points"], cache["extrinsic"])
    valid = _viewer_valid_mask(cache, geometry[2])
    valid_indices = np.flatnonzero(valid)
    valid_indices.flags.writeable = False
    if tuning.early_background_candidates:
        # Labels are unavailable here. NN/SOR must wait for the candidate domain.
        prepare_filter = False
        logger.info("Viewer early background candidates: deferring scene filter until labels")
    scene_filter = (
        prepare_scene_filter(
            cache["points"].reshape(-1, 3)[valid], filter_config,
            shared_neighbors=True,
        )
        if prepare_filter else None
    )
    textures = prepare_surfel_textures(cache, cache_path, images_dir, surfel_texture_edge)
    sharpness = None
    if tuning.single_owner:
        from src.surfel_ownership import frame_sharpness_weights

        sources = _resolve_source_images(images_dir)
        sharpness = frame_sharpness_weights([sources[int(i)] for i in cache["image_ids"]])
    if identity != _cache_identity(cache_path):
        raise WebViewerExportError("DA3 cache changed while preparing viewer geometry")
    return PreparedViewerGeometry(
        cache_path, identity, images_dir, surfel_texture_edge, tuning,
        cache, geometry, textures, sharpness, filter_config, valid_indices, scene_filter, backend,
    )


def export_web_viewer_bundle(
    *,
    dataset_name: str,
    da3_cache_path: Path,
    global_mapping_path: Path,
    output_dir: Path,
    source_images_dir: Path,
    sam3_mask_cache_root: Path,
    sku_masterdata_csv: Path | None = None,
    backend: str = "DA3",
    voxel_size_m: float = 0.005,
    filter_config: PointCloudFilterConfig | None = None,
    surfel_texture_edge: int | None = None,
    tuning: ViewerExportTuning | None = None,
    prepared: PreparedViewerGeometry | None = None,
    display_target: DisplayTarget | None = None,
    surface_video_frame_map: Path | None = None,
) -> dict[str, object]:
    """Publish up to 2M product points, balanced by global ID, plus 500K background."""
    tuning = tuning or ViewerExportTuning()
    filter_config = filter_config or PointCloudFilterConfig()
    if backend != "Pi3X":
        from utils.scene_backend import get_scene_backend

        try:
            backend = get_scene_backend(backend).label
        except ValueError as error:
            raise WebViewerExportError(f"Unsupported viewer backend: {backend}") from error
    repair_surfaces = (surfel_texture_edge is not None or display_target is not None) and backend in {"DA3", "PromptDA"}
    if repair_surfaces and surface_video_frame_map is None:
        dataset_map = Path(source_images_dir).parent / "video_frames.json"
        if dataset_map.is_file():
            surface_video_frame_map = dataset_map
    if surface_video_frame_map is not None and not repair_surfaces:
        raise WebViewerExportError("Surface video tracks require a DA3 or PromptDA Surfel export")
    if prepared is not None:
        if not isinstance(prepared, PreparedViewerGeometry):
            raise WebViewerExportError("prepared must be PreparedViewerGeometry")
        if backend == "Pi3X" or surfel_texture_edge is None:
            raise WebViewerExportError("prepared geometry requires metric-grid Surfel export")
        if prepared.backend != backend:
            raise WebViewerExportError("prepared geometry backend differs from export backend")
        if (prepared.cache_path != Path(da3_cache_path).resolve()
                or prepared.source_images_dir != Path(source_images_dir).resolve()
                or prepared.texture_edge != surfel_texture_edge or prepared.tuning != tuning
                or prepared.filter_config != filter_config):
            raise WebViewerExportError("prepared geometry inputs differ from export inputs")
        if prepared.cache_identity != _cache_identity(Path(da3_cache_path)):
            raise WebViewerExportError("DA3 cache changed since preparing viewer geometry")
    if surfel_texture_edge is None and replace(tuning, early_background_candidates=0) != ViewerExportTuning():
        raise WebViewerExportError("viewer export tuning requires Surfel export")
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise WebViewerExportError("dataset_name must be a non-empty string")
    voxel_size = _validate_export_options(voxel_size_m)
    cache_identity = (
        prepared.cache_identity if prepared is not None else _cache_identity(Path(da3_cache_path))
    ) if backend != "Pi3X" else None
    cache = prepared.cache if prepared is not None else (
        _load_pi3x_cache(Path(da3_cache_path), Path(source_images_dir))
        if backend == "Pi3X" else _load_da3_cache(Path(da3_cache_path), backend=backend)
    )
    geometry_options = {}
    if display_target is not None or repair_surfaces:
        if backend == "Pi3X":
            raise WebViewerExportError("Display footprint requires DA3 or PromptDA")
        geometry_options["display_intrinsic"] = _processed_intrinsics(da3_cache_path, len(cache["image_ids"]))
        if display_target is not None:
            geometry_options["display_target"] = display_target
        if surface_video_frame_map is not None:
            geometry_options["surface_video_frame_map"] = surface_video_frame_map
    objects = build_global_object_index(GlobalIDMapper(str(Path(global_mapping_path))))
    source_images = _resolve_source_images(Path(source_images_dir))
    if repair_surfaces:
        geometry_options["surface_sources"] = [source_images[int(i)] for i in cache["image_ids"]]
    frame_sharpness = prepared.frame_sharpness if prepared is not None else None
    if tuning.single_owner and prepared is None:
        from src.surfel_ownership import frame_sharpness_weights

        frame_sharpness = frame_sharpness_weights(
            [source_images[int(image_id)] for image_id in cache["image_ids"]]
        )
    orientation = None
    level_rotation = None
    if backend != "Pi3X":
        orientation, _cache_event = get_scene_orientation(Path(da3_cache_path))
        if cache_identity != _cache_identity(Path(da3_cache_path)):
            raise WebViewerExportError("DA3 cache changed while preparing viewer geometry")
        level_rotation = (orientation.rotation, orientation.status == "fitted")
    sampled = _sample_points(
        cache,
        objects,
        mask_cache_root=Path(sam3_mask_cache_root),
        voxel_size=voxel_size,
        filter_config=filter_config,
        adaptive_surfels=surfel_texture_edge is not None,
        scanner_display=backend == "PromptDA" and bool(cache.get("scanner_geometry")),
        ground_height=(-orientation.plane_offset_m if orientation is not None
                       and orientation.status == "fitted" and orientation.plane_offset_m is not None else None),
        level_rotation=level_rotation,
        tuning=tuning,
        frame_sharpness=frame_sharpness,
        prepared_geometry=prepared,
        **geometry_options,
    )
    if surfel_texture_edge is not None:
        from src.surfel_export import prepare_surfels

        surface_cache = sampled.pop("surface_cache", cache)
        textures = None if prepared is None else prepared.textures
        if textures is not None and not np.array_equal(surface_cache["extrinsic"], cache["extrinsic"]):
            textures = replace(textures, frames=[
                {**frame, "extrinsic": e.tolist()}
                for frame, e in zip(textures.frames, surface_cache["extrinsic"], strict=True)
            ])
        sampled["surfel_files"] = prepare_surfels(
            surface_cache, sampled["source_indices"], Path(da3_cache_path),
            Path(source_images_dir), surfel_texture_edge,
            scales=sampled.pop("surfel_scales"), geometry=sampled.pop("surfel_geometry"),
            prepared_textures=textures,
        )
    _attach_point_index_ranges(
        objects, sampled["instance_labels"], sampled["label_keys"]
    )
    # A confirmed box covering two distinct products is retained in the
    # matching evidence. It cannot supply a separately selectable product.
    objects = {
        gid: obj for gid, obj in objects.items()
        if not obj["instances"] or any(not obs.get("compound_detection") for obs in obj["instances"])
    }
    if "orbit_display" in sampled:
        matched = len(objects)
        visible_gids = {sampled["label_keys"][i][0]
                        for i in np.unique(sampled["instance_labels"]) if i >= 0}
        objects = {gid: obj for gid, obj in objects.items() if gid in visible_gids}
        sampled["orbit_display"].update(matched_objects=matched, visible_objects=len(objects))
    thumbnails = _generate_thumbnails(objects, source_images)
    manifest = {
        "schema_version": "3.0.0",
        "backend": backend,
        "dataset_name": dataset_name,
        "frame_count": int(len(cache["image_ids"])),
        "measurement": {
            "coordinate_unit": cache.get("coordinate_unit", "unknown") if backend != "Pi3X" else "unknown",
            "horizontal_plane": "viewer_xz",
            "orientation_status": "fitted" if sampled["level_rotation"][1] else "not_found",
        },
        "display_bounds": _robust_display_bounds(sampled["positions"]),
        "world_to_view": [
            float(value)
            for value in _compute_world_to_view(
                sampled["filtered_points"], sampled["level_rotation"]
            ).reshape(-1)
        ],
    }
    if "orbit_display" in sampled:
        manifest["scene_scope"] = "orbit_display"
    if display_target is not None:
        footprint = sampled["display_footprint"]
        transform = manifest["world_to_view"]
        footprint["outline_xz"] = [
            [x + transform[3], z + transform[11]] for x, z in footprint["outline_xz"]
        ]
        if footprint["outline_xz"] and orientation is not None and orientation.plane_offset_m is not None:
            # The leveling rotation maps the fitted plane normal to +Y.
            footprint["plane_y"] = transform[7] - orientation.plane_offset_m
        manifest["display_footprint"] = footprint
    minimal_objects = _minimal_objects(objects, point_count=len(sampled["positions"]))
    sku_masterdata = None if sku_masterdata_csv is None else load_sku_masterdata_csv(
        Path(sku_masterdata_csv),
        {
            sku["sku_id"]
            for entry in minimal_objects.values()
            for sku in entry["ordered_skus"]
        },
    )
    generation = _publish_bundle(
        Path(output_dir),
        manifest,
        minimal_objects,
        sku_masterdata,
        sampled,
        thumbnails,
    )
    if display_target is not None:
        logger.info(
            "Display footprint: %s, area_m2=%s, reason=%s",
            footprint["status"], footprint["area_m2"], footprint["reason"],
        )
    return {
        "output_dir": str(Path(output_dir)),
        "manifest_path": str(generation / "manifest.json"),
        "point_count": int(len(sampled["positions"])),
        "thumbnail_count": len(thumbnails),
        **({"display_footprint": manifest["display_footprint"]} if display_target is not None else {}),
        **({"surface_repair": sampled["surface_repair"]} if "surface_repair" in sampled else {}),
    }


def publish_sku_masterdata_for_current_bundle(
    output_dir: Path, sku_masterdata_csv: Path
) -> Path:
    """Clone the current complete bundle and atomically add its SKU metadata."""
    root = Path(output_dir)
    try:
        pointer = json.loads((root / "CURRENT").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WebViewerExportError("Viewer bundle CURRENT is invalid") from error
    run_id = pointer.get("run_id") if isinstance(pointer, dict) else None
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id:
        raise WebViewerExportError("Viewer bundle CURRENT run_id is invalid")
    source = root / "runs" / run_id
    if not source.is_dir():
        raise WebViewerExportError("Viewer bundle CURRENT run is missing")
    try:
        objects = json.loads((source / "objects.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WebViewerExportError("Viewer bundle objects.json is invalid") from error
    if not isinstance(objects, dict):
        raise WebViewerExportError("Viewer bundle objects.json is invalid")
    sku_ids: set[str] = set()
    for entry in objects.values():
        candidates = entry.get("ordered_skus") if isinstance(entry, dict) else None
        if not isinstance(candidates, list):
            raise WebViewerExportError("Viewer bundle ordered_skus is invalid")
        for candidate in candidates:
            sku_id = candidate.get("sku_id") if isinstance(candidate, dict) else None
            if not isinstance(sku_id, str):
                raise WebViewerExportError("Viewer bundle SKU ID is invalid")
            sku_ids.add(sku_id)
    sku_masterdata = load_sku_masterdata_csv(Path(sku_masterdata_csv), sku_ids)
    runs_root = root / "runs"
    next_run_id = uuid.uuid4().hex
    temporary = Path(tempfile.mkdtemp(prefix=f".{next_run_id}.", dir=runs_root))
    generation = runs_root / next_run_id
    try:
        shutil.copytree(source, temporary, dirs_exist_ok=True)
        _write_json(temporary / "sku_masterdata.json", sku_masterdata)
        os.rename(temporary, generation)
        _atomic_replace_current(root / "CURRENT", {"run_id": next_run_id})
        return generation
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def _validate_export_options(voxel_size_m: float) -> float:
    if isinstance(voxel_size_m, bool):
        raise WebViewerExportError("voxel_size_m must be a positive finite number")
    try:
        voxel_size = float(voxel_size_m)
    except (TypeError, ValueError) as error:
        raise WebViewerExportError(
            "voxel_size_m must be a positive finite number"
        ) from error
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise WebViewerExportError("voxel_size_m must be a positive finite number")
    return voxel_size


def _load_pi3x_cache(path: Path, source_images_dir: Path) -> dict[str, Any]:
    """Read native Pi3X coordinates and its recorded resize/crop transforms."""
    with np.load(path, allow_pickle=False) as loaded:
        cache = {key: loaded[key] for key in (
            "image_ids", "world_points", "world_points_conf", "images", "extrinsic"
        )}
    transforms = json.loads(path.with_name("transforms.json").read_text())
    frames = {int(frame["image_id"]): frame for frame in transforms["frames"]}
    sources = _resolve_source_images(source_images_dir)
    affine, sizes = [], []
    for image_id in cache["image_ids"]:
        frame = frames[int(image_id)]
        sx, sy = frame["scales"]
        left, top = frame["batch_padding"]
        affine.append([[sx, 0, left], [0, sy, top - frame["crop_start_y"]]])
        with Image.open(sources[int(image_id)]) as image:
            sizes.append(image.size)
    points = cache["world_points"]
    if points.ndim != 4 or points.shape[-1] != 3 or cache["images"].shape != points.shape or cache["world_points_conf"].shape != points.shape[:3]:
        raise WebViewerExportError("Pi3X points, colors and confidence must share a frame grid")
    if tuple(transforms["padded_size"]) != (points.shape[2], points.shape[1]):
        raise WebViewerExportError("Pi3X transforms do not match the cache grid")
    return {
        "image_ids": cache["image_ids"], "points": points,
        "confidence": cache["world_points_conf"], "images": cache["images"],
        "extrinsic": cache["extrinsic"][:, :3, :4].astype(np.float64),
        "affine": np.asarray(affine, dtype=np.float64),
        "source_image_sizes": np.asarray(sizes, dtype=np.int32),
    }


def _load_da3_cache(path: Path, *, backend: str = "DA3") -> dict[str, Any]:
    try:
        with np.load(path, allow_pickle=False) as loaded:
            if backend == "PromptDA":
                from utils.scene_backend import validate_scene_cache_metadata

                validate_scene_cache_metadata(loaded, backend, error=WebViewerExportError)
            missing = sorted(_REQUIRED_CACHE_FIELDS - set(loaded.files))
            if missing:
                raise WebViewerExportError(
                    "DA3 cache missing required fields: " + ", ".join(missing)
                )
            cache = {field: loaded[field].copy() for field in _REQUIRED_CACHE_FIELDS}
            scanner = is_scanner_cache(loaded)
            scanner_alignment = (json.loads(loaded["scanner_depth_alignment"].item())
                                 if "scanner_depth_alignment" in loaded else None)
            source = loaded["camera_source"] if "camera_source" in loaded.files else None
            predicted_poses = (
                backend == "DA3" and source is not None
                and source.shape == () and source.item() == "predicted"
            )
            metric = loaded["is_metric"] if "is_metric" in loaded.files else None
            coordinate_unit = (
                "m" if metric is not None and metric.shape == ()
                and metric.dtype.kind in "biuf" and metric.item() == 1 else "unknown"
            )
    except WebViewerExportError:
        raise
    except (OSError, ValueError) as error:
        raise WebViewerExportError(f"cannot load DA3 cache {path}: {error}") from error

    schema = cache["cache_schema_version"]
    if schema.shape != () or schema.dtype.kind not in "iu" or int(schema.item()) != 3:
        raise WebViewerExportError("DA3 cache schema version must be exactly 3")
    points, confidence, images = (
        cache["world_points"],
        cache["world_points_conf"],
        cache["images"],
    )
    if (
        points.dtype != np.dtype(np.float32)
        or points.ndim != 4
        or points.shape[-1] != 3
    ):
        raise WebViewerExportError(
            "DA3 cache world_points must be float32 with shape (N, H, W, 3)"
        )
    frame_count, height, width, _ = points.shape
    if frame_count < 1 or height < 1 or width < 1:
        raise WebViewerExportError("DA3 cache world_points grid must be nonempty")
    if confidence.dtype != np.dtype(np.float32) or confidence.shape != points.shape[:3]:
        raise WebViewerExportError(
            "DA3 cache world_points_conf must be float32 and align with world_points"
        )
    if images.dtype != np.dtype(np.uint8) or images.shape != (
        frame_count,
        height,
        width,
        3,
    ):
        raise WebViewerExportError("DA3 cache images must align with world_points")
    image_ids = cache["image_ids"]
    if image_ids.dtype.kind not in "iu" or image_ids.shape != (frame_count,):
        raise WebViewerExportError("DA3 cache image_ids must align with frames")
    if len({int(value) for value in image_ids}) != frame_count:
        raise WebViewerExportError("DA3 cache image_ids must be unique")
    int32 = np.iinfo(np.int32)
    if (image_ids.dtype.kind == "i" and np.any(image_ids < int32.min)) or np.any(
        image_ids > int32.max
    ):
        raise WebViewerExportError("DA3 cache image_ids cannot be represented as int32")
    extrinsic = cache["extrinsic"]
    if (
        extrinsic.dtype.kind != "f"
        or extrinsic.ndim != 3
        or extrinsic.shape[0] != frame_count
    ):
        raise WebViewerExportError(
            "DA3 cache extrinsic must be a per-frame transform stack"
        )
    if extrinsic.shape[1:] == (4, 4):
        extrinsic = extrinsic[:, :3, :4]
    if extrinsic.shape[1:] != (3, 4) or not np.isfinite(extrinsic).all():
        raise WebViewerExportError("DA3 cache extrinsic is invalid")
    sizes, affine = cache["source_image_sizes"], cache["source_to_processed_affine"]
    if (
        sizes.dtype.kind not in "iu"
        or sizes.shape != (frame_count, 2)
        or np.any(sizes <= 0)
    ):
        raise WebViewerExportError("DA3 cache source_image_sizes is invalid")
    if (
        affine.dtype.kind not in "fiu"
        or affine.shape != (frame_count, 2, 3)
        or not np.isfinite(affine).all()
    ):
        raise WebViewerExportError("DA3 cache source_to_processed_affine is invalid")
    validate_affine_linear_parts(affine, error=WebViewerExportError)
    return {
        "image_ids": image_ids.astype(np.int32, copy=False),
        "points": points,
        "confidence": confidence,
        "images": images,
        "affine": affine.astype(np.float64, copy=False),
        "extrinsic": extrinsic.astype(np.float64, copy=False),
        "predicted_poses": predicted_poses,
        "scanner_geometry": scanner,
        "scanner_depth_alignment": scanner_alignment,
        "source_image_sizes": sizes,
        "coordinate_unit": coordinate_unit,
    }


def _sample_product_points(
    indices: np.ndarray, labels: np.ndarray, label_keys: list[tuple[str, int]],
    *, sample_group=None,
) -> np.ndarray:
    """Share a fixed point budget equally across nonempty global IDs.

    Multiple frame observations belong to the same group. Small groups retain
    every point; unused quotas are redistributed. Plain points use fixed-seed
    uniform sampling. Surfel export supplies a deterministic edge sampler for
    selection inside the same quotas.
    """
    if len(indices) <= MAX_PRODUCT_POINTS:
        return indices if sample_group is None else sample_group(indices, len(indices))
    label_gids = np.asarray([int(gid) for gid, _ in label_keys], dtype=np.int64)
    gids = label_gids[labels[indices]]
    order = np.argsort(gids, kind="stable")
    _, counts = np.unique(gids[order], return_counts=True)
    quotas = np.zeros(len(counts), dtype=np.int64)
    remaining = MAX_PRODUCT_POINTS
    while remaining:
        active = np.flatnonzero(quotas < counts)
        share, extra = divmod(remaining, len(active))
        if share == 0:
            quotas[active[:extra]] += 1
            break
        grants = np.minimum(counts[active] - quotas[active], share)
        quotas[active] += grants
        remaining -= int(grants.sum())
    offsets = np.concatenate([[0], np.cumsum(counts)])
    rng = np.random.default_rng(42)
    selected = []
    for i, quota in enumerate(quotas):
        group = indices[order[offsets[i]:offsets[i + 1]]]
        if sample_group is not None:
            selected.append(sample_group(group, int(quota)))
        else:
            selected.append(group if quota == len(group) else rng.choice(group, size=int(quota), replace=False))
    return np.sort(np.concatenate(selected))


def _select_background_voxels(
    points: np.ndarray,
    confidence: np.ndarray,
    background: np.ndarray,
    voxel_size: float,
) -> np.ndarray:
    """Keep each voxel's first highest-confidence point, in first-seen voxel order."""
    if len(background) == 0:
        return np.empty(0, dtype=np.int64)
    scaled = np.floor(points[background] / voxel_size)
    limits = np.iinfo(np.int64)
    if (
        not np.isfinite(scaled).all()
        or np.any(scaled < limits.min)
        or np.any(scaled > limits.max)
    ):
        raise WebViewerExportError("DA3 voxel keys exceed int64 representation")
    voxels = scaled.astype(np.int64)
    # lexsort is stable: equal confidence within a voxel retains input order.
    order = np.lexsort((
        -confidence[background], voxels[:, 2], voxels[:, 1], voxels[:, 0],
    ))
    sorted_voxels = voxels[order]
    starts = np.concatenate((
        [0], np.flatnonzero(np.any(sorted_voxels[1:] != sorted_voxels[:-1], axis=1)) + 1,
    ))
    # A later winner must not change the voxel's first-seen position: this order
    # also feeds fixed-seed background sampling.
    first_seen = np.minimum.reduceat(order, starts)
    return background[order[starts[np.argsort(first_seen)]]]


def _viewer_valid_mask(cache: dict[str, Any], depth: np.ndarray | None = None) -> np.ndarray:
    """Original flattened domain, including positive camera depth for Surfels."""
    points = cache["points"].reshape(-1, 3)
    valid = (
        np.isfinite(points).all(axis=1)
        & np.any(points != 0, axis=1)
        & np.isfinite(cache["confidence"].reshape(-1))
    )
    if depth is not None:
        valid &= depth.ravel() > 0
    return valid


def _sample_points(
    cache: dict[str, Any],
    objects: dict[str, Any],
    *,
    mask_cache_root: Path,
    voxel_size: float,
    filter_config: PointCloudFilterConfig,
    adaptive_surfels: bool = False,
    scanner_display: bool = False,
    ground_height: float | None = None,
    level_rotation: tuple[np.ndarray, bool] | None = None,
    tuning: ViewerExportTuning | None = None,
    frame_sharpness: np.ndarray | None = None,
    prepared_geometry: PreparedViewerGeometry | None = None,
    display_target: DisplayTarget | None = None,
    display_intrinsic: np.ndarray | None = None,
    surface_video_frame_map: Path | None = None,
    surface_sources: list[Path] | None = None,
) -> dict[str, Any]:
    if prepared_geometry is not None and (
        not adaptive_surfels or cache is not prepared_geometry.cache
        or filter_config != prepared_geometry.filter_config
    ):
        raise WebViewerExportError("prepared geometry requires its original Surfel cache/config")
    tuning = tuning or ViewerExportTuning()
    early_background = tuning.early_background_candidates
    flat_points = cache["points"].reshape(-1, 3)
    flat_confidence = cache["confidence"].reshape(-1)
    flat_colors = cache["images"].reshape(-1, 3)
    valid = _viewer_valid_mask(cache)
    repair = None
    scene_filter = None if prepared_geometry is None else prepared_geometry.scene_filter
    needs_grid = adaptive_surfels or early_background or surface_sources is not None
    if needs_grid:
        from src.surfel_export import grid_tangents
        from src.surfel_sampling import EdgeAdaptiveSampler

        native_u, native_v, depth = (
            grid_tangents(cache["points"], cache["extrinsic"])
            if prepared_geometry is None else prepared_geometry.geometry
        )
        if adaptive_surfels or surface_sources is not None:
            valid = _viewer_valid_mask(cache, depth)
        elif np.any(valid & (~np.isfinite(depth.reshape(-1)) | (depth.reshape(-1) <= 0))):
            raise WebViewerExportError(
                "early background sampling requires positive camera depth for every valid point"
            )
    valid_indices = np.flatnonzero(valid)
    if prepared_geometry is not None and not np.array_equal(
        valid_indices, prepared_geometry.valid_indices
    ):
        raise WebViewerExportError("prepared geometry valid point domain/order changed")
    if level_rotation is None:
        level_rotation = _fit_level_rotation(flat_points[valid], cache["extrinsic"])
    labels, label_keys = _instance_labels_v2(
        cache, objects, valid_indices, len(flat_points), mask_cache_root
    )
    if needs_grid:
        # Keep semantic boundaries distinct even when neighboring products are
        # on the same depth plane. Multiple observations of one global ID share
        # a region; background has its own region.
        regions, gids = _product_regions(depth.shape, valid_indices, labels, label_keys)
        if surface_sources is not None and (
            cache.get("scanner_geometry") or np.any(labels >= 0) or surface_video_frame_map is not None
        ):
            repair = _repair_labeled_scene(
                cache, (native_u, native_v, depth), display_intrinsic, regions, gids,
                surface_sources, surface_video_frame_map, level_rotation,
            )
            if repair.points is not cache["points"]:
                scene_filter = None
            cache = {**cache, "points": repair.points, "extrinsic": repair.extrinsic}
            native_u, native_v, depth = repair.geometry
    if adaptive_surfels or early_background:
        # A bounded sample of native one-pixel tangents estimates spacing. Zero
        # spacing denotes a wholly degenerate grid, whose surfels have no area.
        steps = np.concatenate([
            np.linalg.norm(tangent.reshape(-1, 3)[valid_indices[::16]], axis=1)
            for tangent in (native_u, native_v)
        ])
        steps = steps[np.isfinite(steps) & (steps > 0)]
        spacing = float(np.median(steps)) if len(steps) else 0.0
        sampler = EdgeAdaptiveSampler(
            depth, valid.reshape(depth.shape), spacing, regions.reshape(depth.shape),
            background_weights=tuning.background_edge_weights,
        )
    display_footprint = None
    if display_target is not None:
        from src.display_footprint import measure_display_footprint

        # Preserve all dense observations for footprint visibility voting.
        products = (labels >= 0) & (flat_confidence[valid_indices] >= 1.0)
        display_footprint = measure_display_footprint(
            {**cache, "intrinsic": display_intrinsic},
            products=valid_indices[products],
            valid=valid & (flat_confidence >= 1.0),
            references=display_target,
            level_rotation=level_rotation,
            product_ids=regions.ravel()[valid_indices[products]] if display_target == "camera_loop" else None,
        )
    valid_points = cache["points"].reshape(-1, 3)[valid].astype(np.float64, copy=False)
    if early_background:
        # Full-grid support remains available to both candidate selection and
        # final Surfel scale estimation; filtering sees only original candidates.
        full_background = np.flatnonzero(labels < 0)
        full_background_sources = valid_indices[full_background]
        background_candidates = _select_background_voxels(
            valid_points, flat_confidence[valid], full_background, voxel_size,
        )
        selected, _ = sampler.select(
            valid_indices[background_candidates], min(len(background_candidates), early_background),
            support_indices=full_background_sources,
        )
        candidates = np.sort(np.concatenate([
            np.flatnonzero(labels >= 0), background_candidates[selected],
        ]))
        candidate_keep = filter_scene_points(
            valid_points[candidates], filter_config, protect_mask=labels[candidates] >= 0,
        )
        keep_filter = np.zeros(len(valid_indices), dtype=bool)
        keep_filter[candidates[candidate_keep]] = True
        early_counts = {
            "full_valid_background": len(full_background),
            "voxel_background_candidates": len(background_candidates),
            "background_candidates": len(selected),
            "background_after_geometry_filter": int(np.count_nonzero(keep_filter & (labels < 0))),
        }
        logger.info("Viewer early background geometry domain (no refill): %s", early_counts)
    else:
        keep_filter = filter_scene_points(
            valid_points, filter_config, protect_mask=labels >= 0,
            prepared=scene_filter,
        )
    if adaptive_surfels and (tuning.quality_filter or tuning.single_owner):
        from src.viewer_point_quality import camera_centers

        centers = camera_centers(cache["extrinsic"])
    if adaptive_surfels and tuning.quality_filter:
        from src.viewer_point_quality import pixel_quality_drop, viewer_quality_keep

        drop, counts = pixel_quality_drop(
            depth=depth, valid=valid.reshape(depth.shape), confidence=cache["confidence"],
            u=native_u, v=native_v, points=cache["points"], centers=centers, spacing=spacing,
        )
        before = int(keep_filter.sum())
        keep_filter &= viewer_quality_keep(indices=valid_indices, labels=labels, drop=drop)
        logger.info("Viewer quality removed %d points; grid rules %s", before - int(keep_filter.sum()), counts)
    if adaptive_surfels and tuning.product_spill_trim:
        from src.viewer_point_quality import product_spill_keep

        before = int(keep_filter.sum())
        keep_filter &= product_spill_keep(indices=valid_indices, labels=labels, depth=depth)
        logger.info("Viewer product spill removed %d points", before - int(keep_filter.sum()))
    if repair is not None:
        keep_filter &= repair.keep.ravel()[valid_indices]
    orbit_report = None
    if adaptive_surfels and scanner_display and repair is not None:
        from src.scanner_orbit_display import scanner_orbit_display_mask

        rotation = level_rotation[0] if level_rotation[1] else np.eye(3)
        crop = scanner_orbit_display_mask(cache["points"], regions, cache["extrinsic"], rotation, ground_height)
        if crop is not None:
            from src.scanner_free_space import filter_scanner_free_space

            dense_keep, report = crop
            before = int(keep_filter.sum())
            dense_keep.ravel()[valid_indices] &= keep_filter
            dense_keep &= valid.reshape(depth.shape)
            after_crop = int(dense_keep.sum())
            dense_keep, votes = filter_scanner_free_space(
                cache["points"], depth, display_intrinsic, cache["extrinsic"], dense_keep,
            )
            if dense_keep.any():
                from src.scanner_overhead import remove_detached_overhead

                dense_keep, overhead = remove_detached_overhead(cache["points"], regions, dense_keep, rotation[1])
                report["detached_overhead"] = overhead
            visible = dense_keep.ravel()[valid_indices]
            if np.any(visible & (labels >= 0)):
                keep_filter = visible
                orbit_report = report
                report.update(input_points=before, cropped_points=after_crop,
                              retained_points=int(visible.sum()), free_space=votes)
                repair.report["orbit_display"] = report
                logger.info("Scanner orbit display: %s", report)
    filtered_points = valid_points[keep_filter]
    if len(filtered_points) == 0:
        raise WebViewerExportError("DA3 point filtering removed every valid point")
    if adaptive_surfels and tuning.single_owner:
        from src.surfel_ownership import select_single_owner

        if frame_sharpness is None:
            raise WebViewerExportError("single-owner export requires frame sharpness weights")
        started = time.monotonic()
        kept = np.flatnonzero(keep_filter)
        sources = valid_indices[kept]
        # Ownership must group observations of the same global ID across frames.
        # Keep the original instance labels for point ranges and thumbnail identity.
        own = select_single_owner(
            points=valid_points[kept], frames=sources // (depth.shape[1] * depth.shape[2]),
            labels=regions.ravel()[sources],
            normals=np.cross(native_u.reshape(-1, 3)[sources], native_v.reshape(-1, 3)[sources]),
            centers=centers, confidence=flat_confidence[sources], sharpness=frame_sharpness,
            spacing=spacing, patch_cells=tuning.owner_patch_cells,
        )
        keep_filter[kept[~own]] = False
        logger.info("Viewer single-owner removed %d/%d points in %.3f s", int((~own).sum()), len(kept), time.monotonic() - started)
    original_labels = labels
    labels = labels[keep_filter]
    points = valid_points[keep_filter]
    confidence = flat_confidence[valid][keep_filter]
    colors = flat_colors[valid][keep_filter]
    protected = np.flatnonzero(labels >= 0)
    background = np.flatnonzero(labels < 0)
    background_budget = MAX_BACKGROUND_POINTS
    sweep = adaptive_surfels and repair is not None and repair.report.get("sweep_source_selection")
    if ((sweep and sweep["removed_samples"]) or orbit_report is not None) and not early_background:
        # Source selection has already removed coincident views. On a shelf the
        # unlabelled gaps, bottle caps and price rails also need continuous RGB.
        # Reuse unused product slots within the existing total transfer budget.
        background_budget += max(0, MAX_PRODUCT_POINTS - len(protected))
        background_keep = background
    else:
        background_keep = _select_background_voxels(points, confidence, background, voxel_size)
    sample_group = None
    if adaptive_surfels:
        filtered_indices = valid_indices[keep_filter]
        scales = np.empty((len(filtered_indices), 2), dtype=np.float32)

        def sample_group(group, budget, *, support=None, support_sources=None):
            local, factors = sampler.select(
                filtered_indices[group], budget,
                support_indices=(support_sources if support_sources is not None
                                 else None if support is None else filtered_indices[support]),
            )
            selected_group = group[local]
            scales[selected_group] = factors
            return selected_group

        background_keep = sample_group(
            background_keep, min(len(background_keep), background_budget), support=background,
            support_sources=full_background_sources if early_background else None,
        )
    elif len(background_keep) > background_budget:
        background_keep = np.sort(
            np.random.default_rng(42).choice(
                background_keep, size=background_budget, replace=False
            )
        )
    product_keep = _sample_product_points(protected, labels, label_keys, sample_group=sample_group)
    keep = np.sort(np.concatenate([product_keep, background_keep]))
    logger.info(
        "Viewer retained %d/%d valid SAM points (product budget %d, equal per global ID) and %d background points (background budget %d)",
        len(product_keep), len(protected), MAX_PRODUCT_POINTS, len(background_keep), background_budget,
    )
    points, colors, labels_final = points[keep], colors[keep], labels[keep]
    source_indices = valid_indices[keep_filter][keep]
    if sweep and sweep["removed_samples"]:
        from src.surfel_label_transfer import transfer_visible_surfel_labels

        labels_final, repair.report["surface_label_transfer"] = transfer_visible_surfel_labels(
            points, source_indices, labels_final,
            regions=regions, depth=depth, intrinsics=display_intrinsic, extrinsics=cache["extrinsic"],
            valid_indices=valid_indices, original_labels=original_labels,
        )
    normals = _estimate_scene_normals(points, cache["extrinsic"])
    order = np.argsort(labels_final, kind="stable")
    positions = np.ascontiguousarray(points[order], dtype="<f4")
    if not np.isfinite(positions).all():
        raise WebViewerExportError("valid DA3 points must be finite float32")
    result = {
        "positions": positions,
        "colors": np.ascontiguousarray(colors[order], dtype=np.uint8),
        "normals": np.ascontiguousarray(
            np.rint(normals[order] * 127.0).clip(-127, 127), dtype=np.int8
        ),
        "instance_labels": labels_final[order],
        "label_keys": label_keys,
        "filtered_points": filtered_points,
        "level_rotation": level_rotation,
        "source_indices": source_indices[order],
    }
    if display_footprint is not None:
        result["display_footprint"] = display_footprint
    if orbit_report is not None:
        result["orbit_display"] = orbit_report
    if repair is not None:
        result["surface_cache"] = cache
        result["surface_repair"] = repair.report
    if early_background:
        early_counts.update(background_after_selection_filters=len(background),
                            background_final=len(background_keep),
                            background_budget=background_budget)
        result["early_background_counts"] = early_counts
        logger.info("Viewer early background candidates (no refill): %s", early_counts)
    if adaptive_surfels:
        sources = result["source_indices"]
        result["surfel_scales"] = scales[keep][order]
        result["surfel_geometry"] = (
            native_u.reshape(-1, 3)[sources], native_v.reshape(-1, 3)[sources], depth,
        )
    return result


def _estimate_scene_normals(points: np.ndarray, _extrinsic: np.ndarray) -> np.ndarray:
    """Use a deterministic safe fallback normal for the fixed normals array."""
    return np.tile(np.asarray([0.0, 0.0, 1.0]), (len(points), 1))


def _bbox_area(box: list[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _bbox_intersection_area(first: list[float], second: list[float]) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def _trim_nested_instance_masks(
    instances: list[tuple[int, list[float], int]],
    masks: dict[int, np.ndarray],
    label_keys: list[tuple[str, int]],
    neighboring_boxes: list[dict[str, list[float]]],
) -> dict[int, np.ndarray]:
    """Keep the smaller instance's pixels if a neighboring frame sees both separately."""
    sized = [
        (label, box, object_id, _bbox_area(box), int(masks[object_id].sum()))
        for label, box, object_id in instances
    ]
    trimmed = {}
    for label, box, object_id, area, count in sized:
        broad = masks[object_id]
        remaining = broad
        gid = label_keys[label][0]
        for other_label, other_box, other_id, other_area, other_count in sized:
            if (
                not other_count
                or other_area > 0.65 * area
                or _bbox_intersection_area(box, other_box) < 0.85 * other_area
            ):
                continue
            other_gid = label_keys[other_label][0]
            separate = any(
                gid in boxes and other_gid in boxes
                and _bbox_intersection_area(boxes[gid], boxes[other_gid])
                <= 0.10 * min(_bbox_area(boxes[gid]), _bbox_area(boxes[other_gid]))
                for boxes in neighboring_boxes
            )
            if separate:
                smaller = masks[other_id]
                if np.count_nonzero(broad & smaller) >= 0.90 * other_count:
                    remaining = remaining & ~smaller
        if remaining is not broad and remaining.sum() >= 0.35 * count:
            trimmed[object_id] = remaining
    return trimmed


def _instance_labels_v2(
    cache: dict[str, Any],
    objects: dict[str, Any],
    valid_indices: np.ndarray,
    flat_count: int,
    mask_cache_root: Path,
) -> tuple[np.ndarray, list[tuple[str, int]]]:
    """Label valid points from canonical SAM3 masks before geometric filtering."""
    frame_count, height, width, _ = cache["points"].shape
    frame_for_image = {
        int(image_id): frame for frame, image_id in enumerate(cache["image_ids"])
    }
    by_image: dict[int, list[tuple[int, list[float], int]]] = defaultdict(list)
    boxes_by_image: dict[int, dict[str, list[float]]] = defaultdict(dict)
    compound_labels: set[int] = set()
    label_keys: list[tuple[str, int]] = []
    for global_id in sorted(objects, key=lambda gid: (0, int(gid)) if gid.isdecimal() else (1, gid)):
        for instance_index, instance in enumerate(objects[global_id]["instances"]):
            bbox = instance.get("bbox")
            if not _valid_bbox(bbox):
                raise WebViewerExportError(
                    f"global mapping bbox is invalid for global ID {global_id}"
                )
            label_keys.append((global_id, instance_index))
            image_id = int(instance["image_id"])
            box = [float(value) for value in bbox]
            if instance.get("compound_detection"):
                compound_labels.add(len(label_keys) - 1)
            else:
                boxes_by_image[image_id][global_id] = box
            by_image[image_id].append(
                (
                    len(label_keys) - 1,
                    box,
                    int(instance["object_id"]),
                )
            )
    grid = np.full(flat_count, -1, dtype=np.int32).reshape(frame_count, height, width)

    for image_id, instances in by_image.items():
        frame = frame_for_image.get(image_id)
        if frame is None:
            raise WebViewerExportError(
                f"global mapping image {image_id} is absent from cache"
            )
        affine = cache["affine"][frame]
        prompts = tuple(
            ProcessedDetectionPrompt(
                object_id=object_id,
                source_bbox_xyxy=tuple(bbox),
                processed_bbox_xyxy=map_source_bbox_to_processed(
                    bbox, affine, (height, width)
                ),
            )
            for _label, bbox, object_id in sorted(instances, key=lambda item: item[2])
        )
        request = FrameMaskCacheRequest(
            cache_root=mask_cache_root,
            image_id=image_id,
            image_path=Path(str(image_id)),
            source_size_wh=tuple(
                int(value) for value in cache["source_image_sizes"][frame]
            ),
            processed_shape_hw=(height, width),
            source_to_processed_affine=affine,
            detections=prompts,
            inference_contract=PVS_INFERENCE_CONTRACT.copy(),
        )
        try:
            result = load_complete_frame_masks(request)
        except FrameMaskCacheError as error:
            raise WebViewerExportError(
                "canonical SAM3 mask cache is incomplete"
            ) from error
        if result.schema != SAM3_MASK_CACHE_SCHEMA:
            raise WebViewerExportError("canonical SAM3 mask cache schema is invalid")
        masks = {}
        for _label, _bbox, object_id in instances:
            mask = result.masks_by_object_id.get(object_id)
            if mask is None or mask.shape != (height, width) or mask.dtype != np.bool_:
                raise WebViewerExportError(
                    "canonical SAM3 mask shape or dtype is invalid"
                )
            masks[object_id] = mask
        nearby = [
            boxes_by_image.get(int(cache["image_ids"][other]), {})
            for other in (frame - 1, frame + 1)
            if 0 <= other < frame_count
        ]
        # Mask cache lookup above requires all original detector prompts. Only
        # single-item observations may subsequently claim product surfaces.
        instances = [row for row in instances if row[0] not in compound_labels]
        trimmed = _trim_nested_instance_masks(instances, masks, label_keys, nearby)
        contents = nested_box_contents([
            {"object_id": object_id, "bbox": bbox} for _label, bbox, object_id in instances
        ])
        for label, bbox, object_id in instances:
            mask = trimmed.get(object_id, masks[object_id])
            if object_id in trimmed:
                yy, xx = np.nonzero(mask)
                processed = np.array([[xx.min(), yy.min()], [xx.max() + 1, yy.max() + 1]])
                source = (processed - affine[:, 2]) / np.diag(affine[:, :2])
                crop_box = np.r_[np.maximum(source[0], bbox[:2]),
                                 np.minimum(source[1], bbox[2:])].tolist()
                if _valid_bbox(crop_box):
                    gid, instance_index = label_keys[label]
                    objects[gid]["instances"][instance_index]["thumbnail_bbox"] = crop_box
            unclaimed = mask & (grid[frame] < 0)
            # A tray owns its exposed surface. Each separately observed item
            # owns its own mask regardless of the order of the global IDs.
            for child in contents.get(object_id, ()):
                unclaimed &= ~trimmed.get(child, masks[child])
            grid[frame][unclaimed] = label
    return grid.reshape(-1)[valid_indices], label_keys


def _valid_bbox(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(item)
            for item in value
        )
        and value[2] > value[0]
        and value[3] > value[1]
    )


def _attach_point_index_ranges(
    objects: dict[str, Any], labels: np.ndarray, label_keys: list[tuple[str, int]]
) -> None:
    # Match the sorted label array's dtype to avoid repeated haystack coercion
    # from Python integer queries, and search all observation boundaries at once.
    queries = np.arange(len(label_keys), dtype=labels.dtype)
    starts = np.searchsorted(labels, queries, side="left")
    ends = np.searchsorted(labels, queries, side="right")
    for (global_id, instance_index), start, end in zip(label_keys, starts, ends):
        objects[global_id]["instances"][instance_index]["point_index_range"] = [
            int(start),
            int(end),
        ]


def _resolve_source_images(images_dir: Path) -> dict[int, Path]:
    """Resolve numeric source-image stems without provenance or hash metadata."""
    if not images_dir.is_dir():
        raise WebViewerExportError(f"source images directory not found: {images_dir}")
    images_by_id: dict[int, Path] = {}
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _IMAGE_EXTS:
            continue
        match = _IMAGE_ID_STEM.fullmatch(path.stem)
        if match is None:
            raise WebViewerExportError(
                f"source image {path.name} must have a numeric image-id stem"
            )
        image_id = int(match.group(1))
        if image_id in images_by_id:
            raise WebViewerExportError(
                f"source image ID {image_id} is ambiguous in {images_dir}"
            )
        images_by_id[image_id] = path
    return images_by_id


def _generate_thumbnails(
    objects: dict[str, Any], images_by_id: dict[int, Path]
) -> dict[str, bytes]:
    """Crop every active and removed instance into a padded 128px JPEG."""
    thumbnails: dict[str, bytes] = {}
    loaded: dict[int, Image.Image] = {}
    try:
        for global_id in sorted(objects, key=int):
            for instance_index, instance in enumerate(objects[global_id]["instances"]):
                image_id = int(instance["image_id"])
                image_path = images_by_id.get(image_id)
                if image_path is None:
                    raise WebViewerExportError(
                        f"source image for observation {image_id} not found"
                    )
                image = loaded.get(image_id)
                if image is None:
                    with Image.open(image_path) as source:
                        image = source.convert("RGB")
                    loaded[image_id] = image
                width, height = image.size
                bbox = instance.get("bbox")
                if not _valid_bbox(bbox):
                    raise WebViewerExportError("global mapping bbox is invalid")
                x1, y1, x2, y2 = (float(value) for value in bbox)
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                    raise WebViewerExportError(
                        f"global mapping bbox exceeds source image bounds {width}x{height}"
                    )
                if "thumbnail_bbox" in instance:
                    x1, y1, x2, y2 = instance["thumbnail_bbox"]
                pad_x = (x2 - x1) * _THUMB_PADDING
                pad_y = (y2 - y1) * _THUMB_PADDING
                padded_left = math.floor(x1 - pad_x)
                padded_top = math.floor(y1 - pad_y)
                padded_right = math.ceil(x2 + pad_x)
                padded_bottom = math.ceil(y2 + pad_y)
                crop = Image.new(
                    "RGB",
                    (padded_right - padded_left, padded_bottom - padded_top),
                    _THUMB_BACKGROUND,
                )
                source_left = max(0, padded_left)
                source_top = max(0, padded_top)
                source_right = min(width, padded_right)
                source_bottom = min(height, padded_bottom)
                crop.paste(
                    image.crop(
                        (source_left, source_top, source_right, source_bottom)
                    ),
                    (
                        source_left - padded_left,
                        source_top - padded_top,
                    ),
                )
                scale = min(_THUMB_SIZE / crop.width, _THUMB_SIZE / crop.height)
                crop = crop.resize(
                    (
                        max(1, round(crop.width * scale)),
                        max(1, round(crop.height * scale)),
                    ),
                    Image.Resampling.LANCZOS,
                )
                thumbnail = Image.new(
                    "RGB", (_THUMB_SIZE, _THUMB_SIZE), _THUMB_BACKGROUND
                )
                thumbnail.paste(
                    crop,
                    (
                        (_THUMB_SIZE - crop.width) // 2,
                        (_THUMB_SIZE - crop.height) // 2,
                    ),
                )
                buffer = io.BytesIO()
                thumbnail.save(buffer, format="JPEG", quality=_THUMB_JPEG_QUALITY)
                relative = f"{_THUMB_DIR}/{global_id}_{instance_index}.jpg"
                thumbnails[relative] = buffer.getvalue()
                instance["thumbnail"] = relative
    finally:
        for image in loaded.values():
            image.close()
    return thumbnails


def _minimal_objects(
    objects: dict[str, Any], *, point_count: int
) -> dict[str, dict[str, Any]]:
    """Publish ordered SKUs, point ranges, and minimal product observations."""
    result: dict[str, dict[str, Any]] = {}
    all_ranges: list[tuple[int, int]] = []
    for global_id, entry in objects.items():
        if not isinstance(global_id, str) or _GLOBAL_ID.fullmatch(global_id) is None:
            raise WebViewerExportError("object global ID is invalid")
        classification = entry.get("classification")
        candidates = (
            classification.get("candidates")
            if isinstance(classification, dict)
            else None
        )
        if not isinstance(candidates, list):
            raise WebViewerExportError("object SKU candidates are invalid")
        ordered_skus = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise WebViewerExportError("object SKU candidate is invalid")
            sku_id, sku_name = candidate.get("sku_id"), candidate.get("sku_name")
            if (
                not isinstance(sku_id, str)
                or not sku_id
                or not isinstance(sku_name, str)
                or not sku_name
            ):
                raise WebViewerExportError("object SKU candidate is invalid")
            ordered_skus.append({"sku_id": sku_id, "sku_name": sku_name})
        ranges = []
        observations = []
        for instance in entry.get("instances", []):
            image_id = instance.get("image_id")
            object_id = instance.get("object_id")
            removed = instance.get("removed")
            thumbnail = instance.get("thumbnail")
            if (
                isinstance(image_id, bool)
                or not isinstance(image_id, int)
                or isinstance(object_id, bool)
                or not isinstance(object_id, int)
                or not isinstance(removed, bool)
                or not isinstance(thumbnail, str)
                or not thumbnail.startswith(f"{_THUMB_DIR}/")
            ):
                raise WebViewerExportError("object observation is invalid")
            observations.append(
                {
                    "image_id": image_id,
                    "object_id": object_id,
                    "removed": removed,
                    "thumbnail": thumbnail,
                }
            )
            point_range = instance.get("point_index_range")
            if point_range is None:
                continue
            if not isinstance(point_range, list) or len(point_range) != 2:
                raise WebViewerExportError("object point range is invalid")
            start, end = point_range
            if (
                any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in point_range
                )
                or start < 0
                or end < start
                or end > point_count
            ):
                raise WebViewerExportError("object point range is invalid")
            if end > start:
                ranges.append([start, end])
                all_ranges.append((start, end))
        result[global_id] = {
            "ordered_skus": ordered_skus,
            "point_ranges": ranges,
            "observations": observations,
        }
    previous_end = 0
    for start, end in sorted(all_ranges):
        if start < previous_end:
            raise WebViewerExportError("object point ranges overlap")
        previous_end = end
    return result


def _fit_level_rotation(valid_points: np.ndarray, extrinsic: np.ndarray) -> tuple[np.ndarray, bool]:
    """Retain the existing entry point for callers using in-memory geometry."""
    orientation = fit_scene_orientation(valid_points, extrinsic)
    return orientation.rotation, orientation.status == "fitted"


def _compute_world_to_view(
    filtered_points: np.ndarray, level_rotation: tuple[np.ndarray, bool]
) -> np.ndarray:
    """Center post-filter points after applying the fitted world-to-view rotation."""
    if len(filtered_points) == 0:
        raise ValueError("DA3 cache has too few points to orient the scene")
    rotation, _leveled = level_rotation
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -np.median(filtered_points @ rotation.T, axis=0)
    return transform



def _robust_display_bounds(positions: np.ndarray) -> list[float]:
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or len(positions) == 0
        or not np.isfinite(positions).all()
    ):
        raise WebViewerExportError("cannot export finite display_bounds")
    bounds = np.percentile(
        positions.astype(np.float64, copy=False), [1.0, 99.0], axis=0
    )
    return [float(value) for value in (*bounds[0], *bounds[1])]


def _publish_bundle(
    output_dir: Path,
    manifest: dict[str, Any],
    objects: dict[str, Any],
    sku_masterdata: dict[str, dict[str, str | bool | None]] | None,
    arrays: dict[str, np.ndarray],
    thumbnails: dict[str, bytes],
) -> Path:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_root = output_dir / "runs"
    runs_root.mkdir(exist_ok=True)
    run_id = uuid.uuid4().hex
    generation = runs_root / run_id
    temporary = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=runs_root))
    try:
        for relative, payload in arrays.get("surfel_files", {}).items():
            (temporary / relative).write_bytes(payload)
        _write_json(temporary / "manifest.json", manifest)
        if "surface_repair" in arrays:
            _write_json(temporary / "surface-repair.json", arrays["surface_repair"])
        (temporary / "positions.f32.bin").write_bytes(
            arrays["positions"].tobytes(order="C")
        )
        (temporary / "colors.u8.bin").write_bytes(arrays["colors"].tobytes(order="C"))
        (temporary / "normals.i8.bin").write_bytes(arrays["normals"].tobytes(order="C"))
        _write_json(temporary / "objects.json", objects)
        if sku_masterdata is not None:
            _write_json(temporary / "sku_masterdata.json", sku_masterdata)
        thumbs_dir = temporary / _THUMB_DIR
        thumbs_dir.mkdir()
        for relative, payload in thumbnails.items():
            (temporary / relative).write_bytes(payload)
        os.rename(temporary, generation)
        _atomic_replace_current(output_dir / "CURRENT", {"run_id": run_id})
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


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
