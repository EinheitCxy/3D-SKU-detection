"""External-classifier request preparation and BSON scene delivery."""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from main import PROJECT_ROOT as MAIN_PROJECT_ROOT, SKUDetectionMain
from src.surfel_delivery import export_scene_surfel
from src.surfel_glb import export_scene_glb
from src.surfel_glb_delivery import current_generation
from utils.config import DEFAULT_MAX_IMAGES, default_sam3_mask_cache_root
from utils.matching_algorithms import PI3_SCENE_CACHE
from utils.sku_matching_system import _DA3_IMAGE_CACHE, _DA3_TRANSFORMS_CACHE

from . import DEFAULT_SCENE_FORMAT
from .cos_upload import upload_scene_surfel
from .scanner_request import (
    ScannerInputs,
    align_embedded_frames,
    prepare_local_scanner,
    prepare_scanner_request,
    reconstruct_da3,
    reconstruct_promptda,
)

def _scene_field(scene_format: str) -> str:
    if scene_format == "surfel":
        return "scene_surfel"
    if scene_format == "glb":
        return "scene_glb"
    raise ValueError("scene_format must be 'surfel' or 'glb'")


@dataclass(frozen=True)
class PreparedRequest:
    dataset_dir: Path
    scanner_inputs: ScannerInputs | None = None

    @property
    def backend(self) -> str:
        return self.scanner_inputs.backend if self.scanner_inputs is not None else "da3"


def _clear_request_cache() -> None:
    PI3_SCENE_CACHE.clear()
    _DA3_IMAGE_CACHE.clear()
    _DA3_TRANSFORMS_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def process(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Upload the Viewer scene and return GLB bytes only when requested."""
    task_id = inputs["taskID"]
    export_glb = inputs.get("export_glb", False)
    with tempfile.TemporaryDirectory(prefix="global-id-mapping-") as work_dir:
        try:
            root = Path(work_dir)
            prepared = prepare_request(inputs, root)
            result = run_mapping_request(
                prepared.dataset_dir, root / "outputs", root / "viewer",
                os.environ["PROMPTDA_MODEL_PATH" if prepared.backend == "promptda" else "DA3_MODEL_PATH"],
                backend=prepared.backend, scanner_inputs=prepared.scanner_inputs,
                export_glb=export_glb,
            )
            return build_success_response(
                Path(result["global_skus_path"]), Path(result["scene_surfel_path"]),
                Path(result["scene_glb_path"]) if export_glb else None,
                task_id=task_id,
            )
        finally:
            _clear_request_cache()


def process_local(
    *, images_dir: Path, depths_dir: Path, confidences_dir: Path, cameras_path: Path,
    skus_path: Path, output_dir: Path, scene_format: str = DEFAULT_SCENE_FORMAT,
) -> dict[str, str]:
    """Keep local results on disk for the next workflow node, without BSON/ZIP I/O."""
    _scene_field(scene_format)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        dataset, sensor = prepare_local_scanner(
            images_dir=images_dir, depths_dir=depths_dir, confidences_dir=confidences_dir,
            cameras_path=cameras_path, skus_path=skus_path, work_root=output_dir,
            core_root=MAIN_PROJECT_ROOT, canonical_frame=_canonical_frame,
        )
        result = run_mapping_request(
            dataset, output_dir / "outputs", output_dir / "viewer", os.environ["PROMPTDA_MODEL_PATH"],
            backend="promptda", scanner_inputs=sensor, scene_format=scene_format,
        )
        public_path = output_dir / "global_skus.json"
        public_path.write_text(json.dumps(read_public_skus(Path(result["global_skus_path"])), ensure_ascii=False), encoding="utf-8")
        result["global_skus_path"] = str(public_path)
        return result
    finally:
        _clear_request_cache()


def prepare_request(inputs: Mapping[str, Any], work_root: Path) -> PreparedRequest:
    """Convert upstream fields directly into the pipeline's dataset layout."""
    if {"depths", "confidences", "cameras"} & inputs.keys():
        dataset_dir, scanner_inputs = prepare_scanner_request(
            inputs, Path(work_root), MAIN_PROJECT_ROOT, _canonical_frame,
        )
        return PreparedRequest(dataset_dir, scanner_inputs)

    inputs = align_embedded_frames(inputs, MAIN_PROJECT_ROOT)
    images, skus = inputs["images"], inputs["skus"]
    dataset_dir = Path(work_root) / "dataset"
    images_dir = dataset_dir / "images"
    detections_dir = dataset_dir / "detections_results"
    images_dir.mkdir(parents=True, exist_ok=False)
    detections_dir.mkdir()
    for index, image_bytes in enumerate(images):
        frame = _canonical_frame(skus[index], index)
        (images_dir / f"{index}.jpg").write_bytes(image_bytes)
        (detections_dir / f"{index}.json").write_text(
            json.dumps(frame, ensure_ascii=False), encoding="utf-8"
        )
    return PreparedRequest(dataset_dir=dataset_dir)


def _canonical_frame(payload: Any, index: int) -> dict[str, Any]:
    frame = json.loads(payload) if isinstance(payload, str) else payload
    classes = frame["classes"]
    return {"skus": [{
        "classes": deepcopy(classes),
        "objects": [_canonical_object(obj, classes["cls"]) for obj in frame["objects"]],
    }]}


def _canonical_object(obj: dict, labels: list) -> dict[str, Any]:
    output = deepcopy(obj)
    sku_id, _, sku_name = labels[obj["classes"]["cls"]].partition("^")
    output["classification"] = {
        "schema_version": "1.0.0",
        "source": "personalcare",
        "project_id": 51,
        "status": "resolved",
        "sku_id": sku_id.strip(),
        "sku_name": sku_name.strip(),
        "confidence": float(obj["confidences"]["cls"]),
        "metadata": {
            "status": "master_data_pending",
            "manufacturer": None,
            "brand": None,
            "category": None,
            "object_kind": None,
        },
    }
    return output


def read_public_skus(global_skus_path: Path) -> list[str]:
    """Project published SKU strings without internal classification."""
    global_skus = json.loads(Path(global_skus_path).read_text(encoding="utf-8"))
    for index, item in enumerate(global_skus):
        decoded = json.loads(item)
        for obj in decoded["objects"]:
            obj.pop("classification", None)
        global_skus[index] = json.dumps(
            decoded, ensure_ascii=False, separators=(",", ":")
        )
    return global_skus


def build_success_response(
    global_skus_path: Path, surfel_path: Path, glb_path: Path | None = None, *, task_id: str,
) -> dict[str, Any]:
    """Finish the file-stream upload before request files are removed."""
    return {
        "global_skus": read_public_skus(global_skus_path),
        "scene_surfel_url": upload_scene_surfel(surfel_path, task_id),
        "scene_glb": Path(glb_path).read_bytes() if glb_path is not None else None,
    }


def run_mapping_request(
    dataset_dir: Path,
    output_root: Path,
    viewer_root: Path,
    model_path: str,
    *,
    backend: str = "da3",
    scanner_inputs: ScannerInputs | None = None,
    scene_format: str = DEFAULT_SCENE_FORMAT,
    export_glb: bool = False,
) -> dict[str, str]:
    """Run matching once, export the Viewer scene and optional GLB."""
    _scene_field(scene_format)
    dataset_dir = Path(dataset_dir)
    output_root = Path(output_root)
    viewer_root = Path(viewer_root)

    dataset_output = output_root / dataset_dir.name
    if backend == "promptda":
        reconstruct_promptda(
            scanner_inputs,
            dataset_dir / "images",
            dataset_output / "promptda_cache" / "predictions.npz",
            core_root=MAIN_PROJECT_ROOT,
            promptda_repo=Path(os.environ["PROMPTDA_REPO"]),
            model_path=Path(model_path),
        )
    elif scanner_inputs is not None:
        reconstruct_da3(
            scanner_inputs,
            dataset_output / "da3_cache" / "predictions.npz",
            core_root=MAIN_PROJECT_ROOT,
            model_path=Path(model_path),
        )
    sam3_mask_cache_root = default_sam3_mask_cache_root(dataset_output, backend=backend)
    pipeline = SKUDetectionMain()
    pipeline.save_root = output_root
    pipeline.match_backend = backend
    pipeline.classifier_enabled = False
    pipeline.config_path = MAIN_PROJECT_ROOT / "config.yaml"

    pipeline.run_complete_pipeline(
        str(dataset_dir), algorithm="3d", model_path=model_path, evaluate_accuracy=False,
        quiet_outputs=True, max_images=DEFAULT_MAX_IMAGES,
        sam3_mask_cache_root=sam3_mask_cache_root,
        surfel_output_dir=viewer_root,
    )
    generation = current_generation(viewer_root)
    result = {
        "global_skus_path": str(dataset_output / "dedup_detections" / "global_skus.json"),
    }
    if scene_format == "surfel":
        scene_path = dataset_output / "scene.sfp"
        export_scene_surfel(generation, scene_path)
        result["scene_surfel_path"] = str(scene_path)
    if scene_format == "glb" or export_glb:
        scene_path = dataset_output / "scene.glb"
        export_scene_glb(generation, scene_path)
        result["scene_glb_path"] = str(scene_path)
    return result
