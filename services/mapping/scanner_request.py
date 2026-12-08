"""Scanner path/BSON adapters for metric DA3 + K/E and PromptDA."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np


@dataclass(frozen=True)
class ScannerInputs:
    images: list[str]
    sensor: dict[str, np.ndarray]
    summary: dict[str, Any]

    @property
    def backend(self) -> str:
        return "promptda" if "lidar_depth" in self.sensor else "da3"


def _scanner_tools(core_root: Path) -> None:
    script_dir = Path(core_root) / "scripts" / "3d" / "scanner"
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))


def align_embedded_frames(inputs, core_root: Path):
    _scanner_tools(core_root)
    from frame_metadata import align_frame_inputs

    return align_frame_inputs(inputs)


def _canonical_skus(skus, ids, canonical_frame):
    return [canonical_frame(skus[index], frame_id) for index, frame_id in enumerate(ids)]


def _dataset(work_root, images, sensor, summary, canonical, *, encoded):
    dataset = Path(work_root) / "dataset"
    images_dir = dataset / "images"
    images_dir.mkdir(parents=True, exist_ok=False)
    detections = dataset / "detections_results"
    detections.mkdir()
    from rgbd_inputs import rgb_extension

    paths = []
    for index, frame_id in enumerate(summary["frame_ids"]):
        source, frame = images[index], canonical[index]
        target = images_dir / f"{frame_id:06d}{rgb_extension(source)}"
        if encoded:
            target.write_bytes(source)  # Keep original JPEG/PNG; downstream texture export needs it.
        else:
            target.symlink_to(Path(source).resolve())
        paths.append(str(target))
        (detections / f"{frame_id}.json").write_text(
            json.dumps(frame, ensure_ascii=False), encoding="utf-8",
        )
    return dataset, ScannerInputs(paths, sensor, summary)


def prepare_scanner_request(
    inputs: Mapping[str, Any], work_root: Path, core_root: Path,
    canonical_frame: Callable[[Any, int], dict[str, Any]],
) -> tuple[Path, ScannerInputs]:
    _scanner_tools(core_root)
    from rgbd_inputs import camera_frames, read_cameras, read_rgbd

    inputs = align_embedded_frames(inputs, core_root)
    images = inputs["images"]
    ids = [record["frame_id"] for record in camera_frames(inputs["cameras"])]
    canonical = _canonical_skus(inputs["skus"], ids, canonical_frame)
    if {"depths", "confidences"} & inputs.keys():
        sensor, summary = read_rgbd(inputs["cameras"], images, inputs["depths"], inputs["confidences"])
    else:
        sensor, summary = read_cameras(inputs["cameras"], images)
    return _dataset(work_root, images, sensor, summary, canonical, encoded=True)


def prepare_local_scanner(
    *, images_dir: Path, depths_dir: Path, confidences_dir: Path, cameras_path: Path,
    skus_path: Path, work_root: Path, core_root: Path,
    canonical_frame: Callable[[Any, int], dict[str, Any]],
) -> tuple[Path, ScannerInputs]:
    _scanner_tools(core_root)
    from rgbd_inputs import camera_frames, load_paths

    cameras = json.loads(Path(cameras_path).read_text())
    ids = [record["frame_id"] for record in camera_frames(cameras)]
    canonical = _canonical_skus(json.loads(Path(skus_path).read_text()), ids, canonical_frame)
    images, sensor, summary = load_paths(images_dir, depths_dir, confidences_dir, cameras_path)
    return _dataset(work_root, images, sensor, summary, canonical, encoded=False)


def reconstruct_da3(
    inputs: ScannerInputs,
    cache_path: Path,
    *,
    core_root: Path,
    model_path: Path,
) -> None:
    """Reuse the selected metric-depth policy and publish the standard DA3 cache."""
    _scanner_tools(core_root)
    from candidates import load_candidate, predict_da3
    from PIL import Image
    from src.da3_runner import _validate_image_orientations, write_da3_cache

    sizes = []
    for path in inputs.images:
        with Image.open(path) as image:
            sizes.append(image.size)
    _validate_image_orientations(sizes)
    model = load_candidate("da3", model_path, "cuda")
    try:
        prediction = predict_da3(model, inputs.images, inputs.sensor)
    finally:
        del model
        import torch

        torch.cuda.empty_cache()
    write_da3_cache(
        SimpleNamespace(**prediction), inputs.images, sizes, cache_path,
        model_path=str(model_path), camera_source="scanner",
    )


def reconstruct_promptda(
    inputs: ScannerInputs,
    source_images_dir: Path,
    cache_path: Path,
    *,
    core_root: Path,
    promptda_repo: Path,
    model_path: Path,
) -> None:
    """Infer dense RGB-grid depth; K/E remain trusted Scanner metric cameras."""
    _scanner_tools(core_root)
    from candidates import reconstruct_promptda_cache

    reconstruct_promptda_cache(inputs.images, inputs.sensor, source_images_dir, cache_path,
                              promptda_repo=promptda_repo, model_path=model_path)
