"""Convert upstream Scanner paths or BSON image bytes into model inputs."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def camera_frames(cameras: dict) -> list[dict]:
    frames = cameras["frames"]
    return [
        {"frame_id": int(key), **{
            field: cameras[field] if field in cameras else frames[key][field]
            for field in ("intrinsics", "extrinsics")
        }}
        for key in sorted(frames, key=int)
    ]


def rgb_extension(source: str | Path | bytes) -> str:
    if isinstance(source, bytes):
        prefix = source[:2]
    else:
        with Path(source).open("rb") as stream:
            prefix = stream.read(2)
    return {b"\x89P": ".png", b"\xff\xd8": ".jpg"}[prefix]


def decode_image(source: str | Path | bytes) -> np.ndarray:
    if isinstance(source, bytes):
        return cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    return cv2.imread(str(source), cv2.IMREAD_UNCHANGED)


def read_cameras(cameras: dict, images: list) -> tuple[dict, dict]:
    """Read original-pixel K and metric c2w in numeric camera-key order."""
    records = camera_frames(cameras)
    source = io.BytesIO(images[0]) if isinstance(images[0], bytes) else images[0]
    with Image.open(source) as image:
        image_size = list(image.size)  # Header only; inference decodes RGB pixels.
    ks, poses = [], []
    for record in records:
        ks.append(np.asarray(record["intrinsics"], dtype=np.float32))
        poses.append(np.asarray(record["extrinsics"], dtype=np.float32))
    ids = np.asarray([record["frame_id"] for record in records], dtype=np.int64)
    c2w = np.stack(poses)
    sensor = {
        "frame_ids": ids, "target_seconds": ids.astype(np.float64),
        "intrinsics": np.stack(ks), "c2w": c2w,
        "w2c": np.linalg.inv(c2w).astype(np.float32),
        "image_size": np.asarray(image_size, dtype=np.int64),
    }
    summary = {
        "source_format": "sku-rgbd/v3 compact", "frame_ids": ids.tolist(),
        "target_seconds": ids.astype(np.float64).tolist(), "image_size": image_size,
        "rgb_decode": "Native JPEG/PNG retained; decoded in memory by inference",
        "coordinates": "Bundle already contains OpenCV c2w; w2c=inverse(c2w)",
    }
    return sensor, summary


def read_rgbd(cameras: dict, images: list, depths: list, confidences: list) -> tuple[dict, dict]:
    """Lists follow numeric ascending cameras.frames keys, including gaps."""
    sensor, summary = read_cameras(cameras, images)
    count = len(sensor["frame_ids"])
    sensor["lidar_depth"] = np.stack([
        decode_image(depths[index]).astype(np.float32) / 1000 for index in range(count)
    ])
    sensor["lidar_confidence"] = np.stack([
        decode_image(confidences[index]) for index in range(count)
    ])
    summary["depth_units"] = "meters; native uint16 PNG millimeters / 1000; zero invalid"
    return sensor, summary


def frame_paths(directory: Path, frame_ids: list[int], extensions: tuple[str, ...]) -> list[str]:
    paths = {
        int(path.stem): str(path.resolve())
        for path in Path(directory).iterdir()
        if path.suffix in extensions and path.stem.isdecimal() and path.is_file()
    }
    return [paths[int(frame_id)] for frame_id in frame_ids]


def load_paths(images_dir: Path, depths_dir: Path, confidences_dir: Path, cameras_path: Path):
    cameras = json.loads(Path(cameras_path).read_text())
    ids = [record["frame_id"] for record in camera_frames(cameras)]
    images = frame_paths(images_dir, ids, (".jpg", ".png"))
    depths = frame_paths(depths_dir, ids, (".png",))
    confidences = frame_paths(confidences_dir, ids, (".png",))
    sensor, summary = read_rgbd(cameras, images, depths, confidences)
    return images, sensor, summary
