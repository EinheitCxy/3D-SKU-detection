"""Track RGB features between sampled video frames and vote for SAM masks."""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


_TRACK_LONG_EDGE = 960
_REVERSE_CHECK_STEPS = 45
_LK_OPTIONS = {"winSize": (23, 23), "maxLevel": 3}
_MASK_INTERIOR_KERNEL = np.ones((5, 5), dtype=np.uint8)


@dataclass(frozen=True)
class MaskTrackVotes:
    seeded: int
    tracked: int
    hits: dict[int, int]
    coverage: dict[int, float]


def _video_to_processed(
    affine: np.ndarray,
    original_wh: tuple[int, int],
    gray: np.ndarray,
) -> np.ndarray:
    # OpenCV resize preserves pixel centers. Include the exact rounded x/y sizes.
    inverse_scale = np.asarray(original_wh, dtype=np.float64) / gray.shape[::-1]
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("SAM mask affine must be a finite 2x3 matrix")
    return np.column_stack((
        matrix[:, :2] * inverse_scale,
        matrix[:, 2] + matrix[:, :2] @ ((inverse_scale - 1.0) / 2.0),
    ))


def _exclusive_labels(masks: dict[int, np.ndarray]) -> tuple[list[int], np.ndarray]:
    ids = sorted(masks)
    labels = np.zeros(masks[ids[0]].shape, dtype=np.int32)
    for slot, object_id in enumerate(ids, 1):
        mask = masks[object_id]
        if mask.ndim != 2 or mask.shape != labels.shape or mask.dtype != np.bool_:
            raise ValueError("SAM masks must be boolean arrays on the same processed grid")
        labels[mask] = np.where(labels[mask] == 0, slot, -1)
    return ids, labels


def _seed_points(
    gray: np.ndarray,
    masks: dict[int, np.ndarray],
    video_to_mask: np.ndarray,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    ids, labels = _exclusive_labels(masks)
    # Warp the categorical mask once. Nearest sampling preserves exclusive labels.
    labels = cv2.warpAffine(
        labels.astype(np.float32),
        video_to_mask,
        gray.shape[::-1],
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    by_id = {}
    for slot, object_id in enumerate(ids, 1):
        interior = cv2.erode(
            (labels == slot).astype(np.uint8),
            _MASK_INTERIOR_KERNEL,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=100, qualityLevel=0.005, minDistance=4,
            mask=interior, blockSize=5,
        )
        by_id[object_id] = points[:, 0, :] if points is not None else np.empty((0, 2), dtype=np.float32)
    return by_id, np.concatenate(list(by_id.values()), axis=0)


def _flow(
    before: np.ndarray,
    after: np.ndarray,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    predicted, status, _ = cv2.calcOpticalFlowPyrLK(
        before, after, points[:, None, :], None, **_LK_OPTIONS,
    )
    if predicted is None or status is None:
        return points[:0], np.empty(0, dtype=np.intp)
    next_points = predicted[:, 0, :]
    inside = ((next_points >= 0) & (next_points < after.shape[::-1])).all(axis=1)
    indices = np.flatnonzero((status[:, 0] != 0) & inside)
    return next_points[indices], indices


def _step(
    before: np.ndarray,
    after: np.ndarray,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    forward, indices = _flow(before, after, points)
    if not len(indices):
        return forward, indices
    backward, reverse_indices = _flow(after, before, forward)
    cycle_error = np.linalg.norm(backward - points[indices[reverse_indices]], axis=1)
    keep = reverse_indices[cycle_error < 0.8]
    return forward[keep], indices[keep]


def _cycle_consistent_indices(
    frames: list[np.ndarray],
    points: np.ndarray,
    start: np.ndarray,
) -> np.ndarray:
    reverse = points
    indices = np.arange(len(points))
    for previous in range(len(frames) - 2, -1, -1):
        if not len(indices):
            break
        reverse, keep = _flow(frames[previous + 1], frames[previous], reverse)
        indices = indices[keep]
    return indices[np.linalg.norm(reverse - start[indices], axis=1) < 1.0]


def _vote(
    ref_points: dict[int, np.ndarray],
    active: np.ndarray,
    tracked_points: np.ndarray,
    target_masks: dict[int, np.ndarray],
    video_to_mask: np.ndarray,
) -> dict[int, MaskTrackVotes]:
    ids, labels = _exclusive_labels(target_masks)
    uv = tracked_points @ video_to_mask[:, :2].T + video_to_mask[:, 2]
    pixels = np.rint(uv).astype(np.intp)
    inside = ((pixels >= 0) & (pixels < labels.shape[::-1])).all(axis=1)
    x, y = pixels[inside].T
    target_slots = np.zeros(len(active), dtype=np.int32)
    target_slots[inside] = labels[y, x]

    result = {}
    start = 0
    for ref_id, seeds in ref_points.items():
        stop = start + len(seeds)
        local = (active >= start) & (active < stop)
        slots = target_slots[local]
        survived = seeds[active[local] - start]
        hits = {}
        coverage = {}
        for slot in np.unique(slots[slots > 0]):
            supporter_points = survived[slots == slot]
            target_id = ids[slot - 1]
            hits[target_id] = len(supporter_points)
            source_span = np.ptp(seeds, axis=0)
            coverage[target_id] = (
                float(np.min(np.ptp(supporter_points, axis=0) / source_span))
                if np.all(source_span > 0)
                else 0.0
            )
        result[ref_id] = MaskTrackVotes(len(seeds), len(survived), hits, coverage)
        start = stop
    return result


class VideoMaskTracker:
    """Read original video ordinals in order and reuse the preceding endpoint."""

    def __init__(self, manifest_path: Path):
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Video frame map must be an object")
        path = manifest.get("video_path")
        indices = manifest.get("frame_indices")
        if not isinstance(path, str) or not path or not isinstance(indices, dict) or not indices:
            raise ValueError("Video frame map requires video_path and a nonempty frame_indices object")
        self.video_path = (manifest_path.parent / path).resolve()
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video frame map source does not exist: {self.video_path}")
        self._frame_indices: dict[int, int] = {}
        for image_id, ordinal in indices.items():
            if not image_id.isdecimal() or type(ordinal) is not int or ordinal < 0:
                raise ValueError("Video frame map IDs and ordinals must be nonnegative integers")
            numeric_id = int(image_id)
            if numeric_id in self._frame_indices:
                raise ValueError(f"Duplicate image ID in video frame map: {numeric_id}")
            self._frame_indices[numeric_id] = ordinal
        if len(set(self._frame_indices.values())) != len(self._frame_indices):
            raise ValueError("Video frame map contains duplicate video ordinals")

        self._capture = None
        self._ordinal = -1
        self._gray = None
        self._source_wh = None

    def __enter__(self) -> "VideoMaskTracker":
        return self

    def __exit__(self, *_exc) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._ordinal = -1
        self._gray = None
        self._source_wh = None

    def _frame_index(self, image_id: int) -> int:
        try:
            return self._frame_indices[image_id]
        except KeyError as exc:
            raise ValueError(f"Video frame map is missing image ID {image_id}") from exc

    def validate_image_ids(self, image_ids: Sequence[int]) -> None:
        ordinals = [self._frame_index(image_id) for image_id in image_ids]
        if any(current >= following for current, following in zip(ordinals, ordinals[1:])):
            raise ValueError("Selected image IDs must map to increasing video ordinals")

    def _read(self, ordinal: int, expected_size_wh: tuple[int, int]) -> np.ndarray:
        if ordinal < self._ordinal:
            raise ValueError("Video mask tracking requires ordered reference frames")
        if self._capture is None:
            self._capture = cv2.VideoCapture(str(self.video_path))
            if not self._capture.isOpened():
                raise ValueError(f"Cannot open video for mask tracking: {self.video_path}")
        if ordinal > self._ordinal:
            # Use decoder ordinals even for variable-rate streams with approximate seeks.
            for _ in range(self._ordinal + 1, ordinal):
                if not self._capture.grab():
                    raise ValueError(f"Video ended before mapped frame {ordinal}")
            ok, frame = self._capture.read()
            if not ok:
                raise ValueError(f"Video ended before mapped frame {ordinal}")
            self._ordinal = ordinal
            self._source_wh = frame.shape[1::-1]
            scale = min(1.0, _TRACK_LONG_EDGE / max(self._source_wh))
            small_wh = tuple(max(1, round(size * scale)) for size in self._source_wh)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self._gray = cv2.resize(gray, small_wh, interpolation=cv2.INTER_AREA)
        if self._source_wh != tuple(expected_size_wh):
            raise ValueError(
                f"Video frame {ordinal} size {self._source_wh} differs "
                f"from the sampled frame size {expected_size_wh}"
            )
        return self._gray

    def track_mask_votes(
        self,
        ref_image_id: int,
        target_image_id: int,
        *,
        ref_size_wh: tuple[int, int],
        target_size_wh: tuple[int, int],
        ref_affine: np.ndarray,
        target_affine: np.ndarray,
        ref_masks: dict[int, np.ndarray],
        target_masks: dict[int, np.ndarray],
    ) -> dict[int, MaskTrackVotes]:
        ref_ordinal = self._frame_index(ref_image_id)
        target_ordinal = self._frame_index(target_image_id)
        if ref_ordinal >= target_ordinal:
            raise ValueError("Video mask tracking requires an advancing frame pair")
        if not ref_masks or not target_masks:
            return {}
        gray = self._read(ref_ordinal, ref_size_wh)
        ref_points, points = _seed_points(gray, ref_masks, _video_to_processed(ref_affine, ref_size_wh, gray))
        active, points, gray = self._track_until(gray, points, target_ordinal, ref_size_wh, target_size_wh)
        target_mapping = _video_to_processed(target_affine, target_size_wh, gray)
        return _vote(ref_points, active, points, target_masks, target_mapping)

    def track_scene_points(
        self,
        ref_image_id: int,
        target_image_id: int,
        *,
        source_sizes: tuple[tuple[int, int], tuple[int, int]],
        affines: tuple[np.ndarray, np.ndarray],
        ref_valid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return paired coordinates on the processed grids for geometry refinement."""
        ref_ordinal = self._frame_index(ref_image_id)
        target_ordinal = self._frame_index(target_image_id)
        if ref_ordinal >= target_ordinal:
            raise ValueError("Video scene tracking requires an advancing frame pair")
        ref_size, target_size = source_sizes
        gray = self._read(ref_ordinal, ref_size)
        ref_map = _video_to_processed(affines[0], ref_size, gray)
        texture_domain = cv2.warpAffine(
            ref_valid.astype(np.uint8), ref_map, gray.shape[::-1],
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        )
        seeds = cv2.goodFeaturesToTrack(
            gray, maxCorners=1600, qualityLevel=0.003, minDistance=8,
            mask=texture_domain, blockSize=5,
        )
        if seeds is None:
            empty = np.empty((0, 2), dtype=np.float64)
            return empty, empty
        ref_points = seeds[:, 0, :]
        active, points, gray = self._track_until(gray, ref_points, target_ordinal, ref_size, target_size)
        target_map = _video_to_processed(affines[1], target_size, gray)
        return (ref_points[active] @ ref_map[:, :2].T + ref_map[:, 2],
                points @ target_map[:, :2].T + target_map[:, 2])

    def _track_until(
        self,
        gray: np.ndarray,
        points: np.ndarray,
        target_ordinal: int,
        ref_size_wh: tuple[int, int],
        target_size_wh: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        active = np.arange(len(points))
        block_start_points = np.empty_like(points)
        while self._ordinal < target_ordinal and len(points):
            block_start_points[active] = points
            frames = [gray]
            block_end = min(self._ordinal + _REVERSE_CHECK_STEPS, target_ordinal)
            for ordinal in range(self._ordinal + 1, block_end + 1):
                expected = target_size_wh if ordinal == target_ordinal else ref_size_wh
                after = self._read(ordinal, expected)
                if after.shape != gray.shape:
                    raise ValueError("Video frame dimensions changed inside the tracking interval")
                points, keep = _step(gray, after, points)
                active = active[keep]
                frames.append(after)
                gray = after
                if not len(points):
                    break
            keep = _cycle_consistent_indices(frames, points, block_start_points[active])
            active = active[keep]
            points = points[keep]
        gray = self._read(target_ordinal, target_size_wh)
        return active, points, gray
