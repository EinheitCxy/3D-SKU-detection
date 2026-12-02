"""Carve contradicted Scanner samples using independent depth observations."""

import numpy as np


_MIN_BASELINE_M = 0.14
_MAX_VOTING_VIEWS = 24
_CHUNK = 96_000


def _flat_depth(depth):
    """Five-pixel window with valid, mutually consistent depths, away from silhouettes."""
    flat = np.zeros(depth.shape, dtype=bool)
    for i, image in enumerate(depth):
        if min(image.shape) < 5:
            continue
        # Separable min/max filters avoid materializing 25 values per pixel.
        rows = [image[dy:dy + image.shape[0] - 4] for dy in range(5)]
        lo_y, hi_y = np.minimum.reduce(rows), np.maximum.reduce(rows)
        width = image.shape[1] - 4
        lo = np.minimum.reduce([lo_y[:, dx:dx + width] for dx in range(5)])
        hi = np.maximum.reduce([hi_y[:, dx:dx + width] for dx in range(5)])
        z = image[2:-2, 2:-2]
        flat[i, 2:-2, 2:-2] = (lo > 0) & np.isfinite(hi) & (hi - lo < np.maximum(0.06, 0.03 * z))
    return flat


def _project(points, matrix, height, width):
    camera = np.einsum("ni,ji->nj", points, matrix[:, :3]) + matrix[:, 3]
    z = camera[:, 2]
    uv = np.divide(camera[:, :2], z[:, None], out=np.zeros_like(camera[:, :2]), where=z[:, None] > 0)
    visible = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= height - 1)
    indices = np.flatnonzero(visible)
    x, y = np.rint(uv[indices]).astype(np.intp).T
    return indices, x, y, z[indices]


def _voting_views(source, probes, projections, distances, height, width):
    # Overlap and distinct optical centers matter for free-space evidence.
    # Rotation at the same camera center cannot supply a second baseline.
    candidates = []
    for frame, matrix in enumerate(projections):
        if distances[source, frame] < _MIN_BASELINE_M:
            continue
        indices, _, _, _ = _project(probes, matrix, height, width)
        if len(indices):
            candidates.append((frame, len(indices)))
    candidates.sort(key=lambda pair: (-pair[1], distances[source, pair[0]]))
    distinct = []
    for frame, _ in candidates:
        if not distinct or np.all(distances[frame, distinct] >= _MIN_BASELINE_M):
            distinct.append(frame)
    if len(distinct) <= _MAX_VOTING_VIEWS:
        return distinct
    # On long orbits retain close views for positive support and distribute the
    # remaining fixed compute budget around the subject for free-space tests.
    near = sorted(distinct, key=lambda frame: distances[source, frame])[:6]
    remaining = [frame for frame in distinct if frame not in near]
    while len(near) < _MAX_VOTING_VIEWS:
        furthest = np.argmax(distances[np.ix_(remaining, near)].min(axis=1))
        near.append(remaining.pop(furthest))
    return near


def filter_scanner_free_space(points, depth, intrinsics, extrinsics, keep):
    """Keep orbit surfaces unless multiple other cameras saw free space through them.

    All inputs use the same metric reconstruction. `keep` restricts candidate
    points, while the complete depth images supply evidence, including a far
    wall outside the subject crop. Occlusions and unobserved space cast no
    votes. Inputs are never modified.
    """
    depth = np.asarray(depth, dtype=np.float32)
    points = np.asarray(points)
    keep = np.asarray(keep, dtype=bool)
    extrinsics = np.asarray(extrinsics, dtype=np.float32)
    if keep.shape != depth.shape or points.shape != depth.shape + (3,):
        raise ValueError("Scanner points, depths, and selection must share the frame grid")
    cameras = extrinsics[:, :3, :]
    projections = np.asarray(intrinsics, dtype=np.float32) @ cameras
    centers = -np.einsum("fij,fi->fj", cameras[:, :, :3], cameras[:, :, 3])
    distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    reliable = _flat_depth(depth)
    output = keep.copy()
    removed = []
    views = []
    _, height, width = keep.shape
    for i, mask in enumerate(keep):
        slots = np.flatnonzero(mask)
        xyz = points[i].reshape(-1, 3)
        probes = xyz[slots[::max(1, (len(slots) + 1023) // 1024)]]
        voting = _voting_views(i, probes, projections, distances, height, width) if len(probes) else []
        views.append(len(voting))
        count = 0
        if len(voting) >= 2:
            for offset in range(0, len(slots), _CHUNK):
                group = slots[offset:offset + _CHUNK]
                sample = np.asarray(xyz[group], dtype=np.float32)
                support = np.zeros(len(group), dtype=np.uint8)
                conflict = np.zeros(len(group), dtype=np.uint8)
                for j in voting:
                    index, x, y, z = _project(sample, projections[j], height, width)
                    observed = depth[j, y, x]
                    delta = observed - z
                    # Surfaces nearer than our sample can legitimately occlude
                    # it. Even at an edge allow a matching surface to defend it.
                    support[index] += (observed > 0) & (np.abs(delta) < np.maximum(0.025, 0.015 * z))
                    conflict[index] += reliable[j, y, x] & (delta > np.maximum(0.08, 0.05 * z))
                drop = (conflict >= 2) & (conflict > 2 * support)
                output[i].flat[group[drop]] = False
                count += int(np.count_nonzero(drop))
        removed.append(count)
    return output, {
        "examined": int(keep.sum()), "removed": sum(removed),
        "removed_per_frame": removed, "voting_views_per_frame": views,
    }
