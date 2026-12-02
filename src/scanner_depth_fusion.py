"""Refine metric depth along fixed Scanner camera rays using visible RGB texture."""

from dataclasses import dataclass
from functools import lru_cache
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

from utils.refinement_correspondences import _mutual_ratio_matches


def scanner_depth_for_cache(images, depth, intrinsics, extrinsics, image_ids):
    """Prepare the shared metric grid once, before matching or export can read it."""
    corrected, _, report = refine_scanner_depth(images, depth, intrinsics, extrinsics, image_ids)
    return corrected, np.asarray(json.dumps(report, separators=(",", ":"), allow_nan=False))


@dataclass(frozen=True)
class _Projection:
    # If z is the depth in the source camera, the target homogeneous image
    # coordinates are z * homography @ [x, y, 1] + translation.
    homography: np.ndarray
    translation: np.ndarray

    def project(self, xy, depth):
        rays = xy @ self.homography[:, :2].T + self.homography[:, 2]
        homogeneous = rays * depth[:, None] + self.translation
        z = homogeneous[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = homogeneous[:, :2] / z[:, None]
        return uv, z

    def texture_depth(self, xy, target):
        rays = xy @ self.homography[:, :2].T + self.homography[:, 2]
        along = self.translation[:2] - target * self.translation[2]
        rhs = target * rays[:, 2, None] - rays[:, :2]
        denominator = np.sum(along * rhs, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.sum(along * along, axis=1) / denominator
            infinity = rays[:, :2] / rays[:, 2, None]
        projection, z = self.project(xy, depth)
        error = np.linalg.norm(projection - target, axis=1)
        error[z <= 0] = np.inf
        return depth, error, np.linalg.norm(target - infinity, axis=1)


def _camera_pair(k, e, source, target):
    rotation = e[target, :, :3] @ e[source, :, :3].T
    translation = e[target, :, 3] - rotation @ e[source, :, 3]
    return _Projection(k[target] @ rotation @ np.linalg.inv(k[source]), k[target] @ translation)


def _sample(depth, xy):
    x, y = np.rint(xy).astype(np.intp).T
    return depth[y, x]


def _visible_depths(camera, xy, target, depth, min_parallax, epi_tolerance):
    reference = _sample(depth, xy)
    measured, epipolar, parallax = camera.texture_depth(xy, target)
    valid = (
        np.isfinite(reference) & (reference > 0) & np.isfinite(measured)
        & (measured > 0) & (epipolar < epi_tolerance) & (parallax > min_parallax)
    )
    return reference, measured, valid


def _flow_anchors(gray, other, depth, other_depth, xy, camera, min_parallax, epi_tolerance):
    z = _sample(depth, xy)
    projected, at_target = camera.project(xy, z)
    h, w = other.shape
    inside = (z > 0) & (at_target > 0) & np.all(
        (projected > 9) & (projected < [w - 9, h - 9]), axis=1,
    )
    xy, projected, at_target = xy[inside], projected[inside], at_target[inside]
    z_other = _sample(other_depth, projected)
    overlap = np.isfinite(z_other) & (z_other > 0) & (
        abs(at_target - z_other) < np.maximum(0.08, 0.12 * z_other)
    )
    xy, projected = xy[overlap], projected[overlap].astype(np.float32)
    if len(xy) < 24:
        return None
    lk = dict(winSize=(17, 17), maxLevel=2, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.015),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    target, status, cost = cv2.calcOpticalFlowPyrLK(gray, other, xy, projected, **lk)
    back, back_status, back_cost = cv2.calcOpticalFlowPyrLK(other, gray, target, xy.copy(), **lk)
    stable = (
        (status.ravel() != 0) & (back_status.ravel() != 0)
        & (np.linalg.norm(back - xy, axis=1) < 0.8)
        & (cost.ravel() < 22) & (back_cost.ravel() < 22)
    )
    xy, target = xy[stable], target[stable]
    reference, measured, good = _visible_depths(
        camera, xy, target, depth, min_parallax, epi_tolerance,
    )
    # Repeated shelf labels can yield a geometrically plausible match on
    # the next bottle. Keep only local corrections to the LiDAR depth prior.
    good &= (measured > 0.88 * reference) & (measured < 1.14 * reference)
    if not np.any(good):
        return None
    return np.column_stack((xy[good], np.log(reference[good]), np.log(measured[good] / reference[good])))


def _local_adjustment(depth, anchors, shared):
    """Interpolate a robust relative correction within locally supported surfaces."""
    h, w = depth.shape
    xy_radius = max(8.0, 0.024 * max(h, w))
    scale = np.array([xy_radius, xy_radius, 0.05])
    tree = cKDTree(anchors[:, :3] / scale)

    # On the coarse grid, a 5% depth change carries the same weight as
    # one image-space radius. Distant surfaces retain their measured depth.
    stride = 3
    yy, xx = np.mgrid[:h:stride, :w:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0)
    queries = np.column_stack((xx[valid], yy[valid], np.log(z[valid]))) / scale
    distances, neighbors = tree.query(queries, k=min(18, len(anchors)))
    values = anchors[neighbors, 3] - shared
    median = np.median(values, axis=1, keepdims=True)
    weights = np.exp(-0.5 * distances**2) / (1.0 + ((values - median) / 0.012)**2)
    delta = np.zeros(z.shape, dtype=np.float32)
    delta[valid] = np.sum(weights * values, axis=1) / np.maximum(0.8, np.sum(weights, axis=1))

    # Bilinear interpolation at the exact original pixel centers. Reject
    # neighbors across a depth step even in the final three-pixel footprint.
    out_y, out_x = np.ogrid[:h, :w]
    y0, x0 = out_y // stride, out_x // stride
    fy = (out_y % stride).astype(np.float32) / stride
    fx = (out_x % stride).astype(np.float32) / stride
    summed = np.zeros((h, w), np.float32)
    support = np.zeros_like(summed)
    for y_index, wy in ((y0, 1 - fy), (np.minimum(y0 + 1, len(z) - 1), fy)):
        for x_index, wx in ((x0, 1 - fx), (np.minimum(x0 + 1, z.shape[1] - 1), fx)):
            weight = (wx * wy) * (abs(z[y_index, x_index] - depth) <= 0.035 * depth)
            summed += weight * delta[y_index, x_index]
            support += weight
    correction = summed / np.maximum(support, 0.25)
    return np.clip(correction, -0.02, 0.02) * 0.5


def _matched_pair(first, last, features, depth, k, e, tolerance):
    _, _, a, desc_a = features(first)
    _, _, b, desc_b = features(last)
    matches = _mutual_ratio_matches(desc_a, desc_b, ratio=0.70)
    xy = a[[m.queryIdx for m in matches]]
    other = b[[m.trainIdx for m in matches]]
    _, unique = np.unique(np.rint(xy), axis=0, return_index=True)
    xy, other = xy[unique], other[unique]
    h, w = depth.shape[1:]
    inside = np.all((np.rint(xy) >= 0) & (np.rint(xy) < [w, h]) &
                    (np.rint(other) >= 0) & (np.rint(other) < [w, h]), axis=1)
    xy, other = xy[inside], other[inside]
    za, zb = _sample(depth[first], xy), _sample(depth[last], other)
    camera = _camera_pair(k, e, first, last)
    q, projected_depth = camera.project(xy, za)
    # The captured-pose epipolar check becomes ill-conditioned when two
    # frames were taken at almost the same position. Direct appearance and
    # the predicted-pixel neighborhood still test their mutual 3-D spacing.
    measured, epi, parallax = camera.texture_depth(xy, other)
    low_baseline = parallax < max(5.0, 0.02 * max(h, w))
    good = (
        np.isfinite(za) & np.isfinite(zb) & (za > 0) & (zb > 0)
        & (projected_depth > 0)
        & (abs(projected_depth - zb) < np.maximum(0.10, 0.16 * zb))
        & (np.linalg.norm(q - other, axis=1) < np.maximum(5.0, 0.19 * parallax))
        & (low_baseline | ((epi < tolerance) & (measured > 0)))
    )
    return xy[good], other[good]


def _pair_errors(i, j, xy, target, a, b, k, e):
    za, zb = _sample(a, xy), _sample(b, target)
    qi, check_z = _camera_pair(k, e, i, j).project(xy, za)
    qj, _ = _camera_pair(k, e, j, i).project(target, zb)
    pixels = np.r_[np.linalg.norm(qi - target, axis=1), np.linalg.norm(qj - xy, axis=1)]
    left = np.column_stack((qi, np.ones(len(qi)))) * check_z[:, None]
    right = np.column_stack((target, np.ones(len(target)))) * zb[:, None]
    world_m = np.linalg.norm((left - right) @ np.linalg.inv(k[j]).T, axis=1)
    return pixels, world_m


def _errors_for_scan(depth_by_frame, pairs, k, e):
    pixels, meters = [], []
    for (i, j), (xy, targets) in pairs.items():
        px, distance = _pair_errors(i, j, xy, targets, depth_by_frame[i], depth_by_frame[j], k, e)
        pixels.append(px)
        meters.append(distance)
    return tuple(map(float, np.r_[np.quantile(np.concatenate(pixels), [0.5, 0.9]),
                                  np.quantile(np.concatenate(meters), [0.5, 0.9])]))


def _supports_proposal(before, after):
    median_px, p90_px, median_m, p90_m = before
    return (median_px - after[0] >= max(0.30, 0.12 * median_px) and after[1] <= p90_px + 0.25 and
            after[2] <= median_m + 0.0005 and after[3] <= p90_m + 0.001)


def _scan_segments(count, adjacent):
    start = 0
    for stop in range(1, count + 1):
        if stop == count or (stop - 1, stop) not in adjacent:
            if stop - start > 1:
                yield range(start, stop)
            start = stop


def _common_adjustment(depth, shared, lo, hi):
    # Extrapolation tapers to zero outside the depths of the triangulated texture.
    z_log = np.log(np.where(np.isfinite(depth) & (depth > 0), depth, 1.0))
    support = np.clip(1.0 - (np.maximum(lo - z_log, 0) + np.maximum(z_log - hi, 0)) / 0.12, 0, 1)
    return shared * support


def refine_scanner_depth(images, depth, k, extrinsics, image_ids):
    """Return corrected depth, changed frame slots and metrics, preserving measured K/E.

    Fit to bidirectional optical flow. Accept a connected capture only when
    independent SIFT correspondences verify both pixel and metric agreement.
    """
    count, h, w = depth.shape
    if count < 2 or min(h, w) < 24:
        return depth, set(), []
    k, e = np.asarray(k, dtype=np.float64), np.asarray(extrinsics, dtype=np.float64)[:, :3]
    # Weak parallax cannot distinguish millimetric pose jitter from a large
    # depth error. Use those views for 3-D validation only.
    strong_parallax = max(5.0, 0.075 * max(h, w))
    epi_tolerance = max(1.25, 0.0025 * max(h, w))
    sift = cv2.SIFT_create(nfeatures=1600)

    @lru_cache(maxsize=9)
    def features(frame):
        gray = cv2.cvtColor(images[frame], cv2.COLOR_RGB2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, 10000, 0.004, 6, blockSize=5)
        keys, desc = sift.detectAndCompute(gray, None)
        return (gray, np.empty((0, 2), np.float32) if corners is None else corners.reshape(-1, 2),
                np.asarray([key.pt for key in keys], dtype=np.float32).reshape(-1, 2), desc)

    adjacent = {}
    for i in range(count - 1):
        p, q = _matched_pair(i, i + 1, features, depth, k, e, epi_tolerance)
        if len(p) >= 16:
            adjacent[i, i + 1] = p, q
    corrected, changed = depth, set()
    report = [{"frame": int(frame), "accepted": False, "flow_anchors": 0} for frame in image_ids]
    for segment in _scan_segments(count, adjacent):
        anchors = {}
        for frame in segment:
            gray, corners, _, _ = features(frame)
            groups = []
            for other in range(max(segment.start, frame - 4), min(segment.stop, frame + 5)):
                if other == frame:
                    continue
                camera = _camera_pair(k, e, frame, other)
                if np.linalg.norm(camera.translation) < 1e-6:
                    continue
                group = _flow_anchors(gray, features(other)[0], depth[frame], depth[other], corners,
                                      camera, strong_parallax, epi_tolerance)
                if group is not None:
                    groups.append(group)
            if groups:
                anchors[frame] = np.concatenate(groups)
                report[frame]["flow_anchors"] = len(anchors[frame])
        supported = [a for a in anchors.values() if len(a) >= 48]
        if len(supported) < max(2, int(np.ceil(0.6 * len(segment)))):
            continue
        # One vote per frame prevents a repeated label in a stationary burst
        # from setting the metric correction for the entire sweep.
        frame_offsets = np.array([np.median(a[:, 3]) for a in supported])
        shared = float(np.median(frame_offsets))
        if abs(shared) > 0.105 or np.mean(abs(frame_offsets - shared) <= 0.02) < 0.7:
            continue
        sample_depths = np.concatenate([a[:, 2] for a in supported])
        lo, hi = np.quantile(sample_depths, [0.01, 0.99])
        pairs = {(i, i+1): adjacent[i, i+1] for i in range(segment.start, segment.stop - 1)}
        for i in range(segment.start, segment.stop - 2):
            p, q = _matched_pair(i, i+2, features, depth, k, e, epi_tolerance)
            if len(p) >= 16:
                pairs[i, i+2] = p, q
        checked_cells = [
            len(np.unique(np.floor(p * [4/w, 4/h]).astype(np.int32), axis=0))
            for p, _ in pairs.values()
        ]
        if np.median(checked_cells) < 4:
            continue
        before = _errors_for_scan(depth, pairs, k, e)
        # Try the locally supported residual on top of the shared calibration
        # first. If its metric consistency is weaker, evaluate the shared fit.
        for use_local in (True, False):
            proposal = {}
            for frame in segment:
                correction = _common_adjustment(depth[frame], shared, lo, hi)
                if use_local and frame in anchors and len(anchors[frame]) >= 48:
                    correction += _local_adjustment(depth[frame], anchors[frame], shared)
                proposal[frame] = depth[frame] * np.exp(correction)
            after = _errors_for_scan(proposal, pairs, k, e)
            if not _supports_proposal(before, after):
                continue
            if not changed:
                corrected = depth.copy()
            for frame, proposed in proposal.items():
                corrected[frame] = proposed
                changed.add(frame)
                report[frame].update(
                    accepted=True, shared_depth_factor=float(np.exp(shared)), local_residual=use_local,
                    validation_tracks=sum(len(xy) for xy, _ in pairs.values()),
                    median_px_before=before[0], median_px_after=after[0],
                    p90_px_before=before[1], p90_px_after=after[1],
                    median_m_before=before[2], median_m_after=after[2],
                    p90_m_before=before[3], p90_m_after=after[3],
                )
            break
    return corrected, changed, report
