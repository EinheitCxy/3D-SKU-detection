"""Regularize shelf-front orientation while anchoring each package at its own depth."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


@dataclass
class _Front:
    frame: int
    group: int
    bounds: tuple
    support: np.ndarray
    normal: np.ndarray
    center: np.ndarray
    width: float
    height: float
    base: float
    step: float


def _unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-12)


def _rays(intrinsic, extrinsic, pixels):
    return pixels @ (np.linalg.inv(intrinsic).T @ extrinsic[:, :3])


def _plane(points, camera):
    # Iterative trimming starts from a central window that usually excludes the
    # top and silhouette. Only this tiny fit is subsampled, never the output.
    samples = points[::max(1, len(points) // 800)]
    kept = samples
    for _ in range(3):
        center = kept.mean(axis=0)
        centered = kept - center
        _, vectors = np.linalg.eigh(centered.T @ centered)
        normal = vectors[:, 0]
        residual = np.abs((samples - center) @ normal)
        kept = samples[residual <= np.quantile(residual, 0.82)]
    if (camera - center) @ normal < 0:
        normal = -normal
    return center, normal


def _front(frame, group, bounds, mask, points, normals, camera, step, up):
    height, width = mask.shape
    if min(height, width) < 12 or mask.sum() < 160:
        return None
    interior = cv2.erode(mask.astype('u1'), None, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    y, x = np.where(interior)
    central = (x >= .16 * width) & (x <= .84 * width) & (y >= .30 * height) & (y <= .84 * height)
    if central.sum() < 45:
        return None
    center, normal = _plane(points[y[central], x[central]], camera)
    if abs(normal @ up) > .40 or _unit(camera - center) @ normal < .43:
        return None
    residual = np.abs((points - center) @ normal)
    normal_cos = np.abs(normals @ normal)
    aligned = interior & (residual < 2.5 * step) & (normal_cos > .93)
    # Separate disconnected patches across visible creases and occlusions.
    _, components, stats, _ = cv2.connectedComponentsWithStats(aligned.astype('u1'), connectivity=8)
    if len(stats) == 1:
        return None
    support = components == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    sy, sx = np.where(support)
    if len(sx) < max(90, .35 * mask.sum()) or np.ptp(sx) < .53 * width or np.ptp(sy) < .40 * height:
        return None
    front_points = points[support]
    center, normal = _plane(front_points, camera)
    # A cylindrical pack can have a broad tangent strip. Compare independent
    # left and right patches so a curved front does not become a flat panel.
    left, right = np.quantile(sx, [.32, .68])
    _, nl = _plane(front_points[sx <= left], camera)
    _, nr = _plane(front_points[sx >= right], camera)
    if nl @ nr < .974:
        return None
    tangent = _unit(np.cross(up, normal))
    lateral = np.quantile(front_points @ tangent, [.02, .98])
    bottom, top = np.quantile(front_points @ up, [.02, .98])
    center = np.median(front_points, axis=0)
    return _Front(frame, group, bounds, support, normal, center, float(np.diff(lateral)[0]),
                  float(top - bottom), float(bottom), step)


def _neighbor(a, b, up):
    shorter = min(a.height, b.height)
    if (a.normal @ b.normal < .955 or abs(a.base - b.base) > .39 * shorter
            or max(a.height, b.height) > 1.65 * shorter):
        return False
    n = _unit(a.normal + b.normal)
    offset = b.center - a.center
    lateral = abs(offset @ _unit(np.cross(up, n)))
    span = (a.width + b.width) / 2
    return (.42 * span < lateral < 1.6 * span
            and abs(offset @ n) < .50 * min(a.width, b.width))


def _rows(by_frame, representatives, up):
    neighbors = defaultdict(set)
    for fronts in by_frame:
        for a, b in combinations(fronts, 2):
            if (_neighbor(a, b, up)
                    and _neighbor(representatives[a.group], representatives[b.group], up)):
                neighbors[a.group].add(b.group)
                neighbors[b.group].add(a.group)
    # Bound the orientation and shelf height over the whole connected run.
    # Pairwise adjacency alone could turn a row around a corner or join levels.
    remaining = set(neighbors)
    while remaining:
        seed = max(remaining, key=lambda g: (len(neighbors[g] & remaining), -g))
        anchor = representatives[seed]
        group = []
        pending = [seed]
        while pending:
            node = pending.pop()
            if node not in remaining:
                continue
            here = representatives[node]
            if (here.normal @ anchor.normal < .955
                    or abs(here.base - anchor.base) > .50 * min(here.height, anchor.height)):
                continue
            group.append(node)
            remaining.remove(node)
            pending.extend(sorted(neighbors[node] & remaining))
        if len(group) >= 3:
            yield sorted(group)


def _angle(n, reference):
    return float(np.rad2deg(np.arccos(np.clip(n @ reference, -1, 1))))


def regularize_row_fronts(depth, k, extrinsics, regions, region_ids, image_ids, up):
    """Return corrected camera depth, changed frame indices and row measurements.

    All geometric distances use input world units. Evidence thresholds scale with
    native pixel spacing or physical package dimensions. Each GID contributes
    one normal, even when a nearby camera records many views of that package.
    """
    report = {"rows": [], "front_observations": 0}
    if up is None or len(region_ids) < 3:
        return depth, set(), report
    up = _unit(np.asarray(up, dtype=float))
    rows, cols = np.indices(depth.shape[1:])
    pixels = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
    by_frame, by_id = [], defaultdict(list)
    for f, (d, labels, intr, e) in enumerate(zip(depth, regions, k, extrinsics)):
        camera = -e[:, 3] @ e[:, :3]
        points = _rays(intr, e, pixels) * d[:, :, None] + camera
        # A few native pixels span enough distance for a stable local normal,
        # including captures quantized to millimetres.
        dy = cv2.Sobel(points, cv2.CV_64F, 0, 1, ksize=5)
        dx = cv2.Sobel(points, cv2.CV_64F, 1, 0, ksize=5)
        local_n = np.cross(dx, dy)
        local_n /= np.maximum(1e-12, np.linalg.norm(local_n, axis=-1, keepdims=True))
        fronts = []
        for group in np.unique(labels[labels >= 0]):
            yy, xx = np.where((labels == group) & np.isfinite(d) & (d > 0))
            if len(xx) < 160:
                continue
            bounds = np.s_[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
            step = float(np.median(d[yy, xx]) / np.sqrt(intr[0, 0] * intr[1, 1]))
            observed = (labels[bounds] == group) & np.isfinite(d[bounds]) & (d[bounds] > 0)
            front = _front(f, int(group), bounds, observed, points[bounds], local_n[bounds], camera, step, up)
            if front is not None:
                fronts.append(front)
                by_id[int(group)].append(front)
        by_frame.append(fronts)
    representatives = {g: max(observations, key=lambda face: face.support.sum())
                       for g, observations in by_id.items()}
    report["front_observations"] = sum(map(len, by_frame))
    changed = set()
    corrected = depth
    for group in _rows(by_frame, representatives, up):
        normals = []
        for g in group:
            ref = representatives[g].normal
            views = [s.normal for s in by_id[g] if s.normal @ ref >= .966]
            normals.append(_unit(np.median(views, axis=0)))
        row_normal = _unit(np.median(normals, axis=0))
        record = {"global_ids": [region_ids[g] for g in group], "normal_world": row_normal.tolist(),
                  "observations": []}
        report["rows"].append(record)
        for g in group:
            for face in by_id[g]:
                before = _angle(face.normal, row_normal)
                if before > 15:
                    continue
                # Keep part of the observed tilt. A real turned package can
                # contribute an independent orientation within an otherwise straight row.
                target = _unit(.55 * row_normal + .45 * face.normal)
                f, bounds = face.frame, face.bounds
                rays = _rays(k[f], extrinsics[f], pixels[bounds][face.support])
                camera = -extrinsics[f, :, 3] @ extrinsics[f, :, :3]
                original = depth[f][bounds][face.support]
                projection = rays @ target
                own_projection = rays @ face.normal
                if np.any(projection >= -.15) or np.any(own_projection >= -.15):
                    continue
                # Anchor independently at the robust depth of this package front.
                # This centers the signed ray shifts even for oblique views.
                intercept = float(np.median(original * projection))
                target_z = intercept / projection
                distance = cv2.distanceTransform(face.support.astype('u1'), cv2.DIST_L2, 5)[face.support]
                blend = np.clip((distance - 1.) / 4., 0., 1.)
                limit = min(2.0 * face.step, .045 * min(face.width, face.height))
                # Preserve subtle relief. Neither curvature nor an actual
                # packaging irregularity is evidence for manufacturing a flat panel.
                own_z = np.median(original * own_projection) / own_projection
                delta = np.clip(target_z - original + .65 * (original - own_z), -limit, limit) * blend
                z = (original + delta).astype(depth.dtype, copy=False)
                moved = z != original
                if np.quantile(np.abs(delta), .9) < .04 * face.step or not np.any(moved):
                    continue
                inner = blend >= .95
                if np.count_nonzero(inner) < 40:
                    continue
                _, previous = _plane(rays[inner] * original[inner, None] + camera, camera)
                _, actual = _plane(rays[inner] * z[inner, None] + camera, camera)
                before, after = _angle(previous, row_normal), _angle(actual, row_normal)
                if after > before + .15:
                    continue
                if not changed:
                    corrected = depth.copy()
                changed.add(f)
                corrected[f][bounds][face.support] = z
                record["observations"].append({
                    "global_id": region_ids[g], "frame": int(image_ids[f]), "pixels": int(moved.sum()),
                    "angle_before_deg": before, "angle_after_deg": after,
                    "median_abs_depth_change": float(np.median(np.abs(z[moved] - original[moved]))),
                })
    return corrected, changed, report
