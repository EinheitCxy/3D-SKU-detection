"""Align repeated, observed package surfaces along their original camera rays."""

from dataclasses import dataclass
import cv2
import numpy as np

from utils.geometry_refinement import _bilinear_valid


@dataclass
class _Pair:
    group: int
    source: int
    reference: int
    source_uv: np.ndarray
    reference_uv: np.ndarray
    reference_pixels: int


def _interior_labels(labels, uv):
    """Accept a texture match only when all four depth samples belong to the object."""
    height, width = labels.shape
    xy = np.floor(uv).astype(np.intp)
    inside = (xy >= 0).all(axis=1) & (xy[:, 0] < width - 1) & (xy[:, 1] < height - 1)
    out = np.full(len(uv), -1, dtype=np.int32)
    x, y = xy[inside].T
    top = labels[y, x]
    same = (labels[y, x + 1] == top) & (labels[y + 1, x] == top) & (labels[y + 1, x + 1] == top)
    out[inside] = np.where(same, top, -1)
    return out


def _tracked_observations(regions, pairs):
    counts = [np.bincount(grid[grid >= 0]) for grid in regions]
    observations = []
    for left, pair in pairs.items():
        right = left + 1
        x, y = pair.source_xy, pair.target_xy
        a = _interior_labels(regions[left], x)
        b = _interior_labels(regions[right], y)
        same = np.where((a >= 0) & (a == b), a, -1)
        for group in np.unique(same[same >= 0]):
            use = same == group
            small, large = right, left
            u, v = y[use], x[use]
            if counts[right][group] > counts[left][group]:
                small, large = left, right
                u, v = v, u
            # Global and mask-local features can identify the very same printed corner.
            _, distinct = np.unique(np.rint(u).astype(np.int32), axis=0, return_index=True)
            observations.append(_Pair(int(group), small, large, u[distinct], v[distinct],
                                      int(counts[large][group])))
    return sorted(observations, key=lambda p: (-p.reference_pixels, -len(p.source_uv), p.source))


def _rays(uv, k, e):
    return np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T @ e[:, :3]


def _origin(e):
    return -e[:, 3] @ e[:, :3]


def _project(points, k, e):
    local = points @ e[:, :3].T + e[:, 3]
    pixels = local @ k.T
    uv = np.divide(pixels[:, :2], pixels[:, 2, None], out=np.full((len(points), 2), -1.0),
                   where=pixels[:, 2, None] > 0)
    return uv, local[:, 2]


def _track_geometry(pair, depth, k, e):
    s, t = pair.source, pair.reference
    zs, valid_s, _ = _bilinear_valid(depth[s], pair.source_uv)
    zt, valid_t, _ = _bilinear_valid(depth[t], pair.reference_uv)
    valid = valid_s & valid_t
    u, v = pair.source_uv[valid], pair.reference_uv[valid]
    rays = _rays(u, k[s], e[s])
    ps = _origin(e[s]) + rays * zs[valid, None]
    pt = _origin(e[t]) + _rays(v, k[t], e[t]) * zt[valid, None]
    return u, v, rays, ps, pt, zs[valid]


def _metrics(source, target, reference_uv, k, e):
    uv, _ = _project(source, k, e)
    distances = np.linalg.norm(source - target, axis=1)
    pixels = np.linalg.norm(uv - reference_uv, axis=1)
    return {name: float(value) for name, value in zip(
        ('gap', 'gap_p90', 'px', 'px_p90'),
        [*np.quantile(distances, [.5, .9]), *np.quantile(pixels, [.5, .9])],
    )}


def _acceptable(before, after, step):
    """Keep a measurable gain while allowing subpixel or sub-grid movement in the other metric."""
    gap_gain = before['gap'] - after['gap']
    pixel_gain = before['px'] - after['px']
    improved = gap_gain >= max(0.10 * step, 0.05 * before['gap']) or pixel_gain >= 0.15
    return (improved and gap_gain >= -0.25 * step and pixel_gain >= -0.30
            and after['gap_p90'] <= before['gap_p90'] + 0.75 * step
            and after['px_p90'] <= before['px_p90'] + 0.75)


def _local_normals(depth, uv, k, e):
    """Centered differences on the depth grid, expressed in world coordinates."""
    h, w = depth.shape
    x, y = np.rint(uv).astype(np.intp).T
    x, y = np.clip(x, 1, w - 2), np.clip(y, 1, h - 2)
    left, right = depth[y, x - 1], depth[y, x + 1]
    upper, lower = depth[y - 1, x], depth[y + 1, x]
    z = depth[y, x]
    inv_k = np.linalg.inv(k)
    ray = np.c_[x, y, np.ones(len(x))] @ inv_k.T
    du = ray * ((right - left) / 2)[:, None] + z[:, None] * inv_k[:, 0]
    dv = ray * ((lower - upper) / 2)[:, None] + z[:, None] * inv_k[:, 1]
    valid = ((z > 0) & (np.minimum.reduce([left, right, upper, lower]) > 0)
             & (np.maximum(abs(right - left), abs(lower - upper)) < 0.04 * z))
    normal = _normalize(np.cross(du, dv)) @ e[:, :3]
    normal[~valid] = 0
    return normal


def _correction_weights(pair, depth, k, e, regions, u, v):
    """Correct the observed face inside the spread of its actual texture correspondences."""
    s, t = pair.source, pair.reference
    # One instance can show two sides. Fit its dominant planar texture warp
    # using only the consensus when defining the support and the validation set.
    H, inliers = cv2.findHomography(u, v, cv2.RANSAC, 2.0)
    if H is None or inliers is None or np.count_nonzero(inliers) < max(16, 0.55 * len(u)):
        return None
    inliers = inliers.ravel() != 0
    u, v = u[inliers], v[inliers]
    seeds = np.zeros(depth[s].shape, dtype=np.uint8)
    hull = cv2.convexHull(np.rint(u).astype(np.int32))
    cv2.fillConvexPoly(seeds, hull, 1)
    extended = cv2.dilate(seeds, np.ones((9, 9), dtype=np.uint8))
    domain = (regions[s] == pair.group) & (depth[s] > 0) & (extended != 0)
    y, x = np.nonzero(domain)
    uv = np.column_stack((x, y))
    ps = _origin(e[s]) + _rays(uv, k[s], e[s]) * depth[s, y, x, None]
    warped, predicted_z = _project(ps, k[t], e[t])
    # An independently observed homography maps one locally planar printed surface.
    # Other visible faces of the package may project into the same instance mask.
    mapped = cv2.perspectiveTransform(uv.astype(np.float64)[None], H)[0]
    support_normals = _local_normals(depth[s], u, k[s], e[s])
    principal = _normalize(np.median(support_normals, axis=0))
    # Require both observations to see the very same oriented side of the package.
    # Points of a complementary top inside the printed face's hull stay put.
    source_normals = _local_normals(depth[s], uv, k[s], e[s])
    ref_normals = _local_normals(depth[t], mapped, k[t], e[t])
    good = _interior_labels(regions[t], mapped) == pair.group
    good &= ((source_normals @ principal >= 0.82) & (ref_normals @ principal >= 0.82)
             & ((source_normals * ref_normals).sum(axis=1) >= 0.82))
    observed_z, valid, _ = _bilinear_valid(depth[t], mapped)
    good &= valid & (np.abs(observed_z - predicted_z) <= 0.045 * observed_z)
    # The point must already agree with the observed planar warp to within
    # the displacement supported by actual tracks. This limits transfer at folds.
    reference_points = _origin(e[s]) + _rays(u, k[s], e[s]) * _bilinear_valid(depth[s], u)[0][:, None]
    reference_warp, _ = _project(reference_points, k[t], e[t])
    limit = np.clip(np.quantile(np.linalg.norm(reference_warp - v, axis=1), .9) + 1.0, 2.5, 9.0)
    good &= np.linalg.norm(warped - mapped, axis=1) <= limit
    domain[y, x] = good
    # Freeze the outermost depth sample and taper the change across four samples.
    distance = cv2.distanceTransform(np.pad(domain.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return np.clip((distance - 1.0) / 4.0, 0, 1), inliers


def align_observed_faces(depth, k, e, regions, region_ids, image_ids, images, pairs):
    """Fit one camera-depth offset per texture-supported patch, with fixed K/E."""
    result = depth.copy()
    changed, fixed, moved = set(), set(), set()
    records = []
    for pair in _tracked_observations(regions, pairs):
        s, t, group = pair.source, pair.reference, pair.group
        record = dict(global_id=region_ids[group], frame=int(image_ids[s]),
                      reference=int(image_ids[t]), tracks=len(pair.source_uv), accepted=False)
        records.append(record)
        if (s, group) in fixed or (s, group) in moved or (t, group) in moved:
            record['reason'] = 'reference_already_assigned'
            continue
        u, v, rays, ps, pt, zs = _track_geometry(pair, depth, k, e)
        if len(u) < 16:
            record['reason'] = 'insufficient_tracks'
            continue
        support = _correction_weights(pair, depth, k, e, regions, u, v)
        if support is None:
            record['reason'] = 'multiple_or_unresolved_faces'
            continue
        weights, inliers = support
        w = cv2.remap(weights, u[:, 0].astype(np.float32)[:, None],
                      u[:, 1].astype(np.float32)[:, None], cv2.INTER_LINEAR).ravel()
        supported = inliers & (w > 0.5)
        u, v, rays, ps, pt, zs, w = (arr[supported] for arr in (u, v, rays, ps, pt, zs, w))
        record['supported_tracks'] = len(u)
        blocks = np.floor(u / 8).astype(np.int32)
        folds = blocks.sum(axis=1) % 2
        if min(np.count_nonzero(folds == fold) for fold in (0, 1)) < 6 or len(np.unique(blocks, axis=0)) < 4:
            record['reason'] = 'insufficient_spatial_holdout'
            continue
        step = float(np.median(zs) / np.sqrt(k[s, 0, 0] * k[s, 1, 1]))
        shifts = ((pt - ps) * rays).sum(axis=1) / ((rays * rays).sum(axis=1) * w)
        offsets = np.array([np.median(shifts[folds != test]) for test in (0, 1)])
        delta = float(np.median(shifts))
        if (np.abs(offsets).max() > min(0.035 * np.median(zs), 12 * step)
                or np.ptp(offsets) > max(step, 0.5 * abs(delta))):
            record['reason'] = 'inconsistent_or_large_offsets'
            continue
        before = _metrics(ps, pt, v, k[t], e[t])
        heldout = ps + rays * (offsets[folds] * w)[:, None]
        after = _metrics(heldout, pt, v, k[t], e[t])
        record.update(before=before, heldout=after, shift=delta, native_step=step)
        if not _acceptable(before, after, step):
            record['reason'] = 'insufficient_gain_or_regression'
            continue
        patch = weights > 0
        result[s][patch] += weights[patch] * delta
        fixed.add((t, group))
        moved.add((s, group))
        changed.add(s)
        record.update(accepted=True, pixels=int(patch.sum()))
    return result, changed, records


def _normalize(values):
    length = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, length, out=np.zeros_like(values), where=length > 0)


def _quality(image, point, normal, k, e, depth):
    """Smooth local texture acutance, incidence and projected sampling density."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    local_edges = cv2.GaussianBlur(lap, (0, 0), 3)
    acutance = 0.65 + 0.35 * local_edges / (local_edges + 8.0)
    cosine = np.abs((_normalize(point - _origin(e)) * normal).sum(axis=-1))
    return acutance * cosine * np.sqrt(k[0, 0] * k[1, 1]) / np.maximum(depth, 1e-6)


def select_face_owners(points, geometry, k, e, regions, region_ids, image_ids, images, pairs, keep):
    """Retire a sample only with observable, retained support from the chosen texture."""
    result = keep.copy()
    protected = np.zeros(keep.shape, dtype=bool)
    tangents_u, tangents_v, depth = geometry
    records = []
    observations = _tracked_observations(regions, pairs)
    # Bound working memory to the neighboring frame pair for long recordings.
    observations.sort(key=lambda p: min(p.source, p.reference))
    cached = {}
    for pair in observations:
        s, t, group = pair.source, pair.reference, pair.group
        if len(pair.source_uv) < 8:
            continue
        u, v, _, ps, pt, zs = _track_geometry(pair, depth, k, e)
        if len(u) < 8:
            continue
        step = float(np.median(zs) / np.sqrt(k[s, 0, 0] * k[s, 1, 1]))
        stats = _metrics(ps, pt, v, k[t], e[t])
        if stats['gap'] > 4 * step or stats['px'] > 3.5:
            continue
        for old in set(cached) - {s, t}:
            del cached[old]
        for f in (s, t):
            if f not in cached:
                normals = _normalize(np.cross(tangents_u[f], tangents_v[f]))
                cached[f] = normals, _quality(images[f], points[f], normals, k[f], e[f], depth[f])
        # The pair has a single texture owner. Pixelwise winners on a smooth
        # package front would cut its text into alternating source fragments.
        sx, sy = np.rint(u).astype(np.intp).T
        tx, ty = np.rint(v).astype(np.intp).T
        source_q, reference_q = cached[s][1][sy, sx], cached[t][1][ty, tx]
        uv_check, projected_z = _project(ps, k[t], e[t])
        ref_z = (pt @ e[t, :, :3].T + e[t, :, 3])[:, 2]
        paired = (result[s, sy, sx] & result[t, ty, tx] & (source_q > 0) & (reference_q > 0)
                  & (np.sum(cached[s][0][sy, sx] * cached[t][0][ty, tx], axis=1) >= 0.90)
                  & (np.abs(projected_z - ref_z) <= np.maximum(4 * step, .012 * ref_z))
                  & (np.linalg.norm(uv_check - v, axis=1) <= 4))
        if np.count_nonzero(paired) < 8:
            continue
        log_ratio = float(np.median(np.log(source_q[paired] / reference_q[paired])))
        # For equivalent observed quality, t covers more of this package.
        src, dst = (t, s) if log_ratio > np.log(1.08) else (s, t)
        eligible = result[src] & ~protected[src] & (regions[src] == group)
        y, x = np.nonzero(eligible)
        if not len(y):
            continue
        uv, projected_z = _project(points[src, y, x], k[dst], e[dst])
        support = (result[dst] & (regions[dst] == group)).astype(np.uint8)
        # A complete target neighborhood guards mask holes, grazing
        # silhouettes and edges of an earlier owner's retained coverage.
        covered = cv2.erode(support, np.ones((3, 3), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
        ix, iy = np.rint(uv).astype(np.intp).T
        h, w = support.shape
        use = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix, iy, y, x, z, uv = (a[use] for a in (ix, iy, y, x, projected_z, uv))
        ref_depth, smooth, _ = _bilinear_valid(depth[dst], uv)
        same_face = (cached[src][0][y, x] * cached[dst][0][iy, ix]).sum(axis=1) >= 0.90
        tolerance = np.maximum(2.0 * ref_depth / k[dst, 0, 0], 0.006 * ref_depth)
        remove = covered[iy, ix].astype(bool) & smooth & same_face & (np.abs(z - ref_depth) <= tolerance)
        if not remove.any():
            continue
        result[src, y[remove], x[remove]] = False
        locked = np.zeros(support.shape, dtype=np.uint8)
        locked[iy[remove], ix[remove]] = 1
        protected[dst] |= cv2.dilate(locked, np.ones((3, 3), np.uint8)).astype(bool)
        records.append(dict(
            global_id=region_ids[group], frame=int(image_ids[src]), reference=int(image_ids[dst]),
            removed=int(remove.sum()), tracks=len(u), quality_tracks=int(paired.sum()),
            chosen_quality_ratio=float(np.exp(log_ratio if dst == s else -log_ratio)),
            median_gap_after=stats['gap'], median_reprojection_px=stats['px'],
        ))
    return result, records
