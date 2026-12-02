"""Choose contiguous source photographs for surfaces in a lateral shelf scan."""

import numpy as np


def _lateral_sweep(extrinsics, up):
    if up is None or len(extrinsics) < 3:
        return False
    e = np.asarray(extrinsics)
    up = np.asarray(up) / np.linalg.norm(up)
    look = e[:, 2, :3]
    horizontal = look - (look @ up)[:, None] * up
    lengths = np.linalg.norm(horizontal, axis=1)
    if np.min(lengths) < 0.65:
        return False
    normal = (horizontal / lengths[:, None]).mean(axis=0)
    if np.linalg.norm(normal) < 0.94:
        return False
    lateral = np.cross(normal / np.linalg.norm(normal), up)
    centers = -np.einsum("nij,ni->nj", e[:, :, :3], e[:, :, 3])
    travel = np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()
    span = abs((centers[-1] - centers[0]) @ lateral)
    return span > 0.40 and span > 0.82 * travel


def _projection(points, projection):
    p = points @ projection[:, :3].T + projection[:, 3]
    z = p[..., 2]
    valid = (z > 0) & np.isfinite(p).all(axis=-1)
    u = np.divide(p[..., 0], z, out=np.full_like(z, -1), where=valid)
    v = np.divide(p[..., 1], z, out=np.full_like(z, -1), where=valid)
    return u, v, z


def _view_cost(x, y, k, width, height):
    # A smooth preference for the optical axis gives whole patches the same
    # source. Leave a margin for registration errors at the edge of the photo.
    center = ((x - k[0, 2]) / k[0, 0]) ** 2 + ((y - k[1, 2]) / k[1, 1]) ** 2
    border = np.minimum(np.minimum(x, width - 1 - x) / width,
                        np.minimum(y, height - 1 - y) / height)
    return center + 4 * np.maximum(0.025 - border, 0)


def select_sweep_sources(points, depth, k, extrinsics, up, regions, available):
    """Keep the best centered observation of each visible, depth-supported patch.

    Different shelf levels, gaps, and products occluded in the preferred photo
    can still use other photos. Each competitor must actually observe the same
    depth in its own camera and have an available surface at that pixel.
    """
    if not _lateral_sweep(extrinsics, up):
        return available, None
    n, h, w = depth.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    projections = np.asarray(k @ extrinsics, dtype=np.float32)
    observed = available & np.isfinite(depth) & (depth > 0)
    keep = available.copy()
    overlap = []
    for source in range(n):
        own_cost = _view_cost(xx, yy, k[source], w, h)
        source_points = points[source]
        probes = source_points[::32, ::32]
        probe_valid = observed[source, ::32, ::32]
        neighbors = 0
        for other in range(n):
            if other == source:
                continue
            # On longer scans only overlapping camera frusta need a dense test.
            u, v, z = _projection(probes, projections[other])
            overlaps = probe_valid & (z > 0) & (u >= 1) & (u < w-1) & (v >= 1) & (v < h-1)
            if not np.any(overlaps):
                continue
            if not np.any((_view_cost(u, v, k[other], w, h) <= own_cost[::32, ::32] + 0.002)
                          & overlaps):
                continue
            neighbors += 1
            u, v, z = _projection(source_points, projections[other])
            inside = (z > 0) & (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            ix = np.clip(np.rint(u), 0, w - 1).astype(np.intp)
            iy = np.clip(np.rint(v), 0, h - 1).astype(np.intp)
            measured = depth[other, iy, ix]
            supported = inside & observed[other, iy, ix]
            # Two separate shelf layers must be kept, even in image overlap.
            supported &= np.abs(measured - z) < 0.012 + 0.025 * z
            cost = _view_cost(u, v, k[other], w, h)
            better = cost < own_cost - 0.001
            if other < source:
                better |= np.abs(cost - own_cost) <= 0.001
            keep[source] &= ~(supported & better)
        overlap.append(neighbors)
    # An object seen only at an image edge may be detected in the less central
    # photo alone. Keep its best observation available for picking and filtering.
    original = regions[observed & (regions >= 0)]
    kept = regions[keep & (regions >= 0)]
    missing = np.setdiff1d(np.unique(original), np.unique(kept), assume_unique=True)
    if len(missing):
        frames, y, x = np.nonzero(observed & np.isin(regions, missing))
        groups = np.searchsorted(missing, regions[frames, y, x])
        counts = np.bincount(groups * n + frames, minlength=len(missing) * n)
        best_frame = counts.reshape(len(missing), n).argmax(axis=1)
        keep[frames, y, x] |= frames == best_frame[groups]
    return keep, dict(removed_samples=int(np.count_nonzero(observed & ~keep)),
                      retained_samples=int(np.count_nonzero(observed & keep)), restored_objects=len(missing),
                      overlapping_views=overlap)
