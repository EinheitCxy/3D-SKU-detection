"""Remove floating overhead fragments from an isolated Scanner merchandise display."""

import numpy as np
from scipy import ndimage


def remove_detached_overhead(points, regions, keep, up):
    """Keep detached goods at display level and overhead parts connected to the display."""
    # Learn the top of the bulk goods by height, so a few spurious upper masks
    # cannot lift the cutoff to the ceiling. Near the goods, preserve every sample.
    sampled = keep[:, ::5, ::5] & (regions[:, ::5, ::5] >= 0)
    if not np.any(sampled):
        return keep, {"removed": 0}
    up = np.asarray(up, dtype=np.float32)
    heights = points[:, ::5, ::5][sampled] @ up
    ceiling = float(np.quantile(heights, .975) + .18)
    # Dense samples can bridge separated surfaces with a chain of isolated
    # pixels. Build connectivity on supported voxels and rescue their fringe.
    cell = .035
    lows, highs = [], []
    for frame, mask in zip(points, keep):
        if mask.any():
            xyz = frame[mask]
            lows.append(xyz.min(axis=0))
            highs.append(xyz.max(axis=0))
    origin = np.min(lows, axis=0)
    dims = np.floor((np.max(highs, axis=0) - origin) / cell).astype(int) + 1
    if np.prod(dims, dtype=np.int64) > 16_000_000:
        return keep, {"removed": 0}
    shape = tuple(dims)
    def slots(xyz):
        return np.ravel_multi_index(np.floor((xyz - origin) / cell).astype(np.intp).T, shape)
    counts = np.zeros(shape, dtype=np.int32)
    low = np.zeros(shape, dtype=bool)
    for frame, mask in zip(points, keep):
        xyz = frame[mask]
        index = slots(xyz)
        cells, frequency = np.unique(index, return_counts=True)
        counts.flat[cells] += frequency.astype(np.int32)
        low.flat[index[xyz @ up <= ceiling]] = True
    occupied = counts >= 6
    reachable = ndimage.binary_propagation(occupied & low, mask=occupied, structure=np.ones((3, 3, 3), bool))
    fringe = ndimage.maximum_filter(reachable, size=5)
    selected = keep.copy()
    for i, (frame, mask) in enumerate(zip(points, keep)):
        xyz = frame[mask]
        selected[i][mask] = (xyz @ up <= ceiling) | fringe.ravel()[slots(xyz)]
    return selected, {"removed": int(keep.sum() - selected.sum()), "height_cut_m": ceiling}
