import numpy as np

from src.scanner_overhead import remove_detached_overhead


def test_keeps_attached_sign_and_low_stand_while_dropping_separate_high_fragments():
    # A goods stack with a thin, attached sign above it, an adjacent low stand,
    # and a detached patch suspended over the aisle.
    points = []
    kinds = []
    for column, heights, kind in (
        (0, np.linspace(0, 1, 75), 0),
        (0, np.linspace(.99, 1.6, 45), 1),
        (10, np.linspace(.10, .28, 16), 2),
        (18, np.linspace(1.5, 1.7, 16), 3),
    ):
        for height in heights:
            for z in np.linspace(0, .02, 20):
                points.append([column * .035, height, z])
                kinds.append(kind)
    xyz = np.asarray(points, dtype=np.float32).reshape(1, -1, 1, 3)
    kinds = np.asarray(kinds).reshape(xyz.shape[:-1])
    keep = np.ones(kinds.shape, dtype=bool)
    selected, report = remove_detached_overhead(xyz, np.where(kinds == 0, 7, -1), keep, [0, 1, 0])
    assert np.all(selected[kinds != 3])
    assert not np.any(selected[kinds == 3])
    assert report["removed"] == int((kinds == 3).sum())
