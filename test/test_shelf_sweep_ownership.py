import numpy as np

from src.shelf_sweep_ownership import select_sweep_sources


def shelf_scan():
    h, w = 64, 96
    y, x = np.indices((h, w), dtype=np.float32)
    k = np.tile([[80.0, 0, 48], [0, 80.0, 32], [0, 0, 1]], (3, 1, 1))
    e = np.tile(np.eye(3, 4), (3, 1, 1))
    origins = np.array([-0.5, 0.0, 0.5], np.float32)
    e[:, 0, 3] = -origins
    d = np.full((3, h, w), 2.0, np.float32)
    xyz = np.stack([d * (x - 48) / 80 + origins[:, None, None], d * (y - 32) / 80, d], axis=-1)
    return xyz, d, k, e, np.array([0, -1, 0]), np.full(d.shape, -1), np.ones(d.shape, bool)


def test_lateral_scan_keeps_one_front_observation_and_distinct_depth_layers():
    xyz, d, k, e, up, regions, available = shelf_scan()
    # The same world point projects to columns 68, 48 and 28.
    keep, report = select_sweep_sources(xyz, d, k, e, up, regions, available)
    assert report["removed_samples"] > 0
    assert keep[np.arange(3), 32, [68, 48, 28]].tolist() == [False, True, False]
    assert keep[0, 32, 5]
    # A separate foreground in both competing views must not erase the back layer.
    d[1, 30:35, 46:51] = 1.3
    d[2, 30:35, 26:31] = 1.3
    keep, _ = select_sweep_sources(xyz, d, k, e, up, regions, available)
    assert keep[0, 32, 68]


def test_single_observation_object_stays_pickable_and_static_scan_skips_ownership():
    xyz, d, k, e, up, regions, available = shelf_scan()
    regions[0, 29:35, 65:71] = 2
    keep, report = select_sweep_sources(xyz, d, k, e, up, regions, available)
    assert np.any(keep & (regions == 2)) and report["restored_objects"] == 1
    e[:, :, 3] = 0
    keep, report = select_sweep_sources(xyz, d, k, e, up, regions, available)
    assert keep is available and report is None
