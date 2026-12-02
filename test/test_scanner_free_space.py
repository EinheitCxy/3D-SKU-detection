import numpy as np

from src.scanner_free_space import filter_scanner_free_space


def _scan(centers, target_depths):
    size = 25
    depth = np.stack([np.full((size, size), value, np.float32) for value in target_depths])
    k = np.tile(np.array([[16, 0, 12], [0, 16, 12], [0, 0, 1]], np.float32), (len(centers), 1, 1))
    e = np.tile(np.eye(4, dtype=np.float32)[:3], (len(centers), 1, 1))
    e[:, 0, 3] = -np.asarray(centers)
    y, x = np.mgrid[:size, :size]
    points = np.stack(((x - 12) * depth / 16, (y - 12) * depth / 16, depth), axis=-1)
    points[..., 0] += np.asarray(centers)[:, None, None]
    keep = np.zeros(depth.shape, bool)
    keep[0, 10:15, 10:15] = True
    return points, depth, k, e, keep


def test_two_independent_views_can_carve_in_front_of_observed_surfaces_outside_crop():
    data = _scan([0, -0.25, 0.25], [2, 3, 3])
    result, report = filter_scanner_free_space(*data)
    assert not np.any(result)
    assert report["removed_per_frame"] == [25, 0, 0]
    assert data[-1].sum() == 25


def test_near_duplicate_views_occlusions_and_absent_returns_cannot_carve():
    for centers, depths in [
        ([0, -0.25, -0.27], [2, 3, 3]),
        ([0, -0.25, 0.25], [2, 1, 1]),
        ([0, -0.25, 0.25], [2, 3, 0]),
        ([0, -0.25, 0.25, 0.6], [2, 3, 3, 2]),
    ]:
        data = _scan(centers, depths)
        result, report = filter_scanner_free_space(*data)
        np.testing.assert_array_equal(result, data[-1])
        assert report["removed"] == 0


def test_silhouette_or_depth_hole_in_reference_cannot_cast_a_free_space_vote():
    data = _scan([0, -0.25, 0.25], [2, 3, 3])
    _, depth, _, _, keep = data
    keep[:] = False
    keep[0, 12, 12] = True
    # The source center projects to (10,12) in frame 2; a foreground
    # boundary two pixels away invalidates the farther depth observation.
    for edge_value in (1, 0, np.nan):
        depth[2, 14, 12] = edge_value
        result, _ = filter_scanner_free_space(*data)
        np.testing.assert_array_equal(result, keep)
