import numpy as np

from src.surfel_label_transfer import transfer_visible_surfel_labels


def _scene(donor_labels, *, occluded=(), repeated_camera=False):
    n, h, w = 4, 48, 80
    z = np.full((n, h, w), 2.0, np.float32)
    regions = np.full_like(z, -1, dtype=np.int32)
    slots = np.full_like(regions, -1)
    k = np.tile(np.array([[100, 0, 40], [0, 100, 24], [0, 0, 1.]]), (n, 1, 1))
    e = np.tile(np.eye(4)[:3], (n, 1, 1))
    e[:, 0, 3] = np.zeros(n) if repeated_camera else np.arange(n) * -0.08
    for donor, gid in enumerate(donor_labels, start=1):
        if gid < 0:
            continue
        x = round(40 + 50 * e[donor, 0, 3])
        regions[donor, 17:32, x-7:x+8] = gid
        slots[donor, 17:32, x-7:x+8] = 10 + donor
        if donor in occluded:
            z[donor, 17:32, x-7:x+8] = 1.6
    # A known product, an unsupported background point and an invalid source.
    regions[0, 24, 41] = 8
    slots[0, 24, 41] = 9
    regions[0, 24, 44] = -2
    points = np.array([[0, 0, 2], [0.02, 0, 2], [0.64, 0, 2], [0.08, 0, 2]], np.float32)
    target_indices = 24 * w + np.array([40, 41, 72, 44])
    valid = np.flatnonzero(regions != -2)
    original = slots.ravel()[valid]
    selected = np.array([-1, 9, -1, -1], np.int32)
    transferred, report = transfer_visible_surfel_labels(
        points, target_indices, selected, regions=regions, depth=z, intrinsics=k,
        extrinsics=e, valid_indices=valid, original_labels=original,
    )
    np.testing.assert_array_equal(selected, [-1, 9, -1, -1])
    return transferred, report


def test_two_original_masks_of_region_zero_recover_an_unlabeled_sample():
    actual, report = _scene([0, 0, -1])
    np.testing.assert_array_equal(actual, [11, 9, -1, -1])
    assert report["assigned"] == 1


def test_conflicts_occlusion_and_duplicate_viewpoints_cannot_establish_identity():
    for ids, kwargs in (([0, 0, 1], {}), ([0, 0, -1], {"occluded": [2]}),
                        ([0, 0, -1], {"repeated_camera": True}), ([8, -1, -1], {})):
        actual, report = _scene(ids, **kwargs)
        np.testing.assert_array_equal(actual, [-1, 9, -1, -1])
        assert report["assigned"] == 0
