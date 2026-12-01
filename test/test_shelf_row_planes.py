import numpy as np

from src.shelf_row_planes import regularize_row_fronts


def _shelf():
    y, x = np.indices((100, 200))
    k = np.array([[210., 0., 99.], [0., 210., 50.], [0., 0., 1.]])
    e = np.c_[np.eye(3), np.zeros(3)]
    d = np.full(x.shape, 3.1, dtype=np.float32)
    region = np.full(x.shape, -1, dtype=int)
    for group, (start, front, tilt) in enumerate([(12, 2., .01), (67, 2.07, .13), (122, 1.99, -.01)]):
        mask = (x >= start) & (x < start + 50) & (y >= 16) & (y <= 81)
        face = front / (1 - tilt * (x - start - 25) / 210.)
        # Both the top and the side are observed in the same SAM instance.
        d[mask] = (face + .014 * np.maximum(0, 27 - y) + .018 * np.maximum(0, x - start - 43))[mask]
        region[mask] = group
    return d, region, k, e


def test_shared_fronts_preserve_setbacks_top_side_and_mask_edges():
    depth, labels, k, e = _shelf()
    original = depth.copy()
    out, changed, report = regularize_row_fronts(
        depth[None], k[None], e[None], labels[None], ["a", "b", "c"], [19], [0, -1, 0])
    assert changed == {0}
    assert report["rows"][0]["global_ids"] == ["a", "b", "c"]
    surface = next(o for o in report["rows"][0]["observations"] if o["global_id"] == "b")
    assert surface["angle_after_deg"] < .8 * surface["angle_before_deg"]
    assert abs(float(out[0, 50, 92] - out[0, 50, 37]) - .07) < .004
    np.testing.assert_array_equal(out[0, 16:24], depth[16:24])
    np.testing.assert_array_equal(out[0, :, 114:117], depth[:, 114:117])
    np.testing.assert_array_equal(out[0][labels < 0], depth[labels < 0])
    np.testing.assert_array_equal(depth, original)


def test_shared_id_connects_two_partial_views_only_with_a_third_product():
    depth, labels, k, e = _shelf()
    ds = np.stack([depth, depth])
    ks = np.stack([k, k])
    es = np.stack([e, e])
    rs = np.stack([labels, labels])
    rs[0][rs[0] == 2] = -1
    rs[1][rs[1] == 0] = -1
    _, changed, report = regularize_row_fronts(ds, ks, es, rs, ["a", "b", "c"], [7, 9], [0, -1, 0])
    assert changed == {0, 1}
    assert report["rows"][0]["global_ids"] == ["a", "b", "c"]
    rs[1][rs[1] == 2] = -1
    out, changed, report = regularize_row_fronts(ds, ks, es, rs, ["a", "b", "c"], [7, 9], [0, -1, 0])
    assert not changed and not report["rows"]
    np.testing.assert_array_equal(out, ds)


def test_cylinder_cannot_supply_third_planar_neighbor():
    depth, labels, k, e = _shelf()
    y, x = np.indices(depth.shape)
    use = labels == 1
    depth[use] = (2.07 + .20 * ((x - 92) / 24.) ** 2)[use]
    out, changed, report = regularize_row_fronts(
        depth[None], k[None], e[None], labels[None], ["a", "b", "c"], [0], [0, -1, 0])
    assert not changed and not report["rows"]
    np.testing.assert_array_equal(out[0], depth)
