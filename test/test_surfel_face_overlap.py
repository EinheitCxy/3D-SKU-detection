"""Cross-view corrections must preserve held-out texture and unique visibility."""

import numpy as np

from src.surfel_export import grid_tangents
from src.surfel_face_overlap import align_observed_faces, select_face_owners
from utils.refinement_correspondences import VideoTrackPair


def _fixture(baseline=.24):
    h, w = 72, 96
    k = np.repeat([[[100., 0, 48], [0, 100., 36], [0, 0, 1]]], 2, axis=0)
    e = np.repeat(np.c_[np.eye(3), np.zeros(3)][None], 2, axis=0)
    e[1, 0, 3] = -baseline
    depth = np.full((2, h, w), 2., dtype=np.float32)
    region = np.full((2, h, w), -1, dtype=np.int32)
    region[0, 4:68, 5:94] = 0
    region[1, 6:66, 6:86] = 0
    image = np.zeros((2, h, w, 3), dtype=np.uint8)
    y, x = np.mgrid[12:60:4, 12:74:5]
    uv = np.c_[x.ravel(), y.ravel()].astype(float)
    uv0 = uv + [100 * baseline / 2, 0]
    pairs = {0: VideoTrackPair(uv0, uv, uv0, uv)}
    return depth, k, e, region, image, pairs


def _world(depth, k, e):
    yy, xx = np.indices(depth.shape[1:])
    uv = np.stack([xx, yy, xx * 0 + 1], axis=-1)
    return np.stack([(uv @ np.linalg.inv(K).T * d[..., None] - E[:, 3]) @ E[:, :3]
                     for d, K, E in zip(depth, k, e)]).astype(np.float32)


def test_subpixel_increase_allowed_for_large_heldout_3d_improvement():
    d, k, e, region, image, pairs = _fixture()
    d[1, 6:66, 6:86] += .035
    # A 0.20 pixel texture bias favors the longer, incorrect source depth.
    p = pairs[0]
    target = p.source_xy - [.20, 0]
    pairs[0] = VideoTrackPair(target, p.target_xy, target, p.target_xy)
    fixed, frames, records = align_observed_faces(d, k, e, region, [12], [19, 20], image, pairs)
    assert frames == {1}
    assert records[0]['accepted']
    assert records[0]['heldout']['px'] > records[0]['before']['px']
    assert records[0]['heldout']['gap'] < records[0]['before']['gap'] * .2
    np.testing.assert_allclose(fixed[1, 30, 50], 2.0, atol=.002)
    np.testing.assert_equal(fixed[1, 6], d[1, 6])
    np.testing.assert_equal(fixed[0], d[0])
    assert fixed[1, 30, 91] == d[1, 30, 91]


def test_owner_uses_sharper_texture_and_keeps_uncovered_side_and_holes():
    d, k, e, region, image, pairs = _fixture(baseline=0)
    # Frame 1 is sharper on the same planar face; frame 0 sees the extra side.
    y, x = np.indices(d.shape[1:])
    image[1] = np.repeat((255 * ((x // 3 + y // 3) % 2))[..., None], 3, axis=-1)
    pos = _world(d, k, e)
    geometry = grid_tangents(pos, e)
    # A geometrically distinct side can fall inside the same ID in both frames.
    geometry[1][0, 24:30, 35:40] = [0, 0, .02]
    keep = np.ones_like(d, dtype=bool)
    keep[1, 39:42, 40:45] = False
    owners, records = select_face_owners(pos, geometry, k, e, region, [12], [19, 20], image, pairs, keep)
    assert owners[1, 36, 48] and not owners[0, 36, 48]
    assert owners[0, 30, 90]
    assert owners[0, 26, 37]
    assert owners[0, 40, 42] and not owners[1, 40, 42]
    assert any(r['reference'] == 20 and r['removed'] > 100 for r in records)


def test_spatially_uninformative_tracks_do_not_change_depth():
    d, k, e, region, image, pairs = _fixture()
    p = pairs[0]
    use = p.target_xy[:, 0] < 18
    use &= p.target_xy[:, 1] < 23
    pairs = {0: VideoTrackPair(p.source_xy[use], p.target_xy[use], p.source_xy[use], p.target_xy[use])}
    d[1] += .04
    fixed, frames, records = align_observed_faces(d, k, e, region, [12], [19, 20], image, pairs)
    assert not frames and not records[0]['accepted']
    np.testing.assert_equal(fixed, d)


def test_ray_shift_preserves_an_oblique_face_inside_the_texture_hull():
    d, k, e, region, image, pairs = _fixture()
    d[1] += .035
    # Here the package folds across the sampling rays; a surrounding convex
    # hull of printed-front features also contains these pixels in the image.
    d[1, 23:37, 37:48] += .030 * np.arange(-5, 6, dtype=d.dtype)
    fixed, frames, records = align_observed_faces(d, k, e, region, [12], [19, 20], image, pairs)
    assert frames == {1} and records[0]['accepted']
    np.testing.assert_equal(fixed[1, 26:33, 39:45], d[1, 26:33, 39:45])
    assert fixed[1, 48, 58] < d[1, 48, 58] - .025


def test_local_sharpness_changes_do_not_split_a_continuous_front():
    depth, k, e, regions, images, pairs = _fixture(baseline=0)
    y, x = np.indices(depth.shape[1:])
    sharp = np.repeat((255 * ((x // 3 + y // 3) % 2))[..., None], 3, axis=-1)
    images[0, :, :52] = sharp[:, :52]
    images[1, :, 52:] = sharp[:, 52:]
    points = _world(depth, k, e)
    keep, records = select_face_owners(points, grid_tangents(points, e), k, e, regions,
                                       [42], [0, 1], images, pairs, np.ones_like(depth, bool))
    assert len(records) == 1
    owner = records[0]['reference']
    assert keep[owner, 15:54, 18:73].all()
    assert not keep[1 - owner, 15:54, 18:73].any()
