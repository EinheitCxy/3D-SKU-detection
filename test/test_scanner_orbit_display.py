import numpy as np
import pytest

from src.scanner_orbit_display import scanner_orbit_display_mask


def _scene(*, arc=320, outward=False):
    frames, height, width = 16, 12, 16
    angles = np.deg2rad(np.linspace(0, arc, frames))
    cameras = np.column_stack((3*np.cos(angles), np.zeros(frames), 3*np.sin(angles)))
    forward = cameras / (3 if outward else -3)
    up = np.repeat([[0., 1., 0.]], frames, axis=0)
    rotation = np.stack((np.cross(up, forward), up, forward), axis=1)
    extrinsics = np.concatenate((rotation, -(rotation @ cameras[..., None])), axis=2)
    y, x = np.indices((height, width))
    grid = np.empty((frames, height, width, 3), dtype=np.float32)
    for i, phi in enumerate(angles):
        along = (x - 7.5) / 10
        grid[i, ..., 0] = np.cos(phi) - along*np.sin(phi)
        grid[i, ..., 2] = np.sin(phi) + along*np.cos(phi)
        grid[i, ..., 1] = .1*y
    regions = np.broadcast_to(x//4, (frames, height, width)).copy()
    return grid, regions, extrinsics


def test_orbit_crop_keeps_unique_faces_and_plinth_while_excluding_outside_goods_and_ceiling():
    p, labels, e = _scene()
    # Adjacent shelf with a real detection, plus unlabelled points at different heights.
    p[:, 0, 0] = [4., .5, 0.]
    labels[:, 0, 1:4] = -1
    p[:, 0, 1] = [0., 3.5, 0.]
    p[:, 0, 2] = [0., -.30, 0.]
    p[:, 0, 3] = [-.25, .5, .4]
    keep, report = scanner_orbit_display_mask(p, labels, e, np.eye(3))
    assert np.all(keep[:, 1:])
    assert np.all(keep[:, 0, 2:4])
    assert not np.any(keep[:, 0, :2])
    assert report["frames_with_interior_goods"] == len(e)


@pytest.mark.parametrize("arc,outward", [(95, False), (320, True)])
def test_partial_and_outward_scans_have_no_crop(arc, outward):
    p, labels, e = _scene(arc=arc, outward=outward)
    assert scanner_orbit_display_mask(p, labels, e, np.eye(3)) is None


def test_empty_room_and_room_wall_detections_have_no_crop():
    p, labels, e = _scene()
    assert scanner_orbit_display_mask(p, np.full_like(labels, -1), e, np.eye(3)) is None
    p[..., [0, 2]] *= 5
    assert scanner_orbit_display_mask(p, labels, e, np.eye(3)) is None


def test_adjacent_unlabelled_fixture_needs_continuity_and_two_camera_positions():
    p, labels, e = _scene()
    # All sixteen camera positions observe this unlabelled extension. It
    # reaches beyond the product bounds, while the isolated patch does not
    # touch either the goods or the fixture.
    p[:, 0, :, 0] = np.linspace(.95, 1.62, 16)
    p[:, 0, :, 1:] = [.62, 0.]
    labels[:, 0] = -1
    p[0, 1, -1] = [1.62, .2, -.25]
    labels[0, 1, -1] = -1
    keep, report = scanner_orbit_display_mask(p, labels, e, np.eye(3), ground_height=-.6)
    assert np.all(keep[:, 0])
    assert report["connected_fixture_points"] > 0
    assert not keep[0, 1, -1]
