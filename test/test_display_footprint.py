"""Neighbor exclusion and horizontal footprint publication on metric fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon

from src.display_footprint import _assign_candidates, _outline, load_display_target, measure_display_footprint


def _scene():
    height, width = 100, 280
    row, col = np.indices((height, width))
    camera_rotation = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    centers = np.array([[.005, 4., .005], [.105, 4., .005]])
    depths = np.full((height, width), 1.)
    points = np.stack([
        np.stack(((col - 10) * .01 + x, depths, (row - 10) * .01 + z), axis=-1)
        for x, _y, z in centers
    ]).astype(np.float32)
    extrinsic = np.concatenate((
        np.broadcast_to(camera_rotation, (2, 3, 3)),
        -(centers @ camera_rotation.T)[:, :, None],
    ), axis=2)
    intrinsic = np.broadcast_to([[300., 0., 10.], [0., 300., 10.], [0., 0., 1.]], (2, 3, 3))
    affine = np.broadcast_to([[.5, 0., -.25], [0., .5, -.25]], (2, 2, 3))
    size = np.broadcast_to([2 * width, 2 * height], (2, 2))
    x, _y, z = points.transpose(3, 0, 1, 2)
    product = (x >= 0) & (x < 2.5) & (z >= 0) & (z < .8)
    return dict(
        points=points, extrinsic=extrinsic, intrinsic=intrinsic, affine=affine,
        source_image_sizes=size, image_ids=np.array([10, 20]), coordinate_unit="m",
    ), product


def _target(tmp_path, *, clean_first=False, include_second=True):
    views = [{"image_id": 10, "target": [0, 0, 419.5 if clean_first else 560, 200]}]
    if include_second:
        views.append({"image_id": 20, "target": [0, 0, 560, 200], "exclude": [[399.5, 0, 560, 200]]})
    path = tmp_path / "display.json"
    path.write_text(json.dumps({"views": views}), encoding="utf-8")
    return path


def test_foreground_neighbor_can_be_vetoed_by_a_clear_reference(tmp_path):
    cache, products = _scene()
    references = load_display_target(_target(tmp_path))
    result = measure_display_footprint(
        cache, products=np.flatnonzero(products), valid=np.ones(products.size, dtype=bool),
        references=references, level_rotation=(np.eye(3), True),
    )
    assert result["status"] == "estimated"
    assert result["area_m2"] == pytest.approx(1.6)
    assert Polygon(result["outline_xz"]).bounds == pytest.approx((0, 0, 2, .8))


def test_neighbor_in_front_does_not_veto_occluded_target(tmp_path):
    cache, products = _scene()
    h, w = products.shape[1:]
    # A ray that saw a target product in frame 10 hits a closer surface in
    # frame 20. Even though that pixel is excluded, it cannot label the target.
    cache["points"][1, 20, 20, 1] = 1.2
    path = tmp_path / "display.json"
    path.write_text(json.dumps({"views": [
        {"image_id": 10, "target": [0, 0, 419.5, 200]},
        {"image_id": 20, "target": [0, 0, 399.5, 200], "exclude": [[40, 40, 41, 41]]},
    ]}), encoding="utf-8")
    candidates = np.flatnonzero(products)
    selected, negative, _ = _assign_candidates(
        cache, candidates, np.ones(2 * h * w, dtype=bool), load_display_target(path),
    )
    position = np.searchsorted(candidates, 20 * w + 30)
    assert candidates[position] == 20 * w + 30
    assert selected[position] and not negative[position]


def test_unknown_outer_strip_withholds_area(tmp_path):
    cache, product = _scene()
    # Only frame 20 sees the last 10 cm of the target. From frame 10 those
    # candidates have insufficient depth evidence, so they may extend the edge.
    valid = np.ones_like(product)
    hidden = (cache["points"][0, ..., 0] >= 1.9) & (cache["points"][0, ..., 0] < 2.)
    valid[0, hidden] = False
    result = measure_display_footprint(
        cache, products=np.flatnonzero(product & valid), valid=valid.ravel(),
        references=load_display_target(_target(tmp_path, clean_first=True, include_second=False)),
        level_rotation=(np.eye(3), True),
    )
    assert result["status"] == "needs_review"
    assert result["reason"] == "unconfirmed_target_boundary"
    assert result["area_m2"] is None and result["outline_xz"]


def test_closing_does_not_fill_a_confirmed_neighbor_cell():
    cols, rows = np.meshgrid(np.arange(20), np.arange(20))
    region = (np.column_stack((cols.ravel(), rows.ravel())) + .5) * .01
    neighbor = region[[215]]
    target = np.delete(region, 215, axis=0)
    assert _outline(target, np.empty((0, 2)))[0].area == pytest.approx(.04)
    assert _outline(target, neighbor) == (None, "target_outline_has_unresolved_holes")


def test_disconnected_target_keeps_a_closed_candidate_without_area(tmp_path):
    cache, products = _scene()
    x = cache["points"][..., 0]
    products &= (x < 1.2) | (x >= 1.4)
    result = measure_display_footprint(
        cache, products=np.flatnonzero(products), valid=np.ones(products.size, dtype=bool),
        references=load_display_target(_target(tmp_path)),
        level_rotation=(np.eye(3), True),
    )
    assert result["status"] == "needs_review"
    assert result["reason"] == "target_outline_disconnected"
    assert result["area_m2"] is None
    boundary = Polygon(result["outline_xz"])
    assert boundary.is_valid and boundary.exterior.is_ring
    assert boundary.bounds == pytest.approx((0, 0, 1.2, .8))


def test_frontal_surface_alone_does_not_create_metric_depth():
    width_axis = (np.arange(200) + .5) * .01
    target = np.column_stack((width_axis, np.full_like(width_axis, .015)))
    assert _outline(target, np.empty((0, 2))) == (None, "insufficient_target_depth")


def test_viewer_publishes_area_and_outline_in_same_generation(tmp_path, monkeypatch):
    from src import web_viewer_export as exporter
    from utils.classification_aggregation import build_resolved_classification
    from utils.pointcloud_filter import PointCloudFilterConfig
    from utils.sam3_mask_cache import (
        PVS_INFERENCE_CONTRACT, FrameMaskCacheRequest, ProcessedDetectionPrompt,
        load_or_compute_frame_masks, map_source_bbox_to_processed,
    )
    from utils.scene_orientation import SceneOrientation

    cache, product = _scene()
    cache_path = tmp_path / "predictions.npz"
    images = tmp_path / "images"
    images.mkdir()
    np.savez(
        cache_path, cache_schema_version=3, is_metric=1, image_ids=cache["image_ids"],
        world_points=cache["points"], world_points_conf=np.ones(product.shape, np.float32),
        images=np.full((*product.shape, 3), 80, np.uint8), extrinsic=cache["extrinsic"],
        intrinsic=cache["intrinsic"], source_image_sizes=cache["source_image_sizes"],
        source_to_processed_affine=cache["affine"],
    )
    masks = tmp_path / "masks" / "v2"
    mapping = []
    classification = build_resolved_classification(51, "1^Fixture product", 0.9)
    for i, image_id in enumerate(map(int, cache["image_ids"])):
        width, height = map(int, cache["source_image_sizes"][i])
        path = images / f"{image_id}.jpg"
        Image.new("RGB", (width, height), color=(80, 80, 80)).save(path)
        bbox = (0., 0., float(width), float(height))
        request = FrameMaskCacheRequest(
            cache_root=masks, image_id=image_id, image_path=path, source_size_wh=(width, height),
            processed_shape_hw=product.shape[1:], source_to_processed_affine=cache["affine"][i],
            detections=(ProcessedDetectionPrompt(0, bbox, map_source_bbox_to_processed(
                bbox, cache["affine"][i], product.shape[1:],
            )),),
            inference_contract=PVS_INFERENCE_CONTRACT.copy(),
        )
        load_or_compute_frame_masks(request, lambda: {0: product[i]})
        # A deliberately overinclusive mask under a single Global ID.
        mapping.append({
            "image_id": image_id, "object_id": 0, "bbox": bbox, "removed": bool(i),
            "classification": classification,
        })
    mapping_path = tmp_path / "global_mapping.json"
    mapping_path.write_text(json.dumps({"0": mapping}), encoding="utf-8")
    rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    orientation = SceneOrientation("fitted", rotation, np.array([0., 1., 0.]), -.6, {})
    monkeypatch.setattr(exporter, "get_scene_orientation", lambda _: (orientation, "hit"))

    output = tmp_path / "bundle"
    result = exporter.export_web_viewer_bundle(
        dataset_name="two_displays", da3_cache_path=cache_path, global_mapping_path=mapping_path,
        output_dir=output, source_images_dir=images, sam3_mask_cache_root=masks,
        display_target=load_display_target(_target(tmp_path)),
        filter_config=PointCloudFilterConfig(enabled=False),
        surfel_texture_edge=256,
    )
    run_id = json.loads((output / "CURRENT").read_text())["run_id"]
    manifest = json.loads((output / "runs" / run_id / "manifest.json").read_text())
    assert Path(result["manifest_path"]) == output / "runs" / run_id / "manifest.json"
    footprint = manifest["display_footprint"]
    assert footprint == result["display_footprint"]
    assert footprint["status"] == "estimated"
    assert footprint["area_m2"] == pytest.approx(1.6)
    dx, dy, dz = manifest["world_to_view"][3:12:4]
    assert Polygon(footprint["outline_xz"]).bounds == pytest.approx((dx, dz - 2, dx + .8, dz))
    assert dy == pytest.approx(-1.)
    assert footprint["plane_y"] == pytest.approx(-.4)


def _island_fixture(gap=False):
    # A rotated 6 x 1.2 m shelf, an unrelated shelf across the aisle, and one trolley at its end.
    long_camera_x = np.linspace(-2.7, 2.7, 9)
    cameras = np.vstack([[-3.9, 0], np.column_stack([long_camera_x, np.full(9, -1.6)]),
                         [3.9, 0], np.column_stack([long_camera_x[::-1], np.full(9, 1.6)]), [-3.9, 0]])
    forward = np.vstack([[1., 0], np.tile([0, 1], (9, 1)), [-1, 0], np.tile([0, -1], (9, 1)), [1, 0]])
    points, ids, frames = [], [], []
    u, v = np.meshgrid(np.linspace(-1, 1, 18), np.linspace(-1, 1, 4))
    def mask(x, z, dx, dz, frame):
        xy = np.column_stack([x + u.ravel() * dx, z + v.ravel() * dz])
        ids.append(np.full(len(xy), len(ids), dtype=int))
        points.append(xy)
        frames.append(np.full(len(xy), frame, dtype=int))
    for sign in (-1, 1):
        for index, x in enumerate(np.arange(-2.9, 3., .2)):
            if gap and abs(x) < 1:
                continue
            frame = (1 if sign == -1 else 11) + int(np.argmin(abs((long_camera_x * -sign) - x)))
            for _ in range(3):
                mask(x, .59*sign, .10, .01, frame)
            mask(x, 2.6, .10, .04, frame)
    for z in np.linspace(-.48, .48, 5):
        mask(-2.99, z, .01, .12, 0)
        mask(2.99, z, .01, .12, 10)
    mask(3.58, .10, .15, .24, 10)
    angle = .41
    rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    shift = [2.3, -1.7]
    return (np.concatenate(points) @ rotate + shift, np.concatenate(ids), np.concatenate(frames),
            cameras @ rotate + shift, forward @ rotate)


def test_orbit_footprint_encloses_both_sides_and_excludes_aisle_and_trolley(tmp_path):
    from src.orbit_display_footprint import fit_orbit_display

    points, ids, frames, cameras, forward = _island_fixture()
    polygon, reason, evidence = fit_orbit_display(points, ids, frames, cameras, forward)
    assert reason is None
    assert polygon.area == pytest.approx(7.2, abs=.09)
    assert sorted(np.linalg.norm(np.diff(polygon.exterior.coords, axis=0), axis=1))[::2] == pytest.approx([1.2, 6], abs=.03)
    assert not polygon.covers(Polygon(points[ids == ids.max()]).centroid)
    assert evidence["observed_end_faces"] == [True, True]
    assert min(evidence["side_product_counts"]) >= 80
    path = tmp_path / "display.json"
    path.write_text('{"mode":"camera_loop"}')
    assert load_display_target(path) == "camera_loop"


def test_orbit_footprint_withholds_for_one_side_or_a_gap_between_displays():
    from src.orbit_display_footprint import fit_orbit_display

    points, ids, frames, cameras, forward = _island_fixture(gap=True)
    polygon, reason, _ = fit_orbit_display(points, ids, frames, cameras, forward)
    assert polygon is None and reason == "display_sides_discontinuous"
    polygon, reason, _ = fit_orbit_display(points, ids, frames, cameras[:10], forward[:10])
    assert polygon is None and reason == "camera_loop_incomplete"


def test_orbit_footprint_requires_end_evidence_and_will_not_span_a_central_aisle():
    from src.orbit_display_footprint import fit_orbit_display

    points, ids, frames, cameras, forward = _island_fixture()
    # Remove masks on one short face. Without independent dense depth this end is only a candidate.
    keep = frames != 10
    candidate, reason, _ = fit_orbit_display(points[keep], ids[keep], frames[keep], cameras, forward)
    assert candidate is not None and reason == "unconfirmed_display_ends"
    normal = np.array([np.sin(.41), np.cos(.41)])
    lateral = (points - [2.3, -1.7]) @ normal
    keep = np.abs(lateral) > .13
    polygon, reason, _ = fit_orbit_display(points[keep], ids[keep], frames[keep], cameras, forward)
    assert polygon is None and reason == "unconfirmed_display_ends"
