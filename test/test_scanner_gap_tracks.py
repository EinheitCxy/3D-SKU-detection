import numpy as np
import pytest

from utils.scanner_gap_tracks import gap_links, reconnect_scanner_tracks


def write_scene(tmp_path, *, incompatible_camera=False, occluded=False, camera_source="scanner"):
    width, height, frames = 156, 88, 4
    k = np.tile(np.array([[100, 0, 78], [0, 100, 44], [0, 0, 1]], np.float32), (frames, 1, 1))
    e = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))
    e[:, 0, 3] = np.arange(frames) * (1.4 if incompatible_camera else .06)
    canvas = np.random.default_rng(42).integers(25, 230, (height, width, 3), dtype=np.uint8)
    images = np.stack([np.roll(canvas, 6 * i, axis=1) for i in range(frames)])
    depth = np.ones((frames, height, width, 1), np.float32)
    if occluded:
        depth[1, 10:62, 20:62] = .65
    path = tmp_path / "predictions.npz"
    y, x = np.mgrid[:height, :width]
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k[0]).T
    points = rays[None] * depth - e[:, None, None, :3, 3]
    confidence = np.full(depth.shape[:3], 3, dtype=np.float32)
    np.savez(path, image_ids=[1, 3, 5, 7], depth=depth, camera_source=np.array(camera_source),
             images=images, intrinsic=k, extrinsic=e[:, :3],
             source_image_sizes=np.tile([width, height], (frames, 1)),
             depth_conf=confidence, world_points_conf=confidence, world_points=points.astype(np.float32),
             source_to_processed_affine=np.tile(np.eye(2, 3), (frames, 1, 1)))
    return path


def observation(frame, left):
    return {"image_id": frame, "object_id": 0, "bbox": [left, 18, left+30, 52], "removed": False}


def test_two_skipped_detections_reconnect_only_the_same_tracked_item(tmp_path):
    cache = write_scene(tmp_path)
    mapping = {
        "2": [observation(1, 18)], "4": [observation(7, 36)],
        "7": [observation(1, 84), observation(7, 102)],
    }
    result = reconnect_scanner_tracks(mapping, cache)
    assert list(result) == ["2", "7"]
    assert [(o["image_id"], o["removed"]) for o in result["2"]] == [(1, False), (7, True)]
    assert len(result["7"]) == 2


def test_gap_abstains_on_ambiguous_targets_and_incompatible_camera(tmp_path):
    cache = write_scene(tmp_path)
    mapping = {"2": [observation(1, 18)], "4": [observation(7, 36)], "5": [observation(7, 36)]}
    assert gap_links(mapping, cache) == []
    mapping.pop("5")
    assert gap_links(mapping, write_scene(tmp_path, incompatible_camera=True)) == []
    assert gap_links(mapping, write_scene(tmp_path, occluded=True)) == []


def test_two_visible_rows_identify_a_compound_detection_only_in_the_middle(tmp_path):
    from utils.scanner_match_evidence import scanner_match_evidence

    cache = write_scene(tmp_path)
    frame_boxes = []
    for i in range(4):
        left = 18 + i*6
        regions = [(0, 7, 33), (1, 41, 68)] if i != 1 else [(7, 7, 68)]
        frame_boxes.append([{"object_id": oid, "bbox": [left, y, left+31, bot]} for oid, y, bot in regions])
    reciprocal, compound = scanner_match_evidence(cache, {}, (1, 3, 5, 7), frame_boxes)
    assert compound == [set(), {7}, set(), set()]
    assert reciprocal[2][0].target == 0 and reciprocal[2][1].target == 1


def test_certified_neighbor_can_correct_geometry_and_assign_the_released_target():
    from utils.scanner_gap_tracks import TextureVote
    from utils.scanner_match_evidence import reconcile_scanner_candidates

    targets = {i: {"object_id": i, "bbox": b} for i, b in
               [(10, [1, 1, 20, 35]), (11, [20, 1, 40, 35]), (12, [108, 1, 128, 35])]}
    candidates = [{"ref_obj_id": 2, "target_bbox_info": targets[10], "combined_score": .98},
                  {"ref_obj_id": 3, "target_bbox_info": targets[10], "combined_score": .75}]
    votes = {2: TextureVote(11, 20, 21, np.zeros(2)), 3: TextureVote(10, 16, 17, np.zeros(2))}
    decision = reconcile_scanner_candidates(candidates, votes, set(), set(), targets)
    assert {(m['ref_obj_id'], m['target_bbox_info']['object_id']) for m in decision} == {(2, 11), (3, 10)}
    votes[2] = TextureVote(12, 20, 21, np.zeros(2))
    decision = reconcile_scanner_candidates(candidates, votes, set(), set(), targets)
    assert [(m['ref_obj_id'], m['target_bbox_info']['object_id']) for m in decision] == [(2, 10)]


def test_original_video_identity_is_preserved_during_scanner_arbitration():
    from utils.scanner_gap_tracks import TextureVote
    from utils.scanner_match_evidence import reconcile_scanner_candidates

    targets = {i: {"object_id": i, "bbox": [18*i, 0, 18*i+20, 30]} for i in range(4)}
    candidates = [{"ref_obj_id": i, "target_bbox_info": targets[i], "combined_score": .95}
                  for i in range(4)]
    candidates[0]["evidence"] = "rgb_track"
    votes = {i: TextureVote(j, 20, 21, np.zeros(2)) for i, j in [(0, 1), (1, 0), (2, 3), (3, 2)]}
    decisions = reconcile_scanner_candidates(candidates, votes, set(), set(), targets)
    assert {m["ref_obj_id"]: m["target_bbox_info"]["object_id"] for m in decisions} == {0: 0, 1: 1, 2: 3, 3: 2}


@pytest.mark.parametrize(("source", "flagged"), [("scanner", True), ("predicted", False),
                                                 ("external_or_unknown", False)])
def test_da3_matcher_marks_compound_from_scanner_poses_even_without_forward_target(tmp_path, source, flagged):
    import torch

    from utils.config import SKUMatchingConfig
    from utils.matching_algorithms import find_correspondences_3d_mapping
    from utils.transforms import DA3ImageTransform

    folder = tmp_path / "da3_cache"
    folder.mkdir()
    write_scene(folder, camera_source=source)
    frames, transforms = [], []
    for i, frame_id in enumerate([1, 3, 5, 7]):
        x = 18 + i * 6
        limits = [(7, 68)] if i == 1 else [(7, 33), (41, 68)]
        frames.append({"objects": [{"position": [x, low, x+31, high], "confidences": {"det": .9}}
                                   for low, high in limits]})
        transform = DA3ImageTransform(156, 88, 156, 88)
        transform.image_id = frame_id
        transforms.append(transform)
    config = SKUMatchingConfig.for_3d_mapping(
        backend="da3", device="cpu", enable_sam3_mask_sampling=False, min_bbox_area=10,
        output_dir=str(tmp_path / "output_3dmapping_da3" / "1"),
    )
    _, observations = find_correspondences_3d_mapping(
        None, frames, torch.empty((4, 3, 88, 156), device="meta"), config,
        reference_image_idx=1, transforms_info=transforms, target_indices=[],
    )
    assert bool(observations[0].get("compound_detection")) is flagged


@pytest.mark.parametrize(("source", "tracks"), [("scanner", 1), ("predicted", 2)])
def test_file_dedup_reconnects_da3_gaps_only_with_scanner_cameras(tmp_path, source, tracks):
    import json

    from src.deduplicate_detections import deduplicate_sequence, resolve_dataset_paths
    from test.test_web_viewer_export import _classification

    dataset = tmp_path / "scan"
    detections = dataset / "detections_results"
    detections.mkdir(parents=True)
    root = tmp_path / "out"
    cache = root / "scan" / "da3_cache"
    cache.mkdir(parents=True)
    write_scene(cache, camera_source=source)
    for fid, left in [(1, 18), (3, None), (5, None), (7, 36)]:
        objects = [] if left is None else [{"position": observation(fid, left)["bbox"],
                                            "classification": _classification()}]
        (detections / f"{fid}.json").write_text(json.dumps({"objects": objects}))
    deduplicate_sequence(resolve_dataset_paths(dataset), output_root=root, algorithm="3d", backend="da3", output_subdir="dedup")
    result = json.loads((root / "scan/dedup/global_mapping.json").read_text())
    assert len(result) == tracks
    assert sum(len(observations) for observations in result.values()) == 2
