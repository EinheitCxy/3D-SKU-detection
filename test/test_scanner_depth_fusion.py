import cv2
import numpy as np

from src.scanner_depth_fusion import refine_scanner_depth


def _lateral_scan(seed=195):
    height, width, step = 144, 240, 24
    rng = np.random.default_rng(seed)
    texture = rng.integers(0, 256, (height, width + 2 * step), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0.65)
    images = np.stack([cv2.cvtColor(texture[:, x:x + width], cv2.COLOR_GRAY2RGB)
                       for x in (0, step, 2 * step)])
    intrinsic = np.array([[200, 0, width / 2], [0, 200, height / 2], [0, 0, 1.0]])
    intrinsics = np.repeat(intrinsic[None], 3, axis=0)
    cameras = np.repeat(np.eye(4)[None, :3], 3, axis=0)
    cameras[:, 0, 3] = [0, -0.24, -0.48]
    return images, intrinsics, cameras


def test_fixed_metric_cameras_recover_known_textured_plane_without_filling_holes():
    images, k, cameras = _lateral_scan()
    depth = np.full(images.shape[:3], 2.16, np.float32)
    depth[:, :5] = 0
    original = depth.copy()
    poses = cameras.copy()
    refined, accepted, report = refine_scanner_depth(images, depth, k, cameras, [11, 14, 18])
    assert accepted == {0, 1, 2}
    assert [r["frame"] for r in report] == [11, 14, 18]
    assert all(r["median_px_after"] < 0.25 * r["median_px_before"] for r in report)
    # A 24 px shift at f=200, baseline=0.24 m, corresponds to a 2.0 m plane.
    assert np.max(abs(np.median(refined[:, 20:-20, 60:-60], axis=(1, 2)) - 2.0)) < 0.015
    np.testing.assert_array_equal(refined[:, :5], 0)
    np.testing.assert_array_equal(cameras, poses)
    np.testing.assert_array_equal(depth, original)


def test_stationary_and_subpixel_baselines_have_no_observable_stereo_depth():
    images, k, cameras = _lateral_scan()
    depth = np.full(images.shape[:3], 2.16, np.float32)
    height, width = depth.shape[1:]
    for pixel_step in (0.0, 0.35):
        exposures = []
        for i in range(3):
            shift = i * pixel_step
            exposures.append(cv2.warpAffine(images[0], np.float32([[1, 0, -shift], [0, 1, 0]]),
                                            (width, height), borderMode=cv2.BORDER_REFLECT))
            cameras[i, 0, 3] = -shift * 2 / k[i, 0, 0]
        refined, accepted, report = refine_scanner_depth(np.stack(exposures), depth, k, cameras, [1, 2, 3])
        assert refined is depth
        assert not accepted
        assert all(not r["accepted"] for r in report)


def test_a_separate_correctly_calibrated_capture_keeps_its_metric_depth():
    first, ki, ei = _lateral_scan()
    second, kj, ej = _lateral_scan(seed=877)
    ej[:, 1, 3] += 8.0
    images = np.concatenate((first, second))
    k, e = np.concatenate((ki, kj)), np.concatenate((ei, ej))
    depth = np.full(images.shape[:3], 2.0, np.float32)
    depth[:3] = 2.16
    refined, accepted, _ = refine_scanner_depth(images, depth, k, e, np.arange(6))
    assert accepted == {0, 1, 2}
    np.testing.assert_array_equal(refined[3:], depth[3:])


def test_cache_writers_publish_the_depth_used_for_backprojection(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from PIL import Image
    from src.da3_runner import write_da3_cache
    from src.promptda_cache import write_promptda_cache
    from src.web_viewer_export import _load_da3_cache
    from src.viewer_surface_repair import repair_viewer_surfaces

    images, k, e = _lateral_scan()
    images = images[:, :140, :238]
    depth = np.full(images.shape[:3], 2.16, np.float32)
    ids = np.array([1, 5, 6])
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    paths = []
    for index, rgb in zip(ids, images):
        path = image_dir / f"{index}.png"
        Image.fromarray(rgb).save(path)
        paths.append(str(path))
    fields = dict(processed_images=images, depth=depth, intrinsics=k, extrinsics=e,
                  frame_ids=ids, is_metric=np.array(1))
    promptda = tmp_path / "promptda.npz"
    write_promptda_cache({**fields, "preprocess_method": np.array("promptda_resize"),
                          "preprocess_resolution": np.array(1008)}, image_dir, promptda)
    da3 = tmp_path / "da3.npz"
    predicted = tmp_path / "predicted.npz"
    prediction = SimpleNamespace(**fields, conf=None, scale_factor=1.0)
    for source, path in (("scanner", da3), ("predicted", predicted)):
        write_da3_cache(prediction, paths, [(238, 140)] * 3, path, model_path="test",
                        camera_source=source, process_res=238)
    def repeated_fit(*args):
        raise AssertionError("Viewer attempted to fit depth that matching already used")

    monkeypatch.setattr("src.scanner_depth_fusion.refine_scanner_depth", repeated_fit)
    for path in (promptda, da3):
        with np.load(path, allow_pickle=False) as cache:
            assert cache["camera_source"].item() == "scanner"
            report = json.loads(cache["scanner_depth_alignment"].item())
            assert [r["frame"] for r in report if r["accepted"]] == ids.tolist()
            stored = cache["depth"][..., 0]
            assert abs(np.median(stored[:, 20:-20, 60:-60]) - 2.0) < 0.015
            camera_z = np.einsum("fhwc,fc->fhw", cache["world_points"], e[:, 2, :3]) + e[:, 2, 3, None, None]
            np.testing.assert_allclose(camera_z, stored, atol=1e-5)
        scene = _load_da3_cache(path, backend="PromptDA" if path == promptda else "DA3")
        repaired = repair_viewer_surfaces(scene, stored, k, np.full(stored.shape, -1, np.int32), [])
        assert repaired.report["scanner_depth_alignment"] == report
        np.testing.assert_array_equal(repaired.points, scene["points"])
    with np.load(predicted, allow_pickle=False) as cache:
        assert "scanner_depth_alignment" not in cache
        np.testing.assert_array_equal(cache["depth"][..., 0], depth)
