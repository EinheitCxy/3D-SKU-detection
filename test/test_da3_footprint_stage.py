import hashlib
import json
import multiprocessing
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from utils.sam3_mask_cache import PVS_INFERENCE_CONTRACT

from src import da3_footprint_stage as stage
from src.da3_runner import (
    _preprocess_geometry,
    _source_to_processed_affines,
    _validate_model_id,
)
from utils import footprint_evidence as evidence_module
from utils.config import default_sam3_mask_cache_root
from utils.sam3_mask_cache import (
    FrameMaskCacheRequest,
    ProcessedDetectionPrompt,
    load_or_compute_frame_masks,
)


@pytest.mark.parametrize("explicit_root", [False, True])
def test_ground_stack_area_cli_calls_da3_footprint_stage(
    monkeypatch, tmp_path, explicit_root
):
    import main

    calls: list[tuple[str, Path, str | None]] = []
    cache_root = str(tmp_path / "custom_masks" / "v2") if explicit_root else None

    frame_map = tmp_path / "video.json" if explicit_root else None
    def run_da3_footprint(
        dataset: str, save_root: Path, *, sam3_mask_cache_root=None, backend="da3", video_frame_map=None
    ) -> dict[str, object]:
        assert backend == "da3"
        assert video_frame_map == frame_map
        calls.append((dataset, save_root, sam3_mask_cache_root))
        return {
            "success": True,
            "status": "accepted",
            "report_path": str(tmp_path / "measurement_report.json"),
        }

    monkeypatch.setattr(stage, "run_da3_footprint", run_da3_footprint)
    dataset = tmp_path / "dataset"
    save_root = tmp_path / "Output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--mode",
            "ground-stack-area",
            "--dataset",
            str(dataset),
            "--save_root",
            str(save_root),
            *(["--sam3_mask_cache_root", cache_root] if explicit_root else []),
            *(["--video-frame-map", str(frame_map)] if frame_map else []),
        ],
    )

    main.main()

    assert calls == [(str(dataset), save_root.resolve(), cache_root)]


@pytest.mark.parametrize(
    "removed_option,value",
    [
        ("--area-mode", "calibrated_bbox"),
        ("--area-anchor-frame", "0"),
        ("--area-anchor-object", "0"),
        ("--area-anchor-width-cm", "40"),
        ("--area-anchor-height-cm", "30"),
    ],
)
def test_ground_stack_area_cli_rejects_removed_bbox_anchor_options(
    monkeypatch, removed_option, value
):
    import main

    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--mode", "ground-stack-area", removed_option, value],
    )

    with pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code == 2


def test_ground_stack_area_cli_preserves_rejected_exit_and_report_log(
    monkeypatch, tmp_path, capsys
):
    import main

    report_path = tmp_path / "measurement_report.json"
    monkeypatch.setattr(
        stage,
        "run_da3_footprint",
        lambda *_, **__: {
            "success": False,
            "status": "rejected",
            "report_path": str(report_path),
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--mode",
            "ground-stack-area",
            "--save_root",
            str(tmp_path / "Output"),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code == 2
    assert str(report_path) in capsys.readouterr().out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_image(path: Path, value: int = 200) -> None:
    Image.fromarray(np.full((126, 126, 3), value, dtype=np.uint8)).save(path)


def _put_carton(
    world_points: np.ndarray,
    frame: int,
    bbox: list[int],
    x_range: tuple[float, float],
    height: float,
) -> None:
    x1, y1, x2, y2 = bbox
    y_values = np.linspace(0.0, 1.0, y2 - y1, endpoint=True)
    x_values = np.linspace(*x_range, x2 - x1, endpoint=True)
    x_grid, y_grid = np.meshgrid(x_values, y_values, indexing="xy")
    world_points[frame, y1:y2, x1:x2] = np.stack(
        [x_grid, np.full_like(x_grid, 1.0 - height), y_grid + 3.0], axis=-1
    )


def make_metric_fixture(
    tmp_path: Path, mask_factory=None
) -> tuple[Path, Path, list[Path]]:
    dataset = tmp_path / "metric_dataset"
    images = dataset / "images"
    detections = dataset / "detections_results"
    images.mkdir(parents=True)
    detections.mkdir()
    save_root = tmp_path / "Output"
    output = save_root / dataset.name
    (output / "da3_cache").mkdir(parents=True)
    (output / "dedup_detections").mkdir()

    boxes = {
        0: [[16, 24, 80, 104]],
        1: [[18, 22, 82, 102]],
        2: [[62, 24, 126, 104]],
    }
    input_paths: list[Path] = []
    for frame, frame_boxes in boxes.items():
        image_path = images / f"{frame}.png"
        _write_image(image_path)
        detection_path = detections / f"{frame}.json"
        detection_path.write_text(
            json.dumps({"objects": [{"position": box} for box in frame_boxes]})
        )
        input_paths.extend([image_path, detection_path])

    world_points = np.zeros((3, 126, 126, 3), dtype=np.float32)
    xs, ys = np.meshgrid(
        np.linspace(-1.0, 2.0, 126), np.linspace(-1.0, 2.0, 126), indexing="xy"
    )
    world_points[..., 0] = xs
    world_points[..., 1] = 1.0
    world_points[..., 2] = ys + 3.0
    _put_carton(world_points, 0, boxes[0][0], (0.0, 1.0), 0.02)
    _put_carton(world_points, 1, boxes[1][0], (0.0, 1.0), 0.03)
    _put_carton(world_points, 2, boxes[2][0], (0.5, 1.5), 0.80)
    source_paths = [images / f"{frame}.png" for frame in range(3)]
    np.savez_compressed(
        output / "da3_cache" / "predictions.npz",
        world_points=world_points,
        world_points_conf=np.ones((3, 126, 126), dtype=np.float32),
        extrinsic=np.repeat(
            np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)[None],
            3, axis=0,
        ),
        image_ids=np.asarray([0, 1, 2], dtype=np.int32),
        source_image_sizes=np.asarray([(126, 126)] * 3, dtype=np.int32),
        source_to_processed_affine=np.asarray(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]] * 3, dtype=np.float32
        ),
        cache_schema_version=np.asarray(3, dtype=np.int32),
        is_metric=np.asarray(1, dtype=np.int32),
        scale_factor=np.asarray(1.0, dtype=np.float32),
        source_model=np.asarray("depth-anything/DA3NESTED-GIANT-LARGE", dtype="<U64"),
        source_image_sha256=np.asarray(
            [_sha256(path) for path in source_paths], dtype="<U64"
        ),
        affine_convention=np.asarray("pixel_center_v1", dtype="<U32"),
        preprocess_resolution=np.asarray(126, dtype=np.int32),
        preprocess_method=np.asarray("upper_bound_resize", dtype="<U32"),
    )
    mapping = {
        "1": [
            {"image_id": 0, "object_id": 0, "bbox": boxes[0][0]},
            {"image_id": 1, "object_id": 0, "bbox": boxes[1][0]},
        ],
        "2": [{"image_id": 2, "object_id": 0, "bbox": boxes[2][0]}],
    }
    mapping_path = output / "dedup_detections" / "global_mapping.json"
    mapping_path.write_text(json.dumps(mapping))
    input_paths.extend([output / "da3_cache" / "predictions.npz", mapping_path])
    _publish_v2_masks(
        dataset,
        save_root,
        exact_bbox_masks if mask_factory is None else mask_factory,
    )
    return dataset, save_root, input_paths


def exact_bbox_masks(
    image_path: str, bboxes: list[list[float]], *_: object
) -> list[np.ndarray]:
    with Image.open(image_path) as image:
        width, height = image.size
    masks: list[np.ndarray] = []
    for x1, y1, x2, y2 in bboxes:
        mask = np.zeros((height, width), dtype=bool)
        mask[int(y1) : int(y2), int(x1) : int(x2)] = True
        masks.append(mask)
    return masks


def masks_with_one_empty(
    image_path: str, bboxes: list[list[float]], *args: object
) -> list[np.ndarray]:
    masks = exact_bbox_masks(image_path, bboxes, *args)
    if Path(image_path).stem == "2":
        masks[0][:] = False
    return masks


def _publish_v2_masks(dataset: Path, save_root: Path, mask_factory, backend="da3") -> None:
    output = save_root / dataset.name
    with np.load(
        output / f"{backend}_cache" / "predictions.npz", allow_pickle=False
    ) as loaded:
        image_ids = loaded["image_ids"].copy()
        source_sizes = loaded["source_image_sizes"].copy()
        affines = loaded["source_to_processed_affine"].copy()
        processed_shape = tuple(
            int(value) for value in loaded["world_points"].shape[1:3]
        )
    cache_root = default_sam3_mask_cache_root(output, backend=backend)
    for frame_index, raw_image_id in enumerate(image_ids):
        image_id = int(raw_image_id)
        image_path = dataset / "images" / f"{image_id}.png"
        payload = json.loads(
            (dataset / "detections_results" / f"{image_id}.json").read_text()
        )
        objects = payload["objects"]
        affine = np.asarray(affines[frame_index], dtype=np.float64)
        prompts: list[ProcessedDetectionPrompt] = []
        for object_id, item in enumerate(objects):
            x1, y1, x2, y2 = (float(value) for value in item["position"])
            first = affine @ np.asarray([x1, y1, 1.0])
            second = affine @ np.asarray([x2, y2, 1.0])
            prompts.append(
                ProcessedDetectionPrompt(
                    object_id=object_id,
                    source_bbox_xyxy=(x1, y1, x2, y2),
                    processed_bbox_xyxy=(
                        float(first[0]),
                        float(first[1]),
                        float(second[0]),
                        float(second[1]),
                    ),
                )
            )
        request = FrameMaskCacheRequest(
            cache_root=cache_root,
            image_id=image_id,
            image_path=image_path,
            source_size_wh=tuple(int(value) for value in source_sizes[frame_index]),
            processed_shape_hw=processed_shape,
            source_to_processed_affine=affine,
            detections=tuple(prompts),
            inference_contract=PVS_INFERENCE_CONTRACT.copy(),
        )
        masks = mask_factory(str(image_path), [item["position"] for item in objects])
        load_or_compute_frame_masks(
            request,
            lambda masks=masks: {
                object_id: np.asarray(mask, dtype=bool)
                for object_id, mask in enumerate(masks)
            },
        )


def _run_and_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    result = stage.run_da3_footprint(str(dataset), save_root)
    return json.loads(Path(result["report_path"]).read_text())


def test_area_reuses_shared_orientation_without_refitting(monkeypatch, tmp_path):
    from utils import scene_orientation

    dataset, save_root, _ = make_metric_fixture(tmp_path)
    first = stage.run_da3_footprint(str(dataset), save_root)
    first_report = json.loads(Path(first["report_path"]).read_text())
    assert first["success"]
    assert first_report["orientation"]["cache_event"] == "computed"

    def forbid_refitting(*args, **kwargs):
        pytest.fail("an existing orientation must be reused")

    monkeypatch.setattr(scene_orientation, "fit_scene_orientation", forbid_refitting)
    second = stage.run_da3_footprint(str(dataset), save_root)
    second_report = json.loads(Path(second["report_path"]).read_text())
    assert second["success"]
    assert second_report["orientation"]["cache_event"] == "hit"
    assert second_report["plane"] == first_report["plane"]
    assert second_report["value_m2"] == first_report["value_m2"]


def test_area_rejects_unavailable_orientation_without_searching_other_planes(
    monkeypatch, tmp_path
):
    from utils.scene_orientation import SceneOrientation

    dataset, save_root, _ = make_metric_fixture(tmp_path)
    unavailable = SceneOrientation(
        "not_found", np.diag([1.0, -1.0, -1.0]), None, None, {}
    )
    monkeypatch.setattr(stage, "get_scene_orientation", lambda _: (unavailable, "hit"))

    def forbid_plane_search(*args, **kwargs):
        pytest.fail("missing up direction must not trigger another plane search")

    monkeypatch.setattr(stage, "select_support_plane_with_direction", forbid_plane_search)
    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())
    assert not result["success"]
    assert report["value_m2"] is None
    assert report["orientation"]["status"] == "not_found"
    assert "no fitted up direction" in report["rejection_reason"]


def _formal_projection(report: dict[str, object]) -> dict[str, object]:
    return {
        "metric": report["metric"],
        "unit": report["unit"],
        "status": report["status"],
        "value_m2": report["value_m2"],
        "plane": report["plane"],
        "per_global_id": report["per_global_id"],
        "union": report["union"],
        "rejection_reason": report.get("rejection_reason"),
    }


def _published_projection(
    result: dict[str, object],
) -> tuple[dict[str, object], str, np.ndarray]:
    generation = Path(str(result["report_path"])).parent
    report = json.loads((generation / "measurement_report.json").read_text())
    geojson = json.loads((generation / "footprints.geojson").read_text())
    canonical_geojson = json.dumps(geojson, sort_keys=True, separators=(",", ":"))
    with Image.open(generation / "top_down_footprint.png") as image:
        pixels = np.asarray(image.convert("RGBA")).copy()
    return _formal_projection(report), canonical_geojson, pixels


def _add_camera_fields(cache_path: Path, *, bad_contract: bool = False) -> None:
    with np.load(cache_path, allow_pickle=False) as loaded:
        fields = {key: loaded[key] for key in loaded.files}
    world_points = fields["world_points"]
    frame_count, height, width, _ = world_points.shape
    depth = np.maximum(world_points[..., 2:3], 0.01).astype(np.float64)
    intrinsic = np.repeat(np.eye(3, dtype=np.float64)[None], frame_count, axis=0)
    extrinsic = np.repeat(
        np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)[None],
        frame_count,
        axis=0,
    )
    if bad_contract:
        intrinsic[0, 0, 0] = 0.0
    fields.update(
        {
            "depth": depth.reshape(frame_count, height, width, 1),
            "intrinsic": intrinsic,
            "extrinsic": extrinsic,
        }
    )
    np.savez_compressed(cache_path, **fields)


def _run_evidence_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    masks=exact_bbox_masks,
    camera: str | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    dataset, save_root, _ = make_metric_fixture(tmp_path, mask_factory=masks)
    cache_path = save_root / dataset.name / "da3_cache" / "predictions.npz"
    if camera is not None:
        _add_camera_fields(cache_path, bad_contract=camera == "bad")
    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())
    return result, report


def _rejected_publication_report() -> dict[str, object]:
    return {"status": "rejected", "per_global_id": {}}


def _assert_complete_current(output_root: Path) -> tuple[bytes, dict[str, str]]:
    current_bytes = (output_root / "CURRENT").read_bytes()
    resolved = stage._artifact_paths_from_current(output_root)
    generation = Path(resolved["measurement_report"]).parent
    assert {path.name for path in generation.iterdir()} == {
        "measurement_report.json",
        "footprints.geojson",
        "top_down_footprint.png",
        "manifest.json",
    }
    return current_bytes, resolved


def _publish_marker_process(
    output_root: str,
    marker: str,
    queue: object,
    *,
    block_after_replace: bool,
    replaced: object,
    release: object,
    generation_ready: object,
    finished: object,
) -> None:
    """Run the real publisher while process A is paused after CURRENT replace."""
    original_write_generation = stage._write_fsynced_generation

    def observed_write_generation(*args: object, **kwargs: object) -> Path:
        generation = original_write_generation(*args, **kwargs)
        generation_ready.set()
        return generation

    stage._write_fsynced_generation = observed_write_generation
    if block_after_replace:
        original_replace = stage._atomic_replace_current

        def blocked_replace(*args: object, **kwargs: object) -> None:
            original_replace(*args, **kwargs)
            replaced.set()
            if not release.wait(timeout=20):
                raise RuntimeError("publication interleave release timed out")

        stage._atomic_replace_current = blocked_replace
    try:
        paths = stage._publish_generation(
            Path(output_root),
            {"status": "rejected", "per_global_id": {}, "marker": marker},
            {},
            None,
        )
        report = json.loads(Path(paths["measurement_report"]).read_text())
        queue.put(("ok", marker, report["marker"], paths))
    except BaseException as error:
        queue.put(("error", marker, repr(error), {}))
    finally:
        finished.set()


def _publish_two_processes_with_forced_replace_resolve_interleaving(
    output_root: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    first_replaced = context.Event()
    release_first = context.Event()
    first_generation_ready = context.Event()
    second_generation_ready = context.Event()
    first_finished = context.Event()
    second_finished = context.Event()
    first = context.Process(
        target=_publish_marker_process,
        kwargs={
            "output_root": str(output_root),
            "marker": "first",
            "queue": queue,
            "block_after_replace": True,
            "replaced": first_replaced,
            "release": release_first,
            "generation_ready": first_generation_ready,
            "finished": first_finished,
        },
    )
    second = context.Process(
        target=_publish_marker_process,
        kwargs={
            "output_root": str(output_root),
            "marker": "second",
            "queue": queue,
            "block_after_replace": False,
            "replaced": context.Event(),
            "release": context.Event(),
            "generation_ready": second_generation_ready,
            "finished": second_finished,
        },
    )
    first.start()
    assert first_generation_ready.wait(timeout=20)
    assert first_replaced.wait(timeout=20)
    second.start()
    assert second_generation_ready.wait(timeout=20)
    second_finished.wait(timeout=1)
    release_first.set()
    for process in (first, second):
        process.join(timeout=20)
        assert process.exitcode == 0
    results = [queue.get(timeout=2), queue.get(timeout=2)]
    assert all(item[0] == "ok" for item in results), results
    by_marker = {
        item[1]: {"returned_marker": item[2], "paths": item[3]} for item in results
    }
    current_paths = stage._artifact_paths_from_current(output_root)
    current_report = json.loads(Path(current_paths["measurement_report"]).read_text())
    return by_marker["first"], by_marker["second"], current_report


def _install_publication_boundary_probe(
    monkeypatch: pytest.MonkeyPatch, output_root: Path, failure_point: str
) -> None:
    error = OSError(f"injected {failure_point}")
    if failure_point in {
        "output_root_fsync_after_runs_mkdir",
        "runs_root_fsync_after_generation_rename",
    }:
        target = (
            output_root
            if failure_point == "output_root_fsync_after_runs_mkdir"
            else output_root / "runs"
        )
        original_fsync_directory = stage._fsync_directory

        def fail_target_directory_fsync(path: Path) -> None:
            if path == target:
                raise error
            original_fsync_directory(path)

        monkeypatch.setattr(stage, "_fsync_directory", fail_target_directory_fsync)
        return

    target_name = (
        "measurement_report.json"
        if failure_point == "measurement_report_write"
        else "manifest.json"
    )
    original_write_text = Path.write_text

    def fail_target_write(path: Path, *args: object, **kwargs: object) -> int:
        if path.name == target_name:
            raise error
        return original_write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_target_write)


def test_stage_fuses_global_id_views_and_uses_polygon_union(monkeypatch, tmp_path):
    dataset, save_root, input_paths = make_metric_fixture(tmp_path)
    before = {path: path.read_bytes() for path in input_paths}

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert report["schema_version"] == "2.0.0"
    assert report["cache"]["schema_version"] == 3
    assert report["metric"] == "da3_pvs_ground_footprint_union"
    assert report["mask_contract"] == {
        "source": "sam3_pvs",
        "coordinate_space": "da3_processed_pixels",
        "cache_schema": "sam31_pvs_processed_mask_cache_v1",
    }
    assert report["status"] == "accepted"
    assert report["value_m2"] == pytest.approx(1.5, abs=0.03)
    assert report["per_global_id"]["1"]["observations_used"] == 2
    assert report["per_global_id"]["2"]["height_median_m"] > 0.7
    assert all(path.read_bytes() == content for path, content in before.items())
    generation = Path(result["report_path"]).parent
    output_root = generation.parent.parent
    output_names = {path.name for path in generation.iterdir()}
    assert output_names == {
        "measurement_report.json",
        "footprints.geojson",
        "top_down_footprint.png",
        "manifest.json",
    }
    assert (output_root / "CURRENT").is_file()
    assert (output_root / "runs").is_dir()
    assert report["artifacts"] == {
        "measurement_report": "measurement_report.json",
        "footprints_geojson": "footprints.geojson",
        "top_down_footprint_png": "top_down_footprint.png",
    }


def _make_promptda_fixture(tmp_path):
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    output = save_root / dataset.name
    original = output / "da3_cache/predictions.npz"
    cache = stage._load_cache(original)
    cache.update(source_model=np.array("promptda/vitl"),
                 confidence_kind=np.array("validity"),
                 preprocess_resolution=np.array(504),
                 preprocess_method=np.array("promptda_resize"))
    target = output / "promptda_cache/predictions.npz"
    target.parent.mkdir()
    np.savez(target, **cache)
    original.unlink()  # Only this test's fixture; prove no DA3-cache fallback.
    _publish_v2_masks(dataset, save_root, exact_bbox_masks, backend="promptda")
    return dataset, save_root, target


@pytest.mark.parametrize("explicit_cache", [False, True])
def test_promptda_footprint_uses_selected_cache_masks_and_real_metric_identity(tmp_path, explicit_cache):
    dataset, save_root, cache_path = _make_promptda_fixture(tmp_path)
    options = {}
    if explicit_cache:
        selected = tmp_path / "external-promptda.npz"
        cache_path.rename(selected)
        options["cache_path"] = selected
    result = stage.run_da3_footprint(str(dataset), save_root, backend="promptda", **options)
    report = json.loads(Path(result["report_path"]).read_text())
    assert result["success"] is True, report.get("rejection_reason")
    assert report["metric"] == "promptda_pvs_ground_footprint_union"
    assert report["mask_contract"]["coordinate_space"] == "promptda_processed_pixels"
    assert report["sam3_mask_cache"]["cache_root"] == str(default_sam3_mask_cache_root(save_root / dataset.name, "promptda"))
    assert report["value_m2"] == pytest.approx(1.5, abs=.03)


def test_promptda_footprint_accepts_native_cropped_grid_with_identity_affine(tmp_path):
    dataset, save_root, cache_path = _make_promptda_fixture(tmp_path)
    cache = stage._load_cache(cache_path, backend="promptda")
    cache.update(
        preprocess_method=np.array("promptda_native_pad14"),
        preprocess_resolution=np.array(126),
        network_image_sizes=np.tile(np.array([126, 126], dtype=np.int64), (len(cache["image_ids"]), 1)),
    )
    np.savez(cache_path, **cache)
    result = stage.run_da3_footprint(str(dataset), save_root, backend="promptda")
    report = json.loads(Path(result["report_path"]).read_text())
    assert result["success"] is True, report.get("rejection_reason")
    assert report["cache"]["preprocess_method"] == "promptda_native_pad14"
    assert report["cache"]["processed_size"] == [126, 126]
    assert report["value_m2"] == pytest.approx(1.5, abs=.03)


def test_default_ground_area_and_evidence_consume_the_same_dense_surfel_grid(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src import web_viewer_export
    from utils import footprint_evidence

    dataset, save_root, _ = make_metric_fixture(tmp_path)
    path = save_root / dataset.name / "da3_cache" / "predictions.npz"
    _add_camera_fields(path)
    with np.load(path) as archive:
        raw = dict(archive)
    np.savez(path, **raw, images=np.zeros_like(raw["world_points"], dtype=np.uint8))
    frame_map = dataset / "video_frames.json"
    frame_map.write_text("{}")
    corrected = raw["world_points"].copy()
    corrected[..., 0] *= .8
    extrinsic = raw["extrinsic"].copy()
    extrinsic[:, 2, 3] += 0.25
    geometry = stage.grid_tangents(corrected, extrinsic)
    calls = []

    def solve(cache_path, mapping, images_dir, mask_root, backend, video, *, level_rotation):
        assert (cache_path, images_dir, backend, video) == (path, dataset / "images", "DA3", frame_map)
        assert level_rotation[1] and set(mapping) == {"1", "2"} and mask_root.is_dir()
        calls.append("solve")
        return SimpleNamespace(points=corrected, extrinsic=extrinsic, geometry=geometry,
                               report={"segments": [], "shelf_rows": {"rows": []}})

    def check_evidence(**kwargs):
        arrays = kwargs["geometry_arrays"]
        assert arrays["world_points"] is corrected
        assert arrays["extrinsic"] is extrinsic
        assert np.shares_memory(arrays["depth"], geometry[2])
        calls.append("evidence")
        return footprint_evidence.build_shadow_evidence(**kwargs)

    monkeypatch.setattr(web_viewer_export, "prepare_footprint_surfaces", solve)
    monkeypatch.setattr(stage, "build_shadow_evidence", check_evidence)
    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())
    assert result["success"], report["per_global_id"]
    assert calls == ["solve", "evidence"]
    assert report["geometry_source"]["source"] == "surfel_dense_grid"
    assert report["evidence"]["status"] == "available"
    assert report["value_m2"] == pytest.approx(1.2, abs=.03)


@pytest.mark.parametrize("mutation, message", [
    (lambda cache: cache.update(is_metric=np.array(0)), "is_metric"),
    (lambda cache: cache.update(preprocess_method=np.array("upper_bound_resize")), "preprocess_method"),
    (lambda cache: cache.update(source_to_processed_affine=cache["source_to_processed_affine"] + np.array([[[0., 0., .25], [0., 0., 0.]]])), "affine"),
])
def test_promptda_footprint_rejects_mismatched_units_or_preprocessing(tmp_path, mutation, message):
    dataset, save_root, cache_path = _make_promptda_fixture(tmp_path)
    cache = stage._load_cache(cache_path, backend="promptda")
    mutation(cache)
    with pytest.raises(stage.FootprintStageError, match=message):
        stage._validate_cache(cache, stage._image_paths(dataset / "images"), backend="promptda")


def test_promptda_footprint_rejects_a_grid_from_a_different_resize(tmp_path):
    dataset, _save_root, cache_path = _make_promptda_fixture(tmp_path)
    cache = stage._load_cache(cache_path, backend="promptda")
    path = dataset / "images/0.png"
    Image.new("RGB", (1008, 1008), "white").save(path)
    cache["source_image_sizes"][0] = [1008, 1008]
    cache["source_image_sha256"][0] = _sha256(path)
    with pytest.raises(stage.FootprintStageError, match="processed grid"):
        stage._validate_cache(cache, stage._image_paths(dataset / "images"), backend="promptda")


def test_stage_records_digest_of_exact_raw_mapping_bytes(monkeypatch, tmp_path):
    """Catches hashing a reserialized mapping rather than the parsed byte snapshot."""
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    mapping_path = save_root / dataset.name / "dedup_detections" / "global_mapping.json"
    mapping_path.write_bytes(
        b'{\n  "1": [\n    {"image_id": 0, "object_id": 0, "bbox": [16,24,80,104]},\n    {"image_id": 1, "object_id": 0, "bbox": [18,22,82,102]}\n  ],\n  "2": [ {"image_id": 2, "object_id": 0, "bbox": [62,24,126,104]} ]\n}\n'
    )

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert report["global_mapping_sha256"] == _sha256(mapping_path)


def test_stage_rejects_total_when_one_global_id_has_no_mask(monkeypatch, tmp_path):
    dataset, save_root, _ = make_metric_fixture(
        tmp_path, mask_factory=masks_with_one_empty
    )

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is False
    assert report["status"] == "rejected"
    assert report["value_m2"] is None
    assert "empty" in report["per_global_id"]["2"]["observations"][0]["rejection"]
    geojson = json.loads(
        (Path(result["report_path"]).parent / "footprints.geojson").read_text()
    )
    assert geojson["status"] == "rejected"
    assert geojson["measurement_complete"] is False
    assert geojson["features"] == []


def test_no_formal_plane_keeps_unavailable_shadow_schema_and_rejected_artifacts(
    monkeypatch, tmp_path
):
    """Catches bypassing the shadow builder when formal plane selection rejects."""
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    cache_path = save_root / dataset.name / "da3_cache" / "predictions.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        fields = {key: cache[key] for key in cache.files}
    world_points = np.zeros_like(fields["world_points"])
    _put_carton(world_points, 0, [16, 24, 80, 104], (0.0, 1.0), 0.02)
    _put_carton(world_points, 1, [18, 22, 82, 102], (0.0, 1.0), 0.03)
    _put_carton(world_points, 2, [62, 24, 126, 104], (0.5, 1.5), 0.80)
    fields["world_points"] = world_points
    np.savez_compressed(cache_path, **fields)

    first_result = stage.run_da3_footprint(str(dataset), save_root)
    first_report = json.loads(Path(first_result["report_path"]).read_text())
    first_projection = _published_projection(first_result)
    second_result = stage.run_da3_footprint(str(dataset), save_root)
    second_projection = _published_projection(second_result)

    assert first_result["success"] is False
    assert first_report["status"] == "rejected"
    assert first_report["value_m2"] is None
    assert first_report["plane"] == {"candidates": [], "selected": None}
    assert first_report["evidence"]["status"] == "unavailable_no_formal_geometry"
    assert (
        first_report["evidence"]["mask_robustness"]["status"]
        == "unavailable_no_formal_geometry"
    )
    assert first_projection[0] == second_projection[0]
    assert first_projection[1] == second_projection[1]
    assert np.array_equal(first_projection[2], second_projection[2])
    assert json.loads(first_projection[1]) == {
        "type": "FeatureCollection",
        "coordinate_space": "local_support_plane_meters",
        "status": "rejected",
        "measurement_complete": False,
        "features": [],
    }


@pytest.mark.parametrize("formal_status", ["accepted", "rejected"])
def test_evidence_failures_do_not_change_frozen_formal_result(
    monkeypatch, tmp_path, formal_status
):
    baseline_root = tmp_path / f"baseline-{formal_status}"
    observed_root = tmp_path / f"observed-{formal_status}"
    masks = exact_bbox_masks if formal_status == "accepted" else masks_with_one_empty
    builder_calls: list[str] = []

    def baseline_builder(**_kwargs: object) -> dict[str, object]:
        builder_calls.append("baseline")
        return {"mode": "shadow", "status": "baseline_evidence"}

    monkeypatch.setattr(stage, "build_shadow_evidence", baseline_builder, raising=False)
    baseline_result, _ = _run_evidence_fixture(baseline_root, monkeypatch, masks=masks)
    baseline_projection = _published_projection(baseline_result)

    def failed_builder(**_kwargs: object) -> dict[str, object]:
        builder_calls.append("failed")
        raise RuntimeError("boom")

    monkeypatch.setattr(stage, "build_shadow_evidence", failed_builder, raising=False)
    observed_result, observed = _run_evidence_fixture(
        observed_root, monkeypatch, masks=masks
    )
    observed_projection = _published_projection(observed_result)

    assert observed_projection[:2] == baseline_projection[:2]
    assert np.array_equal(observed_projection[2], baseline_projection[2])
    assert observed["evidence"]["status"] == "failed_evidence"
    assert observed["evidence"]["reason"] == "boom"
    assert observed["evidence"]["mask_robustness"] == {
        "status": "failed_evidence",
        "reason": "boom",
    }
    assert builder_calls == ["baseline", "failed"]


def test_stage_reports_valid_shadow_evidence_without_changing_formal_area(
    monkeypatch, tmp_path
):
    without_camera_result, without_camera = _run_evidence_fixture(
        tmp_path / "without-camera", monkeypatch
    )
    with_camera_result, with_camera = _run_evidence_fixture(
        tmp_path / "with-camera", monkeypatch, camera="valid"
    )

    assert _formal_projection(with_camera) == _formal_projection(without_camera)
    assert with_camera["evidence"]["status"] == "available"
    assert without_camera["evidence"]["status"] == ("unavailable_missing_camera_fields")
    observation = with_camera["evidence"]["per_global_id"]["1"]["observations"][0]
    assert observation["processed_mask_pixel_count"] == 64 * 80
    with_projection = _published_projection(with_camera_result)
    without_projection = _published_projection(without_camera_result)
    assert with_projection[:2] == without_projection[:2]
    assert np.array_equal(with_projection[2], without_projection[2])


def test_stage_reports_failed_camera_contract_without_changing_formal_area(
    monkeypatch, tmp_path
):
    baseline_result, baseline = _run_evidence_fixture(
        tmp_path / "camera-baseline", monkeypatch
    )
    observed_result, observed = _run_evidence_fixture(
        tmp_path / "bad-camera", monkeypatch, camera="bad"
    )

    assert observed["evidence"]["status"] == "failed_camera_contract"
    assert _formal_projection(observed) == _formal_projection(baseline)
    observed_projection = _published_projection(observed_result)
    baseline_projection = _published_projection(baseline_result)
    assert observed_projection[:2] == baseline_projection[:2]
    assert np.array_equal(observed_projection[2], baseline_projection[2])


def test_mask_robustness_failure_does_not_change_formal_projection_or_artifacts(
    monkeypatch, tmp_path
):
    baseline_result, baseline = _run_evidence_fixture(
        tmp_path / "robustness-baseline", monkeypatch, camera="valid"
    )
    baseline_projection = _published_projection(baseline_result)

    def fail_processed_erosion(*_args: object, **_kwargs: object) -> np.ndarray:
        raise RuntimeError("injected processed morphology failure")

    monkeypatch.setattr(evidence_module.cv2, "erode", fail_processed_erosion)
    observed_result, observed = _run_evidence_fixture(
        tmp_path / "robustness-failure", monkeypatch, camera="valid"
    )
    observed_projection = _published_projection(observed_result)

    assert observed["status"] == baseline["status"] == "accepted"
    assert observed["evidence"]["status"] == "available"
    robustness = observed["evidence"]["mask_robustness"]
    assert robustness["status"] == "available"
    assert robustness["variants"]["eroded"]["status"] == "rejected"
    assert robustness["variants"]["eroded"]["value_m2"] is None
    assert (
        "injected processed morphology failure"
        in robustness["variants"]["eroded"]["reason"]
    )
    assert "polygons" not in robustness["variants"]["eroded"]
    assert observed_projection[:2] == baseline_projection[:2]
    assert np.array_equal(observed_projection[2], baseline_projection[2])


def test_duplicate_observation_does_not_increase_distinct_image_count(
    monkeypatch, tmp_path
):
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    detection_path = dataset / "detections_results" / "0.json"
    detections = json.loads(detection_path.read_text())
    duplicate_bbox = list(detections["objects"][0]["position"])
    detections["objects"].append({"position": duplicate_bbox})
    detection_path.write_text(json.dumps(detections))
    mapping_path = save_root / dataset.name / "dedup_detections" / "global_mapping.json"
    mapping = json.loads(mapping_path.read_text())
    mapping["1"].append({"image_id": 0, "object_id": 1, "bbox": duplicate_bbox})
    mapping_path.write_text(json.dumps(mapping))
    _add_camera_fields(save_root / dataset.name / "da3_cache" / "predictions.npz")
    shutil.rmtree(default_sam3_mask_cache_root(save_root / dataset.name))
    _publish_v2_masks(dataset, save_root, exact_bbox_masks)

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    per_id = report["evidence"]["per_global_id"]["1"]
    assert report["status"] == "accepted"
    assert len(per_id["observations"]) == 3
    assert per_id["distinct_image_id_count"] == 2
    assert all(
        pair["source_image_id"] != pair["target_image_id"] for pair in per_id["pairs"]
    )


def test_wrong_mask_is_the_highest_leave_one_out_influence(monkeypatch, tmp_path):
    def masks_with_wrong_third_view(
        image_path: str, bboxes: list[list[float]], *args: object
    ) -> list[np.ndarray]:
        masks = exact_bbox_masks(image_path, bboxes, *args)
        if Path(image_path).stem == "2":
            x1, y1, x2, y2 = (int(value) for value in bboxes[0])
            masks[0][:] = False
            masks[0][y1:y2, (x1 + x2) // 2 : x2] = True
        return masks

    dataset, save_root, _ = make_metric_fixture(
        tmp_path, mask_factory=masks_with_wrong_third_view
    )
    mapping_path = save_root / dataset.name / "dedup_detections" / "global_mapping.json"
    mapping = json.loads(mapping_path.read_text())
    mapping["1"].extend(mapping.pop("2"))
    mapping_path.write_text(json.dumps(mapping))
    _add_camera_fields(save_root / dataset.name / "da3_cache" / "predictions.npz")

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    leave_one_out = report["evidence"]["per_global_id"]["1"][
        "leave_one_observation_out"
    ]
    available = [item for item in leave_one_out if item["status"] == "available"]
    highest_influence = min(available, key=lambda item: item["polygon_iou"])
    assert report["status"] == "accepted"
    assert highest_influence["image_id"] == 2
    assert highest_influence["polygon_iou"] < 0.8


def test_evidence_input_mutation_cannot_change_published_formal_artifacts(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        stage,
        "build_shadow_evidence",
        lambda **_kwargs: {"mode": "shadow", "status": "baseline_evidence"},
        raising=False,
    )
    baseline_result, _ = _run_evidence_fixture(
        tmp_path / "mutation-baseline", monkeypatch
    )
    baseline_projection = _published_projection(baseline_result)

    def mutating_builder(**kwargs: object) -> dict[str, object]:
        snapshot = kwargs["formal_snapshot"]
        snapshot.polygons.clear()
        assert snapshot.plane is not None
        snapshot.plane.point[:] = 10_000.0
        for observation in kwargs["observations"]:
            observation.processed_mask[:] = False
            observation.valid_mask[:] = False
        return {"mode": "shadow", "status": "mutated_inputs"}

    monkeypatch.setattr(stage, "build_shadow_evidence", mutating_builder, raising=False)
    observed_result, observed = _run_evidence_fixture(
        tmp_path / "mutation-observed", monkeypatch
    )
    observed_projection = _published_projection(observed_result)

    assert observed["evidence"]["status"] == "mutated_inputs"
    assert observed_projection[:2] == baseline_projection[:2]
    assert np.array_equal(observed_projection[2], baseline_projection[2])


def _install_legacy_producer_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """Guard both historical import shapes against a future stage regression."""
    from utils import sam3_utils

    calls: list[str] = []

    def sentinel(*_args: object, **_kwargs: object) -> object:
        calls.append("legacy_predict_inst")
        raise AssertionError("footprint must not invoke a SAM3 producer")

    monkeypatch.setattr(
        stage, "sam3_masks_from_bboxes_predict_inst", sentinel, raising=False
    )
    monkeypatch.setattr(sam3_utils, "sam3_masks_from_bboxes_predict_inst", sentinel)
    return calls


def test_legacy_producer_sentinel_exposes_a_stage_reintroduction(monkeypatch, tmp_path):
    calls = _install_legacy_producer_sentinel(monkeypatch)
    dataset, save_root, _ = make_metric_fixture(tmp_path)

    def simulated_legacy_stage_path(*_args: object, **_kwargs: object) -> object:
        return stage.sam3_masks_from_bboxes_predict_inst()

    monkeypatch.setattr(stage, "load_complete_frame_masks", simulated_legacy_stage_path)

    with pytest.raises(
        AssertionError, match="footprint must not invoke a SAM3 producer"
    ):
        stage.run_da3_footprint(str(dataset), save_root)
    assert calls == ["legacy_predict_inst"]


def test_stage_consumes_v2_masks_without_sam3_producer(monkeypatch, tmp_path):
    calls = _install_legacy_producer_sentinel(monkeypatch)
    dataset, save_root, _ = make_metric_fixture(tmp_path)

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is True
    assert calls == []
    assert [frame["cache_event"] for frame in report["sam3_mask_cache"]["frames"]] == [
        "hit",
        "hit",
        "hit",
    ]
    assert "sam3_source_masks" not in report["performance"]["stages_seconds"]
    assert report["performance"]["stages_seconds"]["load_pvs_masks"] >= 0.0
    stage_source = Path(stage.__file__).read_text()
    assert "import torch" not in stage_source
    assert "utils.sam3_utils" not in stage_source
    assert "sam3_masks_from_bboxes_predict_inst" not in stage_source


@pytest.mark.parametrize("cache_present", [False, True])
def test_stage_uses_only_explicit_mask_cache_root(monkeypatch, tmp_path, cache_present):
    calls = _install_legacy_producer_sentinel(monkeypatch)
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    custom_root = tmp_path / "custom_masks" / "v2"
    if cache_present:
        custom_root.parent.mkdir()
        shutil.move(
            str(default_sam3_mask_cache_root(save_root / dataset.name)), custom_root
        )

    result = stage.run_da3_footprint(
        str(dataset), save_root, sam3_mask_cache_root=custom_root
    )
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is cache_present
    assert report["sam3_mask_cache"]["cache_root"] == str(custom_root)
    assert calls == []
    if cache_present:
        assert all(
            frame["cache_event"] == "hit"
            for frame in report["sam3_mask_cache"]["frames"]
        )
    else:
        assert report["rejection_reason"] == (
            "canonical PVS mask cache is incomplete; run SKU matching first"
        )


def test_missing_v2_cache_rejects_with_canonical_message(monkeypatch, tmp_path):
    calls = _install_legacy_producer_sentinel(monkeypatch)
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    shutil.rmtree(default_sam3_mask_cache_root(save_root / dataset.name))

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is False
    assert report["status"] == "rejected"
    assert report["value_m2"] is None
    assert report["rejection_reason"] == (
        "canonical PVS mask cache is incomplete; run SKU matching first"
    )
    assert calls == []


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_frame",
        "missing_object",
        "duplicate_object",
        "bbox_mismatch",
        "processed_shape_mismatch",
        "affine_mismatch",
        "wrong_schema",
    ],
)
def test_v2_cache_contract_mismatch_rejects_without_sam3_producer(
    monkeypatch, tmp_path, mutation
):
    calls = _install_legacy_producer_sentinel(monkeypatch)
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    cache_root = default_sam3_mask_cache_root(save_root / dataset.name)
    entry = cache_root / "entries" / "0"
    if mutation == "missing_frame":
        shutil.rmtree(entry)
    else:
        manifest_path = entry / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if mutation == "missing_object":
            manifest["detections"] = []
            manifest["payload"]["mask_count"] = 0
        elif mutation == "duplicate_object":
            manifest["detections"].append(manifest["detections"][0].copy())
        elif mutation == "bbox_mismatch":
            manifest["detections"][0]["source_bbox_xyxy"][0] += 1.0
        elif mutation == "processed_shape_mismatch":
            manifest["processed_shape_hw"] = [125, 126]
        elif mutation == "affine_mismatch":
            manifest["source_to_processed_affine"][0][2] = 0.5
        elif mutation == "wrong_schema":
            manifest["schema"] = "wrong-schema"
        manifest_path.write_text(json.dumps(manifest))

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is False
    assert report["rejection_reason"] == (
        "canonical PVS mask cache is incomplete; run SKU matching first"
    )
    assert calls == []


def test_current_points_to_complete_single_artifact_generation(monkeypatch, tmp_path):
    dataset, save_root, _ = make_metric_fixture(tmp_path)

    result = stage.run_da3_footprint(str(dataset), save_root)
    generation = Path(result["report_path"]).parent
    output_root = generation.parent.parent
    current = json.loads((output_root / "CURRENT").read_text())
    manifest = json.loads((generation / "manifest.json").read_text())

    assert current == {"complete": True, "run_id": generation.name}
    assert generation == output_root / "runs" / current["run_id"]
    assert {path.name for path in generation.iterdir()} == {
        "measurement_report.json",
        "footprints.geojson",
        "top_down_footprint.png",
        "manifest.json",
    }
    assert manifest["complete"] is True
    assert manifest["run_id"] == current["run_id"]
    assert manifest["sha256"] == {
        name: _sha256(generation / name)
        for name in (
            "measurement_report.json",
            "footprints.geojson",
            "top_down_footprint.png",
        )
    }


def test_two_publishers_return_own_generation_and_reader_sees_complete_current(
    tmp_path,
):
    """Catches resolving a competing publisher's CURRENT after releasing identity."""
    output_root = tmp_path / "ground_stack_footprint"
    output_root.mkdir()

    first, second, current = (
        _publish_two_processes_with_forced_replace_resolve_interleaving(output_root)
    )

    assert first["returned_marker"] == "first"
    assert second["returned_marker"] == "second"
    assert current["marker"] in {"first", "second"}
    for result in (first, second):
        paths = result["paths"]
        generation = Path(paths["measurement_report"]).parent
        assert {path.name for path in generation.iterdir()} == {
            "measurement_report.json",
            "footprints.geojson",
            "top_down_footprint.png",
            "manifest.json",
        }


def test_unlocked_current_resolver_rejects_another_expected_run(tmp_path):
    output_root = tmp_path / "ground_stack_footprint"
    output_root.mkdir()
    stage._publish_generation(output_root, _rejected_publication_report(), {}, None)

    with pytest.raises(OSError, match="expected run"):
        stage._artifact_paths_from_current_unlocked(
            output_root, expected_run_id="0" * 32
        )


def test_failed_first_generation_write_never_creates_current(monkeypatch, tmp_path):
    dataset, save_root, _ = make_metric_fixture(tmp_path)

    def fail_generation_write(*_args: object, **_kwargs: object) -> Path:
        raise OSError("injected generation write failure")

    monkeypatch.setattr(stage, "_write_fsynced_generation", fail_generation_write)
    with pytest.raises(OSError, match="injected generation write failure"):
        stage.run_da3_footprint(str(dataset), save_root)

    output_root = save_root / dataset.name / "ground_stack_footprint"
    assert not (output_root / "CURRENT").exists()


@pytest.mark.parametrize(
    "failure_point",
    [
        "generation_write",
        "artifact_fsync",
        "generation_fsync",
        "generation_rename",
        "current_temp",
        "current_replace",
    ],
)
def test_pre_current_replace_failure_preserves_previous_complete_generation(
    monkeypatch, tmp_path, failure_point
):
    output_root = tmp_path / "ground_stack_footprint"
    output_root.mkdir()
    old_paths = stage._publish_generation(
        output_root, _rejected_publication_report(), {}, None
    )
    old_current, old_resolved = _assert_complete_current(output_root)
    assert old_resolved == old_paths

    if failure_point == "generation_write":
        monkeypatch.setattr(
            stage,
            "_write_artifacts",
            lambda *_args: (_ for _ in ()).throw(
                OSError("injected generation write failure")
            ),
        )
    elif failure_point == "artifact_fsync":
        monkeypatch.setattr(
            stage,
            "_fsync_file",
            lambda *_args: (_ for _ in ()).throw(
                OSError("injected artifact fsync failure")
            ),
        )
    elif failure_point == "generation_fsync":
        original_fsync_directory = stage._fsync_directory

        def fail_generation_fsync(path: Path) -> None:
            if path.parent == output_root / "runs" and path.name.startswith("."):
                raise OSError("injected generation fsync failure")
            original_fsync_directory(path)

        monkeypatch.setattr(stage, "_fsync_directory", fail_generation_fsync)
    elif failure_point == "generation_rename":
        monkeypatch.setattr(
            stage.os,
            "rename",
            lambda *_args: (_ for _ in ()).throw(
                OSError("injected generation rename failure")
            ),
        )
    elif failure_point == "current_temp":
        monkeypatch.setattr(
            stage.tempfile,
            "mkstemp",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                OSError("injected CURRENT temp failure")
            ),
        )
    else:
        monkeypatch.setattr(
            stage.os,
            "replace",
            lambda *_args: (_ for _ in ()).throw(
                OSError("injected CURRENT replace failure")
            ),
        )

    with pytest.raises(OSError, match="injected"):
        stage._publish_generation(output_root, _rejected_publication_report(), {}, None)

    assert (output_root / "CURRENT").read_bytes() == old_current
    assert stage._artifact_paths_from_current(output_root) == old_paths


@pytest.mark.parametrize(
    "has_previous_current", [False, True], ids=["first", "replacement"]
)
@pytest.mark.parametrize(
    "failure_point",
    [
        "output_root_fsync_after_runs_mkdir",
        "measurement_report_write",
        "manifest_write",
        "runs_root_fsync_after_generation_rename",
    ],
)
def test_pre_replace_boundary_failure_preserves_old_or_no_current(
    monkeypatch, tmp_path, failure_point, has_previous_current
):
    output_root = tmp_path / "ground_stack_footprint"
    output_root.mkdir()
    old_current: bytes | None = None
    old_paths: dict[str, str] | None = None
    if has_previous_current:
        old_paths = stage._publish_generation(
            output_root, _rejected_publication_report(), {}, None
        )
        old_current, resolved = _assert_complete_current(output_root)
        assert resolved == old_paths

    _install_publication_boundary_probe(monkeypatch, output_root, failure_point)
    with pytest.raises(OSError, match=failure_point):
        stage._publish_generation(output_root, _rejected_publication_report(), {}, None)

    if has_previous_current:
        assert old_current is not None
        assert old_paths is not None
        assert (output_root / "CURRENT").read_bytes() == old_current
        assert stage._artifact_paths_from_current(output_root) == old_paths
    else:
        assert not (output_root / "CURRENT").exists()


def test_post_current_replace_directory_fsync_warns_and_returns_new_generation(
    monkeypatch, tmp_path, caplog
):
    output_root = tmp_path / "ground_stack_footprint"
    output_root.mkdir()
    old_paths = stage._publish_generation(
        output_root, _rejected_publication_report(), {}, None
    )
    output_root_fsyncs = 0
    original_fsync_directory = stage._fsync_directory

    def fail_post_replace_fsync(path: Path) -> None:
        nonlocal output_root_fsyncs
        if path == output_root:
            output_root_fsyncs += 1
            if output_root_fsyncs == 2:
                raise OSError("injected post-replace directory fsync failure")
        original_fsync_directory(path)

    monkeypatch.setattr(stage, "_fsync_directory", fail_post_replace_fsync)
    caplog.set_level("WARNING")
    new_paths = stage._publish_generation(
        output_root, _rejected_publication_report(), {}, None
    )

    assert new_paths != old_paths
    assert stage._artifact_paths_from_current(output_root) == new_paths
    assert "CURRENT was replaced" in caplog.text
    assert "durability" in caplog.text


@pytest.mark.parametrize(
    "mutation", ["stale_hash", "legacy_schema", "incomplete_mapping"]
)
def test_stage_rejects_cache_or_mapping_contract(monkeypatch, tmp_path, mutation):
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    output = save_root / dataset.name
    cache_path = output / "da3_cache" / "predictions.npz"
    if mutation == "stale_hash":
        _write_image(dataset / "images" / "0.png", value=201)
    elif mutation == "legacy_schema":
        with np.load(cache_path, allow_pickle=False) as cache:
            fields = {
                key: cache[key] for key in cache.files if key != "cache_schema_version"
            }
        np.savez_compressed(cache_path, **fields)
    else:
        (output / "dedup_detections" / "global_mapping.json").write_text(
            json.dumps(
                {"1": [{"image_id": 0, "object_id": 0, "bbox": [16, 24, 80, 104]}]}
            )
        )

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is False
    assert report["status"] == "rejected"
    assert report["value_m2"] is None
    assert report["rejection_reason"]


def test_runner_affine_uses_pixel_centres():
    affine = _source_to_processed_affines(
        [(100, 50)], output_height=42, output_width=84, process_res=84
    )[0]

    assert affine[0, 0] == pytest.approx(0.84)
    assert affine[0, 2] == pytest.approx((0.84 - 1.0) / 2.0)
    assert affine[1, 1] == pytest.approx(0.84)
    assert affine[1, 2] == pytest.approx((0.84 - 1.0) / 2.0)


def test_runner_preprocess_geometry_records_input_processor_dimensions():
    geometry = _preprocess_geometry(
        100, 50, process_res=84, output_height=42, output_width=84
    )

    assert geometry["processed_width"] == 84
    assert geometry["processed_height"] == 42
    assert np.allclose(geometry["affine"], [[0.84, 0.0, -0.08], [0.0, 0.84, -0.08]])


def test_stage_rejects_current_numeric_image_and_detection_absent_from_cache(
    monkeypatch, tmp_path
):
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    _write_image(dataset / "images" / "3.png")
    (dataset / "detections_results" / "3.json").write_text(json.dumps({"objects": []}))

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is False
    assert report["value_m2"] is None
    assert "numeric source image ids" in report["rejection_reason"]


def test_nonempty_mask_without_valid_da3_points_rejects_total(monkeypatch, tmp_path):
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    cache_path = save_root / dataset.name / "da3_cache" / "predictions.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        fields = {key: cache[key] for key in cache.files}
    world_points = fields["world_points"].copy()
    world_points[2, 24:104, 62:126] = 0.0
    fields["world_points"] = world_points
    np.savez_compressed(cache_path, **fields)

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())
    observation = report["per_global_id"]["2"]["observations"][0]
    geojson = json.loads(
        (Path(result["report_path"]).parent / "footprints.geojson").read_text()
    )

    assert result["success"] is False
    assert report["status"] == "rejected"
    assert report["value_m2"] is None
    assert observation["valid_point_count"] == 0
    assert "fewer than 32 valid DA3 points" in observation["rejection"]
    assert geojson["measurement_complete"] is False
    assert geojson["features"] == []


def test_runner_rejects_unsafe_model_id_before_inference():
    with pytest.raises(ValueError, match="safe model id"):
        _validate_model_id("model id with spaces")


@pytest.mark.parametrize(
    "mutation",
    [
        "singular_affine",
        "reflection_affine",
        "translated_affine",
        "missing_provenance",
        "bad_method",
    ],
)
def test_stage_rejects_unverified_affine_or_preprocess_provenance(
    monkeypatch, tmp_path, mutation
):
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    cache_path = save_root / dataset.name / "da3_cache" / "predictions.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        fields = {key: cache[key] for key in cache.files}
    affine = fields["source_to_processed_affine"].copy()
    if mutation == "singular_affine":
        affine[0, 0, 0] = 0.0
    elif mutation == "reflection_affine":
        affine[0, 0, 0] = -1.0
    elif mutation == "translated_affine":
        affine[0, 0, 2] += 10.0
    elif mutation == "missing_provenance":
        fields.pop("preprocess_resolution")
    else:
        fields["preprocess_method"] = np.asarray("unknown_method", dtype="<U32")
    if mutation in {"singular_affine", "reflection_affine", "translated_affine"}:
        fields["source_to_processed_affine"] = affine
    np.savez_compressed(cache_path, **fields)

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is False
    assert report["status"] == "rejected"
    assert report["value_m2"] is None
    assert (
        "preprocess" in report["rejection_reason"]
        or "affine" in report["rejection_reason"]
    )


@pytest.mark.parametrize("mutation", ["affine_unicode", "sizes_unicode"])
def test_stage_rejects_non_numeric_affine_or_non_integer_source_sizes(
    monkeypatch, tmp_path, mutation
):
    dataset, save_root, _ = make_metric_fixture(tmp_path)
    cache_path = save_root / dataset.name / "da3_cache" / "predictions.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        fields = {key: cache[key] for key in cache.files}
    if mutation == "affine_unicode":
        fields["source_to_processed_affine"] = np.full((3, 2, 3), "1", dtype="<U2")
    else:
        fields["source_image_sizes"] = np.full((3, 2), "126", dtype="<U4")
    np.savez_compressed(cache_path, **fields)

    result = stage.run_da3_footprint(str(dataset), save_root)
    report = json.loads(Path(result["report_path"]).read_text())

    assert result["success"] is False
    assert report["status"] == "rejected"
    assert report["value_m2"] is None
    assert "dtype" in report["rejection_reason"]
