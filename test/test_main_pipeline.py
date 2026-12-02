"""Regression coverage for DA3 pipeline artifact routing."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from src import inference


@pytest.mark.parametrize("quiet_override", [None, False])
def test_pipeline_defaults_to_quiet_and_can_restore_auxiliary_outputs(
    monkeypatch, tmp_path, quiet_override,
):
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.classifier_enabled = False
    _write_enriched_detections(dataset)
    seen = {}
    monkeypatch.setattr(
        app, "run_sku_matching",
        lambda *_a, **kw: seen.update(kw),
    )
    monkeypatch.setattr(app, "run_dedup_sequence", lambda *_a, **_kw: None)
    options = {} if quiet_override is None else {"quiet_outputs": quiet_override}

    summary = app.run_complete_pipeline(str(dataset), "3d", **options)

    assert seen["quiet_outputs"] is (quiet_override is None)
    assert summary["dedup"] is True
    for key in ("visualization", "improved_analysis", "dedup_visualization", "accuracy_evaluation"):
        assert (key in summary) is (quiet_override is False)


@pytest.mark.parametrize("quiet_override", [None, False])
def test_concise_defaults_to_quiet_and_only_evaluates_when_restored(
    monkeypatch, tmp_path, quiet_override,
):
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    seen = {}
    evaluations = []
    monkeypatch.setattr(app, "run_sku_matching", lambda *_a, **kw: seen.update(kw))
    monkeypatch.setattr(app, "run_accuracy_evaluation", lambda *_a, **_kw: evaluations.append(True))
    options = {} if quiet_override is None else {"quiet_outputs": quiet_override}

    summary = app.run_concise_pipeline(str(dataset), "3d", **options)

    assert seen["quiet_outputs"] is (quiet_override is None)
    assert evaluations == ([True] if quiet_override is False else [])
    assert ("accuracy_evaluation" in summary) is (quiet_override is False)


@pytest.mark.parametrize("mode", ["pipeline", "concise", "interactive"])
@pytest.mark.parametrize(
    ("yaml_text", "flags", "expected"),
    [
        ("{}\n", [], True),
        ("main:\n  quiet_outputs: false\n", [], False),
        ("inference:\n  quiet_outputs: false\n", [], False),
        ("main:\n  quiet_outputs: false\n", ["--quiet_outputs"], True),
        ("{}\n", ["--no-quiet_outputs"], False),
        ("inference: null\n", [], True),
        ("main:\n  quiet_outputs: false\ninference: null\n", [], False),
    ],
)
def test_main_cli_forwards_quiet_setting_to_pipeline_and_interactive_modes(
    monkeypatch, tmp_path, mode, yaml_text, flags, expected,
):
    config = tmp_path / "config.yaml"
    config.write_text(yaml_text, encoding="utf-8")
    seen = {}
    monkeypatch.setattr(main, "_configure_logging_to_save_root", lambda _p: None)
    method = {
        "pipeline": "run_complete_pipeline",
        "concise": "run_concise_pipeline",
        "interactive": "interactive_mode",
    }[mode]
    monkeypatch.setattr(main.SKUDetectionMain, method, lambda _s, *_a, **kw: seen.update(kw))
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--config", str(config), "--mode", mode, *flags])

    main.main()

    assert seen["quiet_outputs"] is expected


@pytest.mark.parametrize("quiet", [True, False])
def test_interactive_menu_forwards_quiet_setting_to_both_pipelines(
    monkeypatch, tmp_path, quiet,
):
    app, _dataset = _pipeline_fixture(monkeypatch, tmp_path)
    answers = iter(["1", "point_tracking", "2", "point_tracking", "0"])
    calls = []
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    monkeypatch.setattr(app, "show_banner", lambda: None)
    monkeypatch.setattr(
        app, "run_complete_pipeline",
        lambda *_a, **kw: calls.append(("pipeline", kw["quiet_outputs"])),
    )
    monkeypatch.setattr(
        app, "run_concise_pipeline",
        lambda *_a, **kw: calls.append(("concise", kw["quiet_outputs"])),
    )

    app.interactive_mode(quiet_outputs=quiet)

    assert calls == [("pipeline", quiet), ("concise", quiet)]


@pytest.mark.parametrize(
    ("yaml_value", "flags", "expected"),
    [
        (None, [], True),
        (None, ["--no-quiet_outputs"], False),
        (False, [], False),
        (False, ["--quiet_outputs"], True),
        (True, ["--no-quiet_outputs"], False),
    ],
)
def test_inference_resolves_cli_and_yaml_quiet_outputs(
    monkeypatch, tmp_path, yaml_value, flags, expected,
):
    images = tmp_path / "images"
    detections = tmp_path / "detections"
    images.mkdir()
    detections.mkdir()
    argv = ["--image_folder", str(images), "--detection_dir", str(detections),
            "--device", "cpu", "--save_json", *flags]
    if yaml_value is not None:
        config = tmp_path / "config.yaml"
        config.write_text(f"inference:\n  quiet_outputs: {str(yaml_value).lower()}\n")
        argv.extend(["--config", str(config)])
    seen = []
    monkeypatch.setattr(
        inference, "run_3d_mapping",
        lambda args: seen.append(inference._create_config_from_yaml(args, "3d_mapping")
                                 if args.config else inference.create_config_from_args(args, "3d_mapping")) or {},
    )

    inference.main(argv)

    assert seen[0].quiet_outputs is expected
    assert seen[0].save_json is (not expected)


@pytest.mark.parametrize("quiet", [True, False])
def test_matching_forwards_both_quiet_values_over_yaml(monkeypatch, tmp_path, quiet):
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(f"inference:\n  quiet_outputs: {str(not quiet).lower()}\n")
    app.config_path = config
    seen = []
    monkeypatch.setattr(
        inference, "run_3d_mapping",
        lambda args: seen.append(inference._create_config_from_yaml(args, "3d_mapping")) or {},
    )

    app.run_sku_matching(str(dataset), "3d", batch_all_refs=False,
                         backend="da3", device="cpu", quiet_outputs=quiet, save_json=True)

    assert seen[0].quiet_outputs is quiet
    assert seen[0].save_json is (not quiet)


def _pipeline_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[main.SKUDetectionMain, Path]:
    """Build a pipeline whose non-classification stages are deterministic."""
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
    (dataset / "detections_results").mkdir()
    app = main.SKUDetectionMain()
    app.save_root = tmp_path / "Output"
    app.match_backend = "da3"
    monkeypatch.setattr(app, "validate_dataset", lambda _path: True)
    monkeypatch.setattr(
        app, "run_reconstruction", lambda *_args, **_kwargs: {"success": True}
    )
    monkeypatch.setattr(
        app,
        "run_detection_visualization",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_improved_sku_analysis",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_accuracy_evaluation",
        lambda *_args, **_kwargs: {"success": True},
    )
    return app, dataset


@pytest.mark.parametrize("custom_mask_root", [False, True])
def test_promptda_pipeline_reuses_scene_prepares_in_parallel_and_keeps_backend_identity(monkeypatch, tmp_path, custom_mask_root):
    from src import web_viewer_export
    from utils.config import default_sam3_mask_cache_root

    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.match_backend = "promptda"
    app.classifier_enabled = False
    _write_enriched_detections(dataset)
    cache_path = app.save_root / dataset.name / "promptda_cache/predictions.npz"
    cache_path.parent.mkdir(parents=True)
    np.savez(cache_path, cache_schema_version=np.array(3), is_metric=np.array(1),
             preprocess_method=np.array("promptda_resize"), preprocess_resolution=np.array(504),
             source_model=np.array("promptda/vitl"), confidence_kind=np.array("validity"))
    preparing, matched = threading.Event(), threading.Event()
    calls, prepared = [], object()
    mask_root = tmp_path / "custom-masks" if custom_mask_root else None

    def prepare(**kwargs):
        assert kwargs["backend"] == "PromptDA"
        assert kwargs["da3_cache_path"] == cache_path
        preparing.set()
        assert matched.wait(timeout=5)
        return prepared

    def match(*_args, **kwargs):
        assert kwargs["backend"] == "promptda"
        assert kwargs.get("sam3_mask_cache_root") == (str(mask_root) if mask_root else None)
        assert preparing.wait(timeout=5)
        matched.set()
        calls.append("matching")

    def publish(**kwargs):
        assert calls[-1] == "dedup"
        assert kwargs["prepared"] is prepared
        assert kwargs["backend"] == "PromptDA"
        assert kwargs["sam3_mask_cache_root"] == (mask_root or default_sam3_mask_cache_root(cache_path.parent.parent, "promptda"))
        calls.append("publish")

    monkeypatch.setattr(app, "run_reconstruction", lambda *_a, **_k: pytest.fail("PromptDA cache must not run DA3"))
    monkeypatch.setattr(app, "run_sku_matching", match)
    monkeypatch.setattr(app, "run_dedup_sequence", lambda *_a, **_k: calls.append("dedup"))
    monkeypatch.setattr(web_viewer_export, "prepare_web_viewer_geometry", prepare)
    monkeypatch.setattr(web_viewer_export, "export_web_viewer_bundle", publish)
    summary = app.run_complete_pipeline(str(dataset), "3d", surfel_output_dir=tmp_path / "viewer", sam3_mask_cache_root=mask_root)
    assert calls == ["matching", "dedup", "publish"]
    assert summary["surfel"] is True


def test_promptda_pipeline_missing_scene_cache_is_an_explicit_error(monkeypatch, tmp_path):
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.match_backend, app.classifier_enabled = "promptda", False
    _write_enriched_detections(dataset)
    monkeypatch.setattr(app, "run_reconstruction", lambda *_a, **_k: pytest.fail("No reconstruction fallback"))
    with pytest.raises(FileNotFoundError, match=r"Missing PromptDA scene cache.*depths, confidences, cameras.json"):
        app.run_complete_pipeline(str(dataset), "3d")


@pytest.mark.parametrize("checkpoint_source", ["argument", "environment", "repository"])
def test_promptda_pipeline_builds_one_cache_from_raw_scanner_input(monkeypatch, tmp_path, checkpoint_source):
    from PIL import Image
    import torch

    monkeypatch.syspath_prepend(str(main.PROJECT_ROOT / "scripts/3d/scanner"))
    import candidates

    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.match_backend, app.classifier_enabled = "promptda", False
    _write_enriched_detections(dataset)
    image_dir = dataset / "images"
    for directory in ("depths", "confidences"):
        (dataset / directory).mkdir()
    matrix = [[5, 0, 3.5], [0, 5, 2.5], [0, 0, 1]]
    camera = {"intrinsics": matrix, "frames": {}}
    for frame in [10, 2]:
        pose = np.eye(4)
        pose[0, 3] = frame / 10
        camera["frames"][str(frame)] = {"extrinsics": pose.tolist()}
        Image.fromarray(np.full((6, 8, 3), frame, np.uint8)).save(image_dir / f"{frame}.jpg")
        Image.fromarray(np.full((3, 4), 1000 + frame, np.uint16)).save(dataset / "depths" / f"{frame}.png")
        Image.fromarray(np.full((3, 4), 2, np.uint8)).save(dataset / "confidences" / f"{frame}.png")
        (dataset / "detections_results" / f"{frame}.json").write_bytes(
            (dataset / "detections_results/0.json").read_bytes())
    (dataset / "detections_results/0.json").unlink()
    (dataset / "cameras.json").write_text(json.dumps(camera))
    cache_path = app.save_root / dataset.name / "promptda_cache/predictions.npz"
    repo = tmp_path / "models"
    monkeypatch.setenv("PROMPTDA_REPO", str(repo))
    environment_model = tmp_path / "environment.ckpt"
    if checkpoint_source == "repository":
        monkeypatch.delenv("PROMPTDA_MODEL_PATH", raising=False)
    else:
        monkeypatch.setenv("PROMPTDA_MODEL_PATH", str(environment_model))
    argument = str(tmp_path / "explicit.ckpt") if checkpoint_source == "argument" else None
    expected_model = (Path(argument) if argument else environment_model
                      if checkpoint_source == "environment" else repo / "checkpoints/vitl/model.ckpt")
    calls = []

    def load(name, checkpoint, device, checkout):
        assert (name, checkpoint, device, checkout) == ("promptda", expected_model, "cuda", repo)
        calls.append("load")
        return object()

    def predict(name, model, paths, sensor, device):
        assert [Path(path).stem for path in paths] == ["2", "10"]
        np.testing.assert_array_equal(sensor["w2c"][:, 0, 3], np.array([-.2, -1], np.float32))
        np.testing.assert_allclose(sensor["lidar_depth"][:, 0, 0], [1.002, 1.01])
        np.testing.assert_array_equal(sensor["lidar_confidence"][:, 0, 0], [2, 2])
        calls.append("predict")
        return dict(depth=np.full((2, 6, 8), 2.0, np.float32),
                    processed_images=np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths]),
                    intrinsics=sensor["intrinsics"], extrinsics=sensor["w2c"][:, :3],
                    frame_ids=sensor["frame_ids"], is_metric=np.array(1),
                    preprocess_method=np.array("promptda_resize"), preprocess_resolution=np.array(1008))

    def match(*args, **kwargs):
        assert kwargs["backend"] == "promptda"
        with np.load(cache_path, allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache["image_ids"], [2, 10])
            np.testing.assert_allclose(cache["extrinsic"][:, 0, 3], [-.2, -1])
            assert cache["world_points"].shape == (2, 6, 8, 3)
            assert cache["camera_source"].item() == "scanner"
            assert "scanner_depth_alignment" in cache
        calls.append("match")

    monkeypatch.setattr(candidates, "load_candidate", load)
    monkeypatch.setattr(candidates, "predict_candidate", predict)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("release"))
    monkeypatch.setattr(app, "run_sku_matching", match)
    monkeypatch.setattr(app, "run_dedup_sequence", lambda *_a, **_kw: None)
    app.run_complete_pipeline(str(dataset), "3d", model_path=argument)
    app.run_complete_pipeline(str(dataset), "3d", model_path=argument)
    assert calls == ["load", "predict", "release", "match", "match"]
    assert list(tmp_path.rglob("*.npz")) == [cache_path]


@pytest.mark.parametrize("mode", ["viewer-web", "ground-stack-area"])
def test_promptda_standalone_cli_forwards_backend_and_cache_selection(monkeypatch, tmp_path, mode):
    from src import da3_footprint_stage, web_viewer_export

    config = tmp_path / "config.yaml"
    config.write_text("{}\n")
    seen = {}

    def run(*_args, **kwargs):
        seen.update(kwargs)
        return dict(success=True, status="accepted", report_path="unused", value_m2=1.,
                    output_dir="unused", manifest_path="unused", point_count=1, thumbnail_count=0)

    monkeypatch.setattr(main, "_configure_logging_to_save_root", lambda _path: None)
    monkeypatch.setattr(web_viewer_export, "export_web_viewer_bundle", run)
    monkeypatch.setattr(da3_footprint_stage, "run_da3_footprint", run)
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--config", str(config), "--mode", mode,
                        "--dataset", str(tmp_path / "scan"), "--save_root", str(tmp_path / "out"),
                        "--match_backend", "promptda", "--viewer-web-output", str(tmp_path / "viewer")])
    main.main()
    if mode == "viewer-web":
        assert seen["backend"] == "PromptDA"
        assert seen["da3_cache_path"] == tmp_path / "out/scan/promptda_cache/predictions.npz"
        assert seen["sam3_mask_cache_root"] == tmp_path / "out/scan/sam3_mask_cache_promptda_sam31_pvs/v2"
    else:
        assert seen["backend"] == "promptda"


def _resolved_classification(sku_id: str) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "source": "personalcare",
        "project_id": 51,
        "status": "resolved",
        "sku_id": sku_id,
        "sku_name": f"SKU {sku_id}",
        "confidence": 0.9,
        "metadata": {
            "status": "master_data_pending",
            "manufacturer": None,
            "brand": None,
            "category": None,
            "object_kind": None,
        },
    }


def _write_enriched_detections(dataset: Path) -> None:
    (dataset / "detections_results" / "0.json").write_text(
        json.dumps(
            {
                "classes": {},
                "objects": [
                    {
                        "position": [0, 0, 4, 4],
                        "classification": _resolved_classification("100"),
                    },
                    {
                        "position": [4, 0, 8, 4],
                        "classification": _resolved_classification("101"),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def test_pipeline_external_classifier_uses_enriched_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """External enriched detections bypass local classification and feed dedup."""
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.classifier_enabled = False
    _write_enriched_detections(dataset)
    calls: list[str] = []
    monkeypatch.setattr(
        app,
        "run_personalcare_classification",
        lambda *_: pytest.fail("local classifier must not run"),
    )
    monkeypatch.setattr(
        app,
        "run_sku_matching",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_dedup_sequence",
        lambda *_args, **kwargs: calls.append(kwargs["detection_dir"])
        or {"success": True},
    )

    summary = app.run_complete_pipeline(str(dataset), algorithm="3d")

    assert summary["classification"] is True
    assert calls == [str(dataset / "detections_results")]


@pytest.mark.parametrize("reuse_cache", [False, True])
def test_pipeline_prepares_surfel_during_matching_and_publishes_after_dedup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reuse_cache: bool,
) -> None:
    from src import web_viewer_export

    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.classifier_enabled = False
    _write_enriched_detections(dataset)
    monkeypatch.setattr(main, "_is_reusable_da3_cache", lambda _path: reuse_cache)
    preparing = threading.Event()
    matching_done = threading.Event()
    calls = []
    prepared = object()

    def prepare(**kwargs):
        calls.append("prepare")
        assert kwargs["da3_cache_path"] == app.save_root / dataset.name / "da3_cache" / "predictions.npz"
        preparing.set()
        assert matching_done.wait(timeout=5), "preparation blocked matching"
        return prepared

    def match(*_args, **_kwargs):
        assert preparing.wait(timeout=5), "preparation was not submitted before matching"
        calls.append("matching")
        matching_done.set()

    def publish(**kwargs):
        assert calls[-1] == "dedup"
        assert kwargs["prepared"] is prepared
        assert kwargs["surfel_texture_edge"] == 1920
        assert kwargs["global_mapping_path"] == app.save_root / dataset.name / "dedup_detections" / "global_mapping.json"
        calls.append("publish")

    monkeypatch.setattr(web_viewer_export, "prepare_web_viewer_geometry", prepare)
    monkeypatch.setattr(web_viewer_export, "export_web_viewer_bundle", publish)
    monkeypatch.setattr(app, "run_reconstruction", lambda *_a, **_k: calls.append("reconstruct"))
    monkeypatch.setattr(app, "run_sku_matching", match)
    monkeypatch.setattr(app, "run_dedup_sequence", lambda *_a, **_k: calls.append("dedup"))
    monkeypatch.setattr(app, "run_accuracy_evaluation", lambda *_a, **_k: calls.append("evaluate"))

    summary = app.run_complete_pipeline(
        str(dataset), algorithm="3d", quiet_outputs=False,
        surfel_output_dir=tmp_path / "viewer",
    )

    assert summary["surfel"] is True
    assert calls == (["reconstruct"] if not reuse_cache else []) + [
        "prepare", "matching", "dedup", "publish", "evaluate",
    ]


@pytest.mark.parametrize("failure_stage", ["matching", "dedup", "prepare"])
def test_pipeline_surfel_failure_drains_worker_without_publishing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_stage: str,
) -> None:
    from src import web_viewer_export

    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.classifier_enabled = False
    _write_enriched_detections(dataset)
    preparing = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def prepare(**_kwargs):
        preparing.set()
        try:
            assert release.wait(timeout=5)
            if failure_stage == "prepare":
                raise RuntimeError("prepare failed")
            return object()
        finally:
            finished.set()

    def match(*_args, **_kwargs):
        assert preparing.wait(timeout=5)
        release.set()
        if failure_stage == "matching":
            raise RuntimeError("matching failed")

    def dedup(*_args, **_kwargs):
        if failure_stage == "dedup":
            raise RuntimeError("dedup failed")

    monkeypatch.setattr(web_viewer_export, "prepare_web_viewer_geometry", prepare)
    monkeypatch.setattr(web_viewer_export, "export_web_viewer_bundle", lambda **_k: pytest.fail("failed run published"))
    monkeypatch.setattr(app, "run_sku_matching", match)
    monkeypatch.setattr(app, "run_dedup_sequence", dedup)

    with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
        app.run_complete_pipeline(
            str(dataset), algorithm="3d", quiet_outputs=True,
            surfel_output_dir=tmp_path / "viewer",
        )
    assert finished.is_set()


def test_pipeline_cli_enables_early_surfel_export(monkeypatch, tmp_path):
    captured = {}
    dataset = tmp_path / "dataset"
    bundle = tmp_path / "surfel"
    masterdata = tmp_path / "skus.csv"

    def run(_self, dataset_path, algorithm, **kwargs):
        captured.update(dataset=dataset_path, algorithm=algorithm, **kwargs)

    monkeypatch.setattr(main.SKUDetectionMain, "run_complete_pipeline", run)
    monkeypatch.setattr(main.sys, "argv", [
        "main.py", "--mode", "pipeline", "--algorithm", "3d",
        "--dataset", str(dataset), "--save_root", str(tmp_path / "out"),
        "--viewer-web-output", str(bundle), "--surfel-texture-edge", "1024",
        "--viewer-web-sku-masterdata-csv", str(masterdata),
    ])
    main.main()
    assert captured["dataset"] == str(dataset)
    assert captured["algorithm"] == "3d"
    assert captured["surfel_output_dir"] == bundle
    assert captured["surfel_texture_edge"] == 1024
    assert captured["surfel_sku_masterdata_csv"] == masterdata


def test_external_classification_directory_rejects_invalid_object(
    tmp_path: Path,
) -> None:
    """A malformed later object cannot bypass external enriched-input validation."""
    dataset = tmp_path / "dataset"
    (dataset / "detections_results").mkdir(parents=True)
    _write_enriched_detections(dataset)
    invalid = json.loads(
        (dataset / "detections_results" / "0.json").read_text(encoding="utf-8")
    )
    invalid["objects"][1]["classification"]["confidence"] = 2.0
    (dataset / "detections_results" / "0.json").write_text(
        json.dumps(invalid), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="confidence"):
        main.validate_external_classification_directory(dataset)


def _published_classifier_payload(
    dataset: Path, output_root: Path, *, run_id: str = "123456789-4321"
) -> tuple[dict[str, object], Path, Path]:
    run_dir = (
        output_root
        / dataset.name
        / "personalcare_classification"
        / "runs"
        / run_id
    )
    detection_dir = run_dir / "detections"
    detection_dir.mkdir(parents=True)
    result_path = run_dir / "result.json"
    payload: dict[str, object] = {
        "success": True,
        "run_id": run_id,
        "detection_dir": str(detection_dir),
        "result_path": str(result_path),
        "frame_count": 1,
        "object_count": 2,
        "unavailable_count": 0,
    }
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    (run_dir.parents[1] / "CURRENT").write_text(
        json.dumps({"run_id": run_id, "complete": True}), encoding="utf-8"
    )
    return payload, detection_dir, result_path


def test_personalcare_classification_accepts_only_successful_json_with_existing_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A malformed, failed, or unpublished classifier stage cannot enter dedup."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    app = main.SKUDetectionMain()
    app.save_root = tmp_path / "Output"
    app.classifier_device = "cuda:7"
    payload, detection_dir, result_path = _published_classifier_payload(
        dataset, app.save_root
    )
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = app.run_personalcare_classification(str(dataset))

    assert result["success"] is True
    assert result["detection_dir"] == str(detection_dir)
    assert payload["result_path"] == str(result_path)
    assert captured["command"] == [
        "uv",
        "run",
        "--project",
        str(main.CLASSIFIER_ROOT),
        "python",
        str(main.CLASSIFIER_SCRIPT),
        "--dataset",
        str(dataset),
        "--output-root",
        str(app.save_root),
        "--device",
        "cuda:7",
    ]
    assert captured["kwargs"] == {
        "capture_output": True,
        "text": True,
        "check": False,
    }


@pytest.mark.parametrize(
    ("returncode", "payload", "make_detection_dir"),
    [
        (1, {"success": True}, False),
        (0, {"success": False}, False),
        (0, {"success": True, "detection_dir": "/missing"}, False),
    ],
)
def test_personalcare_classification_rejects_nonpublished_subprocess_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    returncode: int,
    payload: dict[str, object],
    make_detection_dir: bool,
) -> None:
    """Changing any subprocess success guard must block classified input."""
    detection_dir = tmp_path / "classified"
    if make_detection_dir:
        detection_dir.mkdir()
        payload["detection_dir"] = str(detection_dir)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=returncode,
            stdout=json.dumps(payload),
            stderr="classifier stderr",
        ),
    )

    with pytest.raises(RuntimeError):
        main.SKUDetectionMain().run_personalcare_classification(
            str(tmp_path / "dataset")
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda payload, _run_dir, _publication_root: payload.update(run_id="invalid"),
        lambda payload, run_dir, _publication_root: payload.update(
            detection_dir=str(run_dir.parent / "unrelated"),
        ),
        lambda payload, _run_dir, _publication_root: payload.update(extra="forbidden"),
        lambda payload, _run_dir, _publication_root: payload.update(frame_count=True),
        lambda payload, _run_dir, _publication_root: payload.pop("object_count"),
        lambda payload, run_dir, _publication_root: (run_dir / "result.json").write_text(
            json.dumps({**payload, "object_count": 99}), encoding="utf-8"
        ),
        lambda _payload, _run_dir, publication_root: (publication_root / "CURRENT").write_text(
            json.dumps({"run_id": "123456789-4321", "complete": False}),
            encoding="utf-8",
        ),
    ],
)
def test_personalcare_classification_rejects_unbound_publication_payloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation
) -> None:
    """Any stale, incomplete, or mismatched Task2 publication must be rejected."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    output_root = tmp_path / "Output"
    payload, _detection_dir, _result_path = _published_classifier_payload(
        dataset, output_root
    )
    run_dir = output_root / dataset.name / "personalcare_classification" / "runs" / payload["run_id"]
    publication_root = run_dir.parents[1]
    (run_dir.parent / "unrelated").mkdir()
    mutation(payload, run_dir, publication_root)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr="classifier stderr"
        ),
    )
    app = main.SKUDetectionMain()
    app.save_root = output_root

    with pytest.raises(RuntimeError):
        app.run_personalcare_classification(str(dataset))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda payload, run_dir, _publication_root: (run_dir / "result.json").write_text(
            json.dumps({**payload, "frame_count": True}), encoding="utf-8"
        ),
        lambda payload, run_dir, _publication_root: (run_dir / "result.json").write_text(
            json.dumps({**payload, "extra": "forbidden"}), encoding="utf-8"
        ),
        lambda _payload, _run_dir, publication_root: (publication_root / "CURRENT").write_text(
            json.dumps({"run_id": "123456789-4321", "complete": 1}),
            encoding="utf-8",
        ),
        lambda _payload, _run_dir, publication_root: (publication_root / "CURRENT").write_text(
            json.dumps(
                {"run_id": "123456789-4321", "complete": True, "extra": 1}
            ),
            encoding="utf-8",
        ),
    ],
)
def test_personalcare_classification_rejects_type_confused_publication_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation
) -> None:
    """Task2 disk records must satisfy the same exact typed contract as stdout."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    output_root = tmp_path / "Output"
    payload, _detection_dir, _result_path = _published_classifier_payload(
        dataset, output_root
    )
    run_dir = (
        output_root
        / dataset.name
        / "personalcare_classification"
        / "runs"
        / "123456789-4321"
    )
    mutation(payload, run_dir, run_dir.parents[1])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr="classifier stderr"
        ),
    )
    app = main.SKUDetectionMain()
    app.save_root = output_root

    with pytest.raises(RuntimeError):
        app.run_personalcare_classification(str(dataset))


def test_personalcare_classification_rejects_nonunique_json_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Accepting an additional JSON value would make the subprocess boundary ambiguous."""
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout='{"success": true}\n{"success": true}',
            stderr="classifier stderr",
        ),
    )

    with pytest.raises(json.JSONDecodeError):
        main.SKUDetectionMain().run_personalcare_classification(
            str(tmp_path / "dataset")
        )


def test_run_dedup_sequence_forwards_the_classified_directory_to_task3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Dropping the explicit Task 3 argument would regress classified global output."""
    from src import deduplicate_detections

    dataset = tmp_path / "dataset"
    classified = tmp_path / "classified"
    dataset.mkdir()
    classified.mkdir()
    app = main.SKUDetectionMain()
    app.save_root = tmp_path / "Output"
    captured: dict[str, object] = {}

    def fake_deduplicate(paths, **kwargs):
        captured["paths"] = paths
        captured["detections_dir"] = kwargs["detections_dir"]
        return {}

    monkeypatch.setattr(deduplicate_detections, "deduplicate_sequence", fake_deduplicate)

    result = app.run_dedup_sequence(
        str(dataset), algorithm="3d", backend="da3", detection_dir=classified
    )

    assert result["success"] is True
    assert captured["paths"].detections_dir == classified
    assert captured["detections_dir"] == classified


def test_matching_failure_joins_classification_and_stops_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A matching failure must preserve classification evidence but stop later stages."""
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def classify(_dataset: str) -> dict[str, object]:
        started.set()
        assert release.wait(timeout=2)
        calls.append("classification_done")
        return {"success": True, "detection_dir": str(tmp_path / "classified")}

    def matching(*_args, **_kwargs):
        assert started.wait(timeout=2)
        calls.append("matching_failed")
        release.set()
        raise RuntimeError("matching failed")

    monkeypatch.setattr(app, "run_personalcare_classification", classify)
    monkeypatch.setattr(app, "run_sku_matching", matching)
    monkeypatch.setattr(
        app,
        "run_improved_sku_analysis",
        lambda *_args, **_kwargs: calls.append("analysis") or {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_dedup_sequence",
        lambda *_args, **_kwargs: calls.append("dedup") or {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_accuracy_evaluation",
        lambda *_args, **_kwargs: calls.append("accuracy") or {"success": True},
    )

    with pytest.raises(RuntimeError, match="matching failed"):
        app.run_complete_pipeline(str(dataset), algorithm="3d")

    assert calls.index("matching_failed") < calls.index("classification_done")
    assert calls == ["matching_failed", "classification_done"]


def test_pipeline_exception_waits_for_classifier_shutdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An exception before join must still wait for the classifier executor."""
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    finished = threading.Event()
    shutdown_waits: list[bool] = []
    real_executor = main.ThreadPoolExecutor

    class TrackingExecutor:
        def __init__(self, *args, **kwargs) -> None:
            self._executor = real_executor(*args, **kwargs)

        def submit(self, *args, **kwargs):
            return self._executor.submit(*args, **kwargs)

        def shutdown(self, *, wait: bool) -> None:
            shutdown_waits.append(wait)
            self._executor.shutdown(wait=wait)

    def classify(_dataset: str) -> dict[str, object]:
        time.sleep(0.05)
        finished.set()
        return {"success": True, "detection_dir": str(tmp_path / "classified")}

    monkeypatch.setattr(main, "ThreadPoolExecutor", TrackingExecutor)
    monkeypatch.setattr(app, "run_personalcare_classification", classify)
    monkeypatch.setattr(
        app,
        "run_detection_visualization",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("viz failed")),
    )

    with pytest.raises(RuntimeError, match="viz failed"):
        app.run_complete_pipeline(str(dataset), algorithm="3d", quiet_outputs=False)

    assert finished.is_set()
    assert shutdown_waits == [True]


def test_pipeline_submit_exception_still_shuts_down_executor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Submitting the classifier is inside the executor lifetime boundary."""
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    shutdown_waits: list[bool] = []

    class SubmitRaisesExecutor:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def submit(self, *_args, **_kwargs):
            raise RuntimeError("submit failed")

        def shutdown(self, *, wait: bool) -> None:
            shutdown_waits.append(wait)

    monkeypatch.setattr(main, "ThreadPoolExecutor", SubmitRaisesExecutor)

    with pytest.raises(RuntimeError, match="submit failed"):
        app.run_complete_pipeline(str(dataset), algorithm="3d")

    assert shutdown_waits == [True]


def test_pipeline_cli_defaults_classifier_device_to_cuda_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing the explicit device option would silently change CUDA ownership."""
    captured: dict[str, object] = {}

    class FakeApp:
        def __init__(self) -> None:
            self.default_dataset = ""
            self.save_root = None
            self.match_backend = ""
            self.classifier_device = ""
            self.config_path = None

        def run_complete_pipeline(self, *_args, **_kwargs) -> None:
            captured["classifier_device"] = self.classifier_device

    monkeypatch.setattr(main, "SKUDetectionMain", FakeApp)
    monkeypatch.setattr(main, "_configure_logging_to_save_root", lambda _path: None)
    monkeypatch.setattr(
        main.sys,
        "argv",
        ["main.py", "--mode", "pipeline"],
    )

    main.main()

    assert captured["classifier_device"] == "cuda:0"


def test_reconstruction_cli_rejects_retired_vggt(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        main.sys,
        "argv",
        ["main.py", "--mode", "reconstruct", "--recon_backend", "vggt"],
    )

    with pytest.raises(SystemExit) as exc:
        main.main()

    assert exc.value.code == 2
    assert "invalid choice: 'vggt'" in capsys.readouterr().err


def test_reconstruction_cli_defaults_to_da3_without_yaml_backend(
    monkeypatch, tmp_path
) -> None:
    config = tmp_path / "empty.yaml"
    config.write_text("{}\n", encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(main, "_configure_logging_to_save_root", lambda _path: None)
    monkeypatch.setattr(
        main.SKUDetectionMain,
        "run_reconstruction",
        lambda _self, _dataset, **kwargs: calls.append(kwargs["backend"]),
    )
    monkeypatch.setattr(
        main.sys,
        "argv",
        ["main.py", "--config", str(config), "--mode", "reconstruct"],
    )

    main.main()

    assert calls == ["da3"]


def test_point_tracking_cli_preserves_vggt_matching(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(main, "_configure_logging_to_save_root", lambda _path: None)
    monkeypatch.setattr(
        main.SKUDetectionMain,
        "run_concise_pipeline",
        lambda self, _dataset, algorithm, **_kwargs: calls.append(
            (self.match_backend, algorithm)
        ),
    )
    monkeypatch.setattr(
        main.sys,
        "argv",
        [
            "main.py", "--mode", "concise", "--algorithm", "point_tracking",
            "--match_backend", "vggt",
        ],
    )

    main.main()

    assert calls == [("vggt", "point_tracking")]


def test_programmatic_reconstruction_defaults_to_registered_da3(
    monkeypatch, tmp_path
) -> None:
    import src

    calls: list[str] = []

    class FakeReconstructor:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def reconstruct_from_directory(self, **kwargs):
            return Path(kwargs["output_path"])

    def get_reconstructor(backend):
        calls.append(backend)
        return FakeReconstructor

    monkeypatch.setattr(src, "get_reconstructor", get_reconstructor)
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
    app = main.SKUDetectionMain()
    app.save_root = tmp_path / "Output"

    result = app.run_reconstruction(str(dataset))

    assert calls == ["da3"]
    assert result["success"] is True
    assert Path(result["details"]["output_file"]) == (
        app.save_root / "dataset" / "da3_cache" / "reconstruction_da3.glb"
    )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["main.py", "--mode", "pipeline"], True),
        (["main.py", "--mode", "pipeline", "--no-classifier"], False),
    ],
)
def test_pipeline_cli_can_disable_classifier(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: bool
) -> None:
    """Pipeline CLI preserves local classification by default and can disable it."""
    captured: dict[str, object] = {}

    class FakeApp:
        def __init__(self) -> None:
            self.default_dataset = ""
            self.save_root = None
            self.match_backend = ""
            self.classifier_device = ""
            self.classifier_enabled: bool | None = None
            self.config_path = None

        def run_complete_pipeline(self, *_args, **_kwargs) -> None:
            captured["classifier_enabled"] = self.classifier_enabled

    monkeypatch.setattr(main, "SKUDetectionMain", FakeApp)
    monkeypatch.setattr(main, "_configure_logging_to_save_root", lambda _path: None)
    monkeypatch.setattr(main.sys, "argv", argv)

    main.main()

    assert captured["classifier_enabled"] is expected


def test_pipeline_joins_classification_only_before_dedup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Dedup must observe the completed classified copy, never the in-flight run."""
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    entered = threading.Event()
    release = threading.Event()
    classified = tmp_path / "classified"
    calls: list[str] = []

    def classify(_dataset: str) -> dict[str, object]:
        entered.set()
        assert release.wait(timeout=2)
        calls.append("classification_done")
        return {"success": True, "detection_dir": str(classified)}

    def reconstruct(*_args, **_kwargs):
        assert entered.wait(timeout=2)
        return {"success": True}

    def matching(*_args, **_kwargs):
        release.set()
        calls.append("matching_done")
        return {"success": True}

    monkeypatch.setattr(app, "run_personalcare_classification", classify)
    monkeypatch.setattr(app, "run_reconstruction", reconstruct)
    monkeypatch.setattr(app, "run_sku_matching", matching)
    monkeypatch.setattr(
        app,
        "run_dedup_sequence",
        lambda *_args, **kwargs: calls.append(f"dedup:{kwargs['detection_dir']}")
        or {"success": True},
    )

    summary = app.run_complete_pipeline(str(dataset), algorithm="3d")

    assert summary["classification"] is True
    assert calls.index("classification_done") < calls.index(f"dedup:{classified}")
    assert calls.index("matching_done") < calls.index(f"dedup:{classified}")


def test_classification_failure_stops_before_dedup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed classifier retains core artifacts but blocks global publication."""
    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(
        app,
        "run_personalcare_classification",
        lambda _path: (_ for _ in ()).throw(RuntimeError("model failed")),
    )
    monkeypatch.setattr(
        app,
        "run_sku_matching",
        lambda *_args, **_kwargs: calls.append("matching") or {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_dedup_sequence",
        lambda *_args, **_kwargs: calls.append("dedup") or {"success": True},
    )

    with pytest.raises(RuntimeError, match="model failed"):
        app.run_complete_pipeline(str(dataset), algorithm="3d")
    assert calls == ["matching"]


def test_accuracy_evaluation_invokes_da3_report_for_the_current_save_root(
    monkeypatch, tmp_path: Path
) -> None:
    dataset = tmp_path / "datasets" / "sample"
    output_root = tmp_path / "runtime-output"
    (output_root / dataset.name / "output_3dmapping_da3").mkdir(parents=True)
    app = main.SKUDetectionMain()
    app.save_root = output_root
    captured: dict[str, object] = {}

    def fake_run(*args, **kwargs):
        captured["args"] = args[0]
        captured["cwd"] = kwargs["cwd"]
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = app.run_accuracy_evaluation(str(dataset), backend="da3")

    script = (
        main.PROJECT_ROOT
        / "scripts"
        / "3d"
        / "evaluation"
        / "accuracy_evaluation.sh"
    )
    assert result["success"] is True
    assert captured["args"] == [
        "bash",
        str(script),
        dataset.name,
        "--backend",
        "da3",
        "--save-root",
        str(output_root),
    ]
    assert captured["cwd"] == str(main.PROJECT_ROOT)


@pytest.mark.parametrize("resolution,reuse", [(504, True), (896, False), (None, False)])
def test_da3_pipeline_reuses_only_metric_schema_v3_predictions_cache(
    monkeypatch, tmp_path: Path, resolution, reuse
) -> None:
    dataset = tmp_path / "datasets" / "sample"
    output_root = tmp_path / "runtime-output"
    cache_path = output_root / dataset.name / "da3_cache" / "predictions.npz"
    cache_path.parent.mkdir(parents=True)
    np.savez_compressed(
        cache_path,
        cache_schema_version=np.asarray(3, dtype=np.int32),
        is_metric=np.asarray(1, dtype=np.int32),
        preprocess_method=np.asarray("upper_bound_resize"),
        source_image_sizes=np.asarray([[504, 504]], dtype=np.int32),
        **({"preprocess_resolution": np.asarray(resolution, dtype=np.int32)} if resolution is not None else {}),
    )
    app = main.SKUDetectionMain()
    app.save_root = output_root
    app.match_backend = "da3"
    calls: list[str] = []

    monkeypatch.setattr(app, "validate_dataset", lambda _path: True)
    monkeypatch.setattr(
        app,
        "run_reconstruction",
        lambda *_args, **_kwargs: calls.append("reconstruct") or {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_detection_visualization",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_sku_matching",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_improved_sku_analysis",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_dedup_sequence",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        app,
        "run_personalcare_classification",
        lambda _path: {"success": True, "detection_dir": str(tmp_path / "classified")},
    )
    monkeypatch.setattr(
        app,
        "run_accuracy_evaluation",
        lambda *_args, **_kwargs: {"success": True},
    )

    summary = app.run_complete_pipeline(str(dataset), algorithm="3d")

    assert calls == ([] if reuse else ["reconstruct"])
    assert summary["reconstruction"] is True


def test_inference_main_accepts_explicit_argv(monkeypatch, tmp_path: Path) -> None:
    """Embedding inference must not require callers to mutate process argv."""
    images = tmp_path / "images"
    detections = tmp_path / "detections"
    images.mkdir()
    detections.mkdir()
    observed: list[int] = []

    def fake_3d(args):
        observed.append(args.reference_idx)
        return {}

    monkeypatch.setattr(inference, "run_3d_mapping", fake_3d)

    inference.main(
        [
            "--image_folder",
            str(images),
            "--detection_dir",
            str(detections),
            "--reference_idx",
            "7",
            "--device",
            "cpu",
        ]
    )

    assert observed == [7]


def test_parallel_refs_keep_explicit_reference_argv_serialized(
    monkeypatch, tmp_path: Path
) -> None:
    """parallel_refs schedules work but serializes global-RNG matching calls."""
    dataset = tmp_path / "datasets" / "sample"
    images = dataset / "images"
    detections = dataset / "detections_results"
    images.mkdir(parents=True)
    detections.mkdir()
    for frame_id in (0, 1):
        (images / f"{frame_id}.JPG").write_bytes(b"not-read-by-fake-match")
        (detections / f"{frame_id}.json").write_text(
            json.dumps({"objects": [{"position": [0, 0, 4, 4]}]})
        )

    app = main.SKUDetectionMain()
    output_root = tmp_path / "runtime-output"
    app.save_root = output_root
    active = 0
    max_active = 0
    guard = threading.Lock()
    observed: list[tuple[int, str]] = []

    def fake_3d(args):
        nonlocal active, max_active
        config = inference.create_config_from_args(args, "3d_mapping")
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            observed.append((args.reference_idx, config.output_dir))
            active -= 1
        return {}

    monkeypatch.setattr(inference, "run_3d_mapping", fake_3d)

    result = app.run_sku_matching(
        str(dataset),
        algorithm="3d",
        max_images=2,
        device="cpu",
        batch_all_refs=True,
        backend="da3",
        parallel_refs=2,
    )

    assert result["success"] is True
    assert max_active == 1
    assert sorted(observed) == [
        (0, str(output_root / dataset.name / "output_3dmapping_da3" / "0")),
        (1, str(output_root / dataset.name / "output_3dmapping_da3" / "1")),
    ]


def test_batch_matching_serial_failure_stops_next_reference(
    monkeypatch, tmp_path: Path
) -> None:
    """A failed first reference must stop the serial batch."""
    dataset = tmp_path / "datasets" / "sample"
    detections = dataset / "detections_results"
    detections.mkdir(parents=True)
    app = main.SKUDetectionMain()
    calls: list[int] = []

    monkeypatch.setattr(
        "utils.data_utils.load_detections",
        lambda *_args, **_kwargs: [(17, {}), (23, {})],
    )

    def fake_single(*_args, **_kwargs):
        reference_idx = _args[2]
        calls.append(reference_idx)
        if reference_idx == 0:
            raise RuntimeError("reference mask failed")
        return {"success": True}

    monkeypatch.setattr(app, "_run_single_matching", fake_single)

    with pytest.raises(RuntimeError, match="reference mask failed"):
        app.run_sku_matching(str(dataset), batch_all_refs=True, parallel_refs=1)
    assert calls == [0]


def test_serial_batch_matching_propagates_exception_without_continuing(
    monkeypatch, tmp_path: Path
) -> None:
    """A direct serial exception aborts subsequent references."""
    dataset = tmp_path / "datasets" / "sample"
    detections = dataset / "detections_results"
    detections.mkdir(parents=True)
    app = main.SKUDetectionMain()
    completed: list[int] = []

    monkeypatch.setattr(
        "utils.data_utils.load_detections",
        lambda *_args, **_kwargs: [(17, {}), (23, {}), (31, {})],
    )

    def fake_single(*_args, **_kwargs):
        reference_idx = _args[2]
        if reference_idx == 1:
            raise RuntimeError("serial worker exploded")
        completed.append(reference_idx)
        return {"success": True}

    monkeypatch.setattr(app, "_run_single_matching", fake_single)

    with pytest.raises(RuntimeError, match="serial worker exploded"):
        app.run_sku_matching(str(dataset), batch_all_refs=True, parallel_refs=1)
    assert completed == [0]


def test_parallel_batch_matching_propagates_future_exceptions(
    monkeypatch, tmp_path: Path
) -> None:
    """A failed future propagates after executor cleanup."""
    dataset = tmp_path / "datasets" / "sample"
    detections = dataset / "detections_results"
    detections.mkdir(parents=True)
    app = main.SKUDetectionMain()
    completed: list[int] = []

    monkeypatch.setattr(
        "utils.data_utils.load_detections",
        lambda *_args, **_kwargs: [(17, {}), (23, {}), (31, {})],
    )

    def fake_single(*_args, **_kwargs):
        reference_idx = _args[2]
        if reference_idx == 0:
            raise RuntimeError("reference mask failed")
        if reference_idx == 1:
            raise RuntimeError("worker exploded")
        completed.append(reference_idx)
        return {"success": True}

    monkeypatch.setattr(app, "_run_single_matching", fake_single)

    with pytest.raises(RuntimeError, match="(reference mask failed|worker exploded)"):
        app.run_sku_matching(str(dataset), batch_all_refs=True, parallel_refs=2)


def test_complete_pipeline_matching_failure_stops_later_publication(
    monkeypatch, tmp_path: Path
) -> None:
    """A matching failure is terminal after classifier join."""
    dataset = tmp_path / "datasets" / "sample"
    (dataset / "images").mkdir(parents=True)
    (dataset / "detections_results").mkdir()
    app = main.SKUDetectionMain()

    monkeypatch.setattr(app, "validate_dataset", lambda _path: True)
    monkeypatch.setattr(
        app, "run_detection_visualization", lambda *_args, **_kwargs: {"success": True}
    )
    monkeypatch.setattr(
        app,
        "run_sku_matching",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("matching failed")),
    )
    monkeypatch.setattr(
        app, "run_improved_sku_analysis", lambda *_args, **_kwargs: pytest.fail("analysis after matching failure")
    )
    monkeypatch.setattr(
        app, "run_dedup_sequence", lambda *_args, **_kwargs: pytest.fail("dedup after matching failure")
    )
    monkeypatch.setattr(
        app,
        "run_personalcare_classification",
        lambda _path: {"success": True, "detection_dir": str(tmp_path / "classified")},
    )
    monkeypatch.setattr(
        app, "run_accuracy_evaluation", lambda *_args, **_kwargs: pytest.fail("accuracy after matching failure")
    )

    with pytest.raises(RuntimeError, match="matching failed"):
        app.run_complete_pipeline(str(dataset), algorithm="point_tracking")


def test_root_parallel_refs_publish_real_complete_frame_cache(
    monkeypatch, tmp_path: Path
) -> None:
    """The root scheduler serializes real producer/cache calls for every frame."""
    from PIL import Image

    from utils.data_utils import extract_bboxes_from_detections, load_detections
    from utils.config import default_sam3_mask_cache_root
    from utils.sam3_mask_cache import FrameMaskCacheError, load_complete_frame_masks
    from utils import sam3_utils
    from utils.transforms import DA3ImageTransform

    dataset = tmp_path / "datasets" / "sample"
    images = dataset / "images"
    detections_dir = dataset / "detections_results"
    images.mkdir(parents=True)
    detections_dir.mkdir()
    frames = [
        {"objects": [{"position": [0.0, 0.0, 4.0, 4.0]}]},
        {"objects": [{"position": [4.0, 0.0, 5.0, 1.0]}]},
        {"objects": []},
    ]
    for frame_id, frame in enumerate(frames):
        Image.new("RGB", (8, 6)).save(images / f"{frame_id}.JPG")
        (detections_dir / f"{frame_id}.json").write_text(json.dumps(frame))
    config_path = tmp_path / "matching.yaml"
    config_path.write_text(
        "inference:\n"
        "  enable_sam3_mask_sampling: true\n"
        "  sam3_checkpoint_path: unused-by-test.pt\n"
    )

    active = 0
    max_active = 0
    guard = threading.Lock()
    records: list[tuple[int, str, list[str]]] = []
    producer_calls: list[list[list[float]]] = []

    def cache_bound_transform(frame_id: int) -> DA3ImageTransform:
        transform = DA3ImageTransform(8, 6, 4, 3)
        transform.bind_da3_cache_geometry(
            np.asarray([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]), (3, 4)
        )
        transform.image_id = frame_id
        return transform

    def fake_pvs(*, bboxes_xyxy, **_kwargs):
        producer_calls.append(bboxes_xyxy)
        return [np.ones((3, 4), dtype=bool) for _ in bboxes_xyxy]

    monkeypatch.setattr(sam3_utils, "sam31_masks_from_bboxes", fake_pvs)

    class FakeSystem:
        def __init__(self, config):
            self.config = config

        def process_images(
            self, image_folder, detection_dir, reference_image_idx, max_images
        ):
            nonlocal active, max_active
            image_paths = [str(images / f"{frame_id}.JPG") for frame_id in range(3)]
            detections = load_detections(detection_dir)
            transforms = []
            for frame_id in range(3):
                transforms.append(cache_bound_transform(frame_id))
            events: list[str] = []
            with guard:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.03)
            try:
                for frame_id, frame in enumerate(detections):
                    request = sam3_utils._processed_frame_request(
                        cache_root=Path(self.config.sam3_mask_cache_root),
                        image_path=Path(image_paths[frame_id]),
                        image_id=frame_id,
                        frame_detections=frame["objects"],
                        transform=transforms[frame_id],
                    )
                    try:
                        load_complete_frame_masks(request)
                        events.append("hit")
                    except FrameMaskCacheError:
                        events.append("miss")
                    ref_bboxes = extract_bboxes_from_detections(
                        detections, frame_id, self.config
                    )
                    sam3_utils.get_pvs_masks_for_reference(
                        self.config,
                        image_path=Path(image_paths[frame_id]),
                        image_id=frame_id,
                        frame_detections=frame["objects"],
                        matching_object_ids=[
                            int(bbox["object_id"]) for bbox in ref_bboxes
                        ],
                        transform=transforms[frame_id],
                    )
                records.append(
                    (reference_image_idx, self.config.output_dir, events)
                )
                return {}
            finally:
                with guard:
                    active -= 1

        def cleanup(self):
            return None

    monkeypatch.setattr(inference, "SKUMatchingSystem", FakeSystem)
    global_argv = ["pytest-sentinel"]
    monkeypatch.setattr(main.sys, "argv", global_argv)
    app = main.SKUDetectionMain()
    output_root = tmp_path / "runtime-output"
    app.save_root = output_root
    app.config_path = config_path

    result = app.run_sku_matching(
        str(dataset),
        algorithm="3d",
        max_images=3,
        device="cpu",
        batch_all_refs=True,
        backend="da3",
        parallel_refs=2,
    )

    assert result["success"] is True
    assert main.sys.argv is global_argv
    assert max_active == 1
    assert sorted((reference_idx, output_dir) for reference_idx, output_dir, _ in records) == [
        (0, str(output_root / dataset.name / "output_3dmapping_da3" / "0")),
        (1, str(output_root / dataset.name / "output_3dmapping_da3" / "1")),
        (2, str(output_root / dataset.name / "output_3dmapping_da3" / "2")),
    ]
    event_sequences = [events for _reference_idx, _output_dir, events in records]
    assert event_sequences.count(["miss", "miss", "miss"]) == 1
    assert event_sequences.count(["hit", "hit", "hit"]) == 2
    assert len(producer_calls) == 2
    for frame_id, frame in enumerate(frames):
        transform = cache_bound_transform(frame_id)
        request = sam3_utils._processed_frame_request(
            cache_root=default_sam3_mask_cache_root(output_root / dataset.name),
            image_path=images / f"{frame_id}.JPG",
            image_id=frame_id,
            frame_detections=frame["objects"],
            transform=transform,
        )
        assert set(load_complete_frame_masks(request).masks_by_object_id) == set(
            range(len(frame["objects"]))
        )


def test_pipeline_passes_display_selection_to_export_after_dedup(monkeypatch, tmp_path):
    from src import web_viewer_export

    app, dataset = _pipeline_fixture(monkeypatch, tmp_path)
    app.classifier_enabled = False
    _write_enriched_detections(dataset)
    target = tmp_path / "display.json"
    target.write_text(json.dumps({"views": [
        {"image_id": 0, "target": [0, 0, 500, 600], "exclude": [[400, 0, 500, 600]]},
    ]}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(app, "run_sku_matching", lambda *_a, **_k: calls.append("matching"))
    monkeypatch.setattr(app, "run_dedup_sequence", lambda *_a, **_k: calls.append("dedup"))
    monkeypatch.setattr(web_viewer_export, "prepare_web_viewer_geometry", lambda **_: None)

    def publish(**kwargs):
        assert calls == ["matching", "dedup"]
        assert kwargs["display_target"][0].exclude == ((400., 0., 500., 600.),)
        return {"display_footprint": {"status": "needs_review", "area_m2": None}}

    monkeypatch.setattr(web_viewer_export, "export_web_viewer_bundle", publish)
    result = app.run_complete_pipeline(
        str(dataset), "3d", surfel_output_dir=tmp_path / "viewer", display_target_path=target,
    )
    assert result["surfel"] is True
    assert result["display_footprint"] is False
