"""Project-owned shell entrypoints keep their paths rooted at this checkout."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_legacy_batch_operations_use_the_root_layout() -> None:
    batch = (REPOSITORY_ROOT / "scripts/3d/ops/batch.sh").read_text()
    launcher = (REPOSITORY_ROOT / "scripts/3d/ops/k.sh").read_text()

    assert 'PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"' in batch
    assert 'IMAGE_FOLDER="$PROJECT_ROOT/imdata/$FLOOR_DISPLAY/images"' in batch
    assert "utils/process_image_orientation.py" in batch
    assert "src/inference.py" in batch
    assert "../imdata" not in batch
    assert 'bash "$SCRIPT_DIR/batch.sh"' in launcher
    assert "code/" not in batch + launcher


def test_accuracy_all_uses_the_root_annotation_and_runtime_output() -> None:
    script = (
        REPOSITORY_ROOT / "scripts/3d/evaluation/batch_accuracy_evaluation_all.sh"
    ).read_text()

    assert 'ACCURACY_SCRIPT="$PROJECT_ROOT/src/accuracy_annotation.py"' in script
    assert 'uv run python "$ACCURACY_SCRIPT"' in script
    assert '结果目录: $PROJECT_ROOT/Output/$FD/' in script
    assert '["da3"]="output_3dmapping_da3:accuracy_evaluation_da3:3D Mapping (DA3)"' in script
    assert "for algo_type in pt vggt pi3 da3; do" in script
    assert "code/Output" not in script


def test_accuracy_defaults_and_ignored_local_references_use_current_layout() -> None:
    accuracy = (
        REPOSITORY_ROOT / "scripts/3d/evaluation/accuracy_evaluation.sh"
    ).read_text()
    batch = (
        REPOSITORY_ROOT / "scripts/3d/evaluation/batch_accuracy_evaluation.sh"
    ).read_text()
    ignore = (REPOSITORY_ROOT / ".gitignore").read_text()

    assert 'DATA_ROOT="${SAVE_ROOT:-$PROJECT_ROOT/Output}"' in accuracy
    assert 'DATA_ROOT="${SAVE_ROOT:-$PROJECT_ROOT/Output}"' in batch
    assert 'SUMMARY_DIR="$DATA_ROOT/batch_accuracy_results_${BACKEND}"' in batch
    assert "legacy/" in ignore
    assert "knowledge/" in ignore


def test_video_default_and_viewer_artifacts_are_root_layout_safe() -> None:
    video_script = (REPOSITORY_ROOT / "modules/video_to_dedup/run.sh").read_text()
    viewer_ignore = (REPOSITORY_ROOT / "modules/viewer_web/.gitignore").read_text()

    assert 'VIDEO_ARG="${1:-$REPO_DIR/small_fd_video/video-test/6-1.mp4}"' in video_script
    assert "public/data/CURRENT" in viewer_ignore


MAPPING_ROOT = REPOSITORY_ROOT / "services/mapping"


def test_mapping_images_use_the_same_server_package() -> None:
    full_recipe = (MAPPING_ROOT / "Dockerfile").read_text()
    update_recipe = (MAPPING_ROOT / "Dockerfile.code-update").read_text()
    full_build = (MAPPING_ROOT / "build.sh").read_text()

    for recipe in (full_recipe, update_recipe):
        assert '"services.mapping.api:app"' in recipe
        assert '"--workers", "1"' in recipe
    assert "COPY --from=app services /app/services" in full_recipe
    assert "COPY --from=app / /app/" in update_recipe
    for context in ("venv", "da3_model", "promptda_model", "sam3_checkpoint"):
        assert f"COPY --from={context} " in full_recipe
        assert f"--build-context {context}=" in full_build
    assert 'from=system_debs,target=/tmp/system-debs,ro' in full_recipe
    assert "dpkg -i /tmp/system-debs/*.deb" in full_recipe
    assert "apt-get" not in full_recipe
    assert '--build-context system_debs="$SYSTEM_DEB_DIR"' in full_build
    assert '$DEPENDENCY_CONTEXT:/workspace:ro' in full_build
    assert '$OPENCV_WHEEL_DIR:/workspace/docker/wheels:ro' in full_build
    assert "--frozen --offline --no-dev --no-install-project" in full_build


def test_mapping_code_update_assembles_product_only_context(tmp_path: Path) -> None:
    """Inspect the context passed to BuildKit without invoking a Docker daemon."""
    promptda = tmp_path / "PromptDA"
    for name in (
        "LICENSE",
        "promptda/promptda.py",
        "promptda/model/dpt.py",
        "promptda/utils/logger.py",
        "torchhub/facebookresearch_dinov2_main/hubconf.py",
        "torchhub/facebookresearch_dinov2_main/vision_transformer.py",
        "torchhub/facebookresearch_dinov2_main/LICENSE",
        "torchhub/facebookresearch_dinov2_main/dinov2/__init__.py",
        "torchhub/facebookresearch_dinov2_main/dinov2/layers/__init__.py",
    ):
        path = promptda / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    fake_docker = tmp_path / "docker"
    args_log = tmp_path / "docker-args.txt"
    fake_docker.write_text(
        """#!/usr/bin/env bash
set -euo pipefail

case "$1" in
    image) test "$2" = inspect ;;
    build)
        printf '%s\n' "$@" > "$DOCKER_ARGS_LOG"
        for arg in "$@"; do
            case "$arg" in app=*) app="${arg#app=}" ;; esac
        done
        test -f "$app/main.py"
        test -f "$app/src/promptda_cache.py"
        test -f "$app/scripts/3d/scanner/frame_metadata.py"
        test -f "$app/services/mapping/api.py"
        test -f "$app/services/mapping/processor.py"
        test -f "$app/PromptDA/torchhub/facebookresearch_dinov2_main/hubconf.py"
        for local_data in .env Output modules fd-videos runtime services/mapping/.env.example; do
            test ! -e "$app/$local_data"
        done
        test ! -e "$app/sam31/sam3/perflib/tests"
        ;;
    *) exit 1 ;;
esac
"""
    )
    fake_docker.chmod(0o755)
    subprocess.run(
        ["bash", str(MAPPING_ROOT / "build_code_update.sh")],
        check=True,
        cwd=tmp_path,
        env=os.environ | {
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "TMPDIR": str(tmp_path),
            "PROMPTDA_SOURCE_DIR": str(promptda),
            "BASE_IMAGE": "global-id-mapping:reference",
            "IMAGE_TAG": "global-id-mapping:layout-smoke",
            "DOCKER_ARGS_LOG": str(args_log),
        },
        text=True,
        capture_output=True,
    )

    docker_args = args_log.read_text().splitlines()
    assert "--network=none" in docker_args
    assert "--pull=false" in docker_args
    assert "BASE_IMAGE=global-id-mapping:reference" in docker_args
    assert "global-id-mapping:layout-smoke" in docker_args
    assert str(MAPPING_ROOT / "Dockerfile.code-update") in docker_args
    assert not list(tmp_path.glob("global-id-mapping-code-update.*"))
