#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORE_REPO_ROOT="${CORE_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
CORE_REPO_ROOT="$(realpath -e "$CORE_REPO_ROOT")"
DA3_SOURCE_DIR="${DA3_SOURCE_DIR:-$CORE_REPO_ROOT/Depth-Anything-3}"
DA3_SOURCE_DIR="$(realpath -e "$DA3_SOURCE_DIR")"
SAM31_SOURCE_DIR="${SAM31_SOURCE_DIR:-$CORE_REPO_ROOT/sam31}"
SAM31_SOURCE_DIR="$(realpath -e "$SAM31_SOURCE_DIR")"
PROMPTDA_SOURCE_DIR="${PROMPTDA_SOURCE_DIR:-$CORE_REPO_ROOT/PromptDA}"
PROMPTDA_SOURCE_DIR="$(realpath -e "$PROMPTDA_SOURCE_DIR")"
BASE_IMAGE="${BASE_IMAGE:?Set BASE_IMAGE to an existing image with the model weights and Python environment}"
IMAGE_TAG="${IMAGE_TAG:-global-id-mapping:local-update}"

test -f "$CORE_REPO_ROOT/main.py"

docker image inspect "$BASE_IMAGE" >/dev/null
grep -F 'sam3_checkpoint_path: "sam31/checkpoints/sam3.1_multiplex.pt"' "$CORE_REPO_ROOT/config.yaml" >/dev/null

BUILD_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/global-id-mapping-code-update.XXXXXX")"
trap 'rm -rf "$BUILD_ROOT"' EXIT
APP_CONTEXT="$BUILD_ROOT/app"
CORE_REPO_ROOT="$CORE_REPO_ROOT" DA3_SOURCE_DIR="$DA3_SOURCE_DIR" \
  SAM31_SOURCE_DIR="$SAM31_SOURCE_DIR" PROMPTDA_SOURCE_DIR="$PROMPTDA_SOURCE_DIR" \
  "$SCRIPT_DIR/prepare_app_context.sh" "$APP_CONTEXT"

DOCKER_BUILDKIT=1 docker build --network=none --pull=false \
  -f "$SCRIPT_DIR/Dockerfile.code-update" \
  --build-context app="$APP_CONTEXT" \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  -t "$IMAGE_TAG" \
  "$SCRIPT_DIR"
