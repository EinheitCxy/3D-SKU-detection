#!/usr/bin/env bash
set -euo pipefail

[ "$#" -eq 1 ] || { echo "Usage: $0 NEW_APP_CONTEXT" >&2; exit 2; }

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
core_root="$(realpath -e "${CORE_REPO_ROOT:-$script_dir/../..}")"
da3_source="${DA3_SOURCE_DIR:-$core_root/Depth-Anything-3}"
sam31_source="${SAM31_SOURCE_DIR:-$core_root/sam31}"
promptda_source="${PROMPTDA_SOURCE_DIR:-$core_root/PromptDA}"
app_context="$1"
promptda_context="$app_context/PromptDA"
dinov2_source="$promptda_source/torchhub/facebookresearch_dinov2_main"
dinov2_context="$promptda_context/torchhub/facebookresearch_dinov2_main"

mkdir "$app_context"
mkdir -p "$app_context/Depth-Anything-3" "$app_context/sam31" \
  "$app_context/scripts/3d/scanner" "$app_context/services/mapping" \
  "$promptda_context/promptda/model" "$promptda_context/promptda/utils" \
  "$dinov2_context/dinov2/layers"

cp -a "$core_root"/{main.py,config.yaml,da3_defaults.py,src,utils} "$app_context/"
cp -a "$da3_source/src" "$app_context/Depth-Anything-3/"
cp -a "$sam31_source/sam3" "$app_context/sam31/"
cp "$core_root"/scripts/3d/scanner/{prepare_bundle,rgbd_inputs,frame_metadata,scanner_io,candidates}.py \
  "$app_context/scripts/3d/scanner/"
cp "$script_dir/../__init__.py" "$app_context/services/"
cp "$script_dir"/{__init__,api,processor,scanner_request,local,cos_upload}.py "$app_context/services/mapping/"
cp "$promptda_source/LICENSE" "$promptda_context/"
cp "$promptda_source/promptda/promptda.py" "$promptda_context/promptda/"
cp "$promptda_source/promptda/model/"*.py "$promptda_context/promptda/model/"
cp "$promptda_source/promptda/utils/logger.py" "$promptda_context/promptda/utils/"
cp "$dinov2_source"/{hubconf.py,vision_transformer.py,LICENSE} "$dinov2_context/"
cp "$dinov2_source/dinov2/__init__.py" "$dinov2_context/dinov2/"
cp "$dinov2_source/dinov2/layers/"*.py "$dinov2_context/dinov2/layers/"

# Omit upstream demo/server dependencies from the inference image.
rm -rf "$app_context/Depth-Anything-3/src/depth_anything_3/"{app,bench,services} \
  "$app_context/sam31/sam3/perflib/tests"
rm -f "$app_context/Depth-Anything-3/src/depth_anything_3/cli.py"
find "$app_context" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$app_context" -type f -name '*.py[co]' -delete
