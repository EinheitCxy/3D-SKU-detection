#!/bin/bash
# video -> 去重后的 SKU 数目和机器可读去重结果（默认不输出辅助带框图）
#
# 链路:
#   [1] 抽帧   cv2 按 fps 采样 -> images/0.jpg,1.jpg,... 和 video_frames.json
#   [2] SKU检测 -> detections_results/0.json,1.json,...（modules/sku_detector）
#   [3] pipeline main.py --mode pipeline (da3 + 3d) -> 匹配+去重+global_id
#   [4] 提取   去重SKU数目 = global_mapping.json 的 key 数
#
# 用法:
#   bash video_to_dedup.sh <video> <fps> <gpu> [detections_dir]
set -euo pipefail

# ===== 参数 =====
FPS="${2:-2.0}"
GPU="${3:-0}"
DETECTIONS_SRC="${4:-}"   # 已有 detections 目录(每帧 <i>.json); 空=报错

# ===== 路径 =====
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
CORE_DIR="$REPO_DIR"
VIDEO_ARG="${1:-$REPO_DIR/small_fd_video/video-test/6-1.mp4}"
VIDEO="$(realpath "$VIDEO_ARG" 2>/dev/null || echo "$VIDEO_ARG")"
DATASET_NAME="$(basename "$VIDEO")"; DATASET_NAME="${DATASET_NAME%.*}"
WORK_ROOT="$REPO_DIR/runtime/video_to_dedup"
DATASET_DIR="$WORK_ROOT/$DATASET_NAME"
SAVE_ROOT="${SAVE_ROOT:-$REPO_DIR/Output}"
DETECTOR_ROOT="${DETECTOR_ROOT:-$REPO_DIR/modules/sku_detector}"
DETECTOR_ENV="${DETECTOR_ENV:-$REPO_DIR/runtime/sku_detector/.venv}"
CORE_ENV="${CORE_ENV:-$REPO_DIR/.venv}"
DETECTOR_DEVICE="${DETECTOR_DEVICE:-cpu}"
CLASSIFIER_DEVICE="${CLASSIFIER_DEVICE:-cuda:0}"
export CUDA_VISIBLE_DEVICES="$GPU"

[ -f "$VIDEO" ] || { echo "[ERROR] 视频不存在: $VIDEO" >&2; exit 1; }
[ -n "$DETECTIONS_SRC" ] || [ -x "$DETECTOR_ENV/bin/python" ] || { echo "[ERROR] 检测环境不存在: $DETECTOR_ENV" >&2; exit 1; }
[ -x "$CORE_ENV/bin/python" ] || { echo "[ERROR] 核心环境不存在: $CORE_ENV" >&2; exit 1; }
echo "=== video -> 去重结果 ==="
echo "  video      : $VIDEO"
echo "  dataset    : $DATASET_DIR"
echo "  save_root  : $SAVE_ROOT"
echo "  fps/gpu    : $FPS / $GPU"
echo

run_python() {
  local env_dir="$1"; shift
  VIRTUAL_ENV="$env_dir" uv run --active --no-project python "$@"
}

# ---------- [1] 抽帧 (cv2, 直接输出 0-based) ----------
run_frame_sample() {
  echo "[1/4] 抽帧 -> $DATASET_DIR/images/"
  mkdir -p "$DATASET_DIR/images"
  cd "$CORE_DIR"
  run_python "$CORE_ENV" - "$VIDEO" "$DATASET_DIR/images" "$FPS" <<'PYEOF'
import json
import sys
from pathlib import Path

import cv2

video, out, fps = sys.argv[1], sys.argv[2], float(sys.argv[3])
output_dir = Path(out)
output_dir.mkdir(parents=True, exist_ok=True)
frame_map = output_dir.parent / "video_frames.json"
frame_map.unlink(missing_ok=True)
for path in output_dir.iterdir():
    if path.stem.isdigit() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        path.unlink()
cap = cv2.VideoCapture(video)
if not cap.isOpened():
    sys.exit(f"[ERROR] 无法打开视频: {video}")
vfps = cap.get(cv2.CAP_PROP_FPS)
step = max(1, int(round(vfps / fps)))
frame_indices = {}
fi = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fi % step == 0:
            image_id = len(frame_indices)
            image_path = output_dir / f"{image_id}.jpg"
            if not cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                sys.exit(f"[ERROR] 无法保存抽帧: {image_path}")
            frame_indices[str(image_id)] = fi
        fi += 1
finally:
    cap.release()
if not frame_indices:
    sys.exit(f"[ERROR] 视频没有可解码帧: {video}")
temp_map = frame_map.with_suffix(".json.tmp")
temp_map.write_text(
    json.dumps({"video_path": str(Path(video).resolve()), "frame_indices": frame_indices}),
    encoding="utf-8",
)
temp_map.replace(frame_map)
print(f"  抽帧完成: {len(frame_indices)} 张 -> {out} (视频fps={vfps:.2f}, 采样间隔={step}帧)")
PYEOF
}

run_detection() {
  echo "[2/4] SKU 检测 -> $DATASET_DIR/detections_results/"
  mkdir -p "$DATASET_DIR/detections_results"
  find "$DATASET_DIR/detections_results" -maxdepth 1 -type f -name '*.json' -delete
  if [ -n "$DETECTIONS_SRC" ]; then
    DET_ABS="$(realpath "$DETECTIONS_SRC" 2>/dev/null || echo "$DETECTIONS_SRC")"
    cp "$DET_ABS"/*.json "$DATASET_DIR/detections_results/" 2>/dev/null || true
    echo "  使用已有 detections: $DET_ABS"
  else
    run_python "$DETECTOR_ENV" "$DETECTOR_ROOT/bbox_gen.py" "$DATASET_DIR/images" \
      -o "$DATASET_DIR" --device "$DETECTOR_DEVICE"
  fi
  local n expected
  n=$(find "$DATASET_DIR/detections_results" -maxdepth 1 -name '*.json' | wc -l)
  expected=$(find "$DATASET_DIR/images" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
  [ "$n" -eq "$expected" ] || { echo "[ERROR] 检测 JSON 数量 $n 与帧数 $expected 不一致" >&2; exit 1; }
}

# ---------- [3] 运行 pipeline (main.py --mode pipeline, pi3/3d) ----------
run_pipeline() {
  echo "[3/4] 运行 pipeline: main.py --mode pipeline (da3 + 3d)"
  cd "$CORE_DIR"
  nvidia-smi -L >/dev/null 2>&1 || { echo "[ERROR] DA3 匹配需要可用 NVIDIA GPU；检测结果已保留，未生成 global_mapping.json。" >&2; exit 2; }
  local viewer_args=()
  if [ -n "${PIPELINE_SURFEL_OUTPUT:-}" ]; then
    viewer_args+=(--viewer-web-output "$PIPELINE_SURFEL_OUTPUT")
  fi
  if [ -n "${PIPELINE_DISPLAY_TARGET:-}" ]; then
    viewer_args+=(--display-target "$PIPELINE_DISPLAY_TARGET")
  fi
  run_python "$CORE_ENV" main.py --mode pipeline --dataset "$DATASET_DIR" \
    --algorithm 3d --match_backend da3 --recon_backend da3 \
    --save_root "$SAVE_ROOT" --classifier-device "$CLASSIFIER_DEVICE" "${viewer_args[@]}"
}

# ---------- [4] 提取结果 ----------
extract_results() {
  echo "[4/4] 提取结果"
  local OUT_DIR="$SAVE_ROOT/$DATASET_NAME"
  local DEDUP_DIR="$OUT_DIR/dedup_detections"
  local VIZ_DIR="$OUT_DIR/dedup_imgs_w_bboxes"
  local GM="$DEDUP_DIR/global_mapping.json"
  local CLASSIFICATION_ROOT="$OUT_DIR/personalcare_classification"
  local CLASSIFIED_DIR
  [ -f "$GM" ] || { echo "[ERROR] 未找到 $GM, pipeline 去重未成功" >&2; exit 1; }
  [ -f "$CLASSIFICATION_ROOT/CURRENT" ] || { echo "[ERROR] 未找到分类发布指针: $CLASSIFICATION_ROOT/CURRENT" >&2; exit 1; }
  cd "$CORE_DIR"
  local n; n=$(run_python "$CORE_ENV" -c "import json; print(len(json.load(open('$GM'))))")
  CLASSIFIED_DIR=$(run_python "$CORE_ENV" - "$CLASSIFICATION_ROOT" <<'PYEOF'
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
try:
    current = json.loads((root / "CURRENT").read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as error:
    sys.exit(f"[ERROR] 分类发布指针无效: {error}")
if (
    not isinstance(current, dict)
    or set(current) != {"run_id", "complete"}
    or not isinstance(current["run_id"], str)
    or re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", current["run_id"]) is None
    or current["complete"] is not True
):
    sys.exit("[ERROR] 分类发布指针不是完整 run")
print(root / "runs" / current["run_id"] / "detections")
PYEOF
)
  [ -d "$CLASSIFIED_DIR" ] || { echo "[ERROR] 分类检测目录不存在: $CLASSIFIED_DIR" >&2; exit 1; }
  echo "  ============================================"
  echo "  去重后 SKU 数目 : $n   (global_id 个数)"
  echo "  分类检测目录     : $CLASSIFIED_DIR"
  echo "  辅助带框图片     : 默认关闭（main.py --no-quiet_outputs 可恢复）"
  echo "  去重结果 JSON    : $DEDUP_DIR/{global_mapping.json, global_skus.json, *.json}"
  echo "  ============================================"
}

run_frame_sample
run_detection
run_pipeline
extract_results
