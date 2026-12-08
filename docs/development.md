# 使用与开发

## Python 与模型

根项目使用 Python 3.11 和 `uv`。检测器 `modules/sku_detector/` 和分类器 `modules/personalcare_classifier/` 分别维护自己的锁文件。视频入口默认从 `runtime/sku_detector/.venv` 调用检测器。已有检测可用 `--detections-dir` 复用，具体参数见[视频入口](../scripts/3d/pipeline/README.md)。

根锁文件将 Linux x86_64 的 OpenCV wheel 固定在本地索引 `docker/wheels/`。新 checkout 只需建立该目录并放入文件，服务端代码和 Dockerfile 从 `services/mapping/` 获取。

```bash
mkdir -p docker/wheels
cp /path/to/offline-wheels/opencv_python_headless-4.11.0.86-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
  docker/wheels/
uv sync --frozen --extra dev
```

可用 `scripts/3d/ops/build_unified_env.sh /tmp/retail-eye-env` 创建隔离的离线环境。模型源码及权重的路径见[部署与恢复说明](model_weights_docker.md)和[Scanner 环境](../scripts/3d/scanner/README.md)。默认 SAM 模型是 `sam31/checkpoints/sam3.1_multiplex.pt`。DA3 和 PromptDA 分别消费各自的模型及缓存。

从原视频开始跑时，准备检测和分类的独立环境：

```bash
UV_PROJECT_ENVIRONMENT="$PWD/runtime/sku_detector/.venv" \
  uv sync --project modules/sku_detector --frozen
uv sync --project modules/personalcare_classifier --frozen
```

检测权重默认位于 `modules/sku_detector/checkpoints/best.pt`，分类权重路径见[分类器文档](../modules/personalcare_classifier/README.md)。

## 输入、处理和输出

### 已有检测数据

`--dataset` 指向含 `images/` 与 `detections_results/` 的目录。图像和检测按数字 ID 对齐。默认运行本地分类器。已经提供规范分类字段时，可以显式使用 `--no-classifier`，字段见[分类契约](3d_core.md#personalcare-classification-and-publication)。

```bash
CUDA_VISIBLE_DEVICES=0 uv run python main.py --mode pipeline \
  --dataset /path/to/dataset --classifier-device cuda:0 \
  --viewer-web-output modules/viewer_web/public/data
```

DA3 是默认重建及匹配后端。对于带 LiDAR 的 Scanner 使用 `--match_backend promptda`，或使用[独立路径入口](scanner_inputs.md#本地入口)。Pi3X 和 MapAnything 的环境及适用范围见[核心契约](3d_core.md#默认路径与后端)。场景查重作为独立项目维护，入口见[场景查重说明](../scripts/3d/evaluation/README.md#当前场景查重入口)。

### 重新使用产物

| 路径 | 消费者 |
|---|---|
| `Output/<dataset>/{da3,promptda}_cache/predictions.npz` | 匹配、几何修复、面积、Viewer |
| `Output/<dataset>/sam3_mask_cache*/v2/` | 对应深度网格上的 mask，供匹配和导出使用 |
| `Output/<dataset>/dedup_detections/` | 逐帧全局 ID 和匹配轨迹 |
| Viewer 数据目录的 `CURRENT` 与 `runs/<run_id>/` | 静态 Viewer，通过 `CURRENT` 选择完整的一代 |
| 交付的 `scene.sfp` 或 `scene.glb` | Three.js 商品交互或通用三维工具 |

`--save_root` 可更换核心输出根目录。相对路径按仓库根解析。Viewer 的本地数据根通过 `--viewer-web-output` 指定。Vite 将 `modules/viewer_web/public/data/` 映射为 `/data/`。生产 SFP 交付和 GLB 导出见[交付协议](surfel_delivery.md)。

## 组件归属

- `src/`、`utils/` 是共享核心。产品算法在这里实现一次，由主 CLI 和 Mapping 服务同时调用。
- `services/mapping/` 是 Mapping 服务、Scanner 路径 CLI 和构建配方的维护位置。完整镜像与代码层更新共用 `prepare_app_context.sh`。
- `stray-scanner/` 是产品 iOS App。`frame_sampler/` 和曾独立维护的 Docker 与 Viewer 工作树各自管理。
- `docs/` 保存当前使用和接口文档，`perf/` 保存可运行的性能工具，`reports/` 保存历史证据。正式输入、模型权重、商业主数据、环境与生成产物按本地路径管理。

## 验证

选择与改动相关的测试。在模型或数据不方便取得的环境，可独立执行 CLI、打包上下文和前端检查。

```bash
uv run python main.py --help
uv run python -m services.mapping.local --help
uv run python -m pytest -q test/test_shell_layout.py test/test_aggregate_model_performance.py
npm --prefix modules/viewer_web test -- --run
npm --prefix modules/viewer_web run build
npm --prefix modules/technical_demo test
```

5180 的完整样例构建需要已有示例 generation 与视频素材，见 [Demo 启动说明](../modules/technical_demo/README.md#启动)。生产镜像的构建和运行要求见 [Mapping 服务](../services/mapping/README.md)。

## 环境与发布记录

- [维护历史](README.md#维护历史)
- [Profiling 与显存口径](profiling_breakdown.md)
