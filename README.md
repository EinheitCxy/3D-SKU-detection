# RetailEye · 3D SKU Recognition

RetailEye 从货架和地堆的照片或手机扫描中重建三维场景。系统把同一实物的多帧检测合为一个 Global ID，并输出可点选的 Three.js 场景。指定陈列目标后，可同时导出水平占地轮廓、面积和长宽。

```text
采集 → DA3 / PromptDA → SAM3.1 PVS → 跨帧匹配 → Global ID
                                                  ↓
交付 Surfel / 可选 GLB ← 水平占地 ← 商品表面修正
```

| 输入 | 重建 |
|---|---|
| RGB | DA3，联合估计场景和相机 |
| Scanner RGB + K/E | DA3，使用 Scanner 相机与米制深度 |
| Scanner RGB + K/E + depth + confidence | PromptDA，使用 LiDAR 提示和 Scanner 相机 |

## 快速开始

从仓库根目录运行。Python 3.11 的环境由 `uv.lock` 固定，重建和 PVS 使用 CUDA。首次运行前，按[开发环境](docs/development.md#python-与模型)准备 OpenCV 离线 wheel 和所需模型权重。

```bash
uv sync --frozen --extra dev
uv run python main.py --help
```

已有视频时，按[开发环境](docs/development.md#python-与模型)准备检测和分类，再完成抽帧、检测、重建、匹配和 Viewer 导出：

```bash
npm --prefix modules/viewer_web ci
bash scripts/3d/pipeline/video_to_viewer.sh \
  --video /path/to/scan.mp4 --gpu 0 --serve
```

已有编号图片或 Scanner 采集时，按实际输入选择入口：

| 任务 | 入口 |
|---|---|
| 已有逐帧检测，运行 DA3 匹配 | `uv run python main.py --mode pipeline --dataset /path/to/dataset` |
| 本地 Scanner LiDAR，直接传目录和 JSON 路径 | [本地 Scanner 命令](docs/scanner_inputs.md#本地入口) |
| Omnio 传 BSON，获取 SKU、COS 场景链接或 GLB | [3714 Mapping 服务](services/mapping/README.md) |
| 浏览已有本地或 COS 场景 | [Web Viewer](modules/viewer_web/README.md) |
| 流程演示和样例场景 | [5180 技术 Demo](modules/technical_demo/README.md) |
| iPhone 采集和导出 | [Stray Scanner App](stray-scanner/README.md) |

指定 `--display-target` 可在导出时计算陈列占地。单次匹配默认上限 180 帧。输入布局、输出文件和各阶段配置见[使用与开发](docs/development.md)、[核心契约](docs/3d_core.md)和[完整视频入口](scripts/3d/pipeline/README.md#指定陈列并计算占地)。

## 代码导航

| 目录 | 内容 |
|---|---|
| `main.py`、`config.yaml` | 主 CLI、运行默认值 |
| `src/`、`utils/` | 重建、匹配、去重、计量和 Surfel 导出 |
| `services/mapping/` | BSON API、本地 Scanner CLI、离线镜像构建 |
| `stray-scanner/` | 同步 RGB / LiDAR / K/E 的 iOS App |
| `modules/` | SKU 检测、分类、Web Viewer、技术 Demo |
| `scripts/3d/` | 视频流程、Scanner 工具、评估和运维 |
| `Depth-Anything-3/`、`PromptDA/`、`sam31/` | 模型源码，权重按环境准备 |
| `test/` | 核心、服务和 Viewer 回归 |
| `docs/`、`perf/`、`reports/` | 技术契约、性能工具、历史证据 |

本地输入、模型权重和生成文件独立于源码。产品运行结果默认放在 `Output/`，临时环境和工作目录放在 `runtime/`。完整路径、验证命令和组件边界见[开发指南](docs/development.md)。技术细节从[文档索引](docs/README.md)进入。
