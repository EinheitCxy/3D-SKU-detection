# 3D Pipeline Shell Entrypoints

## 视频到 Viewer

`video_to_viewer.sh` 是从原始视频到产品 Viewer 的 canonical shell 入口：

```text
video
  -> 0-based frames
  -> SKU detector
  -> DA3 reconstruction
  -> SAM3 matching + personalcare classifier | Surfel geometry/textures preparation
  -> dedup/global ID
  -> final protected filtering/sampling -> complete schema 3.0.0 Surfel bundle
  -> optional Vite server
```

基本用法：

```bash
bash scripts/3d/pipeline/video_to_viewer.sh \
  --video /path/to/video.mp4 \
  --fps 2.0 \
  --gpu 2 \
  --classifier-device cuda:0 \
  --serve \
  --host 127.0.0.1 \
  --port 5173
```

参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--video PATH` | 必填 | 输入视频；相对路径按仓库根解析 |
| `--fps FPS` | `2.0` | 每秒目标抽帧数 |
| `--gpu INDEX` | `0` | 写入 `CUDA_VISIBLE_DEVICES` 的物理 GPU 编号 |
| `--detections-dir DIR` | 无 | 复用已有逐帧 JSON；省略时运行 detector |
| `--detector-device DEVICE` | `cpu` | SKU detector 的设备 |
| `--classifier-device DEVICE` | `cuda:0` | GPU mask 后 classifier 使用的设备 |
| `--save-root DIR` | `Output` | reconstruction、matching、classification、dedup 的输出根 |
| `--viewer-output DIR` | `modules/viewer_web/public/data` | Viewer bundle 发布目录 |
| `--serve` | 关闭 | 导出后以前台 Vite 进程提供页面 |
| `--host HOST` | `127.0.0.1` | Vite 监听地址；对外暴露需显式改为 `0.0.0.0` |
| `--port PORT` | `5173` | Vite 监听端口 |
| `--help` | - | 输出内置参数说明 |

`--gpu 2 --classifier-device cuda:0` 表示把物理 GPU 2 映射成进程内的第一张卡。若指定 `--serve`，`--viewer-output` 必须使用默认目录，因为 Vite 只把 `modules/viewer_web/public/data` 映射到浏览器 `/data/`；自定义目录需要部署层另行挂载。

脚本通过 `PIPELINE_SURFEL_OUTPUT` 把输出目录传给 `modules/video_to_dedup/run.sh`，由其调用 `main.py --mode pipeline --viewer-web-output <目录>`。DA3 新建或复用缓存后，一个 CPU worker 提前准备原始 U/V、来源深度、JPEG 和相机元数据；最终 IDs 就绪后在同一进程中复用准备结果，不另起 CLI 重算。最终商品保护、过滤、采样、point ranges、纹理质量与独立 Surfel 导出保持一致。matching、dedup 或准备失败不发布新 generation，退出前等待准备 worker 结束。

完整 bundle 在 dedup 后、辅助可视化和准确率评估之前发布；脚本的 `--serve` 仍在整个 pipeline 结束后启动服务。已有服务可读取新 `CURRENT`，本改动不包含 COS 上传或部署。CPU/RAM 竞争和实际端到端收益待同输入测量。独立 `main.py --mode ground-stack-area` 仍可按需运行，但不是视频到 Viewer 的前置阶段。

只导出、不启动服务：

```bash
bash scripts/3d/pipeline/video_to_viewer.sh \
  --video /path/to/video.mp4 --fps 2.0 --gpu 2

npm --prefix modules/viewer_web run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

已有检测结果：

```bash
bash scripts/3d/pipeline/video_to_viewer.sh \
  --video /path/to/video.mp4 \
  --detections-dir /path/to/detections_results \
  --gpu 2 --serve
```

## 指定陈列并计算占地

给视频入口添加 `--display-target /path/to/display.json`，可在同一趟流水线中计算水平占地。DA3 / PromptDA 纹理 Surfel 使用去重后的商品 ID、SAM mask 和表面修正后的密集点，在 Viewer 点数抽样之前测量。

```bash
bash scripts/3d/pipeline/video_to_viewer.sh \
  --video /path/to/scan.mp4 --fps 1 \
  --display-target /path/to/display.json \
  --viewer-output /path/to/viewer-data
```

按拍摄方式和计量目标为 `display.json` 选择一种写法。

**绕拍完整的矩形陈列**时，使用以下 JSON，无需画框。

```json
{"mode": "camera_loop"}
```

闭合的相机轨迹用于筛选环内商品。算法从商品三维点估计陈列主轴，分别沿两条相对长边检查商品是否连续、朝向是否一致，以及两侧估计的端点是否相符。矩形贴合商品外缘，面积包含两长边之间的内部空间。至少一个短端须有横向连续的正面商品证据。另一短端若缺少商品，则需要从左右两个方向观察到的密集端板几何与商品长边端点吻合。已检测到的端板与商品端点偏离过大也会转入复核。

**只测某一组商品或局部端架**时，用 `views` 标记它在参考帧中的位置。这种写法可测不规则边界。下例中的框应按实际照片调整。

```json
{
  "views": [
    {"image_id": 2, "target": [80, 240, 760, 1510]},
    {"image_id": 7, "target": [170, 200, 950, 1480], "exclude": [[810, 300, 1080, 1490]]}
  ]
}
```

每个 `image_id` 对应数字命名的抽帧照片（视频入口从 0 编号）。`target` 包住该帧能看到的整组目标商品。
`exclude` 标出目标框内漏带进来的邻架部分。框使用原始照片像素 `[left, top, right, bottom]`，
右边和下边为开边界。邻架紧贴时，优先挑能看清分界的参考帧。
目标的一部分若只在侧面可见，可在同一个 JSON 加一个侧面参考框。

`views` 通过多帧可见性确定商品点的归属，再投影至水平面。已确认的邻架点会排除，补缝与填孔会避开其占用区域。此路径使用 1 cm 栅格、2 cm 局部补缝半径和 0.04 m² 最大填孔面积。

结果写入 `CURRENT` 所指 generation 的 `manifest.json`，字段位于 `display_footprint`。

| 字段 | 内容 |
| --- | --- |
| `status` | `estimated` 可显示面积，`needs_review` 需要检查参考帧或覆盖 |
| `area_m2` | 米制多边形面积。需要复核时为 `null` |
| `length_m`、`width_m` | 通过核验后提供。环拍矩形的长、宽以米计，面积等于长 × 宽。`views` 的长宽来自轮廓的最小外接矩形，面积取实际轮廓 |
| `outline_xz` | Viewer 水平面上的外轮廓顶点，不重复首点。轮廓无法提取时为空 |
| `plane_y` | 三维轮廓所在的 Viewer Y 高度，取自该场景已拟合的水平参考面。存在候选轮廓时提供 |
| `reason` | 复核原因。例如 `camera_loop_incomplete` 表示轨迹未可靠包围候选陈列，`unconfirmed_display_ends` 表示短端缺乏支撑或存在冲突 |

环拍结果另记录 `method=camera_loop_product_envelope`。进入对应核验阶段后可在 manifest 查看两条长边的商品数 `side_product_counts`、两端的商品支持 `observed_end_faces`，以及端板相对边界的偏移 `end_panel_delta_m`。

Viewer 打开场景时显示闭合的三维蓝线，虚线标出遮挡边。面积按钮显示估计值或「待复核」，
展开后可选择「仅看轮廓」。候选边界用虚线显示，面积留空。可从 View controls 切换 Top 或 Iso。
已有重建及 matching 缓存时，可在独立 `--mode viewer-web` 命令上加 `--surfel-texture-edge 1920 --display-target /path/to/display.json` 重新生成带占地轮廓的纹理 Surfel。复用视频时传入同一份 `--video-frame-map PATH`。
直接运行 `main.py --mode pipeline` 时，需同时指定 `--algorithm 3d` 和 `--viewer-web-output DIR`。

## Minimal Viewer bundle

发布目录使用不可变 `CURRENT -> runs/<run_id>/`。`CURRENT` 仅包含 `run_id`；run 内的 `manifest.json` 固定为 schema `3.0.0`，包含真实 `dataset_name`、`frame_count`、`display_bounds` 和 `world_to_view`。固定二进制文件为 `positions.f32.bin`、`colors.u8.bin`、`normals.i8.bin`，`point_count` 由 positions 长度推导。

`objects.json` 按 global ID 提供 `ordered_skus`、`point_ranges` 与必填 `observations`。每个
observation 只包含 `image_id`、`object_id`、`removed` 和 bbox crop 的相对 `thumbnail` 路径；
缩略图最长边为 256px。canonical “其他品类”是 `sku_id=56642`、`sku_name=其他品类`；只要存在
任一具体 SKU，其他品类排在具体 SKU 之后，只有全为其他品类时才排在首位。Viewer 不接收或
显示 confidence。

产品界面显示 `Dataset`（`dataset_name · frame_count frames`）和点数；默认 `Select by SKU`，与
`Select by Global ID` 互斥，切换会清除上一选择。SKU 选择保留完整场景并批量 magenta 高亮；
canvas pick 自动切换为 Global ID。`View Controls` 默认折叠，展开后只有 Fit、Top、Iso 和
Point size。右栏 `Selected Object` 显示 Global ID、按发布顺序排列的 SKU、observation
Active/Removed 汇总和 thumbnail grid。

Viewer bundle 不包含或依赖 footprint、evidence、hash/provenance、source digest、confidence
字段或其他审计型 rich-contract 元数据；只保留产品缩略图所需的最小 observation 标识。

## Dataset 批处理

- `batch_run_pipeline.sh`：对配置范围内的 `floor_display*` 运行默认 DA3 pipeline。
- `batch_pipeline_backend.sh`：显式选择 backend、dataset 范围、GPU 和隔离的 save root。

这两个脚本接收已经准备好的 dataset，不负责抽帧、检测、Viewer export 或 Web 服务。`ground-stack-area` 仍是可独立调用的后端计量阶段。
