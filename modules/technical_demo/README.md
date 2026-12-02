# Three.js 技术 Demo

白色与天蓝色主题，按 **视频 → 图片 → Sample 点 → 匹配 → 可视化** 展示系统。
每步切换主画面：真实视频、大图画廊、商品 3D 点、三帧匹配、最终 Viewer。
Viewer 在第五步首次加载。技术说明、历史 profiling 和接口默认折叠。

5180 各场景的视觉问题、同机位前后截图与上线记录见 [Viewer 改善报告](../../docs/work-journal/2026-12-02-viewer-quality/STATUS.md)。

## 启动

在仓库根目录使用 Node.js 22、Python 3.11 和 `uv`。5180 首页构建时默认读取 `Output/technical-demo-5180/whole-display/CURRENT` 指向的整组陈列 Surfel generation。原始对照取自同级 `viewer/CURRENT`，缺少整组陈列发布指针时也使用这份原始样例。首次生成视频预览需要带 `libvpx` 的 FFmpeg，可用 `FFMPEG_BIN` 指定路径。

```bash
npm --prefix modules/technical_demo ci
npm --prefix modules/technical_demo run build
UV_NO_CACHE=1 uv run --offline --no-project --python /usr/bin/python3.11 \
  python modules/technical_demo/serve.py --host 0.0.0.0 --port 5180
```

打开 `http://localhost:5180/`，或者访问 `/?step=5` 直接查看三维边缘。默认样例从同源
`/sample/scene.sfp` 加载。需要 WebGL2。提前预览发布内容时可用 `DEMO_DIST_DIR` 指定构建目录，
再将该目录传给 `serve.py --dist`。

整组陈列样例已发布时，`/surface-review/repaired` 与首页读取相同的修正场景，`/surface-review/original` 提供原始对照。切换时会保留当前商品和相机视角，可用 `?gid=310`、`?gid=317` 或 `?gid=346` 定位货架行。`/surface-review/report.json` 提供修复统计。可在构建时通过 `DEMO_REPAIRED_GENERATION=/path/to/runs/<run_id>` 显式选择另一次修正结果。

页面支持 `?taskID=<Omnio任务ID>&route=promptda`；route 为 `promptda`、`calibrated`、`da3`。
构建时可设置 `DEMO_COS_BASE` 指向场景存储。输入 Omnio taskID 时，Viewer 从 `<base>/<taskID>/scene.sfp` 读取该任务的场景。本地构建默认用同源 `/global-id-mapping`。
`?viewer=<URL编码后的完整Viewer地址>` 可明确使用外部 Viewer；此时商品操作和面积以外部页面能力为准，
Demo 的联动按钮保持禁用，避免假装控制另一个来源。HTTPS 页面要求 HTTPS Viewer。

## LiDAR 场景

从顶栏「LiDAR 场景」进入可视化，勾选一组扫描。页面先读取 `/lidar-scenes/index.json` 的场景名称、帧数和大小，勾选才请求该组 SFP。一次显示一组。取消勾选返回此前的样例或 Omnio 任务，离开可视化步骤也会卸载 LiDAR 场景。「拍摄机位」按原始 frame ID 列出相机位置，可在该机位查看三维纹理、旋转和点选商品。直达饮品货架中段可用 `/viewer.html?lidar_scene=33e44638&frame=5`。

扫过货架正面且各帧朝向一致时，「全景」从拍摄侧取景，自动让整组货架适配画布。「斜视」以同一侧为基准。可以继续自由旋转，查看采集覆盖的范围。

LiDAR 场景渲染时，Viewer 按当前视线限制可参与遮挡、贴图和拾取的 Surfel 来源，避免从另一侧拍到的面片盖住前景。转到缺少实拍覆盖的方向时，未覆盖区域会留空。

`serve.py --lidar-scenes PATH` 指定已发布的 SFP 目录，默认 `Output/technical-demo-5180/lidar-scenes`。在该目录保存 `<八位小写十六进制ID>.sfp`，并以 `{"scenes":[{"id":"6e04b276","label":"纸品地堆","frames":35,"bytes":123456}]}` 的结构发布 `index.json`。先写完 SFP 再发布列表。目录由本机 5180 服务直接读取，更新列表无需重建前端。

## 三分钟展示路线

1. **视频**：直接播放约43秒的真实扫描，支持暂停、拖动进度条和全屏。
2. **图片**：用29帧胶片选择视角；点击大图查看原图，也可逐帧前后翻阅。
3. **Sample 点**：左侧照片显示商品内70个投影点，右侧可旋转对应3D点；支持隔离商品、查看场景参照和复位。
4. **匹配**展示帧 9、10、11 的三次观测。示例的 Global ID 随当前场景映射更新，可跳转三维定位。
5. **可视化**默认展示整组陈列及其水平闭合轮廓。「陈列占地」展开后可查看估算的长、宽和面积，或查看复核原因。可切换「全景」或「仅看轮廓」、高亮商品或手工圈选水平面积。
   支持撤销、闭合、重画；切换流程步骤保留场景与面积。显式定位商品会退出测量，保留已有数值；开始新测量会清空旧顶点。

方向键切换步骤；Viewer 支持放大、Escape 返回。技术细节内切换重建路径说明；
需要时展开 profiling 的模型、PVS/匹配、导出/浏览器三个标签。
`export_glb` 仅改变接口示例，不发起计算。

## 实现与数据

- Demo 复用根 Viewer 的 Surfel 渲染、轮廓和面积面板。
- 默认样例来自 **DA3 + SAM3.1 PVS + RGB 光流关联**，共 29 帧、371 个对象和 711 次观测。视频每隔 1.5 秒取一帧。可在第五步的 Global ID 下拉选择 `#339` 和 `#346`，分别查看两包相邻纸巾的跨帧观测。
- 重新导出整组陈列时，在原数据集的 `--mode viewer-web --surfel-texture-edge 1920` 命令上指定 `--display-target`（文件内容为 `{"mode":"camera_loop"}`）、`--video-frame-map`（原扫描的帧映射）和 `--viewer-web-output Output/technical-demo-5180/whole-display`，随后重新构建 Demo。此模式量取环内商品外缘围成的矩形。原始对照使用 `Output/technical-demo-5180/display-target.json` 的 `views` 框，只测局部端架。两种目标的条件和复核字段见[指定陈列并计算占地](../../scripts/3d/pipeline/README.md#指定陈列并计算占地)。
- 构建从同一 generation 生成 `dist/scene.sfp` 和 `dist/sample.json`。胶片为 180px JPEG，
  点击原图或商品特写时读取 generation 中对应的照片。原视频 `fd-videos/3.mp4` 在构建时生成
  540×960、24fps 的 WebM 预览，支持 HTTP Range 和拖动进度。
- 橙色 70 点来自示例商品已发布的几何。手工圈选输出米制场景中多边形的水平投影面积。
- Demo 与嵌入 Viewer 用限定同源、限定 window 的消息联动。更换 task 会清空旧面积与按钮状态；404 显示错误，不替换成别的场景。

## Profiling 来源

| 展示组 | 来源 | 边界 |
|---|---|---|
| 深度模型 | [14 帧 1008 对照](../../scripts/3d/scanner/profiling_1008.md) | 3 次 warm 中位数、allocated 峰值；不含匹配或导出，分辨率不同 |
| PVS / matching | [阶段分解](../../docs/profiling_breakdown.md) | 历史 6 视频均值，driver 峰值；后续 video3 n=1 优化独立注明 |
| 导出 / Viewer | [SFP / GLB 实测](../../reports/surfel-client-compare-20261116/README.md) | 既有场景导出与本机首绘；RSS 是三次峰值最大值；GPU 帧耗时单独诊断 |

各组窗口不相加；没有声称当前 3714 的端到端延迟或手机性能。SFP 本机首绘较慢、客户端 GPU 成本更高。

## 本地素材

准备已有重建的 Viewer generation、`fd-videos/3.mp4` 和带 libvpx 的 FFmpeg。设置 `FFMPEG_BIN` 可选用自己的 FFmpeg。主数据可随 SFP 提供。若使用独立主数据，准备本地 `modules/viewer_web/masterdata.json`。

## 验证

```bash
npm --prefix modules/technical_demo test
```

`test/browser.mjs` 使用项目现有 Chromium 工具镜像，覆盖真实视频播放/seek、29帧导航、交互点云、
前四步不下载SFP、Viewer只加载一次、画布拾取、圈选面积与跨步骤保留、profiling、手机宽度与404。
执行前核对 GPU 空闲状态，挂载测试脚本到 `/scripts`、报告目录到 `/evidence`。
浏览器测试验证交互和数据加载。
