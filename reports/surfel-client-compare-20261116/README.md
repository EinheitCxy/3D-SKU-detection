# GLB 与客户端 Surfel：2026-11-16 实测

同一份真实扫描中，客户端 Surfel 交付体积减少 **38.9%**，后端交付导出从 **68.34 s 降到 2.42 s**。
代价是本机高速连接下首帧较慢，移动相机时 GPU 绘制成本更高。适合作为自有 Viewer 的候选；手机兼容性与性能仍需真机测试。本次没有修改或部署 3714。

## 测量结果

| 路径 | 交付 MiB | 后端导出 s | 本机首帧 s | 浏览器 RSS 峰值 MiB |
|---|---:|---:|---:|---:|
| 现有 GLB | 113.20 | 68.344 | 1.596 | 1608.7 |
| GLB + 无损 DEFLATE1 | 90.79 | 72.104 | 2.462 | 1581.6 |
| 客户端 Surfel | 69.17 | 2.423 | 3.152 | 1289.9 |

- 耗时为 3 次中位数；RSS 为三次采样峰值中的最大值。单次原始值及范围见 [summary.json](summary.json)、[comparison.csv](comparison.csv)。
- 后端从既有 Surfel generation 开始读取，至交付文件写完；不包含共同的 DA3/PromptDA、matching、过滤、Surfel 准备或 HTTP/BSON 编码。GLB 无损压缩一列为每次已测 GLB 导出加随后测得的压缩/写入时间。
- GLB 新进程 3 次均使用当前源码默认 CPU、LOD、128 色、2 编码 worker。Surfel 是单个实验 `.sfp` 二进制文件，JSON/数组用 zlib level 1，JPEG 原字节保留；不使用 ZIP，不是通用 GLB。
- 浏览器从场景数据请求到首帧 GPU fence 完成；包括下载、解压、图片解码、资源上传和首绘。WebGL 上下文及公共页面代码已就绪。整页导航到首帧中位数分别为 1.701 / 2.535 / 3.224 s。
- 浏览器每次新进程、HTTP 缓存关闭，三条路径轮换顺序，localhost 高速传输；不清空 OS 文件页缓存。无需下载外部 CDN。代码/引擎为三臂共享的页面构建，单列在 resource_sizes，未算进场景字节数。
- 浏览器峰值是 browser/GPU-process/renderer 等整个 Chrome 进程树 RSS 的 100 ms 采样和，可能重复计算共享页并遗漏瞬时峰值；**不是 GPU 显存**。独立后端进程生命周期 RSS 峰值：GLB 931.3 MiB，Surfel 87.3 MiB。未测完整 API 服务峰值或手机内存。

## GPU 绘制

| 路径 | GPU 每帧中位数 ms | 30 帧范围 ms |
|---|---:|---:|
| 现有 GLB | 0.153 | 0.142–1.638 |
| 客户端 Surfel | 4.819 | 3.455–5.050 |

这是独立诊断：每种渲染器 1 次、同一 30 帧移动相机、560×1008、RTX 4090 D；采用 `EXT_disjoint_timer_query_webgl2`，检查无 disjoint，见 [motion.json](motion.json)。不是手机 FPS，也不是包含 UI/浏览器合成的端到端帧率。无损压缩 GLB 解码后相同，未重复 GPU 测试。

最初固定相机的 JS + `gl.finish` 微基准不能代表 GPU 工作量，保留在 `browser-host-finish-precheck.*`，不纳入正式首帧结果或 GPU 结论。正式首帧改用 `fenceSync/clientWaitSync` 确认完成，见 browser.json 的 first_frame_completion。
计时接口依据：[WebGL timer query](https://developer.mozilla.org/en-US/docs/Web/API/EXT_disjoint_timer_query)。

## 固定输入与可比性

- 输入：`modules/viewer_web/public/data-video3-area/runs/c4eaaba6c4fd4fd78c54d6a37359ffda`，DA3 的 video3 历史完整 generation，29 帧、280×504 深度、1080×1920 源纹理、2,349,242 点、408 global IDs、711 observations/缩略图。
- 本次没有重跑模型或 matching，也不是之前 35 帧 Scanner/PromptDA 数据的性能测量。结论针对同一重建结果之后的交付方式。
- A 使用默认 LOD 选中 1,275,182 点，实际烘焙 1,259,712 Surfel / 2,519,424 三角形 / 31 atlas / 91 mesh。位置/UV 已有 16 bit 量化，纹理已有 128 色压缩，并非全精度原始 GLB。
- B 保留全部 2,349,242 Surfel；复用生产 Shader 默认半径及渲染策略。共 751 个原成员在压缩解压后逐字节一致，包括相机、数组、SKU 索引、JPEG 和缩略图；详见 [roundtrip.json](roundtrip.json)。省掉仅用于 points 模式的颜色副本，当前试验只提供 Surfel 模式。
- B 相比 A 含更多原始表面及 SKU 交互数据，展示方法也不同，不能把本次结果解释为相同三角面预算、相同像素输出的编码器胜负。
- 环境：Chromium 130.0.6723.31、Three.js 0.185.1、ANGLE/NVIDIA Vulkan、RTX 4090 D。临时容器只暴露物理 GPU 1，CPU 限额 4 核、内存上限 8 GiB。GPU 0 上其他任务未作为测试资源。宿主 CPU 导出为共享机器条件。
- `resources.json` 在 sandbox 中采集，无法看到 NVIDIA；实际硬件渲染由 browser.json 的 NVIDIA renderer 字段及隔离 GPU 1 的 Docker 命令确认。

## 画面与交互

[离线交互对比页](comparison.html) 可切换三个固定相机、左右滑动对照，页面已内嵌全部图片，不依赖服务。[视角 14 对比图](images/comparison-14.png)。

![源 RGB、GLB 与 Surfel](images/comparison-14.png)

固定图中 Surfel 保留了源图的连续颜色和部分包装细节，GLB 存在烘焙/调色板造成的色块；两者都保留上游几何的空洞和边缘破碎。此处为视觉观察，不构成深度精度、SKU 准确率或全场景质量改善证明。

Surfel 实测点击到 slot 1572158 / global ID 241，并成功高亮；408 个对象的点范围原字节保留。GLB 的实际 primitive 只有 POSITION/TEXCOORD_0，单文件本身不带 SKU 点归属，不能直接完成同样的 SKU 点选；外部 global_skus 输出不受本试验影响。[高亮截图](images/surfel-selected.png)

## 为什么还需要几十 MiB

Surfel 文件含：压缩数组 45.47 MiB、源 JPEG 20.63 MiB、SKU 缩略图 2.98 MiB，加少量 JSON/索引。实际照片和几何仍然占空间；把 Three.js 放到加载端并不能把这些信息变成几百 KB。
GLB 有 72.08 MiB 几何及 41.04 MiB PNG atlas。客户端展开避免重复保存展开网格和烘焙纹理，但代价是实时 Shader 的 GPU 工作。

纯传输理论下限（字节数×8÷带宽，不是网络实测）：20 Mbps 下 GLB / 压缩 GLB / Surfel 分别为 47.48 / 38.08 / 29.01 s。没有将此公式和本机测量相加冒充完整 HTTP 耗时。

## 使用建议与边界

优先把客户端 Surfel 作为自有 Viewer 候选：本场景少传约 44.03 MiB，并省约 65.92 s 后端导出。
正式替换前应做目标手机的 WebGL2/浮点渲染目标、首屏、峰值和持续交互测试。通用 GLB 需求仍由 GLB 路径满足；实验 `.sfp` 不应以 `scene_glb` 名称伪装发布。

本次只新增 `perf/surfel_delivery_compare/`、该报告目录和对应 runtime 实验产物；未改 App、生产模型、matching、根依赖、3714 协议或运行容器。复现说明见 [脚本 README](../../perf/surfel_delivery_compare/README.md)。

离线交互页的三视角切换及滑块检查通过，见 [gallery-check.json](gallery-check.json)。临时 localhost 服务器已关闭，浏览器测试容器已移除；保留首轮 GLB/SFP/压缩 GLB 及全部轮次测量，重复的第二、三轮二进制已清理。

## 2026-11-24 产物退役

本次对照的 `scene-0.glb`、`scene-0.glb.z` 和 `scene-0.sfp` 已退役。报告、截图、导出指标和浏览器记录仍在。

### 2026-11-24 清理补记

浏览器对照实验的 `web/node_modules/` 已清理，`package.json`、`package-lock.json` 与运行证据仍保留。 [执行回执](../runtime-cleanup-20261124-receipt.json)。
