# 客户端 Surfel 单文件交付

后端将已经过滤、采样并关联 SKU 的 Viewer generation 写成 `scene.sfp`；浏览器读取原始点、Surfel 基向量、相机和照片，通过现有 Three.js Surfel renderer 展示。不烘焙 GLB 三角网格或 atlas，不重复 DA3 / PromptDA、SAM3 或 matching。

## Docker / BSON

请求必填 `taskID`（Omnio当前任务ID），沿用`images`、`skus`和可选Scanner camera/depth/confidence字段，新增可选Boolean `export_glb`，默认false。
HTTP固定返回`global_skus`、`scene_surfel_url`、`scene_glb`。SFP始终生成并上传COS，不在响应中传SFP bytes。

| export_glb | scene_surfel_url | scene_glb |
|---|---|---|
| 省略或false | 上传完成的SFP地址 | null（Python None） |
| true | 上传完成的SFP地址 | GLB原始bytes |

```python
import bson
import requests
from urllib.parse import quote

payload["taskID"] = omnio_task_id
payload["export_glb"] = False  # 原生Boolean；payload已包含images/skus/Scanner字段
response = requests.post("http://localhost:3714/api", data=bson.dumps(payload),
                         headers={"Content-Type": "application/bson"})
response.raise_for_status()
result = bson.loads(response.content)
viewer_url = "http://localhost:5175/?scene=" + quote(result["scene_surfel_url"], safe="")
# 需要通用GLB时设置export_glb=True，再保存result["scene_glb"]。
```

服务通过官方COS SDK直接上传SFP文件流到`COS_KEY_PREFIX/<taskID>/scene.sfp`；上传完成才返回，失败按现有HTTP500契约处理。相同task_id重试覆盖同一文件，Cache-Control:no-cache用于重新验证缓存。
五个COS环境变量由运行时env-file注入，不复制凭据到镜像。SFP数组/JSON使用无损DEFLATE1，JPEG原字节保留。
GLB仅在true时烘焙，复用同一generation，不再推理或matching，不上传COS。HTTP的旧scene_format不再消费。

本地`local.py`仍默认返回持久化`scene_surfel_path`，显式`--scene-format glb`返回`scene_glb_path`；本地不上传COS。

## 已有重建结果直接导出

```bash
uv run --no-sync python -m src.surfel_delivery \
  path/to/viewer/runs/run_id path/to/scene.sfp
```

输入是包含 `manifest.json`、`objects.json`、`surfel.json` 的 generation 目录；输出文件必须不存在。Python 接口是 `src.surfel_delivery.export_scene_surfel(generation, output)`。不需要启动模型，也无需先生成 GLB。

## Viewer 打开方式

本地研究 Viewer（`modules/viewer_web`）、英文交付 Viewer（`docker/viewer`）和中文交付源码（`runtime/worktrees/viewer-zn-surfel/viewer`）提供相同的单文件入口：

- 在文件选择入口打开本地 `.sfp`，文件仅在浏览器中读取。
- 用 `?scene=<URL编码后的SFP地址>` 直接请求文件；跨域来源须允许 CORS。此参数优先于已有数据入口，下载失败直接显示错误。
- `?recognition_task_id=<taskID>` 读取COS同任务目录的scene.sfp，与Omnio task_id对应；`?data=`/`CURRENT` 静态入口保留。

SFP 只包含纹理 Surfel 所需的数据，不带 `colors.u8.bin`；不能用 `render=points` 打开。切换文件或关闭页面会释放当前 Viewer 与 Blob URLs。SKU 点击、聚焦和缩略图继续使用同一 `objects.json`。

## SFP1 格式

```text
4 bytes "SFP1" | uint32 little-endian header_length | UTF-8 JSON header | payload
header = {"version": 1, "entries": [
  {"name": "...", "offset": 0, "size": 123, "raw_size": 456, "codec": "deflate"}
]}
```

offset 相对于 payload 开始。JSON 和二进制数组使用 zlib 包装的 DEFLATE level 1，浏览器用 `DecompressionStream("deflate")`；JPEG 用 `raw`，原字节保留。每个成员只存一次。成员包括 manifest、objects、positions/normals、Surfel metadata/U/V/frame/depth、v3 scale、源 JPEG、被 observation 引用的缩略图，以及存在时的 `sku_masterdata.json`。省略颜色副本、未引用缩略图和 generation 外壳。

加载器检查文件头、成员范围、codec、解压长度和必需成员，再复用现有 Viewer 数据契约。压缩不改变预测深度、相机或渲染半径。该格式供本项目 Viewer 使用，不能交给 GLTFLoader。

## 测量与限制

[固定 29 帧场景对比](../reports/surfel-client-compare-20261116/README.md)中，交付大小由 113.20 MiB 降为 69.17 MiB，交付导出由 68.34s 降为 2.42s；本机首帧较慢，实时 GPU 绘制成本更高。这是已有 DA3 重建后的交付阶段测量，不是 PromptDA 推理或完整 HTTP 服务耗时。手机兼容性、峰值内存与持续交互仍需真机验证。

2026-11-17的3714镜像为 `global-id-mapping:omnio-taskid-20261117`，BSON字段按Omnio使用`taskID`；5175中文和5178英文Viewer保持 `omnio-task-id-20261117`，通过`recognition_task_id`加载COS同目录的SFP。
字段修正与部署见[当前报告](../reports/omnio-taskid-fix-20261117/README.md)。两个Viewer此前已通过任务入口下载、解析已有SFP并显示408个对象，见[任务入口记录](../reports/omnio-task-id-20261117/README.md)；真实上传和渲染见[交付记录](../reports/surfel-cos-optional-glb-20261117/README.md)。
