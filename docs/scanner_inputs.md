# Scanner 输入：DA3 + K/E、PromptDA 与本地路径

当前接口把采集数据、模型推理和工作流交付分开。输入不需要 ZIP、config.json、NPZ、delivery
或单独的 frame_ids。支持可选的图片内嵌身份；相机 JSON 的 frames 秒 key 按**数值升序**读取。

## Docker BSON

`POST /api`，`Content-Type: application/bson`。调用方 BSON dumps，服务 BSON loads；成功响应也使用 BSON。

```python
{
    "taskID": "Omnio当前任务ID",
    "images": [rgb_0_bytes, rgb_1_bytes, rgb_3_bytes],
    "depths": [depth_0_bytes, depth_1_bytes, depth_3_bytes],
    "confidences": [confidence_0_bytes, confidence_1_bytes, confidence_3_bytes],
    "cameras": cameras_json_object,
    "skus": [sku_0_json, sku_1_json, sku_3_json],
    "export_glb": False  # 可省略；Boolean，勾选才导出GLB
}
```

| 字段 | 契约 |
|---|---|
| taskID | 必填字符串，Omnio当前任务ID；COS目录原样使用此ID，不生成新UUID |
| images | JPG/PNG 原始 bytes 列表，不用 Base64 |
| depths | 单通道 uint16 PNG bytes 列表，毫米，0为无效 |
| confidences | 单通道 uint8 PNG bytes 列表，值0/1/2，与 depth 同尺寸 |
| cameras | cameras.json 解析后的对象，原图 K 和米制 OpenCV camera-to-world |
| skus | 每帧检测/分类 JSON 对象列表；原接口的逐帧 JSON 字符串也支持 |
| export_glb | 可选Boolean，默认false；true才烘焙并返回GLB bytes |

LiDAR 请求的四个列表须等长，并与 cameras.frames 数量相同，最多180帧。例中秒 key 为 `"0","1","3"`，
第三项对应第3秒。未启用下述身份关联时，调用方按此顺序提供数据。
业务字段继续直接读取并转换，不增加相机刚体或 confidence 值域预校验。模型调度仍采用180帧上限。

**图片内嵌身份是 optional，不增加必填 BSON 字段。** 新 App 在每张图片中保存
`{"scan_id":"本次扫描UUID","frame_id":2}`，frame_id 为整数秒。
JPEG 使用 EXIF ImageDescription（tag 270），值为 `scanner_frame:` 后接紧凑 JSON；
PNG 使用 `tEXt`，keyword 为 `scanner_frame`，值为相同 JSON。元数据读取不解码像素。

- 所有相关图片都有标记：images、depths、confidences 可分别乱序，服务按 frame_id 独立关联到相机 key。
  **skus[i] 始终属于收到的 images[i]**，与 RGB 使用同一置换；SKU 不需要额外 ID。
  普通 images + skus 请求也支持此规则，按内嵌 frame_id 数值升序排序。
- 没有标记，或只有部分图片带标记：**整批跳过自动重排，保留所有列表的收到顺序**。
  此时上游仍须按相机 key 数值升序对齐各列表；服务无法恢复缺失的身份信息。
- 完整标记存在但重复帧、混入不同扫描或 ID 集与相机不一致时，报告具体配对错误。
  cameras 顶层可选的 scan_id 存在时也参与扫描身份比对，不要求旧 cameras 文件补此字段。

只有无标记输入仍需避免文件名字典序 `0.png, 1.png, 10.png, 11.png, 2.png`。
上传时应保留原始图片 bytes；重新编码、截图或去除 EXIF/PNG 文本可能丢失标记。
本地目录入口继续按数值文件 stem 查找对应帧，不依赖内嵌身份。

RGB 尺寸只读取首张图片头；depth/confidence 直接解码为数组。调用方保证同次请求网格一致、RGB/depth 视场对应。不缩放手机采集数据，
模型预处理时再变换 RGB/K。PromptDA 固定长边1008、FP16 autocast、batch2；深度提示保留原生网格。

HTTP 按实际提供的字段选择模型，不需要 backend 开关：

| 输入字段 | 路线 |
|---|---|
| images、skus | 原始 DA3，自行预测相机 |
| images、skus、cameras | DA3 + Scanner K/E，保留模型原生米制深度 |
| images、skus、cameras、depths、confidences | PromptDA + LiDAR |

无 LiDAR 的 App 包只含 images/ + cameras.json。调用方加上逐帧 SKU，使用第二条路线；
不发送 depths/confidences，不制造全零传感器图。只要提供其中一个传感器字段，仍按完整 LiDAR
请求读取；缺另一个字段会报错，不会静默切换为 DA3。
DA3 + K/E 按上述 optional 标记规则对齐 images/skus，支持顶层共享或逐帧 K/E。
原图 K 在 DA3 内按实际预处理调整，c2w 只求逆一次得到 w2c；
复用既有 DA3 修复版的 `align_to_input_ext_scale=False`，保留原生米制深度和输入 w2c，
不再按轨迹拟合的尺度缩放深度。DA3 继续使用长边504及其原生 confidence。
适配层只消费上述字段，其他顶层字段忽略；不使用 scanner_bundle、delivery、config、frame_ids。

## 相机与 SKU JSON

cameras 保持 App 格式，新采集增加可选的 scan_id。每种矩阵可顶层共享，或逐帧变化；存在顶层共享矩阵时优先读取共享值：

```json
{
  "scan_id": "d6b4047d-e80d-477a-86fd-02c813f8a85e",
  "intrinsics": [[1400, 0, 960], [0, 1400, 720], [0, 0, 1]],
  "frames": {
    "0": {"extrinsics": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
    "1": {"extrinsics": [[1,0,0,0.1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
  }
}
```

以上数值只示意结构。K 是原图像素坐标的3×3矩阵；E 是 row-major 4×4 OpenCV **c2w**，
平移单位米。后端求逆得到 w2c，不增加轨迹尺度拟合。

每帧 SKU 结构为：

```json
{
  "classes": {"det": ["商品"], "cls": ["12345^示例商品"]},
  "objects": [{
    "position": [100, 200, 300, 500],
    "classes": {"det": 0, "cls": 0},
    "confidences": {"det": 0.98, "cls": 0.95}
  }]
}
```

position 为原图 `[x1,y1,x2,y2]`；classes 的值是标签数组索引；cls 标签必须为 `sku_id^sku_name`。
没有检测的帧仍须保留条目，可使用空 classes 数组和 objects 列表。服务不运行 detector/classifier。

## 本地入口

此处本地 CLI 仍面向完整 LiDAR 数据，直接提供三个目录和两个 JSON 文件；RGB + K/E 使用上面的 HTTP 三字段入口。
skus.json 是与相机秒 key 数值升序对应的逐帧列表。

```bash
uv run python -m services.mapping.local \
  --images-dir /data/scan/images \
  --depths-dir /data/scan/depths \
  --confidences-dir /data/scan/confidences \
  --cameras-path /data/scan/cameras.json \
  --skus-path /data/skus.json \
  --output-dir Output/scan_result
```

输入目录可以位于不同位置，文件按不补零的秒 ID 命名（如1.jpg、2.jpg）；cameras key 使用相同秒数。
默认使用项目的 PromptDA 源码和 Large checkpoint，可显式指定 `--promptda-repo`、`--checkpoint`。
输出目录须为新目录；默认返回 `global_skus_path` 和 `scene_surfel_path`，增加 `--scene-format glb` 则返回 `scene_glb_path`，供下一节点直接读取。
本地入口不编码 BSON、不打输出 ZIP、不访问 COS，原图使用符号链接，运行期间输入文件需保持可用。

只重建点云而不运行 matching 时，可用相同的四个 RGB-D 路径参数：

```bash
uv run python scripts/3d/scanner/reconstruct.py \
  --images-dir /data/scan/images --depths-dir /data/scan/depths \
  --confidences-dir /data/scan/confidences --cameras-path /data/scan/cameras.json \
  --candidate promptda --promptda-repo PromptDA \
  --checkpoint PromptDA/checkpoints/vitl/model.ckpt --output Output/scan_cloud
```

## Scanner 匹配

本地路径和 BSON 请求共用 `run_complete_pipeline`。重建阶段固定 Scanner 相机，用足够视差的跨帧纹理校正米制深度，匹配直接从同一缓存反投影。PVS 提供实例 mask，匹配解决相邻帧的候选竞争，去重在有双向纹理证据时重连断开的轨迹。已证实跨多件商品的框保留在 `global_skus` 中，带有 `compound_detection: true` 和 `is_deduplicated: true`。Surfel 导出根据跨帧 ID 分配重叠面的几何、纹理和点选归属。输入字段沿用上表。

## 场景输出与文件读写

请求可选Boolean `export_glb`，默认false。HTTP成功响应固定为：

```python
{
    "global_skus": [frame_json_string, ...],
    "scene_surfel_url": "https://<bucket>.cos.<region>.myqcloud.com/<prefix>/<taskID>/scene.sfp",
    "scene_glb": None  # export_glb=true时为GLB bytes
}
```

`export_glb`传原生Boolean，不传字符串。HTTP不再使用scene_format选择格式；该参数只保留在本地CLI。
`global_skus`保留输入classes/objects，增加global_id/is_deduplicated，不返回内部classification。
自动配对时按相机秒key数值升序返回；未配对时保留输入对应关系。

每次HTTP请求生成SFP后以文件流同步上传COS，上传完成才返回`scene_surfel_url`。容器从运行时环境读取
`COS_SECRET_ID`、`COS_SECRET_KEY`、`COS_BUCKET`、`COS_REGION`、`COS_KEY_PREFIX`，不把凭据打入镜像。
COS路径使用请求中的Omnio taskID；文件名scene.sfp，不生成viewer_bundle.zip。上传失败返回HTTP500，不返回成功链接。相同task_id重试会覆盖该任务scene.sfp；对象设置Cache-Control:no-cache，避免读取旧缓存。
Viewer直接打开 `http://服务器:5175/?scene=<URL编码后的scene_surfel_url>`；英文入口为5178；也可直接使用 `?recognition_task_id=<同一个task_id>`，Viewer读取该任务目录的scene.sfp。COS须允许Viewer来源的跨域GET。

默认不烘焙GLB、不读取整份SFP到BSON，`scene_glb`为BSON null（Python None）。`export_glb=true`才额外烘焙GLB，
以BSON binary放入同一个`scene_glb`字段；GLB不上传COS。调用方可保存为.glb供外部工具读取。两个文件复用同一份
Surfel generation，不重复DA3/PromptDA或matching；GLB沿用CPU/encoder2/LOD/128色设置。
请求完成后临时目录清理；本地CLI仍返回持久路径、不访问COS。详见[Surfel交付](surfel_delivery.md)。

HTTP RGB 原字节仅落盘一次以供现有模型/matching/纹理接口读取，没有JPEG重编码；SKU JSON仍落盘供下游读取。
这不是全内存流水线。标记检测只扫描 bytes、读取相关图片头；无标记 RGB 不预解码，
Scanner 读取首张 RGB 图片头获取尺寸。depth/confidence 在内存解码，不另写 PNG。
相机/传感器和原始预测直接传内存，只写最终 matching/Viewer 共用的 scene NPZ。
SFP 的 JSON/数组使用无损 DEFLATE1，JPEG 保留原字节。上传/导出完成后请求临时目录清理；BSON仅在请求GLB时持有其bytes。
JSON解析、索引、媒体解码、矩阵求逆和核心推理中的自然错误仍由 API 返回 HTTP 500 traceback；
适配层不额外包装字段校验错误。核心算法的容量设置和内部检查保持现有行为。

## App 文件

LiDAR 新采集包含 `cameras.json`、`images/`、`depths/`、`confidences/`；无 LiDAR 只需前两项。不保存或导出 config.json。
文件名使用不补零的整数秒：`images/0.jpg`、`images/1.jpg`、`depths/1.png`、`confidences/1.png`。
本地按文件名的数值与 cameras key 关联，已有补零文件仍可读取；Docker bytes 列表通过可选内嵌身份关联。
新 App 在单次 JPEG 编码时写入身份，传感器 PNG 追加一个文本 chunk，不二次编码深度或 confidence。
本地 capture_metadata.json / capture_frames.jsonl 仍保留采集诊断（含尺寸），不参与算法输入；
尺寸一致性检查及 cameras.json 最后原子发布的完成语义保持。
已有扫描中的 config.json 不读取、不删除。App 的系统分享 ZIP 可作文件搬运，算法接口不消费该 ZIP。
