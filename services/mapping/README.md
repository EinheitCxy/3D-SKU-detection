# Omnio Global-ID Mapping

Mapping 服务由 `services.mapping.api:app` 提供。客户端以 BSON 调用 `POST /api`，传入 `taskID`、`images`、`skus`，Scanner 可追加 `cameras`、`depths`、`confidences`。响应包含逐帧 `global_skus`、COS 上的 `scene_surfel_url` 和 `scene_glb`。将 `export_glb` 设为 `true` 可获取 GLB bytes。完整字段和顺序规则见[Scanner 输入接口](../../docs/scanner_inputs.md)。

服务通过单 Uvicorn worker 和请求锁串行执行模型工作。上传 SFP 成功后返回链接，临时数据随请求清理。

## 本地 Scanner

直接从仓库根使用 `uv run python -m services.mapping.local`，传入图片、深度、confidence 路径和相机、SKU JSON。完整命令见[本地入口](../../docs/scanner_inputs.md#本地入口)。

## 构建

两个构建入口共用 [源码上下文脚本](prepare_app_context.sh)，只将推理需要的服务、核心代码和模型源文件交给 Docker。默认使用本 checkout 的核心和模型源码，可通过 `DA3_SOURCE_DIR`、`SAM31_SOURCE_DIR` 和 `PROMPTDA_SOURCE_DIR` 指定其他本地源码。

基于已有 Mapping 镜像更新代码层：

```bash
BASE_IMAGE=global-id-mapping:<existing-tag> \
IMAGE_TAG=global-id-mapping:local-update \
  bash services/mapping/build_code_update.sh
```

完整离线构建使用本地 `harbor-cn.lingmouai.com/alg/sku-classifier-base:0.0.4`、已填充的 uv cache、冻结的根锁文件、OpenCV wheel、Ubuntu 22.04 amd64 的 X11/OpenGL .deb 和三组模型权重。所需模型位置见[恢复说明](../../docs/model_weights_docker.md)。

```bash
DA3_MODEL_CACHE=/path/to/da3-hf-cache \
SAM3_CHECKPOINT_DIR=/path/to/sam31-checkpoint-dir \
PROMPTDA_CHECKPOINT=/path/to/model.ckpt \
OPENCV_WHEEL_DIR=/path/to/wheels \
SYSTEM_DEB_DIR=/path/to/system-debs \
IMAGE_TAG=global-id-mapping:local \
  bash services/mapping/build.sh
```

可以通过 `PREPARE_SYSTEM_DEPS_ONLY=1 bash services/mapping/build.sh` 单独准备 .deb。这一步需要访问 Ubuntu 的包仓库。两个镜像构建入口均使用本地基础镜像和离线构建上下文。

## 运行

参考 [环境变量模板](.env.example)，将实际值填入本地 env 文件并按需指定 GPU。服务在容器内监听 80。

```bash
docker run --rm --gpus device=0 --shm-size=2g -p 3714:80 \
  --env-file /path/to/mapping.env global-id-mapping:local
curl -fsS http://127.0.0.1:3714/openapi.json
```

Viewer 使用 `?recognition_task_id=<taskID>`，也可直接加载响应中的 SFP URL。 [Web Viewer](../../modules/viewer_web/README.md)
