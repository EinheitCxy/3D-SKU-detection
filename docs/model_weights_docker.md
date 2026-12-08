# Mapping 模型与镜像

完整镜像用本地 DA3 Hugging Face cache、SAM3.1 checkpoint 和 PromptDA Large checkpoint。
`services/mapping/build.sh` 接受这些路径：

| 变量 | 内容 |
|---|---|
| `DA3_MODEL_CACHE` | 完整 DA3 模型 cache，包含 blobs、refs 和所需 snapshot |
| `SAM3_CHECKPOINT_DIR` | 包含 `sam3.1_multiplex.pt` 的目录 |
| `PROMPTDA_CHECKPOINT` | PromptDA Large 的 `model.ckpt` |
| `PROMPTDA_SOURCE_DIR` | 本地 PromptDA checkout，含 DINOv2 推理源码 |

使用已有镜像更新代码时，`services/mapping/build_code_update.sh` 沿用镜像里的依赖和模型。构建命令见 [Mapping 服务](../services/mapping/README.md#构建)。
