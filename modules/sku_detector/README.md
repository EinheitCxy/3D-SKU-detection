# SKU Detector

`bbox_gen.py` 使用 YOLO 对编号图片检测商品，每帧写一个 `detections_results/<frame>.json`，供 RetailEye 重建和匹配使用。默认权重路径为 `checkpoints/best.pt`，也可以传 `--model`。编号与原图对应。

从仓库根运行：

```bash
uv run --project modules/sku_detector python modules/sku_detector/bbox_gen.py \
  /path/to/dataset/images --output /path/to/dataset
```

通过 [完整视频入口](../../scripts/3d/pipeline/README.md) 调用时，使用 [开发指南中的检测环境](../../docs/development.md#python-与模型)。已经准备好检测与分类结果的 Omnio 请求，由 [Mapping 服务](../../services/mapping/README.md) 直接消费。
