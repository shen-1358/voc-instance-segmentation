# VOC Instance Segmentation with Detectron2

Pascal VOC 2007/2012 上的 **Mask R-CNN 实例分割**：把 VOC 的实例标注（Separate mask PNG + 框）转成
detectron2/COCO 格式并训练，再用训练好的模型做推理可视化。

- 训练 / 评估：`voc_maskrcnn.py`
- 推理 / 可视化：`voc_predict.py`
- 详细使用说明：[`VOC_README.md`](VOC_README.md)

## 做了什么

- **数据集转换**：解析 `Annotations/*.xml`（类别 + 框）与 `SegmentationObject/*.png`（调色板实例 mask，
  0=背景 255=忽略），用 IoU 贪心匹配把 XML 目标与 mask 实例对齐（阈值 0.3，实测匹配率约 99%），
  mask 编码成 COCO RLE，注册为 detectron2 数据集（`voc_2012_train` / `voc_2012_val` /
  `voc_2012_trainval` / `voc_2007_trainval` / `voc_all_trainval`）。
- **训练**：`COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x` 配置，20 类 VOC，默认 3000 iter，
  batch 2，lr 0.0025，input 640~800，定期在 val 上跑 COCO 评测（segm/AP、bbox/AP）。
- **推理**：COCO 预训练权重或自训权重均可，随机抽 val/trainval 图片，输出 "图 + 实例 mask + 类别 + 置信度" 可视化。

## 用法

在 WSL 的 `d2` 环境里（detectron2 0.6 / torch 2.6.0+cu126）：

```bash
python voc_maskrcnn.py --check                       # 校验数据集（不训练）
python voc_maskrcnn.py --iters 3000                  # 训练
python voc_maskrcnn.py --eval-only --weights ./output/voc_maskrcnn/model_final.pth
python voc_predict.py --n 12 --score 0.4             # 推理可视化
```

## 数据

Pascal VOCdevkit（VOC2007 + VOC2012，仅 SegmentationObject 有实例 mask）不随仓库提交，
按 [VOC_README.md](VOC_README.md) 说明放到本地后用 `--data-root` 指定路径即可。

## 环境

- Python + PyTorch（CUDA）、detectron2 0.6、pycocotools、OpenCV、Pillow
- 本机实测：RTX 4060 Laptop 8 GB，IMS_PER_BATCH=2 显存约 4.5 GB
