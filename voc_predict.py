#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VOC 实例分割推理 / 可视化脚本
=============================
用 COCO 预训练的 Mask R-CNN 在 VOC 图片上直接推理，把结果画成对比图。
**不需要训练**，用来验证整条链路通不通、看效果。

用法 (WSL 的 d2 环境):
    python voc_predict.py                        # 默认跑 val 里 6 张
    python voc_predict.py --n 12 --score 0.4     # 12 张，置信度阈值 0.4
    python voc_predict.py --weights output/voc_maskrcnn/model_final.pth   # 用自己训练的权重
"""
import argparse
import os
import random
import sys
import numpy as np

try:
    from iopath.common.file_io import PathManager
    PathManager._enable_logging = False
except Exception:
    pass

import torch
import detectron2
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.utils.logger import setup_logger

import cv2

setup_logger()

DEFAULT_DATA_ROOT = "/mnt/d/python/FILE/scientificProject1/deep learning/Pascal.voc/VOCdevkit"


def build_predictor(weights, score_thresh, device, min_size, max_size, num_classes):
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    )
    cfg.MODEL.WEIGHTS = weights or model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.DEVICE = device
    cfg.INPUT.MIN_SIZE_TEST = min_size
    cfg.INPUT.MAX_SIZE_TEST = max_size
    return DefaultPredictor(cfg), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--split", default="val", choices=["train", "val", "trainval"])
    ap.add_argument("--year", default="VOC2012", choices=["VOC2007", "VOC2012"])
    ap.add_argument("--n", type=int, default=6, help="可视化多少张")
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--weights", default="")
    ap.add_argument("--num-classes", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-size", type=int, default=640)
    ap.add_argument("--max-size", type=int, default=800)
    ap.add_argument("--out", default="./output/voc_pred")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"detectron2 {detectron2.__version__}  torch {torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}  {p.total_memory / 1024**3:.1f} GB  sm_{p.major}{p.minor}")

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)

    # 直接用 ImageSets/Segmentation 的 id 列表，不依赖 detectron2 的 dataset 注册
    split_file = os.path.join(args.data_root, args.year, "ImageSets", "Segmentation",
                              args.split + ".txt")
    if not os.path.exists(split_file):
        split_file = os.path.join(args.data_root, args.year, "ImageSets", "Main",
                                  args.split + ".txt")
    with open(split_file) as f:
        ids = [l.strip().split()[0] for l in f if l.strip()]
    print(f"{args.year}/{args.split}: {len(ids)} 张可选")

    predictor, cfg = build_predictor(args.weights, args.score, args.device,
                                     args.min_size, args.max_size, args.num_classes)

    # VOC 的 20 类名字，用于可视化标签
    from voc_maskrcnn import VOC_CLASSES
    MetadataCatalog.get("voc_pred_tmp").set(thing_classes=list(VOC_CLASSES))

    picked = random.sample(ids, min(args.n, len(ids)))
    total_inst = 0
    for i, fid in enumerate(picked, 1):
        img_path = os.path.join(args.data_root, args.year, "JPEGImages", fid + ".jpg")
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [{i}] 读不到 {img_path}")
            continue
        out = predictor(img)
        inst = out["instances"].to("cpu")
        n = len(inst)
        total_inst += n
        scores = inst.scores.tolist() if n else []
        classes = [VOC_CLASSES[c] for c in inst.pred_classes.tolist()] if n else []
        print(f"  [{i}/{len(picked)}] {fid}: {n} 个实例  "
              f"{list(zip(classes, [round(s, 2) for s in scores]))[:5]}")

        v = Visualizer(img[:, :, ::-1], metadata=MetadataCatalog.get("voc_pred_tmp"),
                       scale=1.0, instance_mode=ColorMode.IMAGE)
        vis = v.draw_instance_predictions(inst)
        save_path = os.path.join(args.out, f"{fid}_pred.jpg")
        cv2.imwrite(save_path, vis.get_image()[:, :, ::-1])

    print(f"\n共 {total_inst} 个预测实例，图已保存到 {os.path.abspath(args.out)}")
    print("PREDICT OK")


if __name__ == "__main__":
    main()
