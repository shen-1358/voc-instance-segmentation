#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pascal VOC 实例分割 (Mask R-CNN) 训练 / 评估脚本
================================================
用 detectron2 在 Pascal VOC 上做**实例分割**（每个目标独立的 mask + 类别 + 框）。

数据集: VOC2012 SegmentationObject (2913 张) + VOC2007 (422 张)
标注格式: mode=P 调色板 PNG, 像素值 1..N 是实例 id, 0=背景, 255=忽略

用法 (在 WSL 的 d2 环境里):
    python voc_maskrcnn.py --check                 # 只检查数据集，不训练
    python voc_maskrcnn.py --iters 3000            # 训练
    python voc_maskrcnn.py --eval-only --weights output/model_final.pth
"""
import argparse
import os
import sys
import numpy as np
import xml.etree.ElementTree as ET

# --- 静音 iopath telemetry 的无害报错 (AttributeError: _evt) ---
try:
    from iopath.common.file_io import PathManager
    PathManager._enable_logging = False
except Exception:
    pass

from PIL import Image
import pycocotools.mask as mask_util

import torch
import detectron2
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultTrainer, DefaultPredictor, launch
from detectron2.evaluation import COCOEvaluator
from detectron2.structures import BoxMode
from detectron2.utils.logger import setup_logger

setup_logger()

VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)

DEFAULT_DATA_ROOT = "/mnt/d/python/FILE/scientificProject1/deep learning/Pascal.voc/VOCdevkit"


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def load_voc_instance(data_dir, split, iou_thresh=0.3, include_difficult=True,
                      split_source="segmentation"):
    """把 VOC 转成 detectron2 实例分割格式 (含 segmentation RLE)。

    split_source:
      "segmentation" -> 用 ImageSets/Segmentation/<split>.txt（只含有实例标注的图，快）
      "main"         -> 用 ImageSets/Main/<split>.txt（全部图，缺 mask 的自动跳过）
    """
    sub = "Segmentation" if split_source == "segmentation" else "Main"
    split_file = os.path.join(data_dir, "ImageSets", sub, split + ".txt")
    if not os.path.exists(split_file):
        split_file = os.path.join(data_dir, "ImageSets", "Main", split + ".txt")
    with open(split_file) as f:
        fileids = [l.strip().split()[0] for l in f if l.strip()]

    dicts = []
    n_objs = n_matched = n_skip = 0
    for fid in fileids:
        xml_path = os.path.join(data_dir, "Annotations", fid + ".xml")
        img_path = os.path.join(data_dir, "JPEGImages", fid + ".jpg")
        png_path = os.path.join(data_dir, "SegmentationObject", fid + ".png")
        if not (os.path.exists(xml_path) and os.path.exists(img_path) and os.path.exists(png_path)):
            n_skip += 1
            continue

        root = ET.parse(xml_path).getroot()
        objs = []
        for o in root.findall("object"):
            name = o.find("name").text
            if name not in VOC_CLASSES:
                continue
            diff = int(o.findtext("difficult", "0") or 0)
            if diff == 1 and not include_difficult:
                continue
            b = o.find("bndbox")
            bbox = [float(b.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")]
            bbox[0] -= 1.0
            bbox[1] -= 1.0
            objs.append({"name": name, "bbox": bbox, "difficult": diff})

        if not objs:
            n_skip += 1
            continue

        seg = np.array(Image.open(png_path))
        inst_labels = [int(v) for v in np.unique(seg) if v not in (0, 255)]
        if not inst_labels:
            n_skip += 1
            continue

        # 预计算每个实例的 mask 和 bbox
        masks = []
        for v in inst_labels:
            m = (seg == v)
            ys, xs = np.where(m)
            masks.append({
                "label": v,
                "mask": m,
                "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
            })

        # 贪心 IoU 匹配 XML 目标 <-> mask 实例
        used = set()
        annotations = []
        for o in objs:
            n_objs += 1
            best_s, best_j = -1.0, -1
            for j, m in enumerate(masks):
                if j in used:
                    continue
                s = _iou(o["bbox"], m["bbox"])
                if s > best_s:
                    best_s, best_j = s, j
            if best_j < 0 or best_s < iou_thresh:
                continue
            used.add(best_j)
            m = masks[best_j]
            rle = mask_util.encode(
                np.asfortranarray(m["mask"].astype(np.uint8))
            )
            if isinstance(rle["counts"], bytes):
                rle["counts"] = rle["counts"].decode("ascii")
            annotations.append({
                "category_id": VOC_CLASSES.index(o["name"]),
                "bbox": o["bbox"],
                "bbox_mode": BoxMode.XYXY_ABS,
                "segmentation": rle,
                "iscrowd": 0,
            })
            n_matched += 1

        if not annotations:
            n_skip += 1
            continue

        h, w = seg.shape
        dicts.append({
            "file_name": img_path,
            "image_id": fid,
            "height": int(h),
            "width": int(w),
            "annotations": annotations,
        })

    print(f"[{split}] images={len(dicts)}  objects={n_objs}  matched={n_matched}  "
          f"skipped={n_skip}  match_rate={n_matched / max(1, n_objs):.3f}")
    return dicts


def register_voc(data_root, include_difficult=True):
    """注册 voc_2012_train / voc_2012_val / voc_2012_trainval / voc_2007_trainval"""
    specs = [
        # (注册名, 年份, split, 用哪个 ImageSets 子目录)
        ("voc_2012_train", "VOC2012", "train", "segmentation"),
        ("voc_2012_val", "VOC2012", "val", "segmentation"),
        ("voc_2012_trainval", "VOC2012", "trainval", "segmentation"),
        ("voc_2007_trainval", "VOC2007", "trainval", "segmentation"),
        ("voc_2007_train", "VOC2007", "train", "segmentation"),
        ("voc_2007_val", "VOC2007", "val", "segmentation"),
        ("voc_all_trainval", "VOC2012+VOC2007", "trainval", "segmentation"),
    ]
    for name, year, split, src in specs:
        if year == "VOC2012+VOC2007":
            d1 = os.path.join(data_root, "VOC2012")
            d2 = os.path.join(data_root, "VOC2007")
            if not (os.path.isdir(d1) and os.path.isdir(d2)):
                continue
            DatasetCatalog.register(
                name,
                lambda d1=d1, d2=d2, s=split: (
                    load_voc_instance(d1, s, include_difficult=include_difficult,
                                      split_source=src)
                    + load_voc_instance(d2, s, include_difficult=include_difficult,
                                        split_source=src)
                ),
            )
            MetadataCatalog.get(name).set(
                thing_classes=list(VOC_CLASSES),
                thing_dataset_id_to_contiguous_id={i: i for i in range(len(VOC_CLASSES))},
                evaluator_type="coco",
            )
            continue
        d = os.path.join(data_root, year)
        if not os.path.isdir(d):
            print(f"WARN: {d} 不存在，跳过 {name}")
            continue
        DatasetCatalog.register(
            name,
            lambda d=d, s=split, src=src: load_voc_instance(
                d, s, include_difficult=include_difficult, split_source=src
            ),
        )
        MetadataCatalog.get(name).set(
            thing_classes=list(VOC_CLASSES),
            thing_dataset_id_to_contiguous_id={i: i for i in range(len(VOC_CLASSES))},
            evaluator_type="coco",
            dirname=d,
        )


class VOCMaskTrainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        os.makedirs(output_folder, exist_ok=True)
        return COCOEvaluator(dataset_name, output_dir=output_folder)


def build_cfg(args):
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    )
    cfg.DATASETS.TRAIN = (args.train_dataset,)
    cfg.DATASETS.TEST = (args.eval_dataset,)
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.MODEL.WEIGHTS = args.weights or model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    cfg.SOLVER.IMS_PER_BATCH = args.batch
    cfg.SOLVER.BASE_LR = args.lr
    cfg.SOLVER.MAX_ITER = args.iters
    cfg.SOLVER.STEPS = (int(args.iters * 0.7), int(args.iters * 0.9))
    cfg.SOLVER.WARMUP_ITERS = min(1000, max(100, args.iters // 10))
    cfg.SOLVER.CHECKPOINT_PERIOD = max(500, args.iters // 5)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(VOC_CLASSES)
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
    cfg.TEST.EVAL_PERIOD = max(500, args.iters // 5)
    cfg.MODEL.DEVICE = args.device
    # VOC 图片只有 ~500x375，缩小输入能显著提速
    cfg.INPUT.MIN_SIZE_TRAIN = (args.min_size,)
    cfg.INPUT.MAX_SIZE_TRAIN = args.max_size
    cfg.INPUT.MIN_SIZE_TEST = args.min_size
    cfg.INPUT.MAX_SIZE_TEST = args.max_size
    cfg.OUTPUT_DIR = args.output
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    return cfg


def main():
    ap = argparse.ArgumentParser("VOC instance segmentation with detectron2")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--output", default="./output/voc_maskrcnn")
    ap.add_argument("--train-dataset", default="voc_2012_trainval")
    ap.add_argument("--eval-dataset", default="voc_2012_val")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2, help="IMS_PER_BATCH，8G 显存建议 2")
    ap.add_argument("--lr", type=float, default=0.0025)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-size", type=int, default=640)
    ap.add_argument("--max-size", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", default="")
    ap.add_argument("--check", action="store_true", help="只检查数据集")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--exclude-difficult", action="store_true")
    ap.add_argument("--num-gpus", type=int, default=1)
    args = ap.parse_args()

    print(f"detectron2 {detectron2.__version__}  torch {torch.__version__}  "
          f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}  "
              f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    register_voc(args.data_root, include_difficult=not args.exclude_difficult)

    if args.check:
        for name in ["voc_2012_train", "voc_2012_val", "voc_2007_trainval"]:
            if name in DatasetCatalog.list():
                ds = DatasetCatalog.get(name)
                n_ann = sum(len(d["annotations"]) for d in ds)
                print(f"  {name}: {len(ds)} images, {n_ann} instances, "
                      f"classes={len(MetadataCatalog.get(name).thing_classes)}")
        print("CHECK OK")
        return

    cfg = build_cfg(args)

    if args.eval_only:
        if not args.weights:
            print("--eval-only 需要同时指定 --weights")
            sys.exit(1)
        from detectron2.evaluation import COCOEvaluator as CE
        from detectron2.engine import DefaultPredictor
        cfg.MODEL.WEIGHTS = args.weights
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
        predictor = DefaultPredictor(cfg)
        from detectron2.data import build_detection_test_loader
        from detectron2.evaluation import inference_on_dataset
        results = inference_on_dataset(
            predictor.model, build_detection_test_loader(cfg, args.eval_dataset),
            CE(args.eval_dataset, output_dir=os.path.join(cfg.OUTPUT_DIR, "inference")),
        )
        print(results)
        return

    trainer = VOCMaskTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()


if __name__ == "__main__":
    main()
