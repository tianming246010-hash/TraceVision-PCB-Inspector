#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比"整图缩放推理"与"切片推理"在测试集上的精度与耗时。
输出 COCO 风格 mAP@0.5 / mAP@0.5:0.95、召回、平均耗时。
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_gt(label_path, w, h):
    """读取 YOLO 标签，返回 [N,4] xyxy 像素坐标与类别。"""
    boxes, classes = [], []
    if not label_path.exists():
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append([x1, y1, x2, y2])
        classes.append(c)
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(classes, dtype=int)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0)


def compute_ap(preds, gts, n_classes, iou_thr, num_gt):
    """preds: list of (img_idx, cls, conf, box)；gts: dict img_idx -> (boxes, classes)。"""
    by_cls = defaultdict(list)
    for img_idx, cls, conf, box in preds:
        by_cls[cls].append((conf, img_idx, box))

    aps = []
    for c in range(n_classes):
        items = sorted(by_cls.get(c, []), key=lambda x: -x[0])
        npos = sum((gts[i][1] == c).sum() for i in gts)
        if npos == 0:
            continue
        used = {i: np.zeros(len(gts[i][0]), dtype=bool) for i in gts}
        tp = np.zeros(len(items))
        fp = np.zeros(len(items))
        for k, (conf, img_idx, box) in enumerate(items):
            gb, gc = gts[img_idx]
            sel = gc == c
            if sel.sum() == 0:
                fp[k] = 1
                continue
            ious = iou_matrix(box[None], gb[sel])[0]
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr and not used[img_idx][np.where(sel)[0][j]]:
                tp[k] = 1
                used[img_idx][np.where(sel)[0][j]] = True
            else:
                fp[k] = 1
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / max(npos, 1)
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        # 全点插值
        mrec = np.concatenate([[0], recall, [1]])
        mpre = np.concatenate([[1], precision, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        aps.append(ap)
    return float(np.mean(aps)) if aps else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--out", default="report/metrics/slicing_compare.json")
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(ROOT))
    from src.custom_modules import register_custom_modules
    register_custom_modules()
    from src.sliced_inference import sliced_predict, full_predict
    from ultralytics import YOLO

    w = Path(args.weights)
    if not w.is_absolute():
        w = ROOT / w
    model = YOLO(str(w))

    img_dir = Path(args.images)
    lbl_dir = Path(args.labels)
    images = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".png", ".jpeg")])
    if args.max_images:
        images = images[:args.max_images]
    print(f"测试图片数：{len(images)}")

    gts = {}
    for i, p in enumerate(images):
        img = cv2.imread(str(p))
        h, wd = img.shape[:2]
        gts[i] = load_gt(lbl_dir / (p.stem + ".txt"), wd, h)

    results = {}
    for mode in ("full", "sliced"):
        preds = []
        t0 = time.time()
        for i, p in enumerate(images):
            img = cv2.imread(str(p))
            if mode == "full":
                b, s, c = full_predict(model, img, imgsz=args.imgsz, conf=args.conf)
            else:
                b, s, c = sliced_predict(model, img, imgsz=args.imgsz,
                                         overlap=args.overlap, conf=args.conf)
            for k in range(len(b)):
                preds.append((i, int(c[k]), float(s[k]), b[k]))
        elapsed = time.time() - t0

        thresholds = np.arange(0.5, 0.96, 0.05)
        ap50 = compute_ap(preds, gts, len(model.names), 0.5, None)
        aps = [compute_ap(preds, gts, len(model.names), t, None) for t in thresholds]
        results[mode] = {
            "mAP50": ap50,
            "mAP50-95": float(np.mean(aps)),
            "num_dets": len(preds),
            "ms_per_image": elapsed / max(len(images), 1) * 1000,
        }
        print(f"[{mode}] mAP50={ap50:.4f} mAP50-95={np.mean(aps):.4f} "
              f"检出={len(preds)} 耗时={results[mode]['ms_per_image']:.1f}ms/张")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
