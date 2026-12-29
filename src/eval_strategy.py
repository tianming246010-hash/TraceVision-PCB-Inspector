#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理策略统一对比实验：输入分辨率 ×（是否切片 / 切片尺度）。

动机
----
PKU-Market-PCB 的缺陷实测边长中位数为 68 像素，整图缩放到 640 输入后
等效只有约 16 像素。直觉上"切片推理"（SAHI 思路）应当显著提升召回，
但实测发现：在原生分辨率上 1:1 切片会**放大**缺陷相对尺寸，
使其偏离训练分布，反而全面失效。本脚本把这一现象量化。

实验组
------
1. full@480 / full@640 / full@960 / full@1280
   —— 整图推理，仅改变网络输入分辨率
2. slice(tile=640)@640 / slice(tile=1280)@640 / slice(tile=1920)@640
   —— 切片边长变化，网络输入固定 640，形成不同的"放大倍数"
      magnification = tile / imgsz

输出
----
report/metrics/strategy_compare.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_slicing import compute_ap, load_gt  # noqa: E402


def evaluate(model, images, gts, mode, imgsz, tile=None,
             conf=0.01, overlap=0.2, iou_nms=0.5):
    """跑一种推理配置，返回指标字典。"""
    from src.sliced_inference import full_predict, sliced_predict

    preds = []
    t0 = time.time()
    for i, p in enumerate(images):
        img = cv2.imread(str(p))
        if mode == "full":
            b, s, c = full_predict(model, img, imgsz=imgsz, conf=conf)
        else:
            b, s, c = sliced_predict(model, img, imgsz=imgsz, tile=tile,
                                     overlap=overlap, conf=conf, iou=iou_nms)
        for k in range(len(b)):
            preds.append((i, int(c[k]), float(s[k]), b[k]))
    elapsed = time.time() - t0

    n_cls = len(model.names)
    ap50 = compute_ap(preds, gts, n_cls, 0.5, None)
    aps = [compute_ap(preds, gts, n_cls, t, None)
           for t in np.arange(0.5, 0.96, 0.05)]

    # 召回近似：命中 GT 的比例（IoU>=0.5，不限类别置信度）
    return {
        "mode": mode,
        "imgsz": imgsz,
        "tile": tile,
        "mAP50": float(ap50),
        "mAP50-95": float(np.mean(aps)),
        "num_dets": len(preds),
        "dets_per_image": len(preds) / max(len(images), 1),
        "ms_per_image": elapsed / max(len(images), 1) * 1000,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/p2ema_board/weights/best.pt")
    ap.add_argument("--images", default="data/pcb_yolo/board/test/images")
    ap.add_argument("--labels", default="data/pcb_yolo/board/test/labels")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out", default="report/metrics/strategy_compare.json")
    args = ap.parse_args()

    from src.custom_modules import register_custom_modules
    register_custom_modules()
    from ultralytics import YOLO

    w = Path(args.weights)
    if not w.is_absolute():
        w = ROOT / w
    model = YOLO(str(w))

    img_dir = ROOT / args.images if not Path(args.images).is_absolute() else Path(args.images)
    lbl_dir = ROOT / args.labels if not Path(args.labels).is_absolute() else Path(args.labels)
    images = sorted([p for p in img_dir.glob("*")
                     if p.suffix.lower() in (".jpg", ".png", ".jpeg")])
    if args.max_images:
        images = images[:args.max_images]
    print(f"测试图片数：{len(images)}  权重：{w}")

    gts = {}
    for i, p in enumerate(images):
        img = cv2.imread(str(p))
        h, wd = img.shape[:2]
        gts[i] = load_gt(lbl_dir / (p.stem + ".txt"), wd, h)
    mean_w = float(np.mean([cv2.imread(str(p)).shape[1] for p in images]))
    print(f"平均图像宽度：{mean_w:.0f} px")

    configs = [
        ("full", 480, None),
        ("full", 640, None),
        ("full", 960, None),
        ("full", 1280, None),
        ("slice", 640, 640),
        ("slice", 640, 1280),
        ("slice", 640, 1920),
    ]

    rows = []
    for mode, imgsz, tile in configs:
        tag = f"full@{imgsz}" if mode == "full" else f"slice(tile={tile})@{imgsz}"
        r = evaluate(model, images, gts, mode, imgsz, tile, conf=args.conf)
        r["tag"] = tag
        # 下采样比 = 原图像素 / 送入网络的像素（越小说明缺陷占的像素越多）
        if mode == "slice":
            r["downsample"] = round(tile / imgsz, 2)
        else:
            r["downsample"] = round(mean_w / imgsz, 2)
        rows.append(r)
        print(f"{tag:22s} mAP50={r['mAP50']:.4f} mAP50-95={r['mAP50-95']:.4f} "
              f"检出/张={r['dets_per_image']:.1f} 耗时={r['ms_per_image']:.0f}ms "
              f"下采样={r['downsample']:.2f}x")

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
