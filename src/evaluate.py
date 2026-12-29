#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估脚本：在指定 split 上评测权重，输出 JSON（总体 + 每类 + 速度 + 复杂度）。

用法：
  python src/evaluate.py --weights runs/detect/base_board/weights/best.pt \
      --data data/pcb_yolo/board/data.yaml --split test --out report/metrics/base_board.json
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    # 自定义结构需要先注册模块
    import sys
    sys.path.insert(0, str(ROOT))
    from src.custom_modules import register_custom_modules
    register_custom_modules()
    if Path(args.out).exists():
        ap.error("评测文件已存在，请改用新路径")

    w = Path(args.weights)
    if not w.is_absolute():
        w = ROOT / w
    d = Path(args.data)
    if not d.is_absolute():
        d = ROOT / d

    model = YOLO(str(w))
    m = model.val(
        data=str(d),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=args.plots,
        workers=0,
        verbose=False,
    )

    names = model.names
    per_class = {}
    for i, cid in enumerate(m.ap_class_index):
        per_class[str(names[int(cid)])] = {
            "precision": float(m.box.p[i]),
            "recall": float(m.box.r[i]),
            "mAP50": float(m.box.ap50[i]),
            "mAP50-95": float(m.box.ap[i]),
        }

    result = {
        "weights": str(w),
        "data": str(d),
        "split": args.split,
        "overall": {
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
            "mAP50": float(m.box.map50),
            "mAP50-95": float(m.box.map),
        },
        "per_class": per_class,
        "speed_ms": getattr(m, "speed", {}),
        "params_M": sum(p.numel() for p in model.model.parameters()) / 1e6,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== {w.parent.parent.name} / {args.split} ===")
    print(f"mAP50    : {result['overall']['mAP50']:.4f}")
    print(f"mAP50-95 : {result['overall']['mAP50-95']:.4f}")
    print(f"P / R    : {result['overall']['precision']:.4f} / {result['overall']['recall']:.4f}")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
