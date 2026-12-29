#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
适配 RTX 4060 Laptop (8GB) 的训练脚本。
相对原 train_quick.py：开启 AMP、按显卡调整 batch/workers、路径改为可配置。

用法：
  python scripts/train_pcb.py --data data/board_split/data.yaml --name baseline_board --epochs 100
  python scripts/train_pcb.py --data data/random_split/data.yaml --name baseline_random --epochs 100
"""

import argparse
import multiprocessing
import os
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="YOLO PCB 缺陷检测训练（4060 适配）")
    p.add_argument("--data", default="data/board_split/data.yaml")
    p.add_argument("--model", default="yolo11n.pt", help="权重路径，可用本地源码的模型")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16, help="4060 8GB 建议 16，OOM 降到 8")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--name", default="baseline")
    p.add_argument("--project", default="runs/detect")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--copy_paste", type=float, default=0.1,
                   help="小目标增强，PCB 缺陷建议 0.1~0.3")
    args = p.parse_args()

    if not Path(args.model).exists() and not Path(args.model).name.endswith(".pt"):
        raise SystemExit(f"权重文件不存在：{args.model}")

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=4,
        name=args.name,
        project=args.project,
        amp=True,            # 4060 支持 Tensor Core，混合精度显著加速
        cache="ram",         # 数据集小，缓存到内存加快训练
        cozy=False,
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        patience=args.patience,
        save_period=10,
        # 适合小目标/工业缺陷的增强组合
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=10.0,        # 旋转鲁棒性
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=args.copy_paste,
        close_mosaic=10,
        val=True,
        plots=True,
    )

    metrics = results.results_dict if hasattr(results, "results_dict") else {}
    print("\n=== 训练完成 ===")
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
