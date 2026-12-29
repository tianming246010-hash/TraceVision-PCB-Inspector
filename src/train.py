#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一训练脚本（RTX 4060 适配）。

示例：
  # 基线（按板划分）
  python src/train.py --model yolo11n.pt --data data/pcb_yolo/board/data.yaml --name base_board
  # 基线（随机划分）
  python src/train.py --model yolo11n.pt --data data/pcb_yolo/random/data.yaml --name base_random
  # 改进模型（P2+EMA，按板划分）
  python src/train.py --model configs/yolo11n_p2_ema.yaml --data data/pcb_yolo/board/data.yaml --name p2ema_board --pretrained yolo11n.pt

训练结束会把关键指标写入 runs/detect/<name>/metrics_summary.json。
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def build_model(model_arg, pretrained=None):
    is_yaml = model_arg.endswith(".yaml")
    if is_yaml:
        import sys
        sys.path.insert(0, str(ROOT))
        from src.custom_modules import register_custom_modules
        register_custom_modules()
        model = YOLO(str(ROOT / model_arg) if not Path(model_arg).is_absolute() else model_arg)
        if pretrained:
            p = Path(pretrained)
            p = p if p.is_absolute() else ROOT / p
            if not p.is_file():
                raise FileNotFoundError(p)
            model.load(str(p))
    else:
        p = Path(model_arg)
        p = p if p.is_absolute() else ROOT / p
        model = YOLO(str(p) if p.exists() else model_arg)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--pretrained", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    print(f"[INFO] GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"[INFO] 数据集: {args.data}")

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise SystemExit(f"数据集配置不存在：{data_path}")

    model = build_model(args.model, args.pretrained)

    project_dir = Path(args.project)
    if not project_dir.is_absolute():
        project_dir = ROOT / project_dir
    project_dir.mkdir(parents=True, exist_ok=True)

    if (project_dir / args.name).exists():
        ap.error("训练目录已存在，请改用新名称")
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_dir),
        name=args.name,
        exist_ok=False,
        pretrained=True,
        optimizer="auto",
        amp=not args.no_amp,
        cache=False,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        # PCB 缺陷为小目标，增强以几何变换为主
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.1,
        close_mosaic=10,
        val=True,
        plots=True,
        verbose=True,
    )

    # 汇总指标
    save_dir = Path(results.save_dir)
    metrics = {}
    rd = getattr(results, "results_dict", {}) or {}
    for k, v in rd.items():
        try:
            metrics[k] = float(v)
        except (TypeError, ValueError):
            pass

    # 模型复杂度
    try:
        from ultralytics.utils.torch_utils import get_flops
        n_params = sum(p.numel() for p in model.model.parameters())
        flops = get_flops(model.model, args.imgsz)
        metrics["params_M"] = n_params / 1e6
        metrics["gflops"] = flops
    except Exception:
        pass

    metrics["model"] = args.model
    metrics["data"] = str(data_path)
    metrics["epochs"] = args.epochs
    metrics["imgsz"] = args.imgsz
    metrics["batch"] = args.batch

    (save_dir / "metrics_summary.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== 训练完成 ===")
    for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"):
        if k in metrics:
            print(f"{k}: {metrics[k]:.4f}")
    print(f"结果目录: {save_dir}")


if __name__ == "__main__":
    main()
