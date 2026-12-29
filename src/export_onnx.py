#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出 ONNX 并做一次推理校验，用于论文"模型部署"章节。

用法：
  python src/export_onnx.py --weights runs/detect/p2ema_board/weights/best.pt
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--out", default="weights")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(ROOT))
    from src.custom_modules import register_custom_modules
    register_custom_modules()
    from ultralytics import YOLO

    w = Path(args.weights)
    if not w.is_absolute():
        w = ROOT / w
    model = YOLO(str(w))

    path = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True)
    print(f"ONNX 已导出：{path}")

    # 推理校验
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    dummy = np.random.rand(1, 3, args.imgsz, args.imgsz).astype(np.float32)
    inp = sess.get_inputs()[0].name
    outs = sess.run(None, {inp: dummy})
    print(f"ONNX 推理校验通过，输出张量数：{len(outs)}，首输出形状：{outs[0].shape}")

    size_mb = Path(path).stat().st_size / 1e6
    print(f"模型体积：{size_mb:.1f} MB")


if __name__ == "__main__":
    main()
