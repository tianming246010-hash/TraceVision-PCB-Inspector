# -*- coding: utf-8 -*-
"""断点续训：恢复 leak_leaky 实验（从 epoch 85 继续到 120）。

背景：该实验首次运行在 epoch 85 被中断（非模型报错），
      权重与优化器状态完好保存在 last.pt，可无损续训。

注意：Windows 下 DataLoader 使用 spawn 启动子进程，
      必须在 __main__ 保护块内调用 train()，否则会抛
      "An attempt has been made to start a new process before ..."。
"""
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    last = root / "runs" / "detect" / "leak_leaky" / "weights" / "last.pt"

    if not last.exists():
        print("[FAIL] 找不到 last.pt:", last)
        return 1

    from ultralytics import YOLO

    print("[RESUME] from", last, flush=True)
    model = YOLO(str(last))
    # resume=True 会读取同目录 args.yaml 并接着 last.pt 的 epoch 继续
    model.train(resume=True)
    print("[DONE] resume finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
