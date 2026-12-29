#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补跑多 seed 实验（base_board 与 p2ema_board 各 seed=1,2），并汇总均值±方差。

断点续跑：若 runs/detect/<name>/weights/best.pt 与 report/metrics/<name>.json 均已存在则跳过。
预计耗时：约 1.5–2 小时（RTX 4060 Laptop）。

用法：
    python tools/run_multiseed.py
    python tools/run_multiseed.py --dry-run   # 只打印命令
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DATA = "data/pcb_yolo/board/data.yaml"
JOBS = [
    ("base_board", "yolo11n.pt", None),
    ("p2ema_board", "configs/yolo11n_p2_ema.yaml", "yolo11n.pt"),
]
SEEDS = [1, 2]


def run(cmd, log):
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write("\n>>> " + " ".join(str(c) for c in cmd) + "\n")
        p = subprocess.run([str(c) for c in cmd], cwd=str(ROOT),
                           stdout=f, stderr=subprocess.STDOUT, text=True)
    return p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    log = ROOT / "logs" / "multiseed.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    for prefix, model, pretrained in JOBS:
        for seed in SEEDS:
            name = f"{prefix}_s{seed}"
            weights = ROOT / "runs" / "detect" / name / "weights" / "best.pt"
            metric = ROOT / "report" / "metrics" / f"{name}.json"
            if weights.exists() and metric.exists():
                print(f"[跳过] {name} 已存在", flush=True)
                continue

            cmd = [PY, "src/train.py", "--model", model, "--data", DATA,
                   "--name", name, "--seed", str(seed),
                   "--epochs", "120", "--batch", "8", "--imgsz", "640"]
            if pretrained:
                cmd += ["--pretrained", pretrained]
            if args.dry_run:
                print(" ".join(str(c) for c in cmd))
            elif run(cmd, log) != 0:
                print(f"[警告] {name} 训练返回非零，仍尝试评估", flush=True)

            ev = [PY, "src/evaluate.py", "--weights", str(weights),
                  "--data", DATA, "--split", "test", "--out", f"report/metrics/{name}.json"]
            if args.dry_run:
                print(" ".join(str(c) for c in ev))
            else:
                run(ev, log)

    if args.dry_run:
        return

    print("\n=== 三次运行汇总（含已有 seed=0）===", flush=True)
    import numpy as np
    for prefix, _, _ in JOBS:
        files = [ROOT / "report" / "metrics" / f"{prefix}.json"]
        files += [ROOT / "report" / "metrics" / f"{prefix}_s{s}.json" for s in SEEDS]
        rows = [json.loads(p.read_text(encoding="utf-8"))["overall"]
                for p in files if p.exists()]
        for k in ("mAP50", "mAP50-95", "precision", "recall"):
            a = np.array([r[k] for r in rows])
            print(f"{prefix:14s} {k:10s} {a.mean():.4f} ± {a.std():.4f}  n={len(a)}")


if __name__ == "__main__":
    main()
