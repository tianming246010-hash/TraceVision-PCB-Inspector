#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验总调度：依次训练 6 组实验，再统一在 test 集评估，汇总成表。

支持断点续跑：已存在 metrics_summary.json 的实验会跳过训练。
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
RUNS = ROOT / "runs" / "detect"
METRICS = ROOT / "report" / "metrics"
LOGS = ROOT / "logs"
for p in (METRICS, LOGS):
    p.mkdir(parents=True, exist_ok=True)

EPOCHS = 120
BATCH = 8

EXPERIMENTS = [
    # name, model, pretrained, data, desc
    ("base_random", "yolo11n.pt", None, "data/pcb_yolo/random/data.yaml", "YOLO11n 基线（随机划分）"),
    ("base_board", "yolo11n.pt", None, "data/pcb_yolo/board/data.yaml", "YOLO11n 基线（按板划分）"),
    ("p2_board", "configs/yolo11n_p2.yaml", "yolo11n.pt", "data/pcb_yolo/board/data.yaml", "+P2 小目标头（按板）"),
    ("ema_board", "configs/yolo11n_ema.yaml", "yolo11n.pt", "data/pcb_yolo/board/data.yaml", "+EMA 注意力（按板）"),
    ("p2ema_board", "configs/yolo11n_p2_ema.yaml", "yolo11n.pt", "data/pcb_yolo/board/data.yaml", "+P2+EMA 完整模型（按板）"),
    ("p2ema_random", "configs/yolo11n_p2_ema.yaml", "yolo11n.pt", "data/pcb_yolo/random/data.yaml", "+P2+EMA（随机划分对照）"),
]


def run(cmd, log_file):
    print(f"\n>>> {' '.join(str(c) for c in cmd)}")
    with log_file.open("w", encoding="utf-8") as f:
        proc = subprocess.run(
            [str(c) for c in cmd],
            cwd=str(ROOT),
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return proc.returncode


def main():
    summary = []
    for name, model, pretrained, data, desc in EXPERIMENTS:
        run_dir = RUNS / name
        done_file = run_dir / "metrics_summary.json"
        if done_file.exists() and (run_dir / "weights" / "best.pt").exists():
            print(f"[跳过训练] {name} 已完成")
        else:
            cmd = [PY, "src/train.py", "--model", model, "--data", data,
                   "--name", name, "--epochs", EPOCHS, "--batch", BATCH]
            if pretrained:
                cmd += ["--pretrained", pretrained]
            code = run(cmd, LOGS / f"train_{name}.log")
            if code != 0 or not (run_dir / "weights" / "best.pt").exists():
                print(f"[失败] {name} 训练退出码 {code}，跳过评估")
                summary.append({"name": name, "desc": desc, "error": f"train exit {code}"})
                continue

        # 评估
        split = "test"
        out_json = METRICS / f"{name}.json"
        code = run(
            [PY, "src/evaluate.py",
             "--weights", f"runs/detect/{name}/weights/best.pt",
             "--data", data, "--split", split,
             "--out", f"report/metrics/{name}.json",
             "--plots"],
            LOGS / f"eval_{name}.log",
        )
        if code != 0 or not out_json.exists():
            print(f"[失败] {name} 评估退出码 {code}")
            summary.append({"name": name, "desc": desc, "error": f"eval exit {code}"})
            continue

        m = json.loads(out_json.read_text(encoding="utf-8"))
        summary.append({
            "name": name,
            "desc": desc,
            "data": data,
            "mAP50": m["overall"]["mAP50"],
            "mAP50-95": m["overall"]["mAP50-95"],
            "precision": m["overall"]["precision"],
            "recall": m["overall"]["recall"],
            "params_M": m.get("params_M"),
            "speed_ms": m.get("speed_ms", {}),
        })

    (ROOT / "report" / "results_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print(f"{'实验':<16}{'mAP50':>9}{'mAP50-95':>11}{'P':>9}{'R':>9}{'参数量M':>10}")
    print("-" * 78)
    for s in summary:
        if "error" in s:
            print(f"{s['name']:<16}  失败: {s['error']}")
            continue
        print(f"{s['name']:<16}{s['mAP50']:>9.4f}{s['mAP50-95']:>11.4f}"
              f"{s['precision']:>9.4f}{s['recall']:>9.4f}{(s['params_M'] or 0):>10.3f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
