#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 PCB 板号划分数据集（board-disjoint），避免板级泄漏。
同时生成一份"官方随机划分"作为对照实验数据。

用法示例：
  python scripts/split_by_board.py --images_dir data/raw/images --labels_dir data/raw/labels
"""

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

BOARD_RE = re.compile(r"^(\d+)[_-]")


def get_board(name: str):
    m = BOARD_RE.match(name)
    return m.group(1) if m else None


def build_pairs(images_dir: Path, labels_dir: Path):
    pairs = []
    for img in sorted(images_dir.rglob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        label = labels_dir / f"{img.stem}.txt"
        if label.exists():
            pairs.append((img, label))
    return pairs


def write_split(dst_root: Path, split_name: str, pairs, copy: bool):
    img_dir = dst_root / split_name / "images"
    lbl_dir = dst_root / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for img, lbl in pairs:
        if copy:
            shutil.copy2(img, img_dir / img.name)
            shutil.copy2(lbl, lbl_dir / lbl.name)
        else:
            (img_dir / img.name).symlink_to(img.resolve())
            (lbl_dir / lbl.name).symlink_to(lbl.resolve())
    return len(pairs)


def write_yaml(dst_root: Path):
    yaml = (
        f"path: {dst_root.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "nc: 6\n"
        "names: [missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper]\n"
    )
    (dst_root / "data.yaml").write_text(yaml, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="按板号划分 PKU-Market-PCB")
    p.add_argument("--images_dir", required=True)
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--board_output", default="data/board_split")
    p.add_argument("--random_output", default="data/random_split")
    p.add_argument("--val_boards", default="")
    p.add_argument("--test_boards", default="")
    p.add_argument("--val_ratio", type=float, default=0.3)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--copy", action="store_true", help="复制文件而非软链接")
    args = p.parse_args()

    img_root = Path(args.images_dir)
    lbl_root = Path(args.labels_dir)
    pairs = build_pairs(img_root, lbl_root)
    print(f"带标签的样本总数：{len(pairs)}")

    if not pairs:
        raise SystemExit("未找到任何图像-标签配对，请检查路径")

    by_board = defaultdict(list)
    no_board = []
    for img, lbl in pairs:
        board = get_board(img.stem)
        if board:
            by_board[board].append((img, lbl))
        else:
            no_board.append((img, lbl))

    print("各板样本数：")
    for b in sorted(by_board):
        print(f"  板 {b}: {len(by_board[b])}")
    if no_board:
        print(f"[WARN] {len(no_board)} 个样本无法解析板号，将全部放入训练集")

    board_ids = sorted(by_board)
    if args.val_boards:
        val_boards = set(args.val_boards.split(","))
    else:
        k = max(1, round(len(board_ids) * args.val_ratio))
        val_boards = set(board_ids[:k])
    if args.test_boards:
        test_boards = set(args.test_boards.split(","))
    else:
        k = max(1, round(len(board_ids) * args.test_ratio))
        test_boards = set(board_ids[-k:]) - val_boards

    board_train = [x for b in board_ids if b not in val_boards | test_boards for x in by_board[b]]
    board_val = [x for b in board_ids if b in val_boards for x in by_board[b]]
    board_test = [x for b in board_ids if b in test_boards for x in by_board[b]]
    board_train += no_board

    board_root = Path(args.board_output)
    counts = {
        "train": write_split(board_root, "train", board_train, args.copy),
        "val": write_split(board_root, "val", board_val, args.copy),
        "test": write_split(board_root, "test", board_test, args.copy),
    }
    write_yaml(board_root)

    meta = {
        "method": "board-disjoint",
        "val_boards": sorted(val_boards),
        "test_boards": sorted(test_boards),
        "counts": counts,
    }
    (board_root / "split_info.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 对照：官方随机划分（同一批样本，随机打乱）
    rng = random.Random(42)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    n = len(shuffled)
    nt, nv = int(n * 0.7), int(n * 0.2)
    rand_root = Path(args.random_output)
    rcounts = {
        "train": write_split(rand_root, "train", shuffled[:nt], args.copy),
        "val": write_split(rand_root, "val", shuffled[nt:nt + nv], args.copy),
        "test": write_split(rand_root, "test", shuffled[nt + nv:], args.copy),
    }
    write_yaml(rand_root)
    (rand_root / "split_info.json").write_text(
        json.dumps({"method": "random", "seed": 42, "counts": rcounts},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== 按板划分 ===")
    print(f"验证板：{sorted(val_boards)}　测试板：{sorted(test_boards)}")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print("\n=== 随机划分（对照）===")
    for k, v in rcounts.items():
        print(f"  {k}: {v}")
    print(f"\n数据集配置：{board_root / 'data.yaml'} / {rand_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
