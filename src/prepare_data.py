#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据准备：PKU-Market-PCB (COCO) -> YOLO 格式，并生成两套划分。

产出：
  data/pcb_yolo/board/   # 按板划分（board-disjoint，核心实验）
  data/pcb_yolo/random/  # 随机划分（对照，复现文献做法）

每套都含 train/val/test 的 images、labels 与 data.yaml。
"""

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

CLASSES = [
    "missing_hole", "mouse_bite", "open_circuit",
    "short", "spur", "spurious_copper",
]
BOARD_RE = re.compile(r"^(\d+)_")


def load_coco(path: Path):
    with path.open(encoding="utf-8") as f:
        d = json.load(f)
    images = {im["id"]: im for im in d["images"]}
    anns = defaultdict(list)
    for a in d["annotations"]:
        anns[a["image_id"]].append(a)
    cat_name = {c["id"]: c["name"] for c in d["categories"]}
    cat_id = {v: i for i, v in enumerate(CLASSES)}
    return images, anns, cat_name, cat_id


def coco_to_yolo_lines(anns, img, cat_name, cat_id):
    """把一张图的所有 COCO 标注转成 YOLO 行。"""
    w, h = img["width"], img["height"]
    lines = []
    for a in anns:
        name = cat_name.get(a["category_id"])
        if name is None:
            continue
        cid = cat_id[name]
        x, y, bw, bh = a["bbox"]
        if bw <= 1 or bh <= 1:
            continue
        cx = min(max((x + bw / 2) / w, 0.0), 1.0)
        cy = min(max((y + bh / 2) / h, 0.0), 1.0)
        nw = min(bw / w, 1.0)
        nh = min(bh / h, 1.0)
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def board_of(filename: str):
    m = BOARD_RE.match(filename)
    return m.group(1) if m else None


def materialize(items, img_src: Path, dst_root: Path, split: str, copy: bool):
    img_dir = dst_root / split / "images"
    lbl_dir = dst_root / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for filename, lines in items:
        src = img_src / filename
        if not src.exists():
            print(f"  [跳过] 图像不存在: {filename}")
            continue
        if copy:
            shutil.copy2(src, img_dir / filename)
        else:
            dst = img_dir / filename
            if not dst.exists():
                dst.symlink_to(src.resolve())
        (lbl_dir / (Path(filename).stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )


def write_yaml(root: Path, split_desc: dict):
    cfg = {
        "path": str(root.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    with (root / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    (root / "split_info.json").write_text(
        json.dumps(split_desc, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_dir", default="data/raw/anno/pcb_cocoanno")
    ap.add_argument("--images_dir", default="data/raw/images")
    ap.add_argument("--out_dir", default="data/pcb_yolo")
    ap.add_argument("--copy", action="store_true", default=True,
                    help="复制而非软链接（Windows 默认需管理员权限建软链，故默认复制）")
    ap.add_argument("--link", dest="copy", action="store_false")
    ap.add_argument("--val_boards", default="10,11")
    ap.add_argument("--test_boards", default="09,12")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    coco_dir = Path(args.coco_dir)
    img_src = Path(args.images_dir)
    out_root = Path(args.out_dir)

    # 合并官方 train/val 的标注（官方那套划分本身有板级泄漏，这里只取样本）
    all_items = {}
    for split_file in ("train.json", "val.json"):
        p = coco_dir / split_file
        if not p.exists():
            continue
        images, anns, cat_name, cat_id = load_coco(p)
        for iid, img in images.items():
            fn = img["file_name"]
            all_items[fn] = coco_to_yolo_lines(anns.get(iid, []), img, cat_name, cat_id)

    print(f"总样本（去重后）：{len(all_items)}")

    by_board = defaultdict(list)
    no_board = []
    for fn, lines in all_items.items():
        b = board_of(fn)
        if b:
            by_board[b].append((fn, lines))
        else:
            no_board.append((fn, lines))

    print("\n各板样本数：")
    for b in sorted(by_board):
        print(f"  板 {b}: {len(by_board[b])}")
    if no_board:
        print(f"  无板号: {len(no_board)}")

    # ---------- 方案 A：按板划分 ----------
    val_boards = set(args.val_boards.split(","))
    test_boards = set(args.test_boards.split(","))
    if val_boards & test_boards:
        ap.error("验证板和测试板不能重叠")
    if any((out_root / part).exists() for part in ("random", "board")):
        ap.error("输出已存在，请使用新的 --out_dir")
    board_root = out_root / "board"
    board_root.mkdir(parents=True, exist_ok=True)

    splits = {"train": [], "val": [], "test": []}
    for b in sorted(by_board):
        if b in test_boards:
            splits["test"].extend(by_board[b])
        elif b in val_boards:
            splits["val"].extend(by_board[b])
        else:
            splits["train"].extend(by_board[b])
    splits["train"].extend(no_board)

    for split, items in splits.items():
        materialize(items, img_src, board_root, split, args.copy)
        print(f"  [board] {split}: {len(items)}")

    write_yaml(board_root, {
        "method": "board-disjoint",
        "val_boards": sorted(val_boards),
        "test_boards": sorted(test_boards),
        "counts": {k: len(v) for k, v in splits.items()},
    })

    # ---------- 方案 B：随机划分（对照） ----------
    rng = random.Random(args.seed)
    pool = [(fn, lines) for fn, lines in all_items.items()]
    rng.shuffle(pool)
    n = len(pool)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    rand_splits = {
        "train": pool[:n_train],
        "val": pool[n_train:n_train + n_val],
        "test": pool[n_train + n_val:],
    }
    random_root = out_root / "random"
    random_root.mkdir(parents=True, exist_ok=True)
    for split, items in rand_splits.items():
        materialize(items, img_src, random_root, split, args.copy)
        print(f"  [random] {split}: {len(items)}")
    write_yaml(random_root, {
        "method": "random",
        "seed": args.seed,
        "counts": {k: len(v) for k, v in rand_splits.items()},
    })

    # ---------- 统计 ----------
    print("\n=== 标注框统计 ===")
    for name, root in (("board", board_root), ("random", random_root)):
        cls_count = Counter()
        for split in ("train", "val", "test"):
            for lbl in (root / split / "labels").glob("*.txt"):
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        cls_count[CLASSES[int(line.split()[0])]] += 1
        print(f"[{name}] 总数 {sum(cls_count.values())}")
        for c in CLASSES:
            print(f"    {c:<18} {cls_count[c]}")

    print(f"\n完成：{board_root} 与 {random_root}")


if __name__ == "__main__":
    main()
