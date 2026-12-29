"""Equal-size replacement by defect class. Never modify the historical experiment."""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]


def load_items(src_root: Path):
    """从已有的 board 划分中收集 (图像路径, 标签路径, 板号)。"""
    items = []
    for split in ("train", "val", "test"):
        img_dir = src_root / split / "images"
        lbl_dir = src_root / split / "labels"
        for img in sorted(img_dir.glob("*")):
            if img.suffix.lower() not in (".jpg", ".png", ".jpeg"):
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                raise FileNotFoundError(lbl)
            else:
                items.append((img, lbl, img.name[:2]))
    return items


def materialize(pairs, dst_root: Path, split: str):
    idir = dst_root / split / "images"
    ldir = dst_root / split / "labels"
    idir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    for img, lbl, _ in pairs:
        shutil.copy2(img, idir / img.name)
        shutil.copy2(lbl, ldir / lbl.name)
    return len(pairs)


def write_yaml(root):
    cfg = {
        "path": str(root.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 6,
        "names": CLASSES,
    }
    with (root / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/pcb_yolo/board")
    ap.add_argument("--out", default="data/pcb_yolo/matched")
    ap.add_argument("--test_boards", default="09,12")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    items = load_items(src)
    print(f"总样本 {len(items)}")

    test_boards = set(args.test_boards.split(","))
    by_board = defaultdict(list)
    for img, lbl, b in items:
        by_board[b].append((img, lbl, b))

    rng = random.Random(args.seed)
    test_pairs, leak_extra = [], []
    for b in sorted(test_boards):
        pool = sorted(by_board[b], key=lambda x: x[0].name)
        rng.shuffle(pool)
        k = int(len(pool) * args.ratio)
        test_pairs.extend(pool[:k])
        leak_extra.extend(pool[k:])

    train_pairs = [p for img, lbl, b in items for p in [(img, lbl, b)]
                   if b not in test_boards and b not in {"10", "11"}]
    val_pairs = [p for img, lbl, b in items for p in [(img, lbl, b)] if b in {"10", "11"}]

    print(f"测试集 {len(test_pairs)} / 训练集(不含同板) {len(train_pairs)} / "
          f"泄漏补充 {len(leak_extra)} / 验证集 {len(val_pairs)}")

    if not 0 < args.ratio < 1 or not test_boards or not test_boards <= by_board.keys() or test_boards & {"10","11"}:
        ap.error("测试板号或比例无效")
    if not val_pairs or not test_pairs or not leak_extra:
        ap.error("空划分")
    replaced, matched = replace_by_class(train_pairs, leak_extra, rng)
    out.mkdir(parents=True, exist_ok=False)
    for name, train in (("clean", train_pairs), ("leaky", matched)):
        root = out / name
        for split, pairs in (("train", train), ("val", val_pairs), ("test", test_pairs)):
            materialize(pairs, root, split)
        write_yaml(root)
    manifest = dict(seed=args.seed, ratio=args.ratio, removed=[i.name for i,_,_ in replaced],
                    added=[i.name for i,_,_ in leak_extra], test=sorted(i.name for i,_,_ in test_pairs))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"两组各 {len(matched)} 张训练图，替换 {len(replaced)} 张")


def replace_by_class(train, extra, rng):
    def category(item):
        ids = {line.split()[0] for line in item[1].read_text().splitlines() if line.strip()}
        if len(ids) != 1:
            raise ValueError(f"预期单类图像: {item[1]}")
        return ids.pop()
    pools = defaultdict(list)
    for item in train:
        pools[category(item)].append(item)
    for group in pools.values():
        rng.shuffle(group)
    removed = []
    for item in extra:
        group = pools[category(item)]
        if not group:
            raise ValueError("同类图像不足")
        removed.append(group.pop())
    missing = set(removed)
    return removed, [item for item in train if item not in missing] + extra


if __name__ == "__main__":
    main()
