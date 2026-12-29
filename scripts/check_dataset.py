#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据校验与统计脚本：
1. 检查图像/标签配对完整性
2. 统计缺陷框尺寸分布，输出 CSV 供论文画图
3. 统计类别分布、小目标占比（归一化面积 < 1%）
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = [
    "missing_hole", "mouse_bite", "open_circuit",
    "short", "spur", "spurious_copper",
]


def main():
    p = argparse.ArgumentParser(description="校验 YOLO 格式数据集")
    p.add_argument("--images_dir", required=True)
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--csv_out", default="defect_stats.csv")
    args = p.parse_args()

    img_dir = Path(args.images_dir)
    lbl_dir = Path(args.labels_dir)

    images = {f.stem: f for f in img_dir.rglob("*")
              if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")}
    labels = {f.stem: f for f in lbl_dir.rglob("*.txt")}

    missing_label = sorted(set(images) - set(labels))
    missing_image = sorted(set(labels) - set(images))

    print(f"图像数：{len(images)}　标签数：{len(labels)}")
    print(f"缺标签图像：{len(missing_label)}")
    print(f"缺图像标签：{len(missing_image)}")
    for name in missing_label[:10]:
        print(f"  [缺标签] {name}")
    for name in missing_image[:10]:
        print(f"  [缺图像] {name}")

    class_count = Counter()
    width_px, height_px, area_ratio = [], [], []
    empty_labels = []
    bad_lines = 0
    per_class_area = defaultdict(list)

    for stem, lbl in labels.items():
        lines = [x.strip() for x in lbl.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not lines:
            empty_labels.append(stem)
        img = images.get(stem)
        if img is None:
            continue
        try:
            from PIL import Image
            with Image.open(img) as im:
                iw, ih = im.size
        except Exception:
            iw, ih = 0, 0

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                bad_lines += 1
                continue
            try:
                cid = int(parts[0])
                w, h = float(parts[3]), float(parts[4])
            except ValueError:
                bad_lines += 1
                continue
            if not 0 <= cid < len(CLASSES):
                bad_lines += 1
                continue
            class_count[CLASSES[cid]] += 1
            area_ratio.append(w * h)
            per_class_area[CLASSES[cid]].append(w * h)
            if iw and ih:
                width_px.append(w * iw)
                height_px.append(h * ih)

    print(f"\n空标签文件：{len(empty_labels)}")
    print(f"格式错误标注行：{bad_lines}")
    print("\n各类别标注框数：")
    for c in CLASSES:
        print(f"  {c:<18} {class_count[c]}")

    if area_ratio:
        small = sum(1 for a in area_ratio if a < 0.01)
        tiny = sum(1 for a in area_ratio if a < 0.003)
        print(f"\n标注框总数：{len(area_ratio)}")
        print(f"小目标占比（归一化面积<1%）：{small / len(area_ratio):.2%}")
        print(f"极小目标占比（<0.3%）：{tiny / len(area_ratio):.2%}")
        if width_px:
            print(f"平均框宽：{sum(width_px) / len(width_px):.1f} px")
            print(f"平均框高：{sum(height_px) / len(height_px):.1f} px")

    with open(args.csv_out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "count", "avg_area_ratio", "small_ratio"])
        for c in CLASSES:
            areas = per_class_area[c]
            if not areas:
                continue
            writer.writerow([
                c, len(areas),
                f"{sum(areas) / len(areas):.6f}",
                f"{sum(1 for a in areas if a < 0.01) / len(areas):.4f}",
            ])
    print(f"\n统计 CSV 已输出：{args.csv_out}")


if __name__ == "__main__":
    main()
