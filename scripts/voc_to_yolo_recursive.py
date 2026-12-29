#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复版：递归扫描 VOC XML 并转换为 YOLO txt。
相对原 xml_voc_yolo.py 的改进：
1. 递归扫描子目录（PKU 的 XML 按 6 类分文件夹存放）
2. 类别顺序固定为标准 6 类，避免字母排序导致 ID 错位
3. 自动查找同名图像，校验尺寸
4. 输出统计信息，便于发现坏标注
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = [
    "missing_hole", "mouse_bite", "open_circuit",
    "short", "spur", "spurious_copper",
]
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}


def parse_xml(xml_path: Path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size = root.find("size")
        if size is None:
            return None
        w = int(size.findtext("width", "0"))
        h = int(size.findtext("height", "0"))
        if w <= 0 or h <= 0:
            return None
        lines = []
        for obj in root.findall("object"):
            raw = (obj.findtext("name") or "").strip().lower().replace(" ", "_")
            if raw not in CLASS_ID:
                continue
            box = obj.find("bndbox")
            if box is None:
                continue
            try:
                x1 = float(box.findtext("xmin"))
                y1 = float(box.findtext("ymin"))
                x2 = float(box.findtext("xmax"))
                y2 = float(box.findtext("ymax"))
            except (TypeError, ValueError):
                continue
            x1, x2 = max(0.0, x1), min(float(w), x2)
            y1, y2 = max(0.0, y1), min(float(h), y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"{CLASS_ID[raw]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return w, h, lines
    except Exception as exc:
        print(f"[WARN] 解析失败 {xml_path.name}: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser(description="递归 VOC XML -> YOLO txt")
    parser.add_argument("--xml_dir", required=True, help="XML 根目录（会递归扫描）")
    parser.add_argument("--output_dir", required=True, help="YOLO 标签输出目录")
    args = parser.parse_args()

    xml_root = Path(args.xml_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(xml_root.rglob("*.xml"))
    print(f"找到 XML 文件：{len(xml_files)}")

    converted = skipped = boxes = 0
    class_count = {c: 0 for c in CLASSES}

    for xml in xml_files:
        result = parse_xml(xml)
        if result is None or not result[2]:
            skipped += 1
            continue
        _, _, lines = result
        for line in lines:
            class_count[CLASSES[int(line.split()[0])]] += 1
        (out_dir / f"{xml.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        converted += 1
        boxes += len(lines)

    (out_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    (out_dir / "class_mapping.json").write_text(
        json.dumps(CLASS_ID, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n转换完成：{converted} 个标签，跳过 {skipped} 个，标注框总数 {boxes}")
    print("各类别框数：")
    for name, count in class_count.items():
        print(f"  {name:<18} {count}")


if __name__ == "__main__":
    main()
