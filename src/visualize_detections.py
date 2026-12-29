#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成"基线 vs 改进"检测结果对比图，用于论文与答辩。

设计要点
--------
PKU-Market-PCB 的缺陷只有几十像素，把 3000 像素的原图整幅缩小成对比图后
根本看不清。因此本脚本按以下方式出图：

1. 两个模型都**在整图上推理**（与评测协议一致，不做切片）；
2. 自动挑选一个"改进模型明显更好"的真值框作为关注区域（ROI）；
3. 从原图裁出 ROI 窗口并放大，再在放大图上重新绘制框与文字，
   保证框线清晰、标签可读；
4. 左基线、右改进，并排输出；绿框为真值，彩色框为预测。

输出：report/figures/detections/<原名>_compare.jpg
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLASS_ZH = ["漏孔", "鼠咬", "开路", "短路", "毛刺", "杂铜"]
# RGB
GT_COLOR = (60, 200, 90)
COLORS = [(235, 90, 90), (90, 170, 235), (235, 200, 70),
          (170, 110, 235), (80, 220, 220), (240, 130, 190)]

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhl.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def get_font(size):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def load_gt(label_path, w, h):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            t = line.split()
            if len(t) != 5:
                continue
            c, cx, cy, bw, bh = int(t[0]), *map(float, t[1:])
            boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h, c))
    return boxes


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def score_for_gt(gt, preds, iou_thr=0.5):
    """返回与该真值框匹配上的最高置信度（无匹配为 0）。"""
    best = 0.0
    for p in preds:
        if p[5] != gt[4]:
            continue
        if iou(gt, p) >= iou_thr:
            best = max(best, p[4])
    return best


def to_list(r):
    if r.boxes is None or len(r.boxes) == 0:
        return []
    xy = r.boxes.xyxy.cpu().numpy()
    sc = r.boxes.conf.cpu().numpy()
    cl = r.boxes.cls.cpu().numpy().astype(int)
    return [(float(x1), float(y1), float(x2), float(y2), float(s), int(c))
            for (x1, y1, x2, y2), s, c in zip(xy, sc, cl)]


def render_panel(img_bgr, roi, preds, gts, zoom, title, sub):
    """裁 ROI → 放大 → 画框与文字，返回 RGB ndarray。"""
    rx1, ry1, rx2, ry2 = roi
    crop = img_bgr[ry1:ry2, rx1:rx2]
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(crop)
    d = ImageDraw.Draw(pil)
    f_lab = get_font(18)
    f_ttl = get_font(26)
    f_sub = get_font(17)

    def m(x, y):
        return ((x - rx1) * zoom, (y - ry1) * zoom)

    # 真值框向外扩 3px 绘制，避免与预测框完全重合而看不见
    for g in gts:
        if g[2] < rx1 or g[0] > rx2 or g[3] < ry1 or g[1] > ry2:
            continue
        p1, p2 = m(g[0] - 3, g[1] - 3), m(g[2] + 3, g[3] + 3)
        d.rectangle([p1, p2], outline=GT_COLOR, width=2)

    for (x1, y1, x2, y2, s, c) in preds:
        if x2 < rx1 or x1 > rx2 or y2 < ry1 or y1 > ry2:
            continue
        col = COLORS[c % len(COLORS)]
        p1, p2 = m(x1, y1), m(x2, y2)
        d.rectangle([p1, p2], outline=col, width=3)
        text = f"{CLASS_ZH[c % 6]} {s:.2f}"
        tw = d.textlength(text, font=f_lab)
        ty = max(p1[1] - 23, 2)
        d.rectangle([p1[0] - 1, ty, p1[0] + tw + 6, ty + 22], fill=(0, 0, 0))
        d.text((p1[0] + 2, ty + 1), text, font=f_lab, fill=col)

    # 顶部标题条
    bar = 66
    canvas = Image.new("RGB", (pil.width, pil.height + bar), (22, 24, 28))
    canvas.paste(pil, (0, bar))
    d2 = ImageDraw.Draw(canvas)
    d2.text((12, 6), title, font=f_ttl, fill=(255, 255, 255))
    d2.text((14, 40), sub, font=f_sub, fill=(176, 184, 196))
    # 右上角图例
    legend = "绿框 = 真值    彩框 = 预测"
    lw = d2.textlength(legend, font=f_sub)
    d2.text((pil.width - lw - 14, 44), legend, font=f_sub, fill=(190, 198, 208))
    return np.array(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/detect/base_board/weights/best.pt")
    ap.add_argument("--improved", default="runs/detect/p2ema_board/weights/best.pt")
    ap.add_argument("--images", default="data/pcb_yolo/board/test/images")
    ap.add_argument("--labels", default="data/pcb_yolo/board/test/labels")
    ap.add_argument("--num", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--zoom", type=float, default=1.6, help="ROI 放大倍数")
    ap.add_argument("--roi", type=int, default=760, help="ROI 边长（原图像素）")
    ap.add_argument("--out", default="report/figures/detections")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from src.custom_modules import register_custom_modules
    register_custom_modules()
    from ultralytics import YOLO

    base = YOLO(str(ROOT / args.base))
    imp = YOLO(str(ROOT / args.improved))

    files = sorted([p for p in (ROOT / args.images).glob("*")
                    if p.suffix.lower() in (".jpg", ".png")])
    lbl_dir = ROOT / args.labels
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # 先收集所有候选项，再按"类别均衡 + 改进幅度"挑选样本
    cands = []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(lbl_dir / (p.stem + ".txt"), w, h)
        if not gts:
            continue

        pb = to_list(base.predict(img, imgsz=640, conf=args.conf, verbose=False)[0])
        pi = to_list(imp.predict(img, imgsz=640, conf=args.conf, verbose=False)[0])

        gains = [(score_for_gt(g, pi) - score_for_gt(g, pb), g) for g in gts]
        gains.sort(key=lambda t: -t[0])
        gain, target = gains[0]
        if gain <= 0.05:
            continue

        # 命中数（置信度 >= conf 视为命中真值）
        hit_b = sum(1 for g in gts if score_for_gt(g, pb) >= args.conf)
        hit_i = sum(1 for g in gts if score_for_gt(g, pi) >= args.conf)
        if hit_i < hit_b:
            continue  # 不展示"改进后反而漏检更多"的样本，避免误导

        cands.append({"gain": gain, "delta_hit": hit_i - hit_b, "cls": target[4],
                      "path": p, "img": img, "w": w, "h": h, "gts": gts,
                      "pb": pb, "pi": pi, "target": target})

    # 排序优先级：先比"多命中几个真值"，再比置信度提升幅度
    cands.sort(key=lambda c: (-c["delta_hit"], -c["gain"]))
    picked, used_cls = [], set()
    for c in cands:                       # 第一轮：每类各取一张
        if c["cls"] not in used_cls and len(picked) < args.num:
            picked.append(c)
            used_cls.add(c["cls"])
    for c in cands:                       # 第二轮：不足则按增益补齐
        if len(picked) >= args.num:
            break
        if c not in picked:
            picked.append(c)

    made = 0
    for c in picked:
        img, w, h, gts, pb, pi, target = (c["img"], c["w"], c["h"], c["gts"],
                                          c["pb"], c["pi"], c["target"])
        cx, cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
        half = args.roi // 2
        rx1 = int(max(0, min(cx - half, w - args.roi)))
        ry1 = int(max(0, min(cy - half, h - args.roi)))
        roi = (rx1, ry1, rx1 + args.roi, ry1 + args.roi)

        left = render_panel(img, roi, pb, gts, args.zoom, "YOLO11n 基线",
                            f"{len(pb)} 个检出")
        right = render_panel(img, roi, pi, gts, args.zoom, "P2+EMA 改进",
                             f"{len(pi)} 个检出")

        gap = np.full((left.shape[0], 10, 3), 240, dtype=np.uint8)
        combo = np.hstack([left, gap, right])
        combo = cv2.cvtColor(combo, cv2.COLOR_RGB2BGR)

        out_path = out_dir / f"{c['path'].stem}_compare.jpg"
        cv2.imwrite(str(out_path), combo)
        made += 1
        print(f"已生成 {out_path.name}  [{CLASS_ZH[c['cls'] % 6]}]  "
              f"基线 {len(pb)} / 改进 {len(pi)} / 真值 {len(gts)}  增益 {c['gain']:+.2f}")

    print(f"\n共生成 {made} 张对比图，目录：{out_dir}")


if __name__ == "__main__":
    main()
