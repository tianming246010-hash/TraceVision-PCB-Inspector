#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高分辨率切片推理（自实现，无需第三方库）。

原理：把大图按 640x640 滑窗切块（带重叠），逐块推理，
再把框映射回原图坐标，最后统一做 NMS。
对 PKU 这种 2500x2500 左右、缺陷仅几十像素的图，能显著减少漏检。
"""

import numpy as np


def _nms(boxes, scores, iou_thres=0.5):
    """纯 numpy 实现的 NMS。boxes: [N,4] xyxy。"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0)
        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


def generate_tiles(w, h, tile=640, overlap=0.2):
    """生成切片坐标列表 [(x1,y1,x2,y2), ...]。"""
    stride = int(tile * (1 - overlap))
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    ys = list(range(0, max(h - tile, 0) + 1, stride))
    if xs[-1] + tile < w:
        xs.append(max(w - tile, 0))
    if ys[-1] + tile < h:
        ys.append(max(h - tile, 0))
    tiles = []
    for y in ys:
        for x in xs:
            tiles.append((x, y, min(x + tile, w), min(y + tile, h)))
    return tiles


def sliced_predict(model, image, imgsz=640, overlap=0.2,
                   conf=0.25, iou=0.5, max_det=1000, batch=8, tile=None):
    """对单张图做切片推理。

    Args:
        model: ultralytics YOLO 实例
        image: np.ndarray (BGR) 或 图片路径
        imgsz: 网络输入尺寸
        overlap: 重叠比例
        conf/iou: 置信度与 NMS 阈值
        tile: 切片在原图上的边长。默认等于 imgsz（即原生分辨率 1:1 切片）；
              设为 imgsz 的整数倍相当于"大块切片 + 下采样"，
              可缓解过度放大带来的尺度失配。
    """
    import cv2

    if isinstance(image, (str, bytes)):
        img = cv2.imread(image)
        if img is None:
            raise ValueError(f"无法读取图像：{image}")
    else:
        img = image

    h, w = img.shape[:2]
    tile = int(tile or imgsz)
    tiles = generate_tiles(w, h, tile=tile, overlap=overlap)

    all_boxes, all_scores, all_cls = [], [], []
    for i in range(0, len(tiles), batch):
        chunk = tiles[i:i + batch]
        crops = []
        for (x1, y1, x2, y2) in chunk:
            crop = img[y1:y2, x1:x2]
            # 边缘块补足到 tile x tile，避免 torch 无法堆叠
            if crop.shape[0] < tile or crop.shape[1] < tile:
                crop = cv2.copyMakeBorder(
                    crop, 0, max(0, tile - crop.shape[0]), 0, max(0, tile - crop.shape[1]),
                    cv2.BORDER_CONSTANT, value=(114, 114, 114),
                )
            crops.append(crop)

        results = model.predict(crops, imgsz=imgsz, conf=conf, iou=iou,
                                max_det=max_det, verbose=False)
        for (x1, y1, _, _), r in zip(chunk, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            sc = r.boxes.conf.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            xyxy[:, [0, 2]] += x1
            xyxy[:, [1, 3]] += y1
            # 裁剪到原图范围
            xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w)
            xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h)
            all_boxes.append(xyxy)
            all_scores.append(sc)
            all_cls.append(cl)

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    boxes = np.concatenate(all_boxes, 0)
    scores = np.concatenate(all_scores, 0)
    classes = np.concatenate(all_cls, 0)

    keep_global = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        keep = _nms(boxes[idx], scores[idx], iou_thres=iou)
        keep_global.extend(idx[keep].tolist())

    keep_global = np.array(sorted(keep_global), dtype=int)
    return boxes[keep_global], scores[keep_global], classes[keep_global]


def full_predict(model, image, imgsz=640, conf=0.25, iou=0.5, max_det=1000):
    """整图直接缩放推理，作为对照。

    max_det 与 sliced_predict 保持一致（默认 1000），
    否则低置信度阈值下整图模式会被截断，导致对比不公平。
    """
    results = model.predict(image, imgsz=imgsz, conf=conf, iou=iou,
                            max_det=max_det, verbose=False)
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    return (r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy().astype(int))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ultralytics import YOLO

    img_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/images/01_short_13.jpg"
    m = YOLO("yolo11n.pt")
    b, s, c = sliced_predict(m, img_path)
    print(f"切片推理检出 {len(b)} 个目标")
