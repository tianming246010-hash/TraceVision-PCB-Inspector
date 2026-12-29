"""Evaluate the actual single-image detector, independently of validation mAP."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from src.custom_modules import register_custom_modules
from src.sliced_inference import full_predict

DATA = Path('data/pcb_yolo/board')
MODES = (.15, .25, .50)


def labels(path):
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] != 5 or not np.isfinite(rows).all():
        raise ValueError(path)
    cls, x, y, w, h = rows.T
    xyxy = np.stack([x-w/2, y-h/2, x+w/2, y+h/2], axis=1)
    if (not np.isin(cls, range(6)).all() or min(w.min(), h.min()) <= 0
            or xyxy.min() < -1e-5 or xyxy.max() > 1.00001):
        raise ValueError(path)
    return cls.astype(int), xyxy


def audit(root):
    seen, summary, digest = set(), {}, hashlib.sha256()
    for split in ('train', 'val', 'test'):
        folder = root / split
        images = sorted((folder/'images').glob('*.jpg'))
        if not images or {p.stem for p in images} != {p.stem for p in (folder/'labels').glob('*.txt')}:
            raise ValueError(folder)
        counts = Counter()
        for image in images:
            key = hashlib.sha256(image.read_bytes()).digest()
            if key in seen:
                raise ValueError(f'duplicate: {image}')
            seen.add(key)
            path = folder/'labels'/(image.stem+'.txt')
            counts.update(labels(path)[0].tolist())
            digest.update((split+'/'+image.name).encode()+key+path.read_bytes())
        summary[split] = dict(images=len(images), boxes=sum(counts.values()),
                              classes=dict(counts), boards=sorted({p.name[:2] for p in images}))
    summary['sha256'] = digest.hexdigest()
    return summary


def match(truth, pred, threshold):
    classes, targets = truth
    boxes, scores, ids = pred
    used = np.zeros(len(classes), bool)
    fp = 0
    for i in np.argsort(-scores):
        if scores[i] < threshold:
            break
        b = boxes[i]
        wh = np.minimum(targets[:, 2:], b[2:]) - np.maximum(targets[:, :2], b[:2])
        inter = wh.clip(0).prod(axis=1)
        union = (targets[:, 2:]-targets[:, :2]).prod(axis=1)+(b[2:]-b[:2]).prod()-inter
        iou = np.where((classes == ids[i]) & ~used, inter / union, 0)
        if len(iou) and iou.max() >= .5:
            used[iou.argmax()] = True
        else:
            fp += 1
    return int(used.sum()), fp, int((~used).sum())


def evaluate(name):
    weight = Path('runs/detect')/name/'weights/best.pt'
    model = YOLO(str(weight))
    times, rows = [], []
    for path in sorted((DATA/'test/images').glob('*.jpg')):
        img = cv2.imdecode(np.fromfile(path, np.uint8), 1)
        cls, boxes = labels(DATA/'test/labels'/(path.stem+'.txt'))
        truth = cls, boxes * np.tile(img.shape[1::-1], 2)
        if not times:
            for _ in range(5):
                full_predict(model, img, conf=.15)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        pred = full_predict(model, img, conf=.15)
        times.append(1000*(time.perf_counter()-start))
        rows.append(dict(file=path.name, counts=[match(truth, pred, c) for c in MODES]))
    results = {}
    for j, c in enumerate(MODES):
        tp, fp, fn = map(int, np.sum([r['counts'][j] for r in rows], axis=0))
        results[str(c)] = dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1,tp+fp),
                               recall=tp/max(1,tp+fn))
    return dict(sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
                device=str(model.device), names=model.names, thresholds=results,
                p50_p95_ms=np.percentile(times, [50,95]).tolist(),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20, cases=rows)


if __name__ == '__main__':
    register_custom_modules()
    info = {name:audit(DATA.parent/name) for name in ('board','random')}
    groups = [set(info['board'][s]['boards']) for s in ('train','val','test')]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError('board overlap')
    print(info, flush=True)
    for name in ('base_board','p2ema_board'):
        info[name] = evaluate(name)
        print(name, info[name]['thresholds'], info[name]['p50_p95_ms'], flush=True)
    out = Path('report/field_test.json')
    with out.open('x', encoding='utf8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
