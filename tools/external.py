"""Deterministic external stress test. No uploads, no training."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import re

import numpy as np
from ultralytics import YOLO
from app.detection import decode
from tools.field_test import match, full_predict, register_custom_modules

SOURCE = 'https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/PCBData/'
CACHE = Path('data/deeppcb_sample')


def fetch(name):
    if not re.fullmatch(r'[A-Za-z0-9_/]+\.(jpg|txt)', name) or name.startswith('/'):
        raise ValueError(name)
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE + name, timeout=20) as response:
            body = response.read(2000001)
        if not body or len(body) > 2000000:
            raise ValueError(name)
        path.write_bytes(body)
    return path.read_bytes()


def sample(line):
    name, label = line.split()
    raw = [fetch(name[:-4]+suffix+'.jpg') for suffix in ('_test','_temp')]
    ann = fetch(label)
    rows = np.array([r.replace(',', ' ').split() for r in ann.decode().splitlines() if r.strip()], float)
    if rows.shape[1] != 5 or not np.isin(rows[:,4], range(1,7)).all():
        raise ValueError(label)
    return name, raw, rows[:,:4], hashlib.sha256(b''.join(raw)+ann).hexdigest()


def main():
    lines = fetch('test.txt').decode().strip().splitlines()
    selected = [lines[i] for i in np.linspace(0,len(lines)-1,24,dtype=int)]
    with ThreadPoolExecutor(4) as pool:
        pairs = list(pool.map(sample, selected))
    register_custom_modules()
    results = {}
    for model_name in ('base_board','p2ema_board'):
        model = YOLO(f'runs/detect/{model_name}/weights/best.pt')
        cases = []
        for name, raw, boxes, digest in pairs:
            pred, negative = [full_predict(model,decode(body),conf=.25) for body in raw]
            counts = match((np.zeros(len(boxes)),boxes), (*pred[:2],np.zeros(len(pred[2]))),.25)
            cases.append(dict(file=name,sha256=digest,counts=counts,template_fp=len(negative[0])))
        results[model_name] = cases
        print(model_name, np.sum([c['counts'] for c in cases],axis=0),sum(c['template_fp'] for c in cases))
    with open('report/external.json','x') as f:
        json.dump(results,f,indent=2)


if __name__ == '__main__':
    main()
