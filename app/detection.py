"""One bounded, serialized inference path shared by both HTTP APIs."""
import hashlib
import io
import math
import threading
import time

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import torch


class InvalidInput(ValueError):
    pass


def decode(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ("PNG", "JPEG", "BMP") or image.width * image.height > 20000000:
                raise InvalidInput("仅支持 2000 万像素以内的 PNG、JPEG、BMP")
    except (OSError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise InvalidInput("无效图片") from exc
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidInput("图片解码失败")
    return img


class Detector:
    def __init__(self, model, path, size, translations):
        self.model = model
        self.names = [model.names[i] for i in range(len(model.names))]
        self.size = size
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.translations = translations
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="inference")
        self.decoders = ThreadPoolExecutor(4, thread_name_prefix="decode")
        self.slots = threading.BoundedSemaphore(2)

    def warmup(self):
        # Synthetic zero tensor only. No user or dataset image is opened.
        self.worker.submit(self._forward, [np.zeros((self.size, self.size, 3), np.uint8)], .25).result()

    def _forward(self, images, conf):
        start = time.perf_counter()
        results = self.model.predict(images, imgsz=self.size, conf=conf, iou=.5,
                                     device=self.device, max_det=1000, verbose=False)
        values = [r.boxes.data.cpu().numpy() for r in results]
        elapsed = (time.perf_counter()-start)*1000
        return [(v, elapsed, r.speed) for v, r in zip(values, results)]

    def detect(self, raw, conf, mode):
        row = self.detect_many([raw], conf, mode)[0]
        if "error" in row:
            raise InvalidInput(row["error"])
        return row

    def detect_many(self, raws, conf, mode="full"):
        if not math.isfinite(conf) or not 0 < conf <= 1 or mode not in ("full", "strict", "sensitive"):
            raise InvalidInput("无效置信度或检测模式")
        if not 1 <= len(raws) <= 4:
            raise InvalidInput("批次大小应为 1 至 4")
        if mode == "strict":
            conf = max(conf, .50)
        elif mode == "sensitive":
            conf = min(conf, .15)
        with self.slots:
            rows = [None] * len(raws)
            groups = defaultdict(list)
            futures = [self.decoders.submit(timed_decode, raw) for raw in raws]
            for i, future in enumerate(futures):
                try:
                    image, ms = future.result()
                    # Preserve the rectangular padding used by single-image prediction.
                    groups[image.shape].append((i, image, ms))
                except Exception:
                    rows[i] = {"error": "图片损坏、格式不支持或超过 2000 万像素"}
            for group in groups.values():
                self._group(group, conf, mode, rows)
            return rows

    def _group(self, group, conf, mode, rows):
        try:
            output = self.worker.submit(self._forward, [x[1] for x in group], conf).result()
            for (idx, image, ms), (data, elapsed, stages) in zip(group, output):
                rows[idx] = self._format(image, data, conf, mode, elapsed, len(group), ms, stages)
            return
        except Exception as exc:
            print("inference failed", type(exc).__name__)
        if len(group) == 1:
            rows[group[0][0]] = {"error":"推理失败，请检查资源后重试"}
        else:
            for item in group:
                self._group([item], conf, mode, rows)

    def _format(self, img, data, conf, mode, elapsed, batch, decode_ms, stages):
        boxes, scores, classes = data[:, :4], data[:, 4], data[:, 5]
        out, counts = [], {}
        for (x1, y1, x2, y2), s, c in zip(boxes, scores, classes):
            name = self.names[int(c)]
            out.append({"x1": float(x1), "y1": float(y1),
                        "x2": float(x2), "y2": float(y2),
                        "score": float(s), "cls": int(c),
                        "name": name, "zh": self.translations.get(name, name)})
            item = counts.setdefault(name, {"count": 0, "max_conf": 0.0})
            item["count"] += 1
            item["max_conf"] = max(item["max_conf"], float(s))

        return {
            "model_sha256": self.digest, "imgsz": self.size, "mode": mode,
            "width": int(img.shape[1]), "height": int(img.shape[0]),
            "elapsed_ms": elapsed / batch, "batch_size": batch,
            "batch_ms": elapsed, "decode_ms": decode_ms, "stages_ms": stages,
            "device": "cuda:0" if self.device == 0 else "cpu", "conf_used": conf,
            "boxes": out, "class_counts": counts,
            "class_index": {n: i for i, n in enumerate(self.names)},
            "class_zh": self.translations,
        }

def timed_decode(raw):
    start = time.perf_counter()
    image = decode(raw)
    return image, (time.perf_counter()-start)*1000


def unpack_batch(body):
    """Sequence of uint32 big-endian byte lengths and unmodified image bytes."""
    frames = []
    offset = 0
    while offset < len(body):
        size = int.from_bytes(body[offset:offset+4], "big")
        offset += 4
        if len(frames) >= 4 or not 0 < size <= 16 << 20 or offset+size > len(body):
            raise InvalidInput("批量请求长度无效")
        frames.append(memoryview(body)[offset:offset+size])
        offset += size
    if not frames:
        raise InvalidInput("批量请求为空")
    return frames
