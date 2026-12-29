#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCB 表面缺陷检测 Web 系统（零额外依赖）。

界面按「基于人工智能的人机协同铁道巡检系统」的布局与交互风格重做：
  工业监控灰 + SCADA 青绿配色，顶部标题栏 / 告警横幅 / 主显示区 + HUD /
  操作条 / 底部状态栏 / 右侧可滚动卡片 / 悬浮 AI 助手面板 + AI 接口设置对话框。

技术栈：Python 标准库 http.server + 原生 Canvas + fetch。
不依赖 Flask / Gradio，也不需要 requests（AI 调用走 urllib）。

AI 模块说明：
  - 支持 OpenAI 兼容接口（DeepSeek / 通义 / 文心 / OpenAI 等）；
  - API Key 由使用者在网页里填写，保存在本机 config/ai_config.json，
    **代码中不含任何 Key**，也不会写进日志；页面只回显掩码；
  - 支持更新与清除配置，调用时返回明确的状态或错误提示；
  - 也可用环境变量 PCB_AI_KEY / PCB_AI_BASE / PCB_AI_MODEL 兜底。

启动：
    python app/web_demo.py --weights runs/detect/p2ema_board/weights/best.pt --port 7860
"""

import argparse
import time
import base64
import json
import os
import sys
import binascii
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse



ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

MODEL = None
MODEL_NAMES = []
MODEL_PATH = None
MODEL_PARAMS = 0
ARGS = None

# ── AI 配置 ─────────────────────────────────────────────────────
AI_CONFIG_PATH = ROOT / "config" / "ai_config.json"
DEFAULT_AI_BASE = "https://api.deepseek.com"
DEFAULT_AI_MODEL = "deepseek-chat"
DEFAULT_AI_PROMPT = (
    "你是一名 PCB 制造质量工程师 AI 助手，服务于「PCB 表面缺陷智能检测系统」。"
    "该系统使用 YOLO11n 加 P2 小目标检测头与 EMA 注意力，检测 6 类缺陷："
    "漏孔 missing_hole、鼠咬 mouse_bite、开路 open_circuit、短路 short、"
    "毛刺 spur、杂铜 spurious_copper。"
    "请基于用户给出的检测结果作答：先给结论，再解释可能的工艺成因与处置建议，"
    "语言简洁、专业，不要编造系统未提供的数据。"
)

CLASS_ZH = {
    "missing_hole": "漏孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "开路",
    "short": "短路",
    "spur": "毛刺",
    "spurious_copper": "杂铜",
}


# ══════════════════════════════════════════════════════════════
# AI 配置读写（Key 只落本机文件，不进代码、不进日志）
# ══════════════════════════════════════════════════════════════
def load_ai_config():
    cfg = {"base_url": "", "key": "", "model": "",
           "system_prompt": DEFAULT_AI_PROMPT}
    try:
        if AI_CONFIG_PATH.exists():
            data = json.loads(AI_CONFIG_PATH.read_text(encoding="utf-8"))
            for k in ("base_url", "key", "model", "system_prompt"):
                if isinstance(data.get(k), str):
                    cfg[k] = data[k]
    except Exception:
        pass
    # 环境变量兜底（优先级低于本地配置文件中的非空值）
    if not cfg["key"]:
        cfg["key"] = os.environ.get("PCB_AI_KEY", "")
    if not cfg["base_url"]:
        cfg["base_url"] = os.environ.get("PCB_AI_BASE", DEFAULT_AI_BASE)
    if not cfg["model"]:
        cfg["model"] = os.environ.get("PCB_AI_MODEL", DEFAULT_AI_MODEL)
    if not cfg["system_prompt"]:
        cfg["system_prompt"] = DEFAULT_AI_PROMPT
    return cfg


def save_ai_config(patch):
    """局部更新配置；patch 中未出现的字段保持不变。"""
    cfg = json.loads(AI_CONFIG_PATH.read_text(encoding="utf8")) if AI_CONFIG_PATH.exists() else {}
    if "base_url" in patch and patch["base_url"].strip() != load_ai_config()["base_url"]:
        raise InvalidInput("服务地址仅允许在本机配置文件中修改")
    for k in ("base_url", "key", "model", "system_prompt"):
        if k in patch and isinstance(patch[k], str):
            cfg[k] = patch[k].strip()
    AI_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = AI_CONFIG_PATH.with_suffix(".tmp")
    temp.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(AI_CONFIG_PATH)
    try:                       # 尽力收紧权限（Windows 上无实际作用，Linux/macOS 有效）
        os.chmod(AI_CONFIG_PATH, 0o600)
    except Exception:
        pass
    return cfg


def mask_key(key):
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:3]}{'*' * 10}{key[-4:]}"


def public_ai_config():
    """返回给浏览器的配置：绝不包含完整 Key。"""
    cfg = load_ai_config()
    return {
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "system_prompt": cfg["system_prompt"],
        "has_key": bool(cfg["key"]),
        "key_masked": mask_key(cfg["key"]),
        "config_path": "config/ai_config.json",
    }


def call_ai(messages, timeout=90):
    """调用 OpenAI 兼容的 /chat/completions。返回 (ok, content_or_error)。"""
    cfg = load_ai_config()
    key = (cfg.get("key") or "").strip()
    if not key:
        return False, "尚未配置 API Key，请点击右上角「AI 设置」填写后再试。"

    base = (cfg.get("base_url") or DEFAULT_AI_BASE).strip().rstrip("/")
    if not base.startswith("https://"):
        return False, "请在本机配置 HTTPS 地址"
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    model = (cfg.get("model") or DEFAULT_AI_MODEL).strip()

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.5,
        "stream": False,
    }, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(url, data=payload, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    })

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return False, f"服务返回错误 HTTP {exc.code}"
    except Exception:
        return False, "外部服务连接失败"

    try:
        data = json.loads(body)
        content = data["choices"][0]["message"]["content"]
    except Exception:
        return False, "响应解析失败"
    return True, content


# ══════════════════════════════════════════════════════════════
# 页面
# ══════════════════════════════════════════════════════════════
PAGE = (ROOT / "app/index.html").read_text(encoding="utf8")
from app.detection import Detector, InvalidInput, unpack_batch


class Handler(BaseHTTPRequestHandler):
    server_version = "PCBDemo/2.0"
    # HTTP/1.1 + 关闭 Nagle：默认的 1.0 短连接 + Nagle 会让每个小响应
    # 多出约 40 ms 的延迟（本机回环也能观察到），批量检测时被放大 N 倍。
    protocol_version = "HTTP/1.1"
    timeout = 30

    def _body(self, limit):
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise InvalidInput("无效长度")
        if not 0 < length <= limit or self.headers.get("Transfer-Encoding"):
            raise InvalidInput("请求为空、过大或编码不支持")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise InvalidInput("请求不完整")
        return raw
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):
        pass

    # ── 工具 ─────────────────────────────────────────────
    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _read_json(self):
        limit = 24 << 20 if urlparse(self.path).path == "/api/detect" else 65536
        data = json.loads(self._body(limit))
        if not isinstance(data, dict):
            raise InvalidInput("预期 JSON 对象")
        return data

    # ── 路由 ─────────────────────────────────────────────
    def do_GET(self):
        assets = {"/desk.css": "text/css", "/desk.js": "application/javascript"}
        if self.path in assets:
            return self._send(200, (ROOT/"app"/self.path[1:]).read_bytes(), assets[self.path]+"; charset=utf-8")
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/model":
            self._json({
                "name": MODEL_PATH.stem if MODEL_PATH else "—",
                "run": MODEL_PATH.parent.parent.name if MODEL_PATH else "",
                "path": str(MODEL_PATH) if MODEL_PATH else "",
                "format": MODEL_PATH.suffix.lstrip(".") if MODEL_PATH else "",
                "params_m": MODEL_PARAMS / 1e6,
                "imgsz": ARGS.imgsz if ARGS else 640,
                "classes": MODEL_NAMES,
            })
        elif self.path == "/api/ai/config":
            self._json(dict(public_ai_config(), enabled=True) if self.server.enable_ai
                       else {"enabled": False, "has_key": False})
        else:
            self._send(404, b"Not Found", "text/plain; charset=utf-8")

    def do_POST(self):
        path = urlparse(self.path).path
        host = self.headers.get("Host", "")
        if host not in {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")} or self.headers.get("Origin", "http://"+host) != "http://"+host:
            return self._json({"error":"仅限本机同源请求"}, 403)
        if path.startswith("/api/ai/") and not self.server.enable_ai:
            return self._json({"error":"外部 AI 默认关闭，需启动参数 --enable-ai"}, 403)
        try:
            if path == "/api/detect_batch":
                params = parse_qs(urlparse(self.path).query)
                conf = float(params.get("conf", ["0.25"])[0])
                frames = unpack_batch(self._body((64 << 20) + 16))
                return self._json(self.server.detector.detect_many(frames, conf))
            if path == "/api/detect":
                return self._handle_detect()
            if path == "/api/detect_raw":
                return self._handle_detect_raw()
            if path == "/api/ai/config":
                return self._handle_ai_save()
            if path == "/api/ai/config/clear":
                return self._handle_ai_clear()
            if path == "/api/ai/chat":
                return self._handle_ai_chat()
            self._send(404, b"Not Found", "text/plain; charset=utf-8")
        except InvalidInput as exc:
            self._json({"error": str(exc)}, 400)
        except (ValueError, TypeError, binascii.Error):
            self._json({"error":"请求格式错误"}, 400)
        except Exception as exc:
            print("处理失败", type(exc).__name__, file=sys.stderr)
            self._json({"error":"处理失败，请检查服务日志"}, 500)

    # ── 检测 ─────────────────────────────────────────────
    def _handle_detect(self):
        """旧接口：JSON + base64（保留兼容）。"""
        payload = self._read_json()
        data_url = payload.get("image", "")
        if not isinstance(data_url, str) or "," not in data_url:
            return self._json({"error": "缺少有效的图像数据"}, 400)
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        self._detect_and_reply(raw, float(payload.get("conf", 0.25)),
                               payload.get("mode", "full"))

    def _handle_detect_raw(self):
        """新接口：请求体就是图片二进制，参数走查询串。少一次 base64 与 JSON 解析。"""
        qs = parse_qs(urlparse(self.path).query)
        conf = float(qs.get("conf", ["0.25"])[0])
        mode = qs.get("mode", ["full"])[0]
        self._detect_and_reply(self._body(16 << 20), conf, mode)

    def _detect_and_reply(self, raw, conf, mode):
        self._json(self.server.detector.detect(raw, conf, mode))

    # ── AI 配置 ──────────────────────────────────────────
    def _handle_ai_save(self):
        patch = self._read_json()
        allowed = {k: patch[k] for k in ("base_url", "key", "model", "system_prompt")
                   if isinstance(patch.get(k), str)}
        if not allowed:
            return self._json({"error": "没有可保存的字段"}, 400)
        if "key" in allowed and len(allowed["key"]) > 4096:
            return self._json({"error": "API Key 长度异常"}, 400)
        save_ai_config(allowed)
        self._json(public_ai_config())

    def _handle_ai_clear(self):
        save_ai_config({"key": ""})
        self._json(public_ai_config())

    # ── AI 对话 ──────────────────────────────────────────
    def _handle_ai_chat(self):
        payload = self._read_json()
        text = (payload.get("message") or "").strip()
        if not text:
            return self._json({"ok": False, "error": "消息为空"}, 400)

        cfg = load_ai_config()
        system = (cfg.get("system_prompt") or DEFAULT_AI_PROMPT).strip()

        ctx = payload.get("context") or {}
        ctx_lines = []
        if isinstance(ctx, dict) and ctx:
            ctx_lines.append("【当前检测结果】")
            ctx_lines.append(f"图像尺寸：{ctx.get('width')}×{ctx.get('height')}，"
                             f"置信度阈值：{ctx.get('conf')}")
            ctx_lines.append(f"检出缺陷数：{ctx.get('boxes')}，判定：{ctx.get('verdict')}")
            cc = ctx.get("class_counts") or {}
            if cc:
                ctx_lines.append("各类别：" + "、".join(f"{k} {v} 处" for k, v in cc.items()))
            else:
                ctx_lines.append("各类别：无检出")
        context = "\n".join(ctx_lines)

        system_full = system + ("\n\n" + context if context else "")
        messages = [{"role": "system", "content": system_full},
                    {"role": "user", "content": text}]

        ok, result = call_ai(messages)
        if ok:
            self._json({"ok": True, "content": result})
        else:
            self._json({"ok": False, "error": result})


def main():
    global MODEL, MODEL_NAMES, MODEL_PATH, MODEL_PARAMS, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/p2ema_board/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    ap.add_argument("--enable-ai", action="store_true")
    args = ap.parse_args()
    ARGS = args

    from src.custom_modules import register_custom_modules
    register_custom_modules()
    from ultralytics import YOLO

    w = Path(args.weights)
    if not w.is_absolute():
        w = ROOT / w
    if not w.exists():
        print(f"[错误] 找不到权重文件：{w}")
        sys.exit(1)

    print(f"加载模型：{w}")
    start = time.perf_counter()
    MODEL = YOLO(str(w))
    MODEL_NAMES = (MODEL.names if isinstance(MODEL.names, list)
                   else [MODEL.names[i] for i in sorted(MODEL.names)])
    MODEL_PATH = w
    try:
        MODEL_PARAMS = sum(p.numel() for p in MODEL.model.parameters())
    except Exception:
        MODEL_PARAMS = 0

    cfg = load_ai_config()
    print(f"AI 配置文件：{AI_CONFIG_PATH}（Key {'已配置' if cfg['key'] else '未配置'}）")

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.detector = Detector(MODEL, w, args.imgsz, CLASS_ZH)
    print(f"加载模型与初始化服务 {(time.perf_counter()-start)*1000:.1f} ms", flush=True)
    start = time.perf_counter()
    srv.detector.warmup()
    print(f"设备 {srv.detector.device} 预热 {(time.perf_counter()-start)*1000:.1f} ms", flush=True)
    srv.enable_ai = args.enable_ai
    print(f"服务已启动：http://{args.host}:{args.port}  （Ctrl+C 停止）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
