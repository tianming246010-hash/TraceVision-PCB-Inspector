#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 report/figures/_src 下的 HTML 架构图渲染成 PNG（用本机 Chrome 无头导出）。

用法：
    python tools/render_figures.py            # 渲染全部
    python tools/render_figures.py fig1       # 只渲染名字含 fig1 的
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "figures" / "_src"
OUT = ROOT / "report" / "figures"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

# 每个图的画布尺寸（与 HTML 里 body 的宽高一致）
SIZES = {
    "fig1_architecture": (1400, 720),
    "fig2_model": (1400, 596),
    "fig3_protocol": (1400, 700),
}


def find_chrome():
    for p in CHROME_CANDIDATES:
        if Path(p).exists():
            return p
    raise SystemExit("找不到 Chrome / Edge，无法渲染图。")


def render(chrome, html_path: Path, out_png: Path, w: int, h: int, scale: int = 2):
    cmd = [
        chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--allow-file-access-from-files",
        f"--force-device-scale-factor={scale}",
        f"--window-size={w},{h}",
        f"--screenshot={out_png}",
        "--virtual-time-budget=3000",
        html_path.as_uri(),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not out_png.exists():
        print(r.stdout[-800:], r.stderr[-800:])
        raise SystemExit(f"渲染失败：{html_path.name}")


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    chrome = find_chrome()
    made = []
    for html in sorted(SRC.glob("*.html")):
        if only and only not in html.name:
            continue
        key = html.stem
        w, h = SIZES.get(key, (1400, 900))
        out = OUT / f"{key}.png"
        render(chrome, html, out, w, h)
        made.append(out)
        print(f"已生成 {out.relative_to(ROOT)}  ({out.stat().st_size/1024:.0f} KB)")
    if not made:
        print("没有匹配的 HTML")


if __name__ == "__main__":
    main()
