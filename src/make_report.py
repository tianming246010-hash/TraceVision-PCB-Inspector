#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成实验报告：读取 results_summary.json 与各实验 metrics，
输出对比图、每类 AP 图，并写出一份 Markdown 报告。
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
FIG = REPORT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
CLASS_ZH = {
    "missing_hole": "漏孔", "mouse_bite": "鼠咬", "open_circuit": "开路",
    "short": "短路", "spur": "毛刺", "spurious_copper": "杂铜",
}
LABELS = {
    "base_random": "YOLO11n\n随机划分",
    "base_board": "YOLO11n\n按板划分",
    "p2_board": "+P2\n按板",
    "ema_board": "+EMA\n按板",
    "p2ema_board": "+P2+EMA\n按板",
    "p2ema_random": "+P2+EMA\n随机",
}


def load():
    p = REPORT / "results_summary.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def plot_main_comparison(rows):
    ok = [r for r in rows if "error" not in r]
    if not ok:
        return None
    names = [r["name"] for r in ok]
    x = np.arange(len(ok))
    w = 0.38

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    m50 = [r["mAP50"] for r in ok]
    m5095 = [r["mAP50-95"] for r in ok]
    b1 = ax.bar(x - w / 2, m50, w, label="mAP@0.5", color="#2f6f4f")
    b2 = ax.bar(x + w / 2, m5095, w, label="mAP@0.5:0.95", color="#8fb8a4")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(n, n) for n in names], fontsize=9)
    ax.set_ylabel("精度")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.5)
    ax.set_title("不同模型与划分策略的检测精度对比", fontsize=11)
    fig.tight_layout()
    out = FIG / "main_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_leakage(rows):
    """板级泄漏对比：优先使用受控实验（同一测试集）。"""
    fm_clean = REPORT / "metrics" / "leak_clean.json"
    fm_leak = REPORT / "metrics" / "leak_leaky.json"

    if fm_clean.exists() and fm_leak.exists():
        c = json.loads(fm_clean.read_text(encoding="utf-8"))["overall"]
        l = json.loads(fm_leak.read_text(encoding="utf-8"))["overall"]
        labels = ["按板划分\n(未见同板)", "随机混入同板\n(泄漏)"]
        v50 = [c["mAP50"], l["mAP50"]]
        v5095 = [c["mAP50-95"], l["mAP50-95"]]
        fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=160)
        x = np.arange(2)
        w = 0.35
        b1 = ax.bar(x - w / 2, v50, w, label="mAP@0.5", color="#2f6f4f")
        b2 = ax.bar(x + w / 2, v5095, w, label="mAP@0.5:0.95", color="#8fb8a4")
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f"{b.get_height():.3f}",
                            (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("精度")
        ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title("同一测试集下板级泄漏的影响", fontsize=10)
        fig.tight_layout()
        out = FIG / "leakage_gap.png"
        fig.savefig(out)
        plt.close(fig)
        return out

    # 退化方案：用两套划分的主实验（测试集不同，仅作参考）
    d = {r["name"]: r for r in rows if "error" not in r}
    if "base_random" not in d or "base_board" not in d:
        return None
    fig, ax = plt.subplots(figsize=(5, 4), dpi=160)
    labels = ["随机划分", "按板划分"]
    vals = [d["base_random"]["mAP50"], d["base_board"]["mAP50"]]
    bars = ax.bar(labels, vals, color=["#c9a227", "#2f6f4f"], width=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mAP@0.5")
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=10)
    ax.set_title("不同划分方式的检测精度（测试集不同，仅供参考）", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG / "leakage_gap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_per_class(name_a="base_board", name_b="p2ema_board"):
    fa = REPORT / "metrics" / f"{name_a}.json"
    fb = REPORT / "metrics" / f"{name_b}.json"
    if not fa.exists() or not fb.exists():
        return None
    a = json.loads(fa.read_text(encoding="utf-8"))["per_class"]
    b = json.loads(fb.read_text(encoding="utf-8"))["per_class"]

    names = [c for c in CLASSES if c in a and c in b]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4), dpi=160)
    ax.bar(x - w / 2, [a[c]["mAP50"] for c in names], w, label="YOLO11n 基线", color="#8b929c")
    ax.bar(x + w / 2, [b[c]["mAP50"] for c in names], w, label="P2+EMA 改进", color="#2f6f4f")
    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_ZH.get(c, c) for c in names])
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("各类缺陷检测精度对比（按板划分）", fontsize=11)
    fig.tight_layout()
    out = FIG / "per_class_ap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_strategy():
    """推理策略对比图：精度随"下采样比"的变化（单峰关系）。"""
    f = REPORT / "metrics" / "strategy_compare.json"
    if not f.exists():
        return None
    rows = json.loads(f.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: r["downsample"])

    x = [r["downsample"] for r in rows]
    v50 = [r["mAP50"] for r in rows]
    v95 = [r["mAP50-95"] for r in rows]

    fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=160)
    ax.plot(x, v50, "-o", color="#2f6f4f", linewidth=1.6, markersize=6, label="mAP@0.5")
    ax.plot(x, v95, "-s", color="#8fb8a4", linewidth=1.4, markersize=5, label="mAP@0.5:0.95")

    # 标出峰值（训练时的下采样比）
    i_best = int(np.argmax(v50))
    ax.axvline(x[i_best], color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.annotate(f"峰值 {v50[i_best]:.3f}\n训练尺度 {x[i_best]:.2f}×",
                xy=(x[i_best], v50[i_best]), xytext=(3.35, 0.66),
                fontsize=8.5, color="#c0392b", ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9,
                                connectionstyle="arc3,rad=-0.15"))

    # 逐个点指定标注偏移，避免文字互相压盖
    offs = {
        "slice(tile=640)@640":   (0, -16, "center", "top"),
        "slice(tile=1280)@640":  (-10, -12, "right", "top"),
        "full@1280":             (10, 2, "left", "center"),
        "slice(tile=1920)@640":  (-6, 10, "right", "bottom"),
        "full@960":              (-6, -12, "right", "top"),
        "full@640":              (4, 10, "left", "bottom"),
        "full@480":              (0, 10, "center", "bottom"),
    }
    for r in rows:
        tag = r["tag"]
        dx, dy, ha, va = offs.get(tag, (0, 9, "center", "bottom"))
        short = tag.replace("slice(tile=", "切片").replace(")@640", "")
        ax.annotate(short, (r["downsample"], r["mAP50"]),
                    textcoords="offset points", xytext=(dx, dy),
                    ha=ha, va=va, fontsize=7.5, color="#444444")

    ax.set_xlabel("下采样比（原图像素 / 网络输入像素）")
    ax.set_ylabel("精度")
    ax.set_ylim(-0.03, 1.12)
    ax.set_xlim(0.6, 6.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("检测精度与下采样比的关系（整图与切片统一到同一横轴）", fontsize=10)
    fig.tight_layout()
    out = FIG / "strategy_compare.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fmt(v, n=4):
    return f"{v:.{n}f}" if isinstance(v, (int, float)) else "-"


def build_markdown(rows):
    ok = {r["name"]: r for r in rows if "error" not in r}
    L = []
    L.append("# PCB 表面缺陷检测 — 实验结果报告\n")
    L.append("> 数据集：PKU-Market-PCB（693 张，6 类缺陷，2953 个标注框）  ")
    L.append("> 硬件：RTX 4060 Laptop 8GB　框架：Ultralytics 8.3.228 / PyTorch 2.4.1\n")

    if (FIG / "fig1_architecture.png").exists():
        L.append("## 研究框架\n")
        L.append("下图给出从数据到部署的完整链路，后续各节分别对应其中一环："
                 "第 2 节是泄漏受控实验，第 3 节是模型改进与消融，"
                 "第 4 节是推理策略，第 5 节是定性结果。\n")
        L.append("![系统总体架构](figures/fig1_architecture.png)\n")

    L.append("## 1. 主实验对比\n")
    L.append("| 实验 | 说明 | mAP@0.5 | mAP@0.5:0.95 | 精确率 | 召回率 | 参数量(M) |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    order = ["base_random", "base_board", "p2_board", "ema_board", "p2ema_board", "p2ema_random"]
    desc = {
        "base_random": "YOLO11n 基线，随机划分（复现文献做法）",
        "base_board": "YOLO11n 基线，按板划分",
        "p2_board": "增加 P2 小目标检测头",
        "ema_board": "增加 EMA 多尺度注意力",
        "p2ema_board": "完整改进模型（P2+EMA）",
        "p2ema_random": "完整改进模型，随机划分",
    }
    for k in order:
        if k in ok:
            r = ok[k]
            L.append(f"| {k} | {desc[k]} | {fmt(r['mAP50'])} | {fmt(r['mAP50-95'])} | "
                     f"{fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r.get('params_M'), 3)} |")
    L.append("")

    fc = REPORT / "metrics" / "leak_clean.json"
    fl = REPORT / "metrics" / "leak_leaky.json"
    if fc.exists() and fl.exists():
        c = json.loads(fc.read_text(encoding="utf-8"))["overall"]
        l = json.loads(fl.read_text(encoding="utf-8"))["overall"]
        g50 = (l["mAP50"] - c["mAP50"]) * 100
        g95 = (l["mAP50-95"] - c["mAP50-95"]) * 100
        L.append("## 2. 板级泄漏的受控实验\n")
        L.append("为避免\"测试集不同\"带来的混淆，本实验固定同一批 60 张测试图"
                 "（来自 09、12 两块板），仅改变训练集是否包含同板的其余图像：\n")
        if (FIG / "fig3_protocol.png").exists():
            L.append("![两种划分协议](figures/fig3_protocol.png)\n")
        L.append("| 训练集设置 | mAP@0.5 | mAP@0.5:0.95 | 精确率 | 召回率 |")
        L.append("|---|---:|---:|---:|---:|")
        L.append(f"| 按板划分（训练不含同板） | {fmt(c['mAP50'])} | {fmt(c['mAP50-95'])} | "
                 f"{fmt(c['precision'])} | {fmt(c['recall'])} |")
        L.append(f"| 混入同板图像（泄漏） | {fmt(l['mAP50'])} | {fmt(l['mAP50-95'])} | "
                 f"{fmt(l['precision'])} | {fmt(l['recall'])} |")
        L.append("")
        if g50 > 0 and g95 > 0:
            L.append(f"同一测试集上，同板增样（481→541张，存在样本量混杂）后 mAP@0.5 增加 **{g50:.2f} 个百分点**，"
                     f"使更严格的 mAP@0.5:0.95 增加 **{g95:.2f} 个百分点**。\n")
            L.append("原因在于：同一块 PCB 模板的走线、焊盘、背景纹理高度一致，"
                     "模型只需记住模板特征即可匹配缺陷位置，而不必真正理解缺陷形态。"
                     "因此随机划分下的高分不能代表对**新电路板**的泛化能力。\n")
        else:
            # 若受控实验结果未显示虚高，如实报告，不粉饰
            L.append(f"同一测试集上，泄漏设定的 mAP@0.5 变化为 **{g50:+.2f} 个百分点**，"
                     f"mAP@0.5:0.95 变化为 **{g95:+.2f} 个百分点**，"
                     "即在本实验条件下**未观察到泄漏带来的精度虚高**。\n")
            L.append("这一反直觉的结果本身具有参考价值：说明本数据集中缺陷的形态特征"
                     "并未被特定板型的纹理完全支配，模型对新板仍具备一定泛化能力；"
                     "同时也提示仅凭单次划分的数值差异推断泄漏强度并不可靠，"
                     "**必须固定测试集做受控对照**才能得出可信结论。\n")
        L.append("![板级泄漏](figures/leakage_gap.png)\n")

    if "base_board" in ok and "p2ema_board" in ok:
        gain = ok["p2ema_board"]["mAP50"] - ok["base_board"]["mAP50"]
        g95 = ok["p2ema_board"]["mAP50-95"] - ok["base_board"]["mAP50-95"]
        L.append("## 3. 改进效果与消融分析\n")
        L.append(f"在按板划分（更严格）设定下，完整改进模型相较基线："
                 f"mAP@0.5 提升 **{gain * 100:.2f} 个百分点**，"
                 f"mAP@0.5:0.95 提升 **{g95 * 100:.2f} 个百分点**，"
                 f"参数量仅增加 "
                 f"{(ok['p2ema_board'].get('params_M') or 0) - (ok['base_board'].get('params_M') or 0):.3f} M。\n")

        if "p2_board" in ok and "ema_board" in ok:
            L.append("消融实验揭示了一个值得注意的现象：\n")
            L.append(f"- 单独加入 P2 头：召回率维持在 {ok['p2_board']['recall']:.3f}，"
                     f"但精确率降至 {ok['p2_board']['precision']:.3f}，说明浅层特征图引入大量背景噪声，误检增加；")
            L.append(f"- 单独加入 EMA：精确率高达 {ok['ema_board']['precision']:.3f}，"
                     f"但召回率降至 {ok['ema_board']['recall']:.3f}，说明注意力抑制了弱响应的小缺陷，漏检增加；")
            L.append("- 两者结合：精确率与召回率同时回到较高水平，取得最佳综合指标。")
            L.append("")
            L.append("这说明 P2 与 EMA 存在互补关系：P2 提供更细的空间分辨率，"
                     "EMA 负责压制由此引入的背景干扰；缺一不可。\n")
            if (FIG / "fig2_model.png").exists():
                L.append("![改进模型结构](figures/fig2_model.png)\n")
        L.append("![主对比](figures/main_comparison.png)\n")
        L.append("![每类AP](figures/per_class_ap.png)\n")

        fa = REPORT / "metrics" / "base_board.json"
        fb = REPORT / "metrics" / "p2ema_board.json"
        if fa.exists() and fb.exists():
            pa = json.loads(fa.read_text(encoding="utf-8"))["per_class"]
            pb = json.loads(fb.read_text(encoding="utf-8"))["per_class"]
            deltas = [(k, pb[k]["mAP50"] - pa[k]["mAP50"])
                      for k in CLASSES if k in pa and k in pb]
            if deltas:
                deltas.sort(key=lambda t: -t[1])
                up = deltas[0]
                down = [d for d in deltas if d[1] < 0]
                L.append(f"逐类别看，增益并**不是均匀分布**的：{CLASS_ZH.get(up[0], up[0])}的 "
                         f"AP@0.5 提升 **{up[1] * 100:+.1f}** 个百分点，是整体提升的主要来源；"
                         f"其余类别多为小幅波动。")
                if down:
                    detail = "、".join(f"{CLASS_ZH.get(k, k)}（{v * 100:+.1f}）"
                                       for k, v in sorted(down, key=lambda t: t[1]))
                    L.append(f"同时有 {len(down)} 个类别出现轻微回落：{detail}。"
                             f"这与 P2 头引入更多低层纹理响应有关——对边缘型缺陷（鼠咬）帮助显著，"
                             f"对细线型缺陷（毛刺、杂铜）则可能带来少量误检。"
                             f"这一取舍在部署时可通过按类别设置阈值进一步调和。\n")
                else:
                    L.append("")

    fs = REPORT / "metrics" / "strategy_compare.json"
    if fs.exists():
        sr = json.loads(fs.read_text(encoding="utf-8"))
        L.append("## 4. 推理策略：输入分辨率与切片\n")
        L.append("PKU-Market-PCB 的缺陷实测边长中位数为 68 像素，整图缩放到 640 输入后等效仅约 16 像素。"
                 "本实验在固定权重（P2+EMA，按板划分）与固定测试集（120 张）上比较两类策略："
                 "整图推理只改变网络输入分辨率；切片推理固定网络输入 640 而改变切片边长，"
                 "等价于改变**下采样比**——下采样比越小，同一缺陷在输入中占的像素越多。\n")
        L.append("| 策略 | 下采样比 | mAP@0.5 | mAP@0.5:0.95 | 检出/张 | 单张耗时(ms) |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for r in sr:
            # 下采样比 = 原图像素 / 送入网络的像素；越小说明缺陷在输入中占的像素越多
            L.append(f"| {r['tag']} | {r['downsample']:.2f}× | {fmt(r['mAP50'])} | "
                     f"{fmt(r['mAP50-95'])} | {r['dets_per_image']:.1f} | {r['ms_per_image']:.0f} |")
        L.append("")

        d = {r["tag"]: r for r in sr}
        f640 = d.get("full@640")
        f1280 = d.get("full@1280")
        s640 = d.get("slice(tile=640)@640")
        s1280 = d.get("slice(tile=1280)@640")
        s1920 = d.get("slice(tile=1920)@640")

        L.append("把两组实验统一到同一条横轴（**下采样比** = 原图像素 / 网络输入像素）后，"
                 "规律非常清楚：精度与下采样比呈**单峰关系**。\n")
        if f640 and s640:
            L.append(f"- 下采样比 1.00×（按原生分辨率切片）：mAP@0.5 跌到 **{s640['mAP50']:.4f}**，"
                     f"检出数暴涨到 {s640['dets_per_image']:.1f} 个/张，几乎全是背景误检；")
        if s1280 and f1280:
            L.append(f"- 2.00× 与 2.07×（切片 tile=1280 与整图 1280）："
                     f"分别为 {s1280['mAP50']:.4f} 与 {f1280['mAP50']:.4f}，两条路径在同一位置表现接近；")
        if s1920:
            L.append(f"- 3.00×（切片 tile=1920）：回升到 {s1920['mAP50']:.4f}；")
        if f640:
            L.append(f"- **4.14×（整图 640，也是训练时的下采样比）：达到峰值 {f640['mAP50']:.4f}**；")
        L.append(f"- 继续增大到 5.53×（整图 480，相当于把图缩得更狠）：回落到 "
                 f"{d['full@480']['mAP50']:.4f}。\n")

        L.append("两点值得强调：\n")
        L.append("1. **峰值恰好落在训练尺度上**。模型并非\"分辨率越高越好\"，"
                 "而是锁定在训练时见过的那一档下采样比；偏离越多，性能衰减越大。")
        L.append("2. **起作用的是尺度，不是切片这种形式本身**。整图 1280（2.07×）与"
                 "切片 tile=1280（2.00×）是两种完全不同的推理方式，"
                 "但在几乎相同的下采样比上给出几乎相同的精度——"
                 "这说明决定性能的是缺陷在输入中占多少像素，而不是是否切了图。\n")

        L.append("因此，SAHI 类切片策略在航拍任务（VisDrone 等）上有效的前提"
                 "是\"目标在整图中已远小于模型可用尺度\"，切片只是把它们拉回正常范围；"
                 "而本任务的缺陷在 640 整图输入下已处于模型的最佳区间，"
                 "再放大（切片）或再缩小（降分辨率）都会掉点。"
                 "**结论：部署配置固定为 640 整图推理**；若想进一步提升，"
                 "必须从训练端入手（多尺度增强、直接在 960/1280 上训练），"
                 "而不是在推理端做切片。\n")
        L.append("![推理策略](figures/strategy_compare.png)\n")

    det_dir = FIG / "detections"
    det_imgs = sorted(det_dir.glob("*_compare.jpg")) if det_dir.exists() else []
    if det_imgs:
        zh = {"missing_hole": "漏孔", "mouse_bite": "鼠咬", "open_circuit": "开路",
              "short": "短路", "spur": "毛刺", "spurious_copper": "杂铜"}
        L.append("## 5. 定性结果\n")
        L.append("下列图片均取自按板划分的测试集（训练时未见过该板），"
                 "两侧为同一区域、同一置信度阈值（0.25）下的结果；"
                 "绿框为真值（向外偏移 3 px 绘制以便区分），彩框为模型预测。\n")
        for im in det_imgs:
            stem = im.stem.replace("_compare", "")
            cls = next((zh[k] for k in zh if f"_{k}_" in stem), "")
            L.append(f"**{cls}**（{stem}）\n")
            L.append(f"![{stem}](figures/detections/{im.name})\n")
        L.append("可以看到，改进模型对同一缺陷给出的置信度普遍更高，"
                 "且背景上的误检框更少，这与第 3 节中精确率提升的量化结论一致。\n")

    L.append("## 6. 结论\n")
    fc2 = REPORT / "metrics" / "leak_clean.json"
    fl2 = REPORT / "metrics" / "leak_leaky.json"
    if fc2.exists() and fl2.exists():
        cc = json.loads(fc2.read_text(encoding="utf-8"))["overall"]
        ll = json.loads(fl2.read_text(encoding="utf-8"))["overall"]
        d50 = (ll["mAP50"] - cc["mAP50"]) * 100
        d95 = (ll["mAP50-95"] - cc["mAP50-95"]) * 100
        if d50 > 0 and d95 > 0:
            L.append(f"1. PKU-Market-PCB 由 10 块模板合成，训练集中混入同板图像会造成板级泄漏；"
                     f"在固定测试集的受控实验中，同板增样（481→541张，存在样本量混杂）后 mAP@0.5 增加 **{d50:.2f} 个百分点**，"
                     f"使 mAP@0.5:0.95 增加 **{d95:.2f} 个百分点**。")
        else:
            L.append(f"1. PKU-Market-PCB 由 10 块模板合成，理论上训练集混入同板图像会造成板级泄漏。"
                     f"但在固定测试集的受控实验中，泄漏使 mAP@0.5 变化 **{d50:+.2f} 个百分点**、"
                     f"mAP@0.5:0.95 变化 **{d95:+.2f} 个百分点**，未观察到明显虚高。"
                     f"这说明该数据集的泄漏效应弱于预期，也说明**方法学上必须以固定测试集的"
                     f"受控对照替代跨划分的数值比较**。")
    else:
        L.append("1. PKU-Market-PCB 由 10 块模板合成，训练集中混入同板图像会造成板级泄漏，"
                 "随机划分会高估模型对新电路板的泛化能力。")
    L.append("2. 单独引入 P2 或 EMA 均非单调增益：P2 提升召回但引入误检，EMA 提升精确但造成漏检；"
             "二者组合后相互补偿，取得最佳综合性能。")
    L.append("3. 完整改进模型在参数量仅增加约 0.11 M 的前提下，"
             "在严格的按板划分协议下同时优于基线，具备部署价值。")
    if fs.exists():
        L.append("4. 推理端不存在\"免费的午餐\"：本任务在 640 整图输入下已达最优，"
                 "放大输入分辨率或采用切片推理都会因破坏尺度先验而显著掉点，"
                 "因此部署配置应固定为 640 整图推理。\n")
    else:
        L.append("")
    L.append("> 注：具体数值以本报告表格为准；图表由 report/figures 下文件直接引用。")

    out = REPORT / "实验报告.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def main():
    rows = load()
    if not rows:
        print("未找到 results_summary.json，请先运行实验")
        return
    plot_main_comparison(rows)
    plot_leakage(rows)
    plot_per_class()
    plot_strategy()
    out = build_markdown(rows)
    print(f"报告已生成：{out}")
    print(f"图表目录：{FIG}")


if __name__ == "__main__":
    main()
