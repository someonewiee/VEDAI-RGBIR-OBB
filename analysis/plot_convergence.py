# -*- coding: utf-8 -*-
"""训练收敛曲线：6 组对齐变体在 VEDAI 9 类口径下的 mAP50 / mAP50-95 随 epoch 收敛情况。
数据来源：ultralytics results.csv（本地 results_vedai/）。
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = "D:/论文/B1_ultralytics/results_vedai"

# 6 组对齐变体：csv 文件名前缀 -> 图例标签 -> 颜色 / 线型 / 线宽
SERIES = [
    ("vedai_mm_9cls",  "No alignment (baseline)", "#9aa0a6", "--", 1.4),
    ("vedai_mm_deform","Deformable conv",        "#6c8ebf", "-",  1.3),
    ("vedai_mm_warp",  "Unidirectional warp",    "#82b0d8", "-",  1.3),
    ("vedai_mm_bidir", "Bidirectional (BMA)",    "#d62728", "-",  2.2),
    ("vedai_mm_ms",    "Multi-scale offset",     "#5b8ff9", "-",  1.3),
    ("vedai_mm_sup",   "Feature supervision",    "#5ad8a6", "-",  1.3),
]

TEXT = "#1a1a1a"
GRID = "#dcdcdc"
FONT = "DejaVu Sans"


def load(name):
    p = os.path.join(BASE, name + "_results.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    ep = np.array([int(r["epoch"]) for r in rows], dtype=float)
    m50 = np.array([float(r["metrics/mAP50(B)"]) for r in rows])
    m5095 = np.array([float(r["metrics/mAP50-95(B)"]) for r in rows])
    return ep, m50, m5095


def smooth(x, w=5):
    """简单移动平均，保持长度不变（两端用边缘填充）。"""
    if len(x) < w:
        return x
    pad = w // 2
    xp = np.concatenate([np.full(pad, x[0]), x, np.full(pad, x[-1])])
    k = np.ones(w) / w
    return np.convolve(xp, k, mode="valid")


def _save(fig, name, width_mm):
    for ext, kw in [
        ("svg", {}),
        ("pdf", {}),
        ("png", {"dpi": 600}),
        ("tiff", {"dpi": 600}),
    ]:
        fig.savefig(
            os.path.join("D:/论文/figures", f"{name}.{ext}"),
            bbox_inches="tight", pad_inches=0.02, **kw,
        )


def main():
    plt.rcParams.update({
        "font.family": FONT,
        "font.size": 7,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 5.8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.dpi": 100,
    })

    width_mm = 180  # 双栏宽
    width_in = width_mm / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(width_in, width_in * 0.52))
    # 手动预留顶部图例区、底部 xlabel 区，避免重叠
    fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.16, wspace=0.28)

    for ax, key, ylabel, ylim in [
        (axes[0], "m50",   "mAP50",      (0.0, 0.85)),
        (axes[1], "m5095", "mAP50-95",   (0.0, 0.65)),
    ]:
        for name, label, color, ls, lw in SERIES:
            ep, m50, m5095 = load(name)
            y = smooth(m50 if key == "m50" else m5095)
            ax.plot(ep, y, color=color, ls=ls, lw=lw, label=label)
        ax.set_xlabel("Epoch", labelpad=4)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(*ylim)
        ax.grid(True, color=GRID, lw=0.4, alpha=0.6)
        ax.set_axisbelow(True)

    # 图例放在整图上方（两行，避免遮挡曲线与坐标轴）
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.99))

    axes[0].text(-0.04, 1.03, "(a)", transform=axes[0].transAxes,
                 fontsize=7, va="bottom", ha="right", color=TEXT)
    axes[1].text(-0.04, 1.03, "(b)", transform=axes[1].transAxes,
                 fontsize=7, va="bottom", ha="right", color=TEXT)

    _save(fig, "fig_convergence", width_mm)
    print("saved fig_convergence.*")


if __name__ == "__main__":
    main()
