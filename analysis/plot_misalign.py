# -*- coding: utf-8 -*-
"""合成错位实验图：错位量 vs mAP（none 未对齐 vs bidir BMA）。
双面板：左 mAP50、右 mAP50-95。none 灰蓝虚线，bidir 红色实线（核心）。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHIFTS = [0, 2, 4, 6, 8]
NONE_50 = [0.7864, 0.7863, 0.7589, 0.6952, 0.6363]
NONE_5095 = [0.6055, 0.5775, 0.4975, 0.4314, 0.3985]
BIDIR_50 = [0.8146, 0.8121, 0.7879, 0.7192, 0.6174]
BIDIR_5095 = [0.6050, 0.5812, 0.5011, 0.4348, 0.3844]

GRAY = "#6C8EBF"   # none 灰蓝
RED = "#C0392B"    # bidir 红
TEXT = "#1A1A1A"
GRID = "#DCDCDC"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#999",
    "axes.linewidth": 0.7, "axes.labelsize": 7, "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2, "legend.fontsize": 6.2, "svg.fonttype": "none",
    "pdf.fonttype": 42, "figure.dpi": 100,
})

fig, axes = plt.subplots(1, 2, figsize=(180/25.4, 180/25.4 * 0.5))
fig.subplots_adjust(left=0.10, right=0.98, top=0.85, bottom=0.16, wspace=0.30)

for ax, key, ylabel in [
    (axes[0], "50", "mAP50"),
    (axes[1], "5095", "mAP50-95"),
]:
    none_y = NONE_50 if key == "50" else NONE_5095
    bidir_y = BIDIR_50 if key == "50" else BIDIR_5095
    ax.plot(SHIFTS, none_y, color=GRAY, ls="--", lw=1.6, marker="o", ms=3.5,
            label="No alignment (baseline)")
    ax.plot(SHIFTS, bidir_y, color=RED, lw=2.0, marker="s", ms=3.5,
            label="BMA (bidirectional)")
    ax.set_xlabel("IR misalignment (pixels, diagonal)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(SHIFTS)
    ax.set_xlim(-0.3, 8.5)
    ax.grid(True, color=GRID, lw=0.4, alpha=0.6)
    ax.set_axisbelow(True)

axes[0].set_ylim(0.60, 0.85)
axes[1].set_ylim(0.35, 0.65)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.99))

axes[0].text(-0.10, 1.05, "(a)", transform=axes[0].transAxes, fontsize=7,
             va="bottom", ha="right", color=TEXT)
axes[1].text(-0.10, 1.05, "(b)", transform=axes[1].transAxes, fontsize=7,
             va="bottom", ha="right", color=TEXT)

for ext, kw in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600}), ("tiff", {"dpi": 600})]:
    fig.savefig(f"D:/论文/figures/fig_misalignment.{ext}", bbox_inches="tight",
                pad_inches=0.02, **kw)
print("saved fig_misalignment.*")
