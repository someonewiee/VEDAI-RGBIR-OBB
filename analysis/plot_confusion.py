# -*- coding: utf-8 -*-
"""混淆矩阵热力图（图 5）：VEDAI 9 类检测混淆矩阵。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

TEXT = "#222222"
RED = "#C0392B"
GRAY = "#888888"

names = ["car", "truck", "tractor", "camping", "van", "other", "pickup", "boat", "plane"]
names_short = ["car", "truck", "tract.", "camp.", "van", "other", "pickup", "boat", "plane"]
cm = np.array([
    [79, 0, 1, 1, 3, 2, 44, 3, 0],
    [0, 21, 0, 2, 3, 3, 0, 0, 0],
    [1, 0, 10, 0, 0, 7, 1, 0, 0],
    [0, 2, 0, 31, 0, 0, 2, 4, 0],
    [1, 4, 0, 0, 3, 0, 2, 0, 0],
    [0, 5, 5, 0, 0, 9, 1, 0, 0],
    [36, 13, 1, 0, 0, 0, 42, 2, 0],
    [3, 0, 0, 2, 0, 2, 0, 10, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1],
], dtype=float)

width_mm = 95
width_in = width_mm / 25.4
fig, ax = plt.subplots(figsize=(width_in, width_in * 0.95))

# 归一化到 [0,1] 用对数尺度增强低值可见性
vmax = cm.max()
normed = np.power(cm / vmax, 0.5)  # sqrt 尺度，增强小值对比
im = ax.imshow(normed, cmap="Blues", vmin=0, vmax=1, aspect="auto")

# 对角线加红色边框
for i in range(len(names)):
    ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                           edgecolor=RED, lw=1.6))

# 数值标注：对角线加粗红色，非对角线深灰
for i in range(len(names)):
    for j in range(len(names)):
        v = int(cm[i, j])
        if v == 0:
            continue
        diag = (i == j)
        color = RED if diag else ("#FFFFFF" if normed[i, j] > 0.45 else "#333333")
        ax.text(j, i, str(v), ha="center", va="center",
                fontsize=8.0 if diag else 6.6,
                color=color, fontweight="bold" if diag else "normal")

ax.set_xticks(range(len(names)))
ax.set_xticklabels(names_short, rotation=45, ha="right", fontsize=6.8, color=TEXT)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=6.8, color=TEXT)
ax.set_xlabel("Predicted", fontsize=7.5, color=TEXT)
ax.set_ylabel("Ground truth", fontsize=7.5, color=TEXT)
ax.xaxis.set_ticks_position("bottom")

# 去除顶部/右侧脊柱
for s in ["top", "right", "left", "bottom"]:
    ax.spines[s].set_visible(False)

fig.tight_layout(pad=0.6)
for ext, kw in [("png", dict(dpi=600)), ("svg", dict()), ("pdf", dict()),
                ("tiff", dict(dpi=600))]:
    fig.savefig(f"fig5_confusion.{ext}", bbox_inches="tight", **kw)
print("saved fig5_confusion.*")
