#!/usr/bin/env python3
"""Publication figures for the BMA paper (Remote Sensing / MDPI).

Three single-panel data figures drawn from real VEDAI fold01 experiments:

  fig_stepwise_gains    -- Table 1 step-wise component gains (single-class)
  fig_sota_comparison   -- Table 2 comparison with state-of-the-art (9-class mAP50)
  fig_alignment_ablation -- Table 3 alignment-strategy ablation (9-class mAP50, hero)

Backend: Python (matplotlib). Labels in English for the target venue.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",     # editable text in SVG
    "pdf.fonttype": 42,         # editable TrueType text in PDF
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

# --- restrained palette ------------------------------------------------
BLUE = "#5B84B1"       # neutral methods / alternatives
BLUE_LIGHT = "#A6C0DD" # secondary metric (mAP50 in step-wise panel)
GRAY = "#8C8C8C"       # true baseline (none / HBB)
RED = "#C0392B"        # highlight: Ours / BMA (hero series)
TEXT = "#333333"

OUT = "D:/论文/figures"


def _save(fig, name, width_mm):
    fig.set_size_inches(width_mm / 25.4, fig.get_figheight())
    for ext, kw in ((".svg", {}), (".pdf", {}),
                    (".tiff", {"dpi": 600}), (".png", {"dpi": 600})):
        fig.savefig(f"{OUT}/{name}{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"saved {name}")


# =======================================================================
# Figure: step-wise gains (Table 1)
# =======================================================================
def fig_stepwise_gains():
    configs = ["HBB\n(RGB)", "OBB\n(RGB)", "Early fusion\n(RGB+IR)", "Ours\n(dual-branch)"]
    m50 = [0.9142, 0.9213, 0.9516, 0.9511]
    m5095 = [0.5157, 0.6443, 0.7022, 0.7052]
    x = np.arange(len(configs))
    w = 0.36

    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    ax.bar(x - w / 2, m50, w, color=BLUE_LIGHT, edgecolor="none", label="mAP50")
    ax.bar(x + w / 2, m5095, w, color=BLUE, edgecolor="none", label="mAP50-95")
    # highlight the final "Ours" group
    ax.patches[-2].set_color(RED)   # mAP50 of Ours
    ax.patches[-1].set_color(RED)   # mAP50-95 of Ours

    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("mAP")
    ax.set_xticks(x)
    ax.set_xticklabels(configs)

    # step-gain labels placed directly above each mAP50-95 bar (2nd..4th)
    for idx in (1, 2, 3):
        label = ["+12.86", "+5.79", "+0.30"][idx - 1]
        ax.text(x[idx] + w / 2, m5095[idx] + 0.03, label,
                ha="center", va="bottom", fontsize=6.5, color=RED, fontweight="bold")

    ax.legend(loc="upper center", frameon=False, fontsize=6.5, ncol=2,
              bbox_to_anchor=(0.5, -0.14))
    _save(fig, "fig_stepwise_gains", 89)


# =======================================================================
# Figure: SOTA comparison (Table 2)
# ---------------------------------------------------------------------
# IMPORTANT: FGMF is intentionally NOT plotted. On VEDAI FGMF reports
# 66.3% mAP50 (its 80.2% is a DroneVehicle result) under a different
# detector (S2ANet) and a ten-fold CV protocol, so it is not directly
# comparable with the other methods here. See Table 3 footnote in the
# manuscript and plot_sota_comparison_v2.py for the active plot.
# =======================================================================
def fig_sota_comparison():
    methods = ["PACGNet", "S4-MSTD", "Ours (BMA)",
               "OST", "ICAFusion", "SuperYOLO", "YOLOFusion"]
    vals = [82.1, 81.2, 80.17, 78.6, 76.6, 76.5, 75.9]
    colors = [RED if m == "Ours (BMA)" else BLUE for m in methods]
    y = np.arange(len(methods))[::-1]

    fig, ax = plt.subplots(figsize=(89 / 25.4, 66 / 25.4))
    ax.barh(y, vals, color=colors, edgecolor="none", height=0.62)

    ax.set_xlim(70, 85)
    ax.set_xticks([70, 75, 80, 85])
    ax.set_xlabel("mAP50 (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    for yi, v in zip(y, vals):
        ax.text(v + 0.15, yi, f"{v}", va="center", ha="left",
                fontsize=6.5, color=TEXT,
                fontweight="bold" if v == 80.17 else "normal")
    _save(fig, "fig_sota_comparison", 89)


# =======================================================================
# Figure: alignment-strategy ablation (Table 3, hero)
# =======================================================================
def fig_alignment_ablation():
    # sorted descending by mAP50 so the winner (BMA) sits on top
    names = ["Bidirectional (BMA)", "Feature supervision", "Multi-scale offset",
             "Bidirectional + multi-scale", "Unidirectional warp",
             "None (baseline)", "Deformable conv"]
    vals = [0.8146, 0.8087, 0.8075, 0.8044, 0.8004, 0.7861, 0.7842]
    gains = ["+2.85", "+2.3", "+2.1", "+1.8", "+1.4", "", "-0.2"]
    colors = [RED, BLUE, BLUE, BLUE, BLUE, GRAY, BLUE]
    y = np.arange(len(names))[::-1]

    fig, ax = plt.subplots(figsize=(95 / 25.4, 70 / 25.4))
    ax.barh(y, vals, color=colors, edgecolor="none", height=0.6)

    ax.set_xlim(0.76, 0.845)
    ax.set_xticks([0.76, 0.78, 0.80, 0.82])
    ax.set_xlabel("mAP50")
    ax.set_yticks(y)
    ax.set_yticklabels(names)

    # baseline reference line (dashed; the "None (baseline)" bar ends exactly on it)
    ax.axvline(0.7861, color=GRAY, lw=0.8, ls="--", alpha=0.8)

    # value + gain annotations (gain = mAP50 change vs baseline, in points)
    baseline = 0.7861
    for yi, v, g, c in zip(y, vals, gains, colors):
        bold = c == RED
        if v < baseline:
            # deformable conv sits below the baseline: label inside the bar
            ax.text(v - 0.0010, yi, f"{v:.4f}", va="center", ha="right",
                    fontsize=6.0, color="white")
        else:
            ax.text(v + 0.0012, yi, f"{v:.4f}", va="center", ha="left",
                    fontsize=6.0, color=TEXT, fontweight="bold" if bold else "normal")
            if g:
                ax.text(v + 0.0135, yi, g, va="center", ha="left",
                        fontsize=6.0, color=RED if bold else GRAY,
                        fontweight="bold" if bold else "normal")
    _save(fig, "fig_alignment_ablation", 95)


if __name__ == "__main__":
    fig_stepwise_gains()
    fig_sota_comparison()
    fig_alignment_ablation()
    print("done")
