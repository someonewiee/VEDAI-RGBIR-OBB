#!/usr/bin/env python3
"""Figure 3 (revised) — Comparison with state-of-the-art methods on VEDAI
(multi-class mAP50).

Revision rationale (vs. the old fig_sota_comparison.py):
  - The old script plotted "FGMF = 80.2" as a 4th-ranked method. That value is
    FGMF's DroneVehicle result, not VEDAI. On VEDAI FGMF reports 66.3% and uses
    a different detector (S2ANet) and a ten-fold protocol, so it must NOT be
    plotted alongside the directly comparable methods. This revision drops it.
  - Table 3 (manuscript) lists exactly 7 methods; this figure now matches.

Contract:
  Core conclusion — Our BMA (80.17%, mean over eight random seeds; the
  single-run seed=0 value is 81.46%) ranks below the two arXiv preprints
  (PACGNet 82.1%, S4-MSTD 81.2%) and above the remaining peer-reviewed methods.
  Under the eight-seed mean the lead over the unaligned baseline is not
  significant (see Section 4.9), which the caption states.
  Archetype — quantitative grid (single-panel horizontal bar).
  Backend — Python (matplotlib), per saved preference.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --- MANDATORY editable-SVG rules --------------------------------------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'   # keep text as <text>, not paths

plt.rcParams.update({
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,          # editable TrueType in PDF
})

# --- restrained palette (single signal + single neutral family) --------
NEUTRAL = "#5B84B1"   # peer methods
HERO    = "#C0392B"   # Ours (BMA)
TEXT    = "#333333"
BASELINE_REF = None   # no baseline reference line needed here

# --- data (must match Table 3 exactly; FGMF excluded) -------------------
methods = [
    "PACGNet", "Ours (BMA)", "S4-MSTD", "OST",
    "ICAFusion", "SuperYOLO", "YOLOFusion",
]
vals = [82.1, 80.17, 81.2, 78.6, 76.6, 76.5, 75.9]

# descending order for the bar chart (highest on top)
order = np.argsort(vals)[::-1]
methods = [methods[i] for i in order]
vals = [vals[i] for i in order]

colors = [HERO if m == "Ours (BMA)" else NEUTRAL for m in methods]
y = np.arange(len(methods))[::-1]

fig, ax = plt.subplots(figsize=(89 / 25.4, 60 / 25.4))
ax.barh(y, vals, color=colors, edgecolor="none", height=0.62)

ax.set_xlim(72, 84)
ax.set_xticks([72, 75, 78, 81, 84])
ax.set_xlabel("mAP50 (%)")
ax.set_yticks(y)
ax.set_yticklabels(methods)

# direct value labels (no legend; categories are fixed)
for yi, v, c in zip(y, vals, colors):
    bold = (c == HERO)
    ax.text(v + 0.12, yi, f"{v:.2f}", va="center", ha="left",
            fontsize=6.5, color=HERO if bold else TEXT,
            fontweight="bold" if bold else "normal")

# highlight the hero (Ours) bar border to make it visually salient
for bar in ax.patches:
    if bar.get_width() == vals[methods.index("Ours (BMA)")]:
        bar.set_edgecolor(HERO)
        bar.set_linewidth(1.0)

# --- export -------------------------------------------------------------
OUT = "D:/论文/figures"
for ext, kw in ((".svg", {}), (".pdf", {}),
                (".tiff", {"dpi": 600}), (".png", {"dpi": 600})):
    fig.savefig(f"{OUT}/fig_sota_comparison{ext}", bbox_inches="tight", **kw)

plt.close(fig)
print("saved fig_sota_comparison.svg/pdf/tiff/png (7 methods, FGMF removed)")
