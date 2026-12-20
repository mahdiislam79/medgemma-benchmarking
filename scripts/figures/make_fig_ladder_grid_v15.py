# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Ladder grid (v15): 3 columns x 4 rows. Columns = whether the dataset is in MedGemma's training data; each dataset takes a
pair of rows, image first on top and question first below, on the same y-axis. Reads ladder_both_layouts_week10.csv
(week-10 recorded runs, Wilson 95% CIs; other item = three draws pooled, CI over n items); no value recomputed."""
import os, sys
REPO_ROOT = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures_style as S
S.use()
OUT = os.environ.get("FIG_OUT", ".")
T = pd.read_csv(os.path.join(REPO_ROOT, "results/figure_data/ladder_both_layouts_week10.csv"))
MODULES = [("In MedGemma's training data", ["VQA-RAD", "SLAKE"]),
           ("Partly in training data, or unknown", ["PMC-VQA", "OmniMedVQA"]),
           ("Not in MedGemma's training data", ["PathVQA", "MedXpertQA"])]
COND = ["real", "hflip", "shuffle", "blur", "mismatch", "noise", "white", "black", "noimage"]
LAB = ["real", "mirror", "shuffle", "blur", "other", "noise", "white", "black", "none"]
SEP = [0.5, 3.5, 4.5, 7.5]
MODELS = ["medgemma-4b-it", "gemma-3-4b-it"]
LAYS = [("IF", "image first"), ("QF", "question first")]
fig = plt.figure(figsize=(S.TEXT_W, 4.75))
gs = GridSpec(5, 3, figure=fig, height_ratios=[1, 1, 0.12, 1, 1], left=0.085, right=0.99, top=0.9, bottom=0.09, hspace=0.1, wspace=0.1)
ROWS = [(0, 1), (3, 4)]
axes = {}
for c, (mod, dss) in enumerate(MODULES):
    for b, ds in enumerate(dss):
        sub = T[T.dataset == ds]; lo, hi = sub.ci_lo.min(), sub.ci_hi.max(); pad = 0.06 * (hi - lo)
        for k, (lay, layname) in enumerate(LAYS):
            r = ROWS[b][k]
            ax = fig.add_subplot(gs[r, c]); axes[(r, c)] = ax
            d = sub[sub.layout == lay]
            for s in SEP: ax.axvline(s, color=S.GRID, lw=0.6, zorder=0)
            for m in MODELS:
                v = d[d.model == m].set_index("image").reindex(COND); x = np.arange(len(COND))
                ax.fill_between(x, v.ci_lo, v.ci_hi, color=S.MODEL_COLOR[m], alpha=0.15, lw=0)
                ax.plot(x, v.acc, "-o", ms=2.4, lw=1.0, color=S.MODEL_COLOR[m], zorder=3)
            ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(-0.5, len(COND) - 0.5)
            ax.grid(axis="y", color=S.GRID, lw=0.45); ax.tick_params(axis="y", labelsize=6.4, pad=1.5)
            ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.set_xticks(range(len(COND)))
            ax.text(0.99, 0.96, layname, transform=ax.transAxes, ha="right", va="top", fontsize=6.2, style="italic", color=S.MUTED)
            if k == 0:
                ax.tick_params(axis="x", labelbottom=False, length=0)
                ax.set_title(ds, loc="left", fontweight="bold", fontsize=8.0, pad=3)
            else:
                ax.set_xticklabels(LAB, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.2)
                ax.tick_params(axis="x", length=1.8, pad=1.5)
            if c == 0: ax.set_ylabel("accuracy (%)", fontsize=6.8, labelpad=2)
fig.canvas.draw()
for c, (name, _) in enumerate(MODULES):
    b = axes[(0, c)].get_position(); y = b.y1 + 0.038
    fig.add_artist(plt.Line2D([b.x0, b.x1], [y, y], color=S.MUTED, lw=0.6, transform=fig.transFigure))
    fig.text((b.x0 + b.x1) / 2, y + 0.006, name, ha="center", va="bottom", fontsize=6.9, style="italic", color=S.INK2)
h = [plt.Line2D([], [], marker="o", ms=3, lw=1.0, color=S.MODEL_COLOR[m], label=S.MODEL_NAME[m]) for m in MODELS]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=7.4, bbox_to_anchor=(0.54, 0.005), columnspacing=2.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_ladder_grid_v15.{ext}"), dpi=400, bbox_inches="tight", pad_inches=0.02)
plt.close(fig); print("saved")
