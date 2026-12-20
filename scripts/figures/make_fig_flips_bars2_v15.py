# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""RQ3 figure v2 (post hoc week-11 analysis): slim bars, both layouts per dataset.
Per dataset, model and layout (question first / image first): share of items whose chosen answer changes when the image is
replaced by a black one (dark) and when the options are rotated (light, mean of 3), same items, image-clustered 95% CI.
Reads results/options_week11/table_flips_week11.csv; no value recomputed."""
import os, sys
REPO_ROOT = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures_style as S
S.use()
OUT = os.environ.get("FIG_OUT", ".")
F = pd.read_csv(os.path.join(REPO_ROOT, "results/answer_flips_options/table_flips_week11.csv"))
DS = ["PMC-VQA", "OmniMedVQA", "MedXpertQA"]; MODELS = ["medgemma-4b-it", "gemma-3-4b-it"]; NAME = {"medgemma-4b-it": "MedGemma", "gemma-3-4b-it": "Gemma 3"}
LAYS = [("QF", "Q first"), ("IF", "I first")]
MEAS = [("image replaced by black", 1.0), ("options rotated (mean of 3)", 0.38)]
W = 0.36
fig, axes = plt.subplots(1, 3, figsize=(S.TEXT_W, 2.45), sharey=True, layout="none")
fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.2, wspace=0.1)
for ax, ds in zip(axes, DS):
    xt, xl = [], []
    for i, m in enumerate(MODELS):
        col = S.MODEL_COLOR[m]
        for k, (lay, lab) in enumerate(LAYS):
            g = F[(F.dataset == ds) & (F.layout == lay) & (F.model == m)].set_index("measure")
            c = i * 3.0 + k * 1.4
            for j, (meas, a) in enumerate(MEAS):
                r = g.loc[meas]; x = c + (j - 0.5) * W
                ax.bar(x, r.pct, width=W * 0.92, color=col, alpha=a, edgecolor=col, lw=0.6)
                ax.errorbar(x, r.pct, yerr=[[r.pct - r.ci_lo], [r.ci_hi - r.pct]], fmt="none", ecolor=S.INK2, lw=0.5, capsize=1.0)
                ax.text(x, r.ci_hi + 1.0, f"{r.pct:.0f}", ha="center", va="bottom", fontsize=5.4, color=S.INK)
            xt.append(c); xl.append(lab)
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=5.8)
    ax.tick_params(axis="x", length=0, pad=2); ax.set_xlim(-0.6, 4.8); ax.set_ylim(0, 62)
    ax.grid(axis="y", color=S.GRID, lw=0.45); ax.set_axisbelow(True); ax.tick_params(axis="y", labelsize=6.4)
    ax.set_title(ds, loc="center", fontweight="bold", fontsize=8.0, pad=3)
axes[0].set_ylabel("answers that change (%)", fontsize=6.8)
axes[1].legend(handles=[Patch(fc=S.MODEL_COLOR[m], ec=S.MODEL_COLOR[m], label=NAME[m]) for m in MODELS] +
           [Patch(fc="#555555", ec="#555555", label="image replaced by black"), Patch(fc="#555555", alpha=0.38, ec="#555555", label="options rotated (mean of 3)")],
           loc="upper center", ncol=4, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, -0.085), bbox_transform=axes[1].transAxes,
           handlelength=1.2, handleheight=0.7, borderpad=0, borderaxespad=0, columnspacing=1.4, handletextpad=0.5)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_flips_bars2_v15.{ext}"), dpi=400, bbox_inches="tight", pad_inches=0.02)
plt.close(fig); print("saved")
