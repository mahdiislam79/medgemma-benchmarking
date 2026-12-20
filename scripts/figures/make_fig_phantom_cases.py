# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Figure: where a phantom finding on a black image comes from.
Presence questions whose ground truth is 'no' (VQA-RAD 63, PathVQA 1,338). A 'yes' with a black image is split by the same model's
answer to the same item with the real image in the same layout: 'yes' there too (the claim follows the question) or 'no' there
(the claim appears only with the empty image). Reads phantom_carried_vs_new.csv (computed from the recorded runs)."""
import os, sys
REPO_ROOT = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures_style as S
S.use()
import matplotlib.pyplot as plt, pandas as pd, numpy as np
from matplotlib.patches import Patch
d = pd.read_csv(os.environ.get("PH_CSV", os.path.join(REPO_ROOT, "results/figure_data/phantom/phantom_carried_vs_new.csv")))
ROWS = [("question first", "medgemma-4b-it"), ("question first", "gemma-3-4b-it"), ("image first", "medgemma-4b-it"), ("image first", "gemma-3-4b-it")]
fig, axes = plt.subplots(1, 2, figsize=(6.0, 1.75), sharey=True)
for k, (ax, ds) in enumerate(zip(axes, ("VQA-RAD", "PathVQA"))):
    for j, (lay, m) in enumerate(ROWS):
        r = d[(d.dataset == ds) & (d.layout == lay) & (d.model == m)].iloc[0]
        y = j + (0.35 if j >= 2 else 0)
        col = S.MODEL_COLOR[m]
        ax.barh(y, r.carried, color=col, height=0.62, edgecolor=col, lw=0.5)
        ax.barh(y, r.new, left=r.carried, color="white", height=0.62, edgecolor=col, hatch="//////", lw=0.5)
        ax.text(r.total + 1.5, y, f"{r.total:.1f}%  ({int(r.k_carried)} + {int(r.k_new)})", va="center", fontsize=6.8, color=S.INK)
    ax.set_xlim(0, 100); ax.set_title(f"{'a' if k == 0 else 'b'}) {ds} ($n$ = {int(r.n):,})", loc="left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color=S.GRID, lw=0.5); ax.set_axisbelow(True)
ys = [0, 1, 2.35, 3.35]
axes[0].set_yticks(ys, ["MedGemma, question first", "Gemma 3, question first", "MedGemma, image first", "Gemma 3, image first"])
axes[0].invert_yaxis()
h = [Patch(facecolor=S.INK2, edgecolor=S.INK2, label="also yes with the real image"),
     Patch(facecolor="white", edgecolor=S.INK2, hatch="//////", label="no with the real image (claim made only for the black image)")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.6, 1.1), ncol=2, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.06, 1, 0.93))
fig.supxlabel("presence items with ground truth no, answered yes with a black image (%)", fontsize=7, y=0.04, x=0.6)
out = os.environ.get("FIG_OUT", "."); os.makedirs(out, exist_ok=True)
for ext in ("pdf", "png"): fig.savefig(os.path.join(out, f"fig_phantom_cases.{ext}"), dpi=300, bbox_inches="tight")
print("saved")
