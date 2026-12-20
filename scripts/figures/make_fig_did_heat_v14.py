# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""DiD for every image condition, both layouts (v14). DiD = (MG real - MG c) - (G3 real - G3 c), accuracy points; positive: MedGemma
loses more. Reads the week-10 derived tables (results/week10): per-draw DiD with Holm within dataset x layout (9 rows), and the
wrong image pooled over three draws with Holm over 12. Detected = Holm p < 0.05 (bold value, dark outline)."""
import os, sys
REPO_ROOT = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures_style as S
S.use()
R = os.environ.get("W10", os.path.join(REPO_ROOT, "results/image_first_complete"))
OUT = os.environ.get("FIG_OUT", ".")
d = pd.read_csv(os.path.join(R, "table_did_both_layouts_week10_full.csv"))
p = pd.read_csv(os.path.join(R, "table_did_mismatch_pooled_both_layouts_week10.csv")).rename(columns={"did_mismatch_pooled": "did", "p_holm_over_12": "p_holm"})
p["image"] = "wrong"
d = pd.concat([d[~d.image.str.startswith("mismatch")], p[["dataset", "layout", "image", "did", "ci_lo", "ci_hi", "p_holm"]]])
DS = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "PathVQA", "MedXpertQA"]
COND = ["hflip", "shuffle", "blur", "wrong", "noise", "white", "black"]
LAB = ["mirror", "shuffle", "blur", "wrong", "noise", "white", "black"]
cmap = LinearSegmentedColormap.from_list("div", ["#b3541e", "#f2dccb", "#f7f6f3", "#cfe0f5", "#1c5cab"])
norm = TwoSlopeNorm(vmin=-10, vcenter=0, vmax=25)
fig, axes = plt.subplots(1, 2, figsize=(S.TEXT_W, 2.35))
fig.set_layout_engine("none")
fig.subplots_adjust(left=0.115, right=0.885, top=0.86, bottom=0.17, wspace=0.06)
for k, (ax, lay, title) in enumerate(zip(axes, ("QF", "IF"), ("a)  Question first", "b)  Image first"))):
    for i, ds in enumerate(DS):
        for j, c in enumerate(COND):
            r = d[(d.dataset == ds) & (d.layout == lay) & (d.image == c)].iloc[0]
            det = r.p_holm < 0.05
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(norm(np.clip(r.did, -10, 25))), ec="white", lw=0.6))
            if det: ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fc="none", ec=S.INK, lw=0.8, zorder=3))
            v = r.did; s = ("+" if v >= 0.05 else ("−" if v <= -0.05 else "")) + f"{abs(v):.1f}"
            ax.text(j, i, s, ha="center", va="center", fontsize=5.9, fontweight="bold" if det else "normal",
                    color="white" if norm(v) > 0.9 else S.INK)
    ax.set_xlim(-0.5, len(COND) - 0.5); ax.set_ylim(len(DS) - 0.5, -0.5)
    ax.set_xticks(range(len(COND))); ax.set_xticklabels(LAB, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(DS))); ax.set_yticklabels(DS if k == 0 else [""] * len(DS), fontsize=7.3)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=3)
cax = fig.add_axes([0.905, 0.17, 0.014, 0.69])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[-10, 0, 10, 20])
cb.ax.tick_params(labelsize=6.6, length=2); cb.outline.set_visible(False)
cb.ax.set_yticklabels(["−10", "0", "+10", "+20"])
cb.set_label("DiD (points)", fontsize=7)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_did_heat_v14.{ext}"), dpi=400, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("saved")
