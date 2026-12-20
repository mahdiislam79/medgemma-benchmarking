# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Colour versions of the DiD and item-group figures, six datasets (PathVQA included).
Reads the data tables written by main_figures_week8 (analysis_week8/main_figures/fig_did_data.csv, fig_groups_data.csv)."""
import os, sys, pandas as pd, numpy as np
BASE = os.environ.get("AUDIT_BASE", "."); sys.path.insert(0, BASE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
S.use()
IN = os.path.join(BASE, "analysis_week8", "main_figures"); OUT = os.environ.get("FIG_OUT", os.path.join(BASE, "analysis_week8", "main_figures_colour")); os.makedirs(OUT, exist_ok=True)
INK, INK2, MUTED, GRID, FLOOR = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#9a9993"
DET = "#8a2462"
DS = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "PathVQA", "MedXpertQA"]   # grouped by relation to training data, as in Figure 2
FS = 7.0
def fmt(v): return ("+" if v >= 0.05 else ("−" if v <= -0.05 else "")) + f"{abs(v):.1f}"
def fmtp(p): return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")

# ------------------------------------------------------------------ DiD
d = pd.read_csv(os.path.join(IN, "fig_did_data.csv"))
d["contrast"] = d.contrast.replace({"wrong image": "wrong"})
fig = plt.figure(figsize=(S.TEXT_W, 3.0))
axes = [fig.add_axes([0.205, 0.15, 0.225, 0.71]), fig.add_axes([0.61, 0.15, 0.225, 0.71])]
rows = [(ds, c) for ds in DS for c in ("black", "wrong")]
HEAD = {"VQA-RAD": "In MedGemma's training data", "PMC-VQA": "Partly in its training data, or unknown", "PathVQA": "Not in its training data"}
ypos, hpos, y = {}, {}, 0
for ds in DS:
    if ds in HEAD: hpos[ds] = y - 0.2; y += 0.75
    for c in ("black", "wrong"): ypos[(ds, c)] = y; y += 1
    y += 0.4
ymax = y - 0.4
for k, (ax, lay, title) in enumerate(zip(axes, ("question first", "image first"), ("a)  Question first", "b)  Image first"))):
    for v in (-10, 0, 10, 20, 30): ax.axvline(v, color=FLOOR if v == 0 else GRID, lw=0.8 if v == 0 else 0.5, zorder=0)
    for (ds, c), yy in ypos.items():
        r = d[(d.dataset == ds) & (d.layout == lay) & (d.contrast == c)]
        if k == 0 or True:
            pass
        if len(r) == 0:
            ax.text(0.8, yy, "not run", fontsize=FS - 0.5, style="italic", ha="left", va="center", color=INK2); continue
        r = r.iloc[0]; det = r.p_holm < 0.05
        ax.plot([r.lo, r.hi], [yy, yy], color=DET if det else MUTED, lw=1.0, zorder=2, solid_capstyle="butt")
        ax.plot([r.did], [yy], "o", ms=4.6, color=DET if det else "white", markeredgecolor=DET if det else MUTED, mew=1.0, zorder=3)
        ax.text(1.03, yy, fmt(r.did) + ("" if det else " †"), transform=ax.get_yaxis_transform(), fontsize=FS - 0.3, ha="left", va="center", color=INK)
        ax.text(1.56, yy, fmtp(r.p_holm), transform=ax.get_yaxis_transform(), fontsize=FS - 0.3, ha="right", va="center", color=INK)
    ax.set_ylim(ymax - 0.4, -1.3); ax.set_xlim(-12, 33); ax.set_yticks([ypos[r_] for r_ in rows])
    ax.set_yticklabels([c for _, c in rows] if k == 0 else [""] * len(rows), fontsize=FS - 0.3, color=INK2)
    ax.set_xticks([-10, 0, 10, 20, 30]); ax.set_xticklabels(["−10", "0", "+10", "+20", "+30"], fontsize=FS - 0.3)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=FS + 1, fontweight="bold", pad=4)
    ax.text(1.03, -1.0, "DiD", transform=ax.get_yaxis_transform(), fontsize=FS - 0.3, ha="left", color=INK2)
    ax.text(1.56, -1.0, "Holm p", transform=ax.get_yaxis_transform(), fontsize=FS - 0.3, ha="right", color=INK2)
    for ds, hy in hpos.items():
        ax.axhline(hy + 0.25, color=GRID, lw=0.5, zorder=0)
    if k == 0:
        for ds, hy in hpos.items():
            ax.annotate(HEAD[ds], xy=(0, hy), xycoords=("figure fraction", "data"), xytext=(0.005, 0), textcoords=("figure fraction", "offset points"),
                        fontsize=FS - 0.8, style="italic", color="#6b6b6b", ha="left", va="center")
        for ds in DS:
            fig.text(0.005, 0, "")
            ax.annotate(ds, xy=(0, (ypos[(ds, "black")] + ypos[(ds, "wrong")]) / 2), xycoords=("figure fraction", "data"),
                        xytext=(0.005, 0), textcoords=("figure fraction", "offset points"), fontsize=FS + 0.6, fontweight="bold", ha="left", va="center", color=INK)
fig.text(0.53, 0.025, "Extra accuracy points MedGemma loses over Gemma 3 without the image (DiD, 95% CI)", ha="center", fontsize=FS)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=DET, ms=4.6, label="detected"),
                    Line2D([], [], marker="o", ls="", color="white", markeredgecolor=MUTED, mew=1.0, ms=4.6, label="not detected †")],
           loc="upper left", bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize=FS - 0.3, handletextpad=0.3, ncol=1, labelspacing=0.25)
for ext in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"fig_did_v7.{ext}"), dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ item groups
g = pd.read_csv(os.path.join(IN, "fig_groups_data.csv"))
GROUPS = ["right only with image", "right even without image", "right only without image", "wrong in both"]
COL = {"right only with image": ("#008a62", None, "white"), "right even without image": ("#62c79a", None, INK),
       "right only without image": ("#a8479b", "////", "white"), "wrong in both": ("#e6e4df", None, INK)}
fig = plt.figure(figsize=(S.TEXT_W, 2.75))
axes = [fig.add_axes([0.285, 0.14, 0.33, 0.72]), fig.add_axes([0.655, 0.14, 0.33, 0.72])]
MODELS = [("MedGemma 4B", "MedGemma", S.MG, "o"), ("Gemma 3 4B", "Gemma 3", S.G3, "s")]
ypos, y = {}, 0
for ds in DS:
    for m, *_ in MODELS: ypos[(ds, m)] = y; y += 1
    y += 0.45
for k, (ax, pan, title) in enumerate(zip(axes, ("a", "b"), ("a)  Question first", "b)  Image first"))):
    for (ds, m), yy in ypos.items():
        r = g[(g.panel == pan) & (g.dataset == ds) & (g.model == m)]
        if len(r) == 0: continue
        r = r.iloc[0]; left = 0
        for grp in GROUPS:
            w = r[grp]; fc, hatch, tc = COL[grp]
            ax.barh(yy, w, left=left, height=0.8, color=fc, edgecolor="white", linewidth=0.6, hatch=hatch)
            if w >= 6: ax.text(left + w / 2, yy, f"{w:.0f}", ha="center", va="center", fontsize=FS - 0.6, color=tc,
                               bbox=dict(fc=fc, ec="none", pad=0.3) if hatch else None)
            left += w
        ax.plot([r["right only with image"] + r.independent_both_right] * 2, [yy - 0.48, yy + 0.48], color=INK, lw=1.6, zorder=4)
    ax.set_ylim(y - 0.45 - 0.5, -0.6); ax.set_xlim(0, 100); ax.set_yticks([])
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.tick_params(labelsize=FS - 0.3)
    ax.set_xlabel("Share of items (%)", fontsize=FS)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=FS + 1, fontweight="bold", pad=3)
    if k == 0:
        for ds in DS:
            ym = (ypos[(ds, "MedGemma 4B")] + ypos[(ds, "Gemma 3 4B")]) / 2
            ax.annotate(ds, xy=(0, ym), xycoords=("figure fraction", "data"), xytext=(0.003, 0), textcoords=("figure fraction", "offset points"), fontsize=FS + 0.3, fontweight="bold", ha="left", va="center")
            for m, lab, col, mk in MODELS:
                yy = ypos[(ds, m)]
                ax.text(-0.075, yy, lab, transform=ax.get_yaxis_transform(), fontsize=FS - 0.3, ha="right", va="center")
                ax.plot([-0.045], [yy], marker=mk, ms=3.6, color=col, transform=ax.get_yaxis_transform(), clip_on=False)
handles = [Patch(fc=COL[x][0], hatch=COL[x][1], ec="white", label=x) for x in GROUPS] + [Line2D([], [], color=INK, lw=1.6, label="expected if independent")]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=FS - 0.3, handlelength=1.4, columnspacing=0.9, handletextpad=0.3)
for ext in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"fig_groups_v7.{ext}"), dpi=300)
print("saved", OUT)
