"""Fig. 3: difference in image dependence (DiD), split by layout: (a) question first | (b) image first.

Reads data/fig_did_data.csv (19 rows, v3.4). Each panel: estimate and Holm p per row (the paper has no DiD table). Same x-scale in both panels, so the shift between layouts is visible.
Filled = detected (Holm p < 0.05); open + dagger = not detected after Holm. Missing cells are drawn as "not run".
Usage: python fig_did.py [out_dir]
"""
import os, sys
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out")
S.use()

# ---------------------------------------------------------------- data
d = pd.read_csv(os.path.join(HERE, "data", "fig_did_data.csv"))
assert len(d) == 19, len(d)
DSETS = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]
CONTRASTS = [("black", "black"), ("wrong image", "wrong")]
LAYOUTS = [("question first", "a  Question first"), ("image first", "b  Image first")]

def fmt_p(p):                               # <0.001; 3 decimals below 0.1 (0.017, 0.045); else 2 decimals
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")

def cell(ds, layout, contrast):
    r = d[(d.dataset == ds) & (d.layout == layout) & (d.contrast == contrast)]
    return None if r.empty else r.iloc[0]

# ---------------------------------------------------------------- geometry (inches; y measured from the bottom)
W, H = S.TEXT_W, 2.35
FS = 7.2                                   # body text
X_DS, X_CON = 0.04, 1.19                   # dataset name (left), contrast label (right-aligned)
PANELS = [(1.30, 1.40, 3.04, 3.52), (3.72, 1.40, 5.46, 5.94)]   # (axes left, axes width, right edge of DiD column, right edge of Holm-p column)
Y0, Y1 = 0.40, 2.10                        # data area bottom / top
XLIM = (-11, 33)
GAP = 0.45                                 # extra space between datasets, in row units

# row positions (row units, 0 = top)
rows, y = [], 0.0
for ds in DSETS:
    for c, _ in CONTRASTS:
        rows.append((ds, c, y)); y += 1
    y += GAP
y_max = y - GAP - 1                         # last row position
pad = 0.6
YLIM = (y_max + pad, -pad)                 # inverted
row_in = (Y1 - Y0) / (YLIM[0] - YLIM[1])   # inches per row unit
def y_fig(yr):                              # row units -> figure fraction
    return (Y0 + (YLIM[0] - yr) * row_in) / H

fig = plt.figure(figsize=(W, H), layout="none")
axes = []
for (left, width, _, _), (layout, title) in zip(PANELS, LAYOUTS):
    ax = fig.add_axes([left / W, Y0 / H, width / W, (Y1 - Y0) / H])
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([-10, 0, 10, 20, 30])
    ax.set_xticklabels([f"{v:+d}".replace("-", "−") if v else "0" for v in (-10, 0, 10, 20, 30)])
    for v in (-10, 10, 20, 30):
        ax.axvline(v, color=S.GRID, lw=0.5, zorder=0)
    ax.axvline(0, color=S.FLOOR, lw=0.8, zorder=1)
    fig.text(left / W, (Y1 + 0.12) / H, title, fontsize=8, fontweight="bold", ha="left", va="baseline")
    axes.append(ax)

# value-column headers
for (left, width, xr, xp), _ in zip(PANELS, LAYOUTS):
    fig.text(xr / W, (Y1 + 0.12) / H, "DiD", fontsize=FS, ha="right", va="baseline", color=S.INK2)
    fig.text(xp / W, (Y1 + 0.12) / H, "Holm p", fontsize=FS, ha="right", va="baseline", color=S.INK2)

# row labels
for ds, c, yr in rows:
    if c == CONTRASTS[0][0]:                # dataset name centred on its two rows
        fig.text(X_DS / W, y_fig(yr + 0.5), ds, fontsize=7.5, fontweight="bold", ha="left", va="center")
    fig.text(X_CON / W, y_fig(yr), dict(CONTRASTS)[c], fontsize=FS, ha="right", va="center", color=S.INK)

# data
for ax, (left, width, xr, xp), (layout, _) in zip(axes, PANELS, LAYOUTS):
    done_notrun = set()
    for ds, c, yr in rows:
        r = cell(ds, layout, c)
        if r is None:
            both_missing = all(cell(ds, layout, cc) is None for cc, _ in CONTRASTS)
            if both_missing:                # one label centred on the dataset's two rows
                if ds in done_notrun: continue
                done_notrun.add(ds); yy = yr + 0.5
            else:
                yy = yr
            ax.text(0.8, yy, "not run", fontsize=FS, style="italic", ha="left", va="center", color=S.INK2)
            continue
        det = r.p_holm < 0.05
        ax.plot([r.lo, r.hi], [yr, yr], color=S.INK, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.plot(r.did, yr, marker="o", ms=4.4, mfc=S.INK if det else "white", mec=S.INK, mew=1.0, zorder=3)
        fig.text(xr / W, y_fig(yr), S.fmt1(r.did), fontsize=FS, ha="right", va="center")
        if not det:
            fig.text((xr + 0.015) / W, y_fig(yr), "†", fontsize=FS, ha="left", va="center")
        fig.text(xp / W, y_fig(yr), fmt_p(r.p_holm), fontsize=FS, ha="right", va="center")

# x-label, centred under both panels
x_mid = (PANELS[0][0] + PANELS[1][3]) / 2
fig.text(x_mid / W, 0.05 / H, "Extra accuracy points MedGemma loses over Gemma 3 without the image (DiD, 95% CI)",
         fontsize=7.5, ha="center", va="baseline", color=S.INK)

# legend in the empty corner under the row labels
leg = fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.4, mfc=S.INK, mec=S.INK, mew=1.0, label="detected"),
                          Line2D([], [], marker="o", ls="", ms=4.4, mfc="white", mec=S.INK, mew=1.0, label="not detected †")],
                 loc="upper left", bbox_to_anchor=(0.03 / W, 1 - 0.03 / H), fontsize=FS, handletextpad=0.3,
                 labelspacing=0.25, borderaxespad=0.0, borderpad=0.0, handlelength=1.0)

if __name__ == "__main__":
    from check_fig import check
    check(fig)
    S.save(fig, OUT, "fig_did")
    print("saved", os.path.join(OUT, "fig_did.pdf"))
