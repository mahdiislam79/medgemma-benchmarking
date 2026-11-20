"""Fig. 2: accuracy with the question first vs the image first, real image (solid) vs black image (dashed).

Reads data/fig_layout_data.csv (24 rows). Every panel spans 45 points; VQA-RAD and SLAKE share one y-axis (45-90).
Numbers next to the real-image lines: image first minus question first (accuracy points), from the same table.
Usage: python fig_layout.py [out_dir]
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

d = pd.read_csv(os.path.join(HERE, "data", "fig_layout_data.csv"))
assert len(d) == 24, len(d)
MODELS = ["medgemma-4b-it", "gemma-3-4b-it"]
MARK = {"medgemma-4b-it": "o", "gemma-3-4b-it": "s"}
DODGE = {"medgemma-4b-it": -0.08, "gemma-3-4b-it": 0.08}
LAYOUTS = ["question first", "image first"]
DSETS = ["VQA-RAD", "SLAKE", "MedXpertQA"]
FLOOR = {"VQA-RAD": 53.0, "SLAKE": 50.7, "MedXpertQA": 21.2}      # most-common-answer baselines (package section 4)
YLO = {"VQA-RAD": 44, "SLAKE": 44, "MedXpertQA": 0}               # same 46-point span in every panel
SPAN = 46                                                          # 45 would clip SLAKE CIs (44.1 to 89.2)
DASH = (0, (3, 1.6))
FS = 7.2

def val(ds, m, img, lay):
    r = d[(d.dataset == ds) & (d.model == m) & (d.image == img) & (d.layout == lay)]
    assert len(r) == 1, (ds, m, img, lay); return r.iloc[0]

# ---------------------------------------------------------------- geometry (inches)
W, H = S.TEXT_W, 1.90
AX_Y0, AX_Y1 = 0.26, 1.53
PANELS = [(0.40, 1.82), (2.34, 1.82), (4.44, 1.50)]      # (left, width); SLAKE shares VQA-RAD's y-axis
XLIM = (-0.32, 1.52)

fig = plt.figure(figsize=(W, H), layout="none")
for k, (ds, (left, width)) in enumerate(zip(DSETS, PANELS)):
    ax = fig.add_axes([left / W, AX_Y0 / H, width / W, (AX_Y1 - AX_Y0) / H])
    lo = YLO[ds]; ax.set_ylim(lo, lo + SPAN); ax.set_yticks(range(50, 91, 10) if lo else range(0, 41, 10))
    ax.set_xlim(*XLIM); ax.set_xticks([0, 1]); ax.set_xticklabels(LAYOUTS, fontsize=7.5)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    if k == 1: ax.tick_params(labelleft=False)
    if k == 0: ax.set_ylabel("Accuracy (%)", fontsize=7.5, labelpad=2, color=S.INK)
    ax.axhline(FLOOR[ds], color=S.FLOOR, lw=0.9, ls=(0, (1, 1.6)), zorder=1)
    n = int(val(ds, MODELS[0], "real", LAYOUTS[0]).n)
    ax.set_title(f"{ds} (n = {n:,})", loc="left", fontsize=8, fontweight="bold", pad=3)
    for m in MODELS:
        col = S.MODEL_COLOR[m]
        for img in ("black", "real"):                     # real drawn last, on top
            v = [val(ds, m, img, lay) for lay in LAYOUTS]
            xs = [i + DODGE[m] for i in range(2)]
            for x_, r in zip(xs, v):
                ax.errorbar(x_, r.acc, yerr=[[r.acc - r.lo], [r.hi - r.acc]], fmt="none", ecolor=col,
                            elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=2)
            ax.plot(xs, [r.acc for r in v], color=col, lw=1.5 if img == "real" else 1.0,
                    ls="-" if img == "real" else DASH, marker=MARK[m], ms=4.4,
                    mfc=col if img == "real" else "white", mec=col, mew=1.0, zorder=4 if img == "real" else 3)
            if img == "real":                             # direct label: change from question first to image first
                delta = round(v[1].acc - v[0].acc, 6)          # strip float noise (23.9 - 23.35 = 0.55, not 0.5499...)
                txt = S.fmt1(delta)
                ax.text(1 + DODGE[MODELS[1]] + 0.10, v[1].acc, txt, fontsize=FS, ha="left", va="center", color=S.INK, zorder=5,
                        bbox=dict(fc="white", ec="none", pad=0.6))      # keeps the baseline line from running through the label

# one-row legend: model by marker + colour, image by line style
H_ = [Line2D([], [], color=S.MG, marker="o", ms=4.4, ls="", label="MedGemma 4B"),
      Line2D([], [], color=S.G3, marker="s", ms=4.4, ls="", label="Gemma 3 4B"),
      Line2D([], [], color=S.INK2, lw=1.5, label="real image (filled)"),
      Line2D([], [], color=S.INK2, lw=1.0, ls=DASH, label="black image (open)"),
      Line2D([], [], color=S.FLOOR, lw=0.9, ls=(0, (1, 1.6)), label="most common answer")]
fig.legend(handles=H_, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.01 / H), ncol=5, fontsize=FS,
           handlelength=1.8, handletextpad=0.4, columnspacing=1.1, borderaxespad=0.0, borderpad=0.1)

if __name__ == "__main__":
    from check_fig import check
    check(fig)
    S.save(fig, OUT, "fig_layout")
    print("saved", os.path.join(OUT, "fig_layout.pdf"))
