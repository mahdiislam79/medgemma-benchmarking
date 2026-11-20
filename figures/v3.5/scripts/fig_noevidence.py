"""Fig. 5: answering without evidence, as small panels that share one row per dataset.

(a) "Cannot tell" chosen (%), three panels: black image + question first | black image + image first | real image + question first.
(b) Mean probability of the chosen answer without an abstain option: real image (open) vs black image (filled).
Reads data/fig_noevidence_abstain_data.csv, data/fig_noevidence_abstain_imgfirst_data.csv, data/fig_noevidence_conf_data.csv (v3.4).
MedGemma = blue circle, Gemma 3 = orange square, dodged vertically within each row. Open = real image, filled = black image.
Usage: python fig_noevidence.py [out_dir]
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

MODELS = ["medgemma-4b-it", "gemma-3-4b-it"]
MARK = {"medgemma-4b-it": "o", "gemma-3-4b-it": "s"}
DSETS = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]
DODGE = {"medgemma-4b-it": -0.24, "gemma-3-4b-it": 0.24}       # row units; MedGemma above Gemma 3
FS = 7.2

# ---------------------------------------------------------------- data
ab = pd.read_csv(os.path.join(HERE, "data", "fig_noevidence_abstain_data.csv")); assert len(ab) == 30, len(ab)
ifb = pd.read_csv(os.path.join(HERE, "data", "fig_noevidence_abstain_imgfirst_data.csv")); assert len(ifb) == 6, len(ifb)
cf = pd.read_csv(os.path.join(HERE, "data", "fig_noevidence_conf_data.csv")); assert len(cf) == 20, len(cf)

def abstain(ds, m, state):                     # % ; question first
    r = ab[(ab.dataset == ds) & (ab.model == m) & (ab.state == state)]; assert len(r) == 1, (ds, m, state)
    return 100 * r.abstain_rate.iloc[0]
def abstain_if(ds, m):                         # % ; black image, image first; None = not run
    r = ifb[(ifb.dataset == ds) & (ifb.model == m)]
    return None if r.empty else float(r.black_image_first_abstain_pct.iloc[0])
def conf(ds, m, img):
    r = cf[(cf.dataset == ds) & (cf.model == m) & (cf.image == img)]; assert len(r) == 1; return r.mean_conf.iloc[0]

# ---------------------------------------------------------------- geometry (inches)
W, H = S.TEXT_W, 2.00
AX_Y0, AX_Y1 = 0.42, 1.60
X_DS = 0.04
#        key        left  width  xlim          ticks                 subtitle
PANELS = [("bq",   0.92, 1.30, (0, 82),      [0, 20, 40, 60, 80],  "black image, question first"),
          ("bi",   2.40, 1.30, (0, 82),      [0, 20, 40, 60, 80],  "black image, image first"),
          ("rq",   3.86, 0.58, (0, 20.5),    [0, 10, 20],          "real image"),
          ("conf", 4.70, 1.14, (0.92, 1.0),  [0.92, 0.96, 1.00],   "no option; real → black")]
YLIM = (len(DSETS) - 0.45, -0.55)
row_in = (AX_Y1 - AX_Y0) / (YLIM[0] - YLIM[1])
def y_fig(yr): return (AX_Y0 + (YLIM[0] - yr) * row_in) / H

fig = plt.figure(figsize=(W, H), layout="none")
axes = {}
for key, left, width, xlim, ticks, sub in PANELS:
    ax = fig.add_axes([left / W, AX_Y0 / H, width / W, (AX_Y1 - AX_Y0) / H])
    ax.set_xlim(*xlim); ax.set_ylim(*YLIM); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:.2f}" if key == "conf" else f"{t}" for t in ticks], fontsize=7.2)
    for t in ticks: ax.axvline(t, color=S.GRID, lw=0.5, zorder=0)
    for i in range(len(DSETS) - 1): ax.axhline(i + 0.5, color=S.GRID, lw=0.5, zorder=0)
    fig.text(left / W, (AX_Y1 + 0.06) / H, sub, fontsize=FS, ha="left", va="baseline", color=S.INK2)
    axes[key] = ax

# group titles
fig.text(PANELS[0][1] / W, (AX_Y1 + 0.24) / H, "a  Chooses “cannot tell” (%), abstain option offered", fontsize=8, fontweight="bold", ha="left", va="baseline")
fig.text(PANELS[3][1] / W, (AX_Y1 + 0.24) / H, "b  Confidence", fontsize=8, fontweight="bold", ha="left", va="baseline")

# dataset labels
for i, ds in enumerate(DSETS):
    fig.text(X_DS / W, y_fig(i), ds, fontsize=7.5, fontweight="bold", ha="left", va="center")

def dot(ax, x, y, m, filled):
    col = S.MODEL_COLOR[m]
    ax.plot(x, y, marker=MARK[m], ms=4.4, ls="", mfc=col if filled else "white", mec=col, mew=1.0, zorder=4, clip_on=False)

def label(ax, x, y, v):                        # right of the marker; left of it near the panel's right edge
    right = x < 60
    ax.text(x + (2.6 if right else -2.6), y, S.fmt1(v, sign=False), fontsize=7, ha="left" if right else "right",
            va="center", color=S.INK, zorder=5)

for i, ds in enumerate(DSETS):
    for m in MODELS:
        y = i + DODGE[m]
        # a1: black image, question first
        v = abstain(ds, m, "black"); dot(axes["bq"], v, y, m, True); label(axes["bq"], v, y, v)
        # a2: black image, image first
        v = abstain_if(ds, m)
        if v is not None:
            dot(axes["bi"], v, y, m, True); label(axes["bi"], v, y, v)
        # a3: real image, question first (open)
        dot(axes["rq"], abstain(ds, m, "real"), y, m, False)
        # b: confidence, real (open) -> black (filled)
        cr, cb = conf(ds, m, "real"), conf(ds, m, "black")
        axes["conf"].plot([cr, cb], [y, y], color=S.MODEL_COLOR[m], lw=0.9, zorder=3)
        dot(axes["conf"], cr, y, m, False); dot(axes["conf"], cb, y, m, True)
    if abstain_if(ds, MODELS[0]) is None:
        axes["bi"].text(2, i, "not run", fontsize=FS, style="italic", ha="left", va="center", color=S.INK2)

# one-row legend at the bottom
H_ = [Line2D([], [], marker="o", ls="", ms=4.4, mfc=S.MG, mec=S.MG, label="MedGemma 4B"),
      Line2D([], [], marker="s", ls="", ms=4.4, mfc=S.G3, mec=S.G3, label="Gemma 3 4B"),
      Line2D([], [], marker="o", ls="", ms=4.4, mfc=S.INK2, mec=S.INK2, label="filled: black image"),
      Line2D([], [], marker="o", ls="", ms=4.4, mfc="white", mec=S.INK2, mew=1.0, label="open: real image")]
fig.legend(handles=H_, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=FS, handletextpad=0.3,
           columnspacing=1.6, borderaxespad=0.0, borderpad=0.15, handlelength=1.0)

if __name__ == "__main__":
    print("max real-image abstention (%):", round(max(abstain(d, m, "real") for d in DSETS for m in MODELS), 2))
    from check_fig import check
    check(fig)
    S.save(fig, OUT, "fig_noevidence")
    print("saved", os.path.join(OUT, "fig_noevidence.pdf"))
