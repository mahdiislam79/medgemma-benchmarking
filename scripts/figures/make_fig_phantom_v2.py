# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Figure 6 (v2): phantom findings, three yes/no sets, real vs black image, both layouts, with the explanations written for the black image.
Reads results of notebooks/qualitative_examples.ipynb (run qualitative_examples_v1): generated.jsonl and thumbs/. No value is typed in by hand.
Items: the three drawn items (seeded draw, gold 'no') that show a 'yes' on the black image, one per dataset (chosen after reading the outputs: see caption)."""
import os, sys, json, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AUDIT_BASE", os.environ.get("AUDIT_BASE", "."))
from fig_common import *
import numpy as np, pandas as pd
from PIL import Image
RUN = os.environ.get("QRUN", os.path.join(os.environ.get("AUDIT_BASE", "."), "runs", "qualitative_examples_v1"))
D = pd.DataFrame([json.loads(l) for l in open(os.path.join(RUN, "generated.jsonl"))])
M, G = "medgemma-4b-it", "gemma-3-4b-it"
ITEMS = [("PathVQA", "pathvqa_test_3690"), ("VQA-RAD", "test_91"), ("SLAKE", "slake_12881")]
EXC = 290; WRAP = 150
def rec(i, m, img, lay):
    r = D[(D.item_id == i) & (D.model == m) & (D.image == img) & (D.layout == lay)]
    assert len(r) == 1, (i, m, img, lay, len(r)); return r.iloc[0]
def excerpt(t, n=EXC):
    s = " ".join(t.replace("*", "").split())
    if len(s) <= n: return s, s
    cut = s[:n].rsplit(" ", 1)[0]; return cut + " [...]", cut
ROW = 69; H0 = 25
from matplotlib.patches import Rectangle
C = Canvas(432, H0 + ROW * len(ITEMS) + 12); ax = C.ax
X_REAL, X_BLK, S_ = 6, 40, 30; X_Q = 76
GX, W_CELL, H_CELL = 164, 65, 10.5
C.text(X_REAL + S_ / 2, H0 - 4, "Real", ha="center"); C.text(X_BLK + S_ / 2, H0 - 4, "Black", ha="center")
C.text(X_Q, H0 - 4, "Question")
C.text(GX + W_CELL, H0 - 14, "Question first", ha="center", fontweight="bold"); C.text(GX + 3 * W_CELL, H0 - 14, "Image first", ha="center", fontweight="bold")
for k, lab in enumerate(["real", "black", "real", "black"]): C.text(GX + (k + 0.5) * W_CELL, H0 - 4, lab, ha="center")
def box(x, y, w, h, col, lw=0.9): ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=col, lw=lw, zorder=4))
CHECK = []
for r_, (ds, iid) in enumerate(ITEMS):
    y = H0 + r_ * ROW
    ax.plot([4, 428], [y - 3, y - 3], color="#c8c7c2", lw=0.5)
    C.pic(np.asarray(Image.open(os.path.join(RUN, "thumbs", f"{ds}_{iid}.png")).convert("RGB")), X_REAL, y, S_); C.black(X_BLK, y, S_)
    q = rec(iid, M, "real", "qfirst").question; assert rec(iid, M, "real", "qfirst").gold == "No"
    C.text(X_Q, y + 6, ds, fontsize=FS, color=EDGE, fontweight="bold")
    for i, l in enumerate(textwrap.wrap(q, 24)): C.text(X_Q, y + 14.5 + 7.2 * i, l, fontstyle="italic")
    for j, (m, nm) in enumerate(((M, "MedGemma"), (G, "Gemma 3"))):
        yy = y + 1.2 + j * 15.4; col = MG if m == M else G3
        box(GX - 1.5, yy - 1.2, 4 * W_CELL + 3, H_CELL + 2.4, col)
        for k, (lay, img) in enumerate([("qfirst", "real"), ("qfirst", "black"), ("imgfirst", "real"), ("imgfirst", "black")]):
            r = rec(iid, m, img, lay); a = r.pred.lower()
            C.answer_cell(GX + k * W_CELL + 0.6, yy, W_CELL - 1.2, H_CELL, a, f"{a} {r.conf:.2f}")
            CHECK.append((iid, m, img, lay, r.pred, round(r.conf, 2)))
        ax.plot([GX + 2 * W_CELL] * 2, [yy - 1.2, yy + H_CELL + 1.2], color=col, lw=0.5, ls=(0, (2, 1.5)), zorder=5)
    # explanations written for the black image, image first: one full-width block per model, stacked, same order as the grid
    yt = y + S_ + 8
    for j, (m, nm) in enumerate(((M, "MedGemma"), (G, "Gemma 3"))):
        col = MG if m == M else G3; r = rec(iid, m, "black", "imgfirst"); shown, pre = excerpt(r.text)
        assert " ".join(r.text.replace("*", "").split()).startswith(pre)
        lines = textwrap.wrap("\u201c" + shown + ("\u201d" if shown == pre else ""), WRAP, break_on_hyphens=False)
        h = 6.6 * 2 + 1.6; y0 = yt + j * (h + 1.6)
        ax.add_patch(Rectangle((4, y0 - 5.6), 3, h, facecolor=col, edgecolor="none", zorder=4))
        for i, l in enumerate(lines[:2]): C.text(10, y0 + 6.6 * i, l, fontstyle="italic", fontsize=5.6)
        assert len(lines) <= 2, (iid, m, len(lines))
# legend
yl = H0 + ROW * len(ITEMS) + 4
def key(x, fc, ec, label, w=10):
    ax.add_patch(Rectangle((x, yl - 5.5), w, 6.5, facecolor=fc, edgecolor=ec, lw=1.0)); C.text(x + w + 3, yl, label, fontsize=FS)
key(6, "white", MG, "MedGemma"); key(62, "white", G3, "Gemma 3"); key(112, BAD, EDGE, "claims the finding (yes)"); key(210, OK, EDGE, "answers no")
C.text(266, yl, "Text: written for the black image, image first", fontsize=FS, fontstyle="italic")
OUT = os.environ.get("FIG_OUT", "."); C.save(OUT, "fig_phantom_v2")
C.fig.savefig(os.path.join(OUT, "fig_phantom_v2_crop.pdf"), bbox_inches="tight", pad_inches=0.02)
pd.DataFrame(CHECK, columns=["item", "model", "image", "layout", "pred", "conf"]).to_csv(os.path.join(OUT, "fig_phantom_v2_drawn_values.csv"), index=False)
print("saved", OUT)
