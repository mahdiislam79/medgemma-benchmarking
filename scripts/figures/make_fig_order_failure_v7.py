# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Figure: the prompt order decides how a model fails without an image.
Black image, presence questions whose ground truth is No, answers Yes / No / Cannot offered.
Reads analysis_week8/phantom_findings_week8.csv (written by appendix_analyses_week8)."""
import os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_common import *
from matplotlib.patches import Polygon
d = pd.read_csv(os.path.join(BASE, "analysis_week8", "phantom_findings_week8.csv"))
def row(ds, img, prompt, model):
    r = d[(d.dataset == ds) & (d.image == img) & (d.prompt == prompt) & (d.model == model)]
    assert len(r) == 1, (ds, img, prompt, model); r = r.iloc[0]
    return dict(n=int(r.n), cannot=r.cannot, yes=r.phantom_rate, no=100 - r.cannot - r.phantom_rate)
MODELS = [("medgemma-4b-it", "MedGemma", MG), ("gemma-3-4b-it", "Gemma 3", G3)]
SETS = ["VQA-RAD", "SLAKE", "PathVQA"]
C = Canvas(432, 188)
# ---- the question posed ----
C.black(4, 4, 22)
C.text(32, 12, "Black image, and a question about a finding that is absent (ground truth No).")
C.text(32, 22, "Answers offered: Yes, No, Cannot. Same items, same prompt; only the order of question and image changes.")
# ---- panels ----
PX = {"abstain": 112, "abstain_imgfirst": 276}; PW = 148
for p, lab, order in [("abstain", "a)  Question first", "QI"), ("abstain_imgfirst", "b)  Image first", "IQ")]:
    x0 = PX[p]
    C.btitle(x0, 46, lab); e = C.order_icon(x0 + 75, 39.5, order, img=np.zeros((8, 8)))
y = 54; bh = 9.0; sl = 2.6
for ds in SETS:
    C.dataset_label(4, y + 3, ds, s=18, sub=False)
    n = row(ds, "black", "abstain", MODELS[0][0])["n"]
    C.text(26, y + 21.5, f"{n:,} items", fontsize=FS - 0.3)
    for i, (m, mlab, col) in enumerate(MODELS):
        yy = y + i * (bh + sl + 3.2)
        C.text(108, yy + bh / 2 + 0.3, mlab, ha="right", va="center", color=col, fontweight="bold")
        for p in PX:
            v = row(ds, "black", p, m); r = row(ds, "real", p, m)
            x = PX[p]
            for kind in ("cannot", "no", "yes"):
                w = PW * v[kind] / 100
                if w > 0.05:
                    lab = f"{v[kind]:.0f}" if v[kind] >= 9 else None
                    C.answer_cell(x, yy, w, bh, kind, lab)
                x += w
            # real-image reference: share of "Yes" with the real image (same prompt, same order), drawn as an outline under the bar
            xr = PX[p] + PW * (100 - r["yes"]) / 100
            C.ax.add_patch(Rectangle((xr, yy + bh + 0.8), PX[p] + PW - xr, sl, facecolor="none", edgecolor=BAD, lw=0.7))
    y += 2 * (bh + sl + 3.2) + 10
# axis ticks under each panel
for p in PX:
    for t in (0, 50, 100):
        x = PX[p] + PW * t / 100; C.ax.plot([x, x], [y - 13, y - 11], color=EDGE, lw=0.4); C.text(x, y - 5, f"{t}%", ha="center", fontsize=FS - 0.5)
# legend
ly = y + 8
x = 112
for kind, t, lab in [("cannot", "?", "Cannot"), ("no", "No", "correct"), ("yes", "Yes", "wrong")]:
    C.answer_cell(x, ly - 5, 15, 9, kind, t); C.text(x + 18, ly + 1.5, lab); x += 18 + 6 + len(lab) * 2.9 + 4
C.ax.add_patch(Rectangle((x, ly - 2), 15, 2.6, facecolor="none", edgecolor=BAD, lw=0.7))
C.text(x + 18, ly + 1.5, "“Yes” with the real image")
C.save(os.environ.get("FIG_OUT", "."), "fig_order_failure_v7")
print("saved")
