"""Fig. 1: audit design as a three-column flow (item -> conditions -> two models -> scores), all text >= 7 pt.
Uses real SLAKE images (examples A and B of Fig. 6). Usage: python figures/make_design.py <out_dir> <paper_examples_dir>"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(__file__))
import style as S

OUT, EX = sys.argv[1], sys.argv[2]; S.use(); FS = 7.2
def load(iid):
    from PIL import Image
    return np.asarray(Image.open(os.path.join(EX, f"{iid}.png")).convert("L").resize((128, 128)), float) / 255
real, other = load("slake_12241"), load("slake_12511")
rng = np.random.default_rng(0)
def shuffle(im, k=4):
    p = im.shape[0] // k; tiles = [im[i*p:(i+1)*p, j*p:(j+1)*p] for i in range(k) for j in range(k)]; o = rng.permutation(len(tiles))
    return np.block([[tiles[o[i*k+j]] for j in range(k)] for i in range(k)])
THUMBS = [("real", real), ("black", np.zeros_like(real)), ("white", np.ones_like(real)), ("noise", rng.random(real.shape)),
          ("blur", gaussian_filter(real, 4)), ("shuffle", shuffle(real)), ("mirror", real[:, ::-1]), ("wrong ×3", other), ("none", None)]

W, H = S.TEXT_W, 3.05
fig = plt.figure(figsize=(W, H), layout="none"); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
BG, EC = "#f6f5f2", "#d6d5d0"
def box(x, y, w, h, fc=BG, ec=EC, lw=0.6): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw))
def arrow(x0, y0, x1, y1): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=S.INK2, shrinkA=0, shrinkB=0))
def head(x, y, t): ax.text(x, y, t, fontsize=FS + 0.6, fontweight="bold", ha="left", va="bottom")
def img(x, y, s, a, label):
    if a is None:
        box(x, y, s, s, fc="white", ec=S.MUTED, lw=0.5); ax.plot([x, x + s], [y, y + s], color=S.MUTED, lw=0.6)
    else:
        ax.imshow(a, cmap="gray", vmin=0, vmax=1, extent=(x, x + s, y, y + s), zorder=3, aspect="auto")
        ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=S.MUTED, lw=0.4, zorder=4))
    ax.text(x + s / 2, y - 0.02, label, fontsize=FS, ha="center", va="top", color=S.INK2)

top = H - 0.3; bh = 2.6; by = 0.06                        # box top, height, bottom
# 1 item
x1, w1 = 0.04, 1.28
head(x1, H - 0.27, "1  One test item"); box(x1, by, w1, bh)
img(x1 + 0.17, by + bh - 1.16, 0.94, real, "")
ax.text(x1 + w1 / 2, by + bh - 1.3, "“Does the picture\ncontain lung?”", fontsize=FS, style="italic", ha="center", va="top", linespacing=1.15)
ax.text(x1 + w1 / 2, by + 0.45, "answers: Yes / No,\nor option letters", fontsize=FS, ha="center", va="top", color=S.INK2, linespacing=1.15)
arrow(x1 + w1 + 0.02, by + bh / 2, x1 + w1 + 0.16, by + bh / 2)
# 2 conditions
x2, w2 = 1.5, 2.72
head(x2, H - 0.27, "2  Same conditions, both models"); box(x2, by, w2, bh)
ax.text(x2 + 0.1, by + bh - 0.1, "Image (11 conditions)", fontsize=FS, fontweight="bold", va="top")
s = 0.34
for i, (lab, a) in enumerate(THUMBS):
    r_, c_ = divmod(i, 5); img(x2 + 0.1 + c_ * (s + 0.13), by + bh - 0.6 - r_ * 0.5, s, a, lab)
rows = [("Question", "original · hidden · from another item"), ("Options", "9 conditions, e.g. rotated order"),
        ("Abstain", "extra answer: “cannot tell”"), ("Layout", "question first · image first")]
yy = by + bh - 1.42
for name, txt in rows:
    ax.text(x2 + 0.1, yy, name, fontsize=FS, fontweight="bold", va="top")
    ax.text(x2 + 0.8, yy, txt, fontsize=FS, va="top", color=S.INK, linespacing=1.15)
    yy -= 0.19 * (txt.count("\n") + 1) + 0.075
arrow(x2 + w2 + 0.02, by + bh / 2, x2 + w2 + 0.16, by + bh / 2)
# 3 models and scores
x3, w3 = 4.4, 1.56
head(x3, H - 0.27, "3  Two models, scored")
mw = 0.74
for k, (name, sub, col) in enumerate([("MedGemma\n4B", "medical", S.MG), ("Gemma 3\n4B", "general", S.G3)]):
    x0 = x3 + k * (mw + 0.08); box(x0, by + bh - 0.72, mw, 0.72, fc="white", ec=col, lw=1.4)
    ax.text(x0 + mw / 2, by + bh - 0.1, name, fontsize=FS, fontweight="bold", ha="center", va="top", linespacing=1.1)
    ax.text(x0 + mw / 2, by + bh - 0.5, sub, fontsize=FS, ha="center", va="top", color=S.INK2)
arrow(x3 + w3 / 2, by + bh - 0.76, x3 + w3 / 2, by + bh - 0.92)
box(x3, by, w3, bh - 0.96, fc="white")
ax.text(x3 + 0.08, by + bh - 1.04, "Scores", fontsize=FS, fontweight="bold", va="top")
ax.text(x3 + 0.08, by + bh - 1.26, "first-token probability\nover the allowed answers\n(greedy generation as check)\n\nPaired tests: McNemar,\nclustered bootstrap, DiD,\nHolm correction", fontsize=FS, va="top", color=S.INK, linespacing=1.15)
ax.set_xlim(0, W); ax.set_ylim(0, H)   # imshow resets the limits
S.save(fig, OUT, "fig_design"); print("done")
