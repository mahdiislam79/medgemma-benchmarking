"""Fig. 1 (left part): audit design as a flowchart. Thumbnails use a synthetic phantom (no dataset images).
Usage: python figures/make_design.py <out_dir>"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.ndimage import gaussian_filter
from skimage.data import shepp_logan_phantom
from skimage.draw import ellipse
from skimage.transform import resize
sys.path.insert(0, os.path.dirname(__file__))
import style as S

OUT = sys.argv[1]; S.use()
N = 96
real = resize(shepp_logan_phantom(), (N, N), anti_aliasing=True)
other = np.zeros((N, N))
for (r, c, a, b, v) in [(48, 48, 40, 44, 0.55), (48, 48, 34, 38, 0.25), (44, 30, 14, 9, 0.8), (44, 66, 14, 9, 0.8), (70, 48, 6, 6, 0.95)]:
    rr, cc = ellipse(r, c, a, b, (N, N)); other[rr, cc] = v
rng = np.random.default_rng(0)
def shuffle(im, k=4):
    p = N // k; tiles = [im[i*p:(i+1)*p, j*p:(j+1)*p] for i in range(k) for j in range(k)]; order = rng.permutation(len(tiles))
    return np.block([[tiles[order[i*k+j]] for j in range(k)] for i in range(k)])
THUMBS = [("real", real), ("black", np.zeros((N, N))), ("white", np.ones((N, N))), ("noise", rng.random((N, N))),
          ("blur", gaussian_filter(real, 6)), ("patch\nshuffle", shuffle(real)), ("mirror", real[:, ::-1]), ("wrong\nimage ×3", other), ("no\nimage", None)]

fig = plt.figure(figsize=(S.TEXT_W, 2.75), layout="none"); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

def box(x, y, w, h, fc="#f6f5f2", ec="#d6d5d0", lw=0.6, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=S.INK2))
fig.canvas.draw(); _R = fig.canvas.get_renderer()
def text_w(t, fs):
    tt = ax.text(0, 0, t, fontsize=fs); bb = tt.get_window_extent(_R).transformed(ax.transData.inverted()); tt.remove(); return bb.width
def head(x, y, t): ax.text(x, y, t, fontsize=7.2, fontweight="bold", color=S.INK, ha="left", va="bottom")
def img(x, y, w, a, label):
    if a is None:
        box(x, y, w, w, fc="white", ec=S.MUTED, lw=0.6, r=0.3); ax.plot([x, x + w], [y, y + w], color=S.MUTED, lw=0.6)
    else:
        ax.imshow(a, cmap="gray", vmin=0, vmax=1, extent=(x, x + w, y, y + w), zorder=3)
        box(x, y, w, w, fc="none", ec=S.MUTED, lw=0.4, r=0.01)
    ax.text(x + w / 2, y - 0.6, label, fontsize=5.4, ha="center", va="top", color=S.INK2, linespacing=0.9)

# column 1: test item
head(1, 41.5, "1  One test item")
box(1, 9, 15.5, 31.5)
img(3.5, 23, 10.5, real, "")
ax.text(8.75, 21, "“Is there an\nabnormality in\nthis image?”", fontsize=6, ha="center", va="top", color=S.INK, style="italic", linespacing=1.0)
ax.text(8.75, 12.8, "Yes / No, or\nA–E options", fontsize=5.8, ha="center", va="top", color=S.INK2, linespacing=1.0)
arrow(16.9, 25, 19.3, 25)

# column 2: interventions
head(19.5, 41.5, "2  The same conditions for every item and both models")
box(19.5, 1.5, 50.5, 39)
ax.text(21, 38.6, "Image", fontsize=6.3, fontweight="bold", color=S.INK, va="top")
w = 4.6
for i, (lab, a) in enumerate(THUMBS):
    img(21 + i * 5.4, 30, w, a, lab)
rows = [("Question", ["original", "hidden", "from another item"]),
        ("Options", ["rotated ×3", "reversed", "shuffled", "“none of the above”"]),
        ("Abstain", ["offer “cannot tell” (yes/no: Cannot; MC: extra option)"]),
        ("Layout", ["question → image", "image → question (MedGemma’s own)"])]
yy = 23.6
for name, chips in rows:
    ax.text(21, yy, name, fontsize=6.3, fontweight="bold", color=S.INK, va="center")
    x = 29
    for c in chips:
        tw = text_w(c, 5.6) + 1.6
        box(x, yy - 1.55, tw, 3.1, fc="white", ec="#c9c8c2", lw=0.5, r=1.6)
        ax.text(x + tw / 2, yy, c, fontsize=5.6, ha="center", va="center", color=S.INK)
        x += tw + 0.7
    yy -= 4.6
ax.text(21, 4.0, "Full test sets: VQA-RAD 251 · SLAKE 355 (yes/no) · PMC-VQA 2,000\nOmniMedVQA 400 (subset) · MedXpertQA-MM 2,000", linespacing=1.0,
        fontsize=5.5, color=S.INK2, va="center")
arrow(70.4, 25, 72.6, 25)

# column 3: models
head(72.8, 41.5, "3  Two models")
for k, (name, sub, col) in enumerate([("MedGemma 4B", "medical", S.MG), ("Gemma 3 4B", "general base", S.G3)]):
    y0 = 27 - k * 11
    box(72.6, y0, 12.6, 9, fc="white", ec=col, lw=1.2)
    ax.text(78.9, y0 + 5.6, name, fontsize=5.9, fontweight="bold", color=S.INK, ha="center", va="center")
    ax.text(78.9, y0 + 2.6, sub, fontsize=5.6, color=S.INK2, ha="center", va="center")
ax.text(78.9, 13.2, "same architecture,\ngreedy decoding", fontsize=5.4, color=S.INK2, ha="center", va="top", linespacing=1.0)
arrow(85.4, 25, 87.0, 25)

# column 4: scoring and statistics
head(87.2, 41.5, "4  Scoring")
items = [("First-token\nprobability", "over the allowed\nanswers (all cells)"),
         ("Generated\nanswer", "checks and paper\nreproduction"),
         ("Paired tests", "McNemar, image-\nclustered bootstrap,\nDiD, Holm")]
for k, (t, s_) in enumerate(items):
    y0 = 30 - k * 12.3
    box(87.2, y0, 12.6, 10.4, fc="white")
    nt = t.count("\n") + 1; ns = s_.count("\n") + 1; tot = nt * 1.7 + 0.9 + ns * 1.5; top = y0 + 5.2 + tot / 2
    ax.text(93.5, top, t, fontsize=6, fontweight="bold", ha="center", va="top", color=S.INK, linespacing=1.0)
    ax.text(93.5, top - nt * 1.7 - 0.9, s_, fontsize=5.3, ha="center", va="top", color=S.INK2, linespacing=1.0)
S.save(fig, OUT, "fig_design")
print("done")
