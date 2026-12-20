"""Shared visual language for the personalized figures (same as Figure 1): answer colours, training-exposure colours,
layout icons, dataset thumbnails. Coordinates are in points (1/72 in) with y pointing down."""
import os, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image
import figures_style as S
S.use()
BASE = os.environ.get("AUDIT_BASE", ".")
TH = os.path.join(BASE, "analysis_week8", "qualitative", "thumbs")
INK, EDGE = "#1f1f1f", "#4a4a4a"
OK, BAD, ABST = "#DDF3DE", "#B64342", "#D4D4D4"
EXPO = {"trained": "#9A4D8E", "partly": "#C9B3D9", "not": "#42949E"}
MG, G3 = S.MG, S.G3
FT, FB, FS = 7.6, 6.4, 5.9
DS = {  # name: (exposure, n, format, thumbnail)
    "VQA-RAD": ("trained", "251", "yes/no", "VQA-RAD_test_325_0.png"),
    "SLAKE": ("trained", "355", "yes/no", "SLAKE_slake_12078_0.png"),
    "PMC-VQA": ("partly", "2,000", "4 options", "PMC-VQA_pmc_1084_0.png"),
    "OmniMedVQA": ("partly", "400", "2–4 options", "OmniMedVQA_omni_DeepDRiD_0061_0.png"),
    "PathVQA": ("not", "3,362", "yes/no", "PathVQA_pathvqa_test_2989_0.png"),
    "MedXpertQA": ("not", "2,000", "5 options", "MedXpertQA_MM-575_0.png")}
EXPO_NAME = {"trained": "In MedGemma training", "partly": "Partly or unknown", "not": "Not in training"}
_thumb_cache = {}
def thumb(name):
    f = DS[name][3]
    if f not in _thumb_cache: _thumb_cache[f] = np.asarray(Image.open(os.path.join(TH, f)).convert("RGB").resize((96, 96)))
    return _thumb_cache[f]
REAL = None
def real_thumb():
    global REAL
    if REAL is None: REAL = np.asarray(Image.open(os.path.join(TH, "SLAKE_slake_12166_0.png")).convert("RGB"))
    return REAL

class Canvas:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W / 72, H / 72))
        self.ax = ax = self.fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    def text(self, x, y, s, **k):
        k.setdefault("fontsize", FS); k.setdefault("va", "baseline"); k.setdefault("color", INK)
        return self.ax.text(x, y, s, **k)
    def ptitle(self, x, y, s): return self.text(x, y, s, fontsize=FT, fontweight="bold")
    def btitle(self, x, y, s): return self.text(x, y, s, fontsize=FB, fontweight="bold")
    def pic(self, arr, x, y, s, hatch_none=False):
        ax = self.ax
        if arr is None:
            ax.add_patch(Rectangle((x, y), s, s, facecolor="#F1ECF6", edgecolor="#9A4D8E", lw=0, hatch="////", zorder=1))
        else:
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255, extent=(x, x + s, y + s, y), aspect="auto", zorder=2, interpolation="lanczos")
        ax.add_patch(Rectangle((x, y), s, s, facecolor="none", edgecolor=EDGE, lw=0.45, zorder=3))
    def black(self, x, y, s): self.pic(np.zeros((8, 8)), x, y, s)
    def order_icon(self, x, y, order, sc=1.0, img=None):
        """Small layout icon: a text box (question) and an image, in the given order ('QI' or 'IQ'). Returns right edge."""
        ax = self.ax; img = real_thumb() if img is None else img
        tw, iw, gp = 12 * sc, 8 * sc, 1.2 * sc
        for k in order:
            if k == "Q":
                ax.add_patch(Rectangle((x, y), tw, iw, facecolor="white", edgecolor=EDGE, lw=0.4))
                for i in range(2): ax.plot([x + 2 * sc, x + tw - 2 * sc - 3 * sc * i], [y + 2.8 * sc + 2.6 * sc * i] * 2, color=EDGE, lw=0.5)
                x += tw + gp
            else:
                self.pic(img, x, y, iw); x += iw + gp
        return x - gp
    def text_icon(self, x, y, sc=1.0):
        """Icon for a generated free-text answer: a page with several lines."""
        ax = self.ax; w, h = 9 * sc, 11 * sc
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=EDGE, lw=0.4))
        for i in range(4): ax.plot([x + 1.6 * sc, x + w - 1.6 * sc - (2.5 * sc if i == 3 else 0)], [y + 2.4 * sc + 2.2 * sc * i] * 2, color=EDGE, lw=0.45)
        return x + w
    def dataset_label(self, x, y, name, s=16, sub=True):
        """Thumbnail + name (+ n, format) with the top of the thumbnail at y."""
        self.pic(thumb(name), x, y, s)
        if sub:
            self.text(x + s + 4, y + s / 2 - 1, name); self.text(x + s + 4, y + s / 2 + 6.5, f"{DS[name][1]}, {DS[name][2]}")
        else:
            self.text(x + s + 4, y + s / 2 + 2.2, name)
    def answer_cell(self, x, y, w, h, kind, label=None):
        fc = {"cannot": ABST, "no": OK, "yes": BAD}[kind]
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=EDGE, lw=0.45))
        if label: self.text(x + w / 2, y + h / 2 + 0.3, label, ha="center", va="center", color="white" if kind == "yes" else INK,
                            fontweight="bold" if kind == "yes" else "normal")
    def save(self, out, name):
        os.makedirs(out, exist_ok=True)
        for ext in ("pdf", "png"): self.fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
