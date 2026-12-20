# figures_style.py: Shared figure style (one colour per model, sizes for the MIDL column).
# Used by: figure scripts and analysis notebooks.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""Shared figure style for the MedGemma audit paper (MIDL, single column, text width about 6.0 in).

One colour per model, used in every figure. Palette checked with the dataviz validator
(light surface; CVD and normal-vision separation pass)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

MG = "#2a78d6"        # MedGemma 4B (blue)
G3 = "#eb6834"        # Gemma 3 4B (orange)
MODEL_COLOR = {"medgemma-4b-it": MG, "gemma-3-4b-it": G3}
MODEL_NAME = {"medgemma-4b-it": "MedGemma 4B", "gemma-3-4b-it": "Gemma 3 4B"}
INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#8a8984"; GRID = "#e4e3df"; FLOOR = "#9a9993"

# item-group colours (a category scale, not a model scale)
GROUP_COLORS = {"right only with image": "#1c5cab", "right even without image": "#9ec5f4",
                "right only without image": "#ec835a", "wrong in both": "#e4e3df"}

TEXT_W = 6.0           # inches, MIDL text width

LM_DIR = "/usr/share/texmf/fonts/opentype/public/lm"

def use():
    """Latin Modern Roman = the paper's body font (Computer Modern, MIDL/jmlr class), so figure text matches the text.
    Figures are drawn at their printed size (6.0 in = MIDL text width): include them with width=\\linewidth, no scaling."""
    import glob, os
    # use the 8-pt optical size of Latin Modern Roman (the figure text is 7-8.5 pt); give it its own family name so
    # matplotlib does not mix in the 12- or 17-pt display cuts that share the family name "Latin Modern Roman"
    for f in glob.glob(os.path.join(LM_DIR, "lmroman8-*.otf")): font_manager.fontManager.addfont(f)
    import dataclasses
    fm = font_manager.fontManager
    fm.ttflist = [dataclasses.replace(e, name="LM Roman 8") if os.path.basename(e.fname).startswith("lmroman8-") else e
                  for e in fm.ttflist if not (e.name == "Latin Modern Roman" and not os.path.basename(e.fname).startswith("lmroman8-"))]
    fm._findfont_cached.cache_clear() if hasattr(fm, "_findfont_cached") else None
    mpl.rcParams.update({
        "font.family": ["LM Roman 8", "DejaVu Sans"], "mathtext.fontset": "cm",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": None,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
    })

def save(fig, out_dir, name):
    """Save a figure at the paper's text width as PDF and PNG in out_dir."""
    import os
    w, h = fig.get_size_inches(); assert abs(w - TEXT_W) < 1e-6, f"{name}: width {w} is not the text width"
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)

def fmt_p(p):
    """Format a p-value for figure labels (p<0.001, three decimals below 0.01, else two)."""
    if p is None: return ""
    if p < 0.001: return "p<0.001"
    if p < 0.01: return f"p={p:.3f}"
    return f"p={p:.2f}"
