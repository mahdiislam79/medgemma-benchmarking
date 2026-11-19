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

def use():
    fams = {f.name for f in font_manager.fontManager.ttflist}
    family = "Inter" if "Inter" in fams else "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": family, "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
    })

def save(fig, out_dir, name):
    import os
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)

def fmt_p(p):
    if p is None: return ""
    if p < 0.001: return "p<0.001"
    if p < 0.01: return f"p={p:.3f}"
    return f"p={p:.2f}"
