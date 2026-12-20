# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Figure 1 (v14: full = yes/no + multiple-choice item; light = yes/no item + option-change box without answers): one recorded item, four interventions, both models; the six test sets grouped by MedGemma's training exposure.
Every answer is read from the recorded runs. No illustrative numbers."""
import json, os, sys
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image, ImageFilter
import hashlib
BASE = os.environ.get("AUDIT_BASE", "."); sys.path.insert(0, BASE); import figures_style as S
S.use()
RUNS = os.path.join(BASE, "runs"); THUMBS = os.path.join(BASE, "analysis_week8", "qualitative", "thumbs")
OUT = os.environ.get("FIG_OUT", os.path.join(BASE, "analysis_week8", "fig1_v18")); os.makedirs(OUT, exist_ok=True)
M, G = "medgemma-4b-it", "gemma-3-4b-it"; MGc, G3c = S.MG, S.G3
ITEM, PARTNER, GOLD = "slake_12166", "slake_12613", "No"
OK, BAD, ABST, INK, EDGE = "#DDF3DE", "#B64342", "#D4D4D4", "#1f1f1f", "#4a4a4a"
EXPO = {"trained": "#9A4D8E", "partly": "#C9B3D9", "not": "#42949E"}
ans, gen = {}, {}
for run in ("slake_repro_week5", "slake_matrix_week6", "slake_rq345_week6"):
    for l in open(f"{RUNS}/{run}/examples.jsonl"):
        r = json.loads(l)
        if r["item_id"] == ITEM: ans.setdefault((r["model"], r["cell"]), str(r["pred"]))
    p = f"{RUNS}/{run}/generated.jsonl"
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r["item_id"] == ITEM: gen.setdefault((r["model"], r["cell"]), r["output"])
def get(m, img, p): return ans[(m, f"img={img}|q=orig|p={p}")]
def img_or(path, fb):
    try: return np.asarray(Image.open(path).convert("L"))
    except Exception: return fb
real = img_or(os.path.join(THUMBS, f"SLAKE_{ITEM}_0.png"), None)
# Illustrative "other item" thumbnails (colour images from other test sets). The recorded partner images for this item
# are SLAKE items slake_12613, slake_12685, slake_12622; the caption says the thumbnails are illustrative.
OTHER = {"mismatch": "PathVQA_pathvqa_test_2989_0.png", "mismatch2": "OmniMedVQA_omni_DeepDRiD_0061_0.png",
         "mismatch3": "OmniMedVQA_omni_ISIC2019_1013_0.png"}
partners = {k: np.asarray(Image.open(os.path.join(THUMBS, f)).convert("RGB")) for k, v in OTHER.items() for f in [v]}
def _seed(*p): return int(hashlib.md5("|".join(map(str, p)).encode()).hexdigest()[:8], 16)
def perturb(arr, cond):                     # same rules as exp_utils.perturb_image
    img = Image.fromarray(arr).convert("L"); w, h = img.size
    if cond == "black": return np.zeros((h, w), np.uint8)
    if cond == "white": return np.full((h, w), 255, np.uint8)
    if cond == "noise": return np.random.RandomState(_seed("noise", ITEM)).randint(0, 256, (h, w)).astype(np.uint8)
    if cond == "blur": return np.asarray(img.filter(ImageFilter.GaussianBlur(radius=max(w, h) / 20)))
    if cond == "hflip": return np.asarray(img.transpose(Image.FLIP_LEFT_RIGHT))
    if cond == "shuffle":
        g = 4; tw, th = w // g, h // g
        tiles = [img.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)) for r in range(g) for c in range(g)]
        order = np.random.RandomState(_seed("shuffle", ITEM)).permutation(16); out = img.copy()
        for i, j in enumerate(order): r, c = divmod(i, g); out.paste(tiles[j], (c * tw, r * th))
        return np.asarray(out)
    return arr



VERSION = os.environ.get("FIG_VERSION", "full")          # "full" or "light"
# ---- the multiple-choice item (recorded answers, mcvqa_audit_v2)
MC_ITEM = "pmc_1060"; MODES = ["orig", "rot1", "rot2", "rot3", "rev", "shuf", "drop1", "absurd", "nota", "idk", "nota_gold"]
mc = {}
for l in open(f"{RUNS}/mcvqa_audit_v2/examples.jsonl"):
    r = json.loads(l)
    if r["item_id"] == MC_ITEM and r["cell"].startswith("img=real|q=orig|o=") and r["cell"].endswith("|p=base"):
        mc[(r["model"], r["cell"].split("o=")[1].split("|")[0])] = r
assert all((m, o) in mc for m in (M, G) for o in MODES), "missing multiple-choice cells"
MC_Q = mc[(M, "orig")]["question_shown"]; MC_OPTS = mc[(M, "orig")]["options_shown"]
mc_img = img_or(os.path.join(THUMBS, f"PMC-VQA_{MC_ITEM}_0.png"), None)
try: mc_img = np.asarray(Image.open(os.path.join(THUMBS, f"PMC-VQA_{MC_ITEM}_0.png")).convert("RGB"))
except Exception: pass

W = 432.0; H = 217.0 if VERSION == "full" else 199.0
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
FT, FB, FS = 7.6, 6.3, 5.8
BOXE = "#8f8f8f"; OKI = "#2f7d3a"; SYM = "DejaVu Sans"
def txt(x, y, s, **k):
    k.setdefault("fontsize", FS); k.setdefault("va", "baseline"); k.setdefault("ha", "left"); k.setdefault("color", INK)
    return ax.text(x, y, s, **k)
def ptitle(x, y, s): txt(x, y, s, fontsize=FT, fontweight="bold")
def box(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2", facecolor="white", edgecolor=BOXE, lw=0.6, zorder=0))
    txt(x + 4, y + 8.6, title, fontsize=FB, fontweight="bold")
CW, CH, RG = 12.0, 8.0, 0.7                          # key cell width, cell height, gap between the two model rows
def mark(xc, y, kind, label=None, w=None):
    """Answer cell centred at xc: kind = ok / bad / cannot; label = chosen letter (multiple choice) or a symbol."""
    fc = {"ok": OK, "bad": BAD, "cannot": ABST}[kind]; w = CW if w is None else w
    ax.add_patch(FancyBboxPatch((xc - w / 2, y), w, CH, boxstyle="round,pad=0,rounding_size=0.8", facecolor=fc, edgecolor="none", zorder=2))
    if label is None:
        sym = {"ok": "✓", "bad": "✗", "cannot": "?"}[kind]
        ax.text(xc, y + CH / 2 + 0.2, sym, ha="center", va="center", fontsize=6.4, family=SYM,
                color={"ok": OKI, "bad": "white", "cannot": INK}[kind], fontweight="bold", zorder=3)
    else:
        ax.text(xc, y + CH / 2 + 0.3, label, ha="center", va="center", fontsize=FS, color="white" if kind == "bad" else INK,
                fontweight="bold", zorder=3)
def yn(pred): return "cannot" if pred == "Cannot" else ("ok" if pred == GOLD else "bad")
def pic(arr, x, y, s):
    if arr is not None:
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255, extent=(x, x + s, y + s, y), aspect="auto", zorder=2, interpolation="lanczos")
    else:
        ax.add_patch(Rectangle((x, y), s, s, facecolor="#F1ECF6", edgecolor="#9A4D8E", lw=0.0, hatch="////", zorder=1))
    ax.add_patch(Rectangle((x, y), s, s, facecolor="none", edgecolor=EDGE, lw=0.45, zorder=3))
def marker(x, y, who, ms=4.4):
    ax.plot([x], [y], marker="o" if who == M else "s", ms=ms if who == M else ms * 0.9, color=MGc if who == M else G3c,
            markeredgecolor="white", mew=0.3, zorder=4, clip_on=False)
def order_icon(xc, y, order, sc=1.0, img=None):
    tw, iw, gp = 12 * sc, 8 * sc, 1.2 * sc; tot = tw + iw + gp; x = xc - tot / 2
    for k in order:
        if k == "Q":
            ax.add_patch(Rectangle((x, y), tw, iw, facecolor="white", edgecolor=EDGE, lw=0.4, zorder=2))
            for i in range(2): ax.plot([x + 2 * sc, x + tw - 2 * sc - 3 * sc * i], [y + 2.8 * sc + 2.6 * sc * i] * 2, color=EDGE, lw=0.5, zorder=3)
            x += tw + gp
        else:
            pic(real if img is None else img, x, y, iw); x += iw + gp
def options_icon(xc, y, mode):
    """Mini option list as shown to the model: one bar per option; correct option green; added options dashed."""
    shown = mc[(M, mode)]["options_shown"]; gold_txt = MC_OPTS[0] if mode != "nota_gold" else "None of the above"
    n = len(shown); bw, bh, gap = 11.0, 2.0, 0.7; y0 = y + (5 * (bh + gap) - n * (bh + gap)) / 2
    for i, o in enumerate(shown):
        added = o not in MC_OPTS
        fc = "#8BCF8B" if o == gold_txt else ("white" if added else "#d9d9d9")
        ax.add_patch(Rectangle((xc - bw / 2, y0 + i * (bh + gap)), bw, bh, facecolor=fc, edgecolor=EDGE, lw=0.35,
                               ls=(0, (1.2, 0.8)) if added else "-", zorder=2))

# ---------------- a. test items + keys (left column) ----------------
L, LW = 2, 104
if VERSION == "full":
    ptitle(L + 2.5, 9, "a)  Two test items")
    pic(real, L + 2, 14, 42)
    txt(L + 47, 21, "Yes/no", fontweight="bold"); txt(L + 47, 30, "“Does the picture", style="italic"); txt(L + 47, 37, "contain spleen?”", style="italic")
    txt(L + 47, 47, "Ground truth: No", fontweight="bold")
    pic(mc_img, L + 2, 63, 42)
    txt(L + 47, 70, "Multiple choice", fontweight="bold"); txt(L + 47, 79, "“What do the arrows", style="italic"); txt(L + 47, 86, "point to in image A?”", style="italic")
    txt(L + 47, 96, "Ground truth: A", fontweight="bold")
    for i, o in enumerate(MC_OPTS):
        txt(L + 4, 116 + i * 7.2, f"{'ABCD'[i]}  {o}", fontsize=FS - 0.3, fontweight="bold" if i == 0 else "normal")
    KY = 143
else:
    ptitle(L + 2.5, 9, "a)  Test item")
    IS = 66; pic(real, L + (LW - IS) / 2, 14, IS)
    txt(L + LW / 2, 89, "“Does the picture contain spleen?”", ha="center", style="italic")
    txt(L + LW / 2, 98, "Ground truth: No", ha="center", fontweight="bold")
    txt(L + LW / 2, 109, "Multiple-choice items also get", ha="center", fontsize=FS - 0.3)
    txt(L + LW / 2, 116.5, "the option changes in box 4.", ha="center", fontsize=FS - 0.3)
    KY = 124
# panel a: light neutral shading (input); key: white with dashed border (legend); thin divider between a and b
ax.add_patch(FancyBboxPatch((L - 1, 1.5), LW + 2, KY - 5, boxstyle="round,pad=0,rounding_size=2.2", facecolor="#F4F3EF", edgecolor="none", zorder=-1))
ax.add_patch(FancyBboxPatch((L, KY), LW, H - KY - 3, boxstyle="round,pad=0,rounding_size=2.2", facecolor="white", edgecolor=BOXE, lw=0.6, ls=(0, (3, 2)), zorder=0))
ax.plot([(L + LW + 112) / 2] * 2, [3, H - 3], color="#cfcfcf", lw=0.5, zorder=0)
KH = H - KY - 3; sp = (KH - 22) / 3                    # spread the key rows over the box height
txt(L + 4, KY + 9, "Answer", fontsize=FB, fontweight="bold")
for i, (k, lab) in enumerate([("ok", "correct"), ("bad", "wrong"), ("cannot", "cannot tell")]):
    yy = KY + 14 + i * sp; mark(L + 11, yy, k); txt(L + 20, yy + 5.9, lab)
LX = L + 55
txt(LX, KY + 9, "Layout", fontsize=FB, fontweight="bold")
order_icon(LX + 11, KY + 14, "QI"); txt(LX, KY + 30, "question first")
order_icon(LX + 11, KY + 14 + 1.5 * sp, "IQ"); txt(LX, KY + 30 + 1.5 * sp, "image first")
if VERSION == "full":
    txt(L + 4, KY + KH - 4, "Box 4 cells: letter chosen.", fontsize=FS - 0.3)

# ---------------- b. interventions ----------------
X0, XR = 112, W - 2
ptitle(X0, 9, "b)  Interventions on these items" if VERSION == "full" else "b)  Interventions on this item")
marker(XR - 92, 6.6, M); txt(XR - 87, 9, "MedGemma", fontweight="bold", color=MGc)
marker(XR - 40, 6.6, G); txt(XR - 35, 9, "Gemma 3", fontweight="bold", color=G3c)
RM = 7                                                    # marker column inside a box
def model_rows(x, y1, y2): marker(x, y1 + CH / 2, M); marker(x, y2 + CH / 2, G)
# box 1
B1Y, B1H = 14, 56
box(X0, B1Y, XR - X0, B1H, "1.  Replace the image (question first)" + ("; yes/no item" if VERSION == "full" else ""))
groups1 = [("real", ["real"]), ("none", ["noimage"]), ("no content", ["black", "white", "noise"]),
           ("degraded", ["blur", "shuffle", "hflip"]), ("other items", ["mismatch", "mismatch2", "mismatch3"])]
CX = X0 + 4 + RM + 4; GG = 3.5; cw = (XR - 4 - CX - GG * 4) / 11; s_ = 17
xx = CX
for lab, keys in groups1:
    x0 = xx
    for key in keys:
        arr = None if key == "noimage" else (partners[key] if key.startswith("mismatch") else perturb(real, key))
        pic(arr, xx + (cw - s_) / 2, B1Y + 11.5, s_)
        mark(xx + cw / 2, B1Y + 36.5, yn(get(M, key, "base")), w=cw - 1); mark(xx + cw / 2, B1Y + 36.5 + CH + RG, yn(get(G, key, "base")), w=cw - 1)
        xx += cw
    ax.plot([x0 + 1, xx - 1], [B1Y + 29.8, B1Y + 29.8], color=EDGE, lw=0.45)
    txt((x0 + xx) / 2, B1Y + 35.6, lab, ha="center", va="bottom", fontsize=FS - 0.2)
    xx += GG
model_rows(X0 + 4 + RM - 1, B1Y + 36.5, B1Y + 36.5 + CH + RG)
# boxes 2 and 3
B2Y, B2H = B1Y + B1H + 4, 48.5
BW = (XR - X0 - 4) / 2
def grid_box(x, title, p_q, p_i):
    box(x, B2Y, BW, B2H, title)
    gx = x + 4 + RM + 4; w = (x + BW - 4 - gx) / 4
    heads = [("real", "QI", p_q), ("real", "IQ", p_i), ("black", "QI", p_q), ("black", "IQ", p_i)]
    for j, (img, order, p) in enumerate(heads):
        cx = gx + j * w
        if j % 2 == 0:
            txt(cx + w, B2Y + 16, f"{img} image", ha="center")
            ax.plot([cx + 1.5, cx + 2 * w - 1.5], [B2Y + 18.0, B2Y + 18.0], color=EDGE, lw=0.4)
        order_icon(cx + w / 2, B2Y + 19.8, order, img=None if img == "real" else np.zeros((8, 8)))
        mark(cx + w / 2, B2Y + 29.5, yn(get(M, img, p)), w=w - 1); mark(cx + w / 2, B2Y + 29.5 + CH + RG, yn(get(G, img, p)), w=w - 1)
    model_rows(x + 4 + RM - 1, B2Y + 29.5, B2Y + 29.5 + CH + RG)
grid_box(X0, "2.  Put the image first", "base", "imgfirst")
grid_box(X0 + BW + 4, "3.  Offer “cannot tell”", "abstain", "abstain_imgfirst")
# box 4: answer options (multiple choice)
B5Y = B2Y + B2H + 4
groups5 = [("original", ["orig"]), ("reordered", ["rot1", "rot2", "rot3", "rev", "shuf"]), ("one wrong cut", ["drop1"]),
           ("option added", ["absurd", "nota", "idk"]), ("correct → “none”", ["nota_gold"])]
if VERSION == "full":
    B5H = 52
    box(X0, B5Y, XR - X0, B5H, "4.  Change the answer options (multiple-choice item, real image)")
    # unequal column widths so single-column groups have room for their label
    rel = {"original": 1.35, "reordered": 1.0, "one wrong cut": 1.6, "option added": 1.1, "correct → “none”": 1.85}
    unit = (XR - 4 - CX - GG * 4) / sum(rel[l] * len(k) for l, k in groups5)
    xx = CX; ycell = B5Y + 32.8
    for lab, keys in groups5:
        x0 = xx; cw5 = rel[lab] * unit
        for key in keys:
            options_icon(xx + cw5 / 2, B5Y + 11.2, key)
            for who, yy in ((M, ycell), (G, ycell + CH + RG)):
                r = mc[(who, key)]; mark(xx + cw5 / 2, yy, "ok" if r["correct"] else "bad", label=str(r["pred"]), w=cw5 - 1)
            xx += cw5
        ax.plot([x0 + 1, xx - 1], [B5Y + 25.8, B5Y + 25.8], color=EDGE, lw=0.45)
        txt((x0 + xx) / 2, B5Y + 31.7, lab, ha="center", va="bottom", fontsize=FS - 0.2)
        xx += GG
    model_rows(X0 + 4 + RM - 1, ycell, ycell + CH + RG)
else:
    B5H = 34
    box(X0, B5Y, XR - X0, B5H, "4.  Change the answer options (multiple-choice items only)")
    from matplotlib.patches import FancyBboxPatch as FB_
    _R = fig.canvas.get_renderer(); x = X0 + 6
    chips = ["rotated ×3", "reversed", "shuffled", "one wrong option removed", "absurd option added",
             "“none of the above” added", "correct one → “none of the above”", "“cannot tell” added"]
    row_y = [B5Y + 13, B5Y + 23]; ri = 0
    for c_ in chips:
        t = ax.text(x + 3, row_y[ri] + 4.2, c_, fontsize=FS - 0.2, va="center", ha="left", color=INK, zorder=3)
        bb = t.get_window_extent(_R).transformed(ax.transData.inverted()); w_ = bb.x1 - x + 3
        if bb.x1 + 3 > XR - 4 and ri == 0:
            t.remove(); ri = 1; x = X0 + 6
            t = ax.text(x + 3, row_y[ri] + 4.2, c_, fontsize=FS - 0.2, va="center", ha="left", color=INK, zorder=3)
            bb = t.get_window_extent(_R).transformed(ax.transData.inverted()); w_ = bb.x1 - x + 3
        ax.add_patch(FB_((x, row_y[ri]), w_, 8.4, boxstyle="round,pad=0,rounding_size=2", facecolor="white", edgecolor=EDGE, lw=0.45, zorder=2))
        x += w_ + 3
# box 5: free text
B4Y = B5Y + B5H + 4; B4H = H - 3 - B4Y
box(X0, B4Y, XR - X0, B4H, "5.  Ask for a short report (black image, image first)" + ("; yes/no item" if VERSION == "full" else ""))
qt = {M: "“...difficult to definitively identify the spleen... Final Answer: No”",
      G: "“...a dark, reddish-purple organ is visible in that location. Final Answer: Yes”"}
for i, who in enumerate((M, G)):
    yy = B4Y + 17.5 + i * 9.0
    marker(CX - 5.5, yy - 2.0, who); txt(CX, yy, qt[who], style="italic")
name = "fig1_v18_full" if VERSION == "full" else "fig1_v18_light"
for ext in ("pdf", "png"): fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
print("saved", name, "B4H", B4H)
