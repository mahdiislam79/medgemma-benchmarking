"""Fig. 6: example answers from the recorded SLAKE generations (paper prompt, image first). Quotes are exact substrings of the stored outputs.

Same three rows on every card: MedGemma real image, MedGemma black image, Gemma 3 black image.
Usage: python figures/make_examples.py <runs_dir> <out_dir> <paper_examples_dir>
  paper_examples_dir holds examples.json (question, modality, img_name per item) and slake_<qid>.png (the SLAKE image of each item)."""
import json, os, re, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(__file__))
import style as S

RUNS, OUT, EX = sys.argv[1], sys.argv[2], sys.argv[3]
S.use()
FS = 7.2                                  # every text in this figure: 7.2 pt (above the 7 pt floor)
CARDS = [("A", "slake_12241"), ("B", "slake_12511"), ("C", "slake_12128")]
ROWS = [("medgemma-4b-it", "gen|img=real|p=paper", "real image"), ("medgemma-4b-it", "gen|img=black|p=paper", "black image"),
        ("gemma-3-4b-it", "gen|img=black|p=paper", "black image")]
gen = {}
for line in open(os.path.join(RUNS, "slake_repro_week5", "generated.jsonl")):
    r = json.loads(line); gen[(r["model"], r["item_id"], r["cell"])] = r
meta = json.load(open(os.path.join(EX, "examples.json")))

W = S.TEXT_W; CARD_H = 1.28; GAP = 0.06; H = 3 * CARD_H + 2 * GAP
fig = plt.figure(figsize=(W, H), layout="none"); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
fig.canvas.draw(); R = fig.canvas.get_renderer()

def width_in(t, **kw):
    tt = ax.text(0, 0, t, fontsize=FS, **kw); w = tt.get_window_extent(R).width / fig.dpi; tt.remove(); return w

def wrap(t, max_w):
    lines, cur = [], ""
    for w_ in t.split():
        trial = (cur + " " + w_).strip()
        if width_in(trial) <= max_w or not cur: cur = trial
        else: lines.append(cur); cur = w_
    return lines + [cur]

def quote(text):
    """Exact text before 'Final Answer', stock opening dropped; first sentence(s) until 60 characters, at most 2 sentences."""
    body = re.split(r"\n\s*\**Final Answer", text)[0].strip()
    body = re.sub(r"^Okay, let[’']s analy[sz]e (the|this) [^.]*\.\s*", "", body)
    body = re.sub(r"\s+", " ", body)
    sents = re.findall(r"[^.!?]+[.!?]", body); out = ""
    for s in sents[:2]:
        out = (out + " " + s.strip()).strip()
        if len(out) >= 60: break
    return out

def card(top, letter, iid):
    y0 = top - CARD_H; m = meta[iid]; r0 = gen[("medgemma-4b-it", iid, ROWS[0][1])]
    ax.add_patch(Rectangle((0.01, y0 + 0.01), W - 0.02, CARD_H - 0.02, fc="#fbfaf8", ec="#d6d5d0", lw=0.6))
    # header: letter, question, modality and gold
    ax.text(0.09, top - 0.07, letter, fontsize=FS + 1.3, fontweight="bold", va="top")
    ax.text(0.28, top - 0.075, f"“{m['question']}”", fontsize=FS, style="italic", va="top")
    ax.text(W - 0.09, top - 0.075, f"{m['modality']} · gold answer: {r0['gold']} · SLAKE {iid.split('_')[1]}", fontsize=FS, va="top", ha="right", color=S.INK2)
    # images
    s = 0.78; ix = 0.1; iy = y0 + 0.25
    img = plt.imread(os.path.join(EX, f"{iid}.png"))
    ax.imshow(img, extent=(ix, ix + s, iy, iy + s), zorder=3, aspect="auto")
    ax.add_patch(Rectangle((ix + s + 0.07, iy), s, s, fc="black", ec="none", zorder=3))
    ax.text(ix + s / 2, iy - 0.03, "real", fontsize=FS, ha="center", va="top", color=S.INK2)
    ax.text(ix + s * 1.5 + 0.07, iy - 0.03, "black", fontsize=FS, ha="center", va="top", color=S.INK2)
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    # rows
    x0 = 1.98; mw = W - x0 - 0.1; y = top - 0.26; rh = 0.335
    for model, cell, cond in ROWS:
        r = gen[(model, iid, cell)]; ok = r["correct"] if r["correct"] is not None else r["exact"]
        ax.add_patch(Rectangle((x0 - 0.08, y - rh + 0.05), 0.035, rh - 0.05, fc=S.MODEL_COLOR[model], ec="none"))
        ax.text(x0, y, f"{S.MODEL_NAME[model]} · {cond}", fontsize=FS, fontweight="bold", va="top")
        ax.text(W - 0.1, y, f"answer: {r.get('answer') or '–'}  {'✓ right' if ok else '✗ wrong'}", fontsize=FS, fontweight="bold",
                va="top", ha="right", color="#0b6b0b" if ok else "#b02a1a")
        for k, ln in enumerate(wrap("“" + quote(r["output"]) + "”", mw)):
            ax.text(x0, y - 0.112 - 0.106 * k, ln, fontsize=FS, va="top", color=S.INK2)
        y -= rh

for k, (letter, iid) in enumerate(CARDS): card(H - k * (CARD_H + GAP), letter, iid)
S.save(fig, OUT, "fig_examples"); print("done")
