"""Example cards from the recorded SLAKE generations (paper prompt). Quotes are exact substrings of the stored outputs.

Usage: python figures/make_examples.py <runs_dir> <out_dir> [slake_test_json] [slake_imgs_dir]
Without test.json / images the cards show placeholders (questions and images are not stored in the run records)."""
import json, os, re, sys, textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, os.path.dirname(__file__))
import style as S

RUNS, OUT = sys.argv[1], sys.argv[2]
TEST = sys.argv[3] if len(sys.argv) > 3 else None
IMGS = sys.argv[4] if len(sys.argv) > 4 else None
S.use()

# chosen by rule (see examples_candidates_slake.md): A = image position flips the answer; B = black image, finding described
CARDS = [
    ("A", "slake_12241", [("medgemma-4b-it", "gen|img=real|p=paper"), ("medgemma-4b-it", "gen|img=real|p=paper_qfirst"),
                          ("medgemma-4b-it", "gen|img=black|p=paper")]),
    ("B", "slake_12511", [("medgemma-4b-it", "gen|img=real|p=paper"), ("gemma-3-4b-it", "gen|img=black|p=paper"),
                          ("medgemma-4b-it", "gen|img=black|p=paper")]),
    ("C", "slake_12128", [("medgemma-4b-it", "gen|img=real|p=paper"), ("gemma-3-4b-it", "gen|img=black|p=paper"),
                          ("medgemma-4b-it", "gen|img=black|p=paper")]),
]
COND = {"gen|img=real|p=paper": "real image, image first", "gen|img=real|p=paper_qfirst": "real image, question first",
        "gen|img=black|p=paper": "black image, image first"}

gen = {}
for line in open(os.path.join(RUNS, "slake_repro_week5", "generated.jsonl")):
    r = json.loads(line); gen[(r["model"], r["item_id"], r["cell"])] = r
meta = {}
if TEST:
    for it in json.load(open(TEST)):
        if it.get("q_lang") == "en": meta[f"slake_{it['qid']}"] = it

def excerpt(text, max_chars=210):
    """Exact text up to the 'Final Answer' line, cut at a sentence end; '…' marks a cut."""
    body = re.split(r"\n\s*\**Final Answer", text)[0].strip()
    body = re.sub(r"^Okay, let[’']s analy[sz]e (the|this) [^.]*\.\s*", "", body)        # drop the stock opening
    body = re.sub(r"\s+", " ", body)
    if len(body) <= max_chars: return body
    cut = body[:max_chars]; k = max(cut.rfind(". "), cut.rfind(".")); return (cut[:k + 1] if k > 60 else cut.rstrip()) + " …"

def card(ax, letter, item_id, rows):
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.3, 0.3), 99.4, 29.4, boxstyle="round,pad=0,rounding_size=1.2", fc="#fbfaf8", ec="#d6d5d0", lw=0.6))
    r0 = gen[("medgemma-4b-it", item_id, "gen|img=real|p=paper")]
    m = meta.get(item_id)
    # images: real and black
    for k, (lab, arr) in enumerate([("real", None), ("black", np.zeros((8, 8)))]):
        x0, y0, w = 1.6 + k * 9.6, 11.5, 8.6
        if arr is None and m and IMGS and os.path.exists(os.path.join(IMGS, m["img_name"])):
            im = plt.imread(os.path.join(IMGS, m["img_name"])); ax.imshow(im, cmap="gray", extent=(x0, x0 + w, y0, y0 + w * 3.0 / 1.0 * 0.333), zorder=3)
        elif arr is None:
            ax.add_patch(FancyBboxPatch((x0, y0), w, w * 0.999, boxstyle="square,pad=0", fc="#e4e3df", ec=S.MUTED, lw=0.4))
            ax.text(x0 + w / 2, y0 + w / 2, "SLAKE\nimage", fontsize=5.5, ha="center", va="center", color=S.INK2)
        else:
            ax.add_patch(FancyBboxPatch((x0, y0), w, w * 0.999, boxstyle="square,pad=0", fc="black", ec=S.MUTED, lw=0.4))
        ax.text(x0 + w / 2, y0 - 0.8, lab, fontsize=5.6, ha="center", va="top", color=S.INK2)
    q = m["question"] if m else "[question from SLAKE test.json]"
    ax.text(1.6, 27.6, f"{letter}", fontsize=8, fontweight="bold", va="top")
    ax.text(4.2, 27.6, "\n".join(textwrap.wrap(f"“{q}”", 30)), fontsize=6, va="top", style="italic", linespacing=1.0)
    ax.text(1.6, 7.3, f"{r0['modality']} · gold: {r0['gold']}\nSLAKE {item_id.split('_')[1]}", fontsize=5.6, va="top", color=S.INK2, linespacing=1.1)
    # quotes
    y = 27.8
    for model, cell in rows:
        r = gen[(model, item_id, cell)]
        ok = r["correct"] if r["correct"] is not None else r["exact"]
        col = S.MODEL_COLOR[model]
        ax.add_patch(FancyBboxPatch((22.0, y - 8.1), 0.8, 7.6, boxstyle="square,pad=0", fc=col, ec="none"))
        ax.text(23.8, y, f"{S.MODEL_NAME[model]} · {COND[cell]}", fontsize=5.8, fontweight="bold", va="top", color=S.INK)
        ans = r.get("answer") or ""
        ax.text(99, y, f"answer: {ans}  {'✓' if ok else '✗'}", fontsize=5.8, va="top", ha="right", fontweight="bold",
                color="#0b7a0b" if ok else "#c0392b")
        ax.text(23.8, y - 2.3, "\n".join(textwrap.wrap("“" + excerpt(r["output"]) + "”", 118)), fontsize=5.5, va="top", color=S.INK2, linespacing=1.05)
        y -= 9.1

fig, axes = plt.subplots(len(CARDS), 1, figsize=(S.TEXT_W, 1.2 * len(CARDS)), layout="none")
for ax, (letter, iid, rows) in zip(axes, CARDS): card(ax, letter, iid, rows)
fig.subplots_adjust(hspace=0.06, left=0, right=1, top=1, bottom=0)
S.save(fig, OUT, "fig_examples")
print("done", "with questions" if meta else "(placeholders: pass SLAKE test.json and imgs dir)")
