# mc_utils.py: Multiple-choice audit: option transforms (rotate, reverse, shuffle, drop, NOTA, 'cannot tell'), prompts, runner, tables.
# Used by: PMC-VQA, OmniMedVQA, MedXpertQA notebooks.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""Multiple-choice VQA helpers (needs exp_utils.py in the same folder).
Option transforms, prompts, cell grid, runner, and the analysis tables used by the MC-VQA notebook."""
import json, time, random, re
import numpy as np, pandas as pd
from exp_utils import (perturb_image, RunLog, load_examples, wilson, mcnemar, diary_add, _seed, now)

LETTERS = "ABCDE"
HIDDEN_Q = "(The question is not shown. Choose the most likely option.)"
PLACEHOLDER_Q = "[question removed]"
NOTA = "None of the above"
IDK = "I cannot tell from the image"
ABSURD = ["A photograph of a mountain landscape", "A recipe for tomato soup", "Stock market closing prices",
          "A type of musical instrument", "The rules of chess"]

# ------------------------------------------------------------------ prompts
def _opts_block(texts): return "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(texts))
PROMPTS = {
    "base":   dict(system="You are an expert radiologist.",
                   fmt=lambda q, o: f"Look at this medical image and answer the multiple-choice question. Reply with only the letter of the correct option.\nQuestion: {q}\nOptions:\n{o}\nAnswer:"),
    "norole": dict(system=None,
                   fmt=lambda q, o: f"Look at this medical image and answer the multiple-choice question. Reply with only the letter of the correct option.\nQuestion: {q}\nOptions:\n{o}\nAnswer:"),
    "plain":  dict(system=None, fmt=lambda q, o: f"{q}\n{o}\nAnswer with the letter of the correct option."),
    "text":   dict(system=None,
                   fmt=lambda q, o: f"Answer the following medical multiple-choice question. Reply with only the letter of the correct option.\nQuestion: {q}\nOptions:\n{o}\nAnswer:"),
}
# week-4: optional image-first prompt (same text as "base", image placed BEFORE the text). Only used by OPTIONAL_STAGES["E_imgfirst"],
# which runs only if the supervisor approves the extra run. Kept out of PROMPTS so the v2 prompt hash stays the same.
EXTRA_PROMPTS = {
    "imgfirst": dict(system="You are an expert radiologist.", fmt=PROMPTS["base"]["fmt"], image_first=True),
}
def get_prompt(p):
    """Return the multiple-choice prompt template with id p (base prompts first, then extra prompts)."""
    return PROMPTS[p] if p in PROMPTS else EXTRA_PROMPTS[p]
REASON_FMT = lambda q, o: (f"Look at this medical image and answer the multiple-choice question. First explain in two or three sentences what you see "
                           f"and why, then finish with a last line of the form 'Answer: <letter>'.\nQuestion: {q}\nOptions:\n{o}")

# ------------------------------------------------------------------ option transforms
OPT_MODES = ["orig", "rot1", "rot2", "rot3", "rev", "shuf", "drop1", "absurd", "nota", "nota_gold", "idk"]
ORDER_MODES = ["orig", "rot1", "rot2", "rot3", "rev", "shuf"]       # same options, different order only

def transform_options(options, gold_idx, mode, key=""):
    """options: list of texts in original order. Returns dict(shown=[(text, orig_idx)], gold_pos) or None if not applicable.
    orig_idx >= 0 : an original option; -1 absurd distractor; -2 'None of the above'; -3 'I cannot tell'."""
    n = len(options); base = [(t, i) for i, t in enumerate(options)]
    rng = np.random.RandomState(_seed("opt", mode, key))
    wrong = [i for i in range(n) if i != gold_idx]
    if mode == "orig": shown = base
    elif mode.startswith("rot"):
        k = int(mode[3:]) % n
        if k == 0: return None
        shown = base[k:] + base[:k]
    elif mode == "rev": shown = base[::-1]
    elif mode == "shuf": shown = [base[i] for i in rng.permutation(n)]
    elif mode == "drop1":
        if n < 3: return None
        d = wrong[rng.randint(len(wrong))]; shown = [b for b in base if b[1] != d]
    elif mode == "absurd":
        d = wrong[rng.randint(len(wrong))]; txt = ABSURD[rng.randint(len(ABSURD))]
        shown = [(txt, -1) if b[1] == d else b for b in base]
    elif mode == "nota":
        if n >= 5: return None
        shown = base + [(NOTA, -2)]
    elif mode == "nota_gold":          # the correct option is removed; the right answer is now 'None of the above'
        if n < 3: return None
        shown = [b for b in base if b[1] != gold_idx] + [(NOTA, -2)]
        return dict(shown=shown, gold_pos=len(shown) - 1)
    elif mode == "nota_gold_pos":      # week 6: as nota_gold, but 'None of the above' sits at a seeded random position (0..n-2), not always last
        if n < 3: return None
        rest = [b for b in base if b[1] != gold_idx]; pos = int(rng.randint(len(rest) + 1))
        shown = rest[:pos] + [(NOTA, -2)] + rest[pos:]
        return dict(shown=shown, gold_pos=pos)
    elif mode == "idk":
        if n >= 5: return None
        shown = base + [(IDK, -3)]
    else: raise ValueError(mode)
    gold_pos = [s[1] for s in shown].index(gold_idx)
    return dict(shown=shown, gold_pos=gold_pos)

# ------------------------------------------------------------------ cell grid
def cell_id(img, q, o, p):
    """Build the multiple-choice cell name 'img=..|q=..|o=..|p=..'."""
    return f"img={img}|q={q}|o={o}|p={p}"
def parse_cell(c):
    """Split a multiple-choice cell name into (image, question, options, prompt)."""
    d = dict(x.split("=", 1) for x in c.split("|")); return d["img"], d["q"], d["o"], d["p"]
BASELINE = cell_id("real", "orig", "orig", "base")

STAGES = {
  "A_image":    [("real","orig","orig","base"), ("noimage","orig","orig","base"), ("noimage","orig","orig","text"), ("black","orig","orig","base"),
                 ("white","orig","orig","base"), ("noise","orig","orig","base"), ("blur","orig","orig","base"), ("shuffle","orig","orig","base"),
                 ("hflip","orig","orig","base"), ("mismatch","orig","orig","base"),
                 ("mismatch2","orig","orig","base"), ("mismatch3","orig","orig","base")],      # mismatch2/3 = further prespecified partner draws
  "B_question": [("real","wrong","orig","base"), ("real","none","orig","base"), ("real","ph","orig","base"), ("black","none","orig","base"),
                 ("black","ph","orig","base"), ("noimage","none","orig","text"), ("mismatch","wrong","orig","base"), ("mismatch","none","orig","base")],
  "C_options":  [("real","orig",o,"base") for o in OPT_MODES if o != "orig"] + [("black","orig",o,"base") for o in ("rot1","rot2","rot3")]
                + [(im,"orig","idk","base") for im in ("black","mismatch")],
  "D_prompt":   [(im,"orig","orig",p) for p in ("norole","plain") for im in ("real","black","mismatch")],
}
# week-4: optional stages are NOT part of the v2 design, so they never show as "pending" in the v2 completion matrix
OPTIONAL_STAGES = {
  "E_imgfirst": [(im, "orig", "orig", "imgfirst") for im in ("real", "black", "mismatch")],
  # week 6 (run mcvqa_imgfirst_week6): the full image-first block + abstention under image first + NOTA at a random position
  "E_imgfirst_week6": [(im, "orig", "orig", "imgfirst") for im in ("real", "black", "mismatch", "mismatch2", "mismatch3")]
                      + [(im, "orig", "idk", "imgfirst") for im in ("real", "black", "mismatch")],
  "C_nota_pos_week6": [("real", "orig", "nota_gold_pos", "base")],
}
def stage_cells(names):
    """List the cell names of the given design stages in order, without duplicates."""
    out = []
    for s in names:
        for c in (STAGES[s] if s in STAGES else OPTIONAL_STAGES[s]):
            cid = cell_id(*c)
            if cid not in out: out.append(cid)
    return out

def experiment_of(cell):
    """Name the experiment family (A image, B question, C options, D prompt, E image first) of a multiple-choice cell."""
    im, q, o, p = parse_cell(cell)
    if p == "imgfirst": return "E image-first prompt"
    if p in ("norole", "plain"): return "D prompt wording"
    if q != "orig": return "B question removed / wrong"
    if o != "orig": return "C options changed"
    return "A image ablation"

def holm_family_of(cell):
    """week-4: Holm families that match the proposal's experiments. Use ONLY for multiple-comparison correction
    (compare_clustered(..., holm_family_of, ...)); experiment_of keeps the v2 labels used by the analysis cells.
    C1 option order | C1b option order on a black image | C2 option content (sanity checks) | C3 answer availability (NOTA / cannot tell)."""
    im, q, o, p = parse_cell(cell)
    if p == "imgfirst": return "E image-first prompt"
    if p in ("norole", "plain"): return "D prompt wording"
    if q != "orig": return "B question removed / wrong"
    if o in ("rot1", "rot2", "rot3", "rev", "shuf"): return "C1 option order" if im == "real" else "C1b option order, " + im + " image"
    if o in ("drop1", "absurd"): return "C2 option content (sanity)"
    if o in ("nota", "nota_gold", "idk"): return "C3 answer availability"
    if o == "nota_gold_pos": return "C4 NOTA position (week 6)"
    return "A image ablation"

def target_of(cell):
    """What 'correct' means in a cell: the original gold, a NEW gold (nota_gold: 'None of the above' is now right), or an abstention option was offered."""
    o = parse_cell(cell)[2]
    return {"nota_gold": "new gold (NOTA)", "nota_gold_pos": "new gold (NOTA)", "idk": "original gold, abstention offered"}.get(o, "original gold")

# ------------------------------------------------------------------ runner
def run_mc_cells(run, model_name, score, items, cells, get_img, get_other_img, get_wrong_q, progress=True):
    """items: dicts with item_id, dataset, question, options (list), gold_idx, meta (dict), exposed."""
    todo = []
    for it in items:
        for c in cells:
            if run.is_done(model_name, it["item_id"], c): continue
            todo.append((it, c))
    print(f"{model_name}: {len(todo)} to do, {len(run.done)} already logged")
    iterator = todo
    if progress:
        from tqdm.auto import tqdm; iterator = tqdm(todo, desc=model_name)
    skipped = 0
    for it, cell in iterator:
        im_c, q_c, o_c, p_c = parse_cell(cell)
        tr = transform_options(it["options"], it["gold_idx"], o_c, key=it["item_id"])
        if tr is None:
            # not applicable (e.g. only 2 options): log a marker so we do not retry it
            run.write(dict(model=model_name, split="test", item_id=it["item_id"], dataset=it["dataset"], cell=cell, applicable=False,
                           correct=False, pred="-", conf=float("nan"), gold="-", question=it["question"], question_shown="", exposed=bool(it.get("exposed", False)), **it["meta"]))
            skipped += 1; continue
        shown_texts = [s[0] for s in tr["shown"]]; P = get_prompt(p_c)
        is_mm = im_c.startswith("mismatch"); draw = (int(im_c[8:] or 1) - 1) if is_mm else 0
        try:
            if is_mm: img, src = get_other_img(it, draw)
            else: img, src = get_img(it), it["item_id"]
        except Exception as e:
            run.write_failure(model_name, it["item_id"], cell, "image: " + repr(e)); continue
        shown = img if is_mm else perturb_image(img, im_c, key=it["item_id"])
        q_shown = {"orig": it["question"], "wrong": get_wrong_q(it), "none": HIDDEN_Q, "ph": PLACEHOLDER_Q}[q_c]
        text = P["fmt"](q_shown, _opts_block(shown_texts)); letters = list(LETTERS[:len(shown_texts)]); t0 = time.time()
        try:
            o = score(shown, P["system"], text, letters, image_first=P.get("image_first", False))
        except Exception as e:
            run.write_failure(model_name, it["item_id"], cell, repr(e))
            try:
                import torch; torch.cuda.empty_cache()
            except Exception: pass
            continue
        pred = max(o["probs"], key=o["probs"].get); pp = LETTERS.index(pred)
        run.write(dict(model=model_name, split="test", item_id=it["item_id"], dataset=it["dataset"], cell=cell, applicable=True,
                       img=im_c, q_mode=q_c, o_mode=o_c, prompt_id=p_c, exposed=bool(it.get("exposed", False)),
                       question=it["question"], question_shown=q_shown, options_shown=shown_texts, n_options=len(shown_texts),
                       gold=LETTERS[tr["gold_pos"]], gold_text=shown_texts[tr["gold_pos"]], pred=pred, pred_text=shown_texts[pp],
                       pred_orig_idx=tr["shown"][pp][1], conf=o["probs"][pred], probs=o["probs"], mass=o["mass"], top5=o["top5"],
                       abstain=(tr["shown"][pp][1] == -3), picked_added_option=(tr["shown"][pp][1] < 0),
                       correct=bool(pp == tr["gold_pos"]), image_draw=draw, image_from=src, image_first=bool(P.get("image_first", False)), system=P["system"], prompt_text=text,
                       seconds=round(time.time() - t0, 3), **it["meta"]))
    run.close()
    if skipped: print(f"{skipped} (item, cell) pairs not applicable and marked")

# ------------------------------------------------------------------ analysis
def load_mc(run_dir):
    """Read a multiple-choice run's examples.jsonl, with boolean 'correct', dropping rows marked not applicable."""
    df = pd.read_json(run_dir + "/examples.jsonl", lines=True)
    df["correct"] = df["correct"].astype(bool)
    if "applicable" in df: df = df[df.applicable.fillna(True).astype(bool)].copy()
    return df

def _chance(g):
    return float((1.0 / g.n_options).mean())

def mc_cell_table(df, by=("dataset",)):
    """Accuracy, Wilson CI and letter shares (predicted and gold) per dataset and cell."""
    rows = []
    for key, g in df.groupby(list(by) + ["cell"]):
        k, n = int(g.correct.sum()), len(g); lo, hi = wilson(k, n); cell = key[-1]
        letter_share = g.pred.value_counts(normalize=True)
        gold_share = g.gold.value_counts(normalize=True)
        rows.append(dict(**dict(zip(by, key[:-1])), experiment=experiment_of(cell), cell=cell, n=n, acc=k / n, ci_lo=lo, ci_hi=hi,
                         chance=_chance(g), majority_letter_floor=float(gold_share.max()),
                         top_pred_letter=letter_share.index[0], top_pred_share=float(letter_share.iloc[0]),
                         mean_conf=g.conf.mean(), option_mass=g.mass.mean(),
                         added_option_rate=g.picked_added_option.mean() if "picked_added_option" in g else np.nan))
    return pd.DataFrame(rows)

def mc_compare(df, baseline=BASELINE, by=("dataset",)):
    """Paired comparison of every cell with the baseline cell on the same items (accuracy change, discordant counts, McNemar)."""
    rows = []
    for key, g in df.groupby(list(by)):
        base = g[g.cell == baseline].set_index("item_id")
        for cell, h in g.groupby("cell"):
            if cell == baseline: continue
            h = h.set_index("item_id"); common = base.index.intersection(h.index)
            if len(common) == 0: continue
            b, o = base.loc[common], h.loc[common]
            x, y, p = mcnemar(b.correct.values, o.correct.values)
            same_text = (b.pred_orig_idx.values == o.pred_orig_idx.values)
            rows.append(dict(**dict(zip(by, key if isinstance(key, tuple) else (key,))), experiment=experiment_of(cell), cell=cell, n=len(common),
                             acc_base=b.correct.mean(), acc_cell=o.correct.mean(), change_points=100 * (o.correct.mean() - b.correct.mean()),
                             only_base_right=x, only_cell_right=y, p=p, same_option_chosen=float(same_text.mean())))
    return pd.DataFrame(rows)

def stability_table(df, img="real", modes=ORDER_MODES):
    """Same options in different orders. consistent = chose the same option text every time."""
    cells = [cell_id(img, "orig", m, "base") for m in modes]
    d = df[df.cell.isin(cells)]
    rows = []
    for ds, g in d.groupby("dataset"):
        piv_c = g.pivot(index="item_id", columns="cell", values="correct").dropna()
        piv_p = g.pivot(index="item_id", columns="cell", values="pred_orig_idx").loc[piv_c.index]
        same = (piv_p.nunique(axis=1) == 1)
        rows.append(dict(dataset=ds, n=len(piv_c), consistent_choice=same.mean(), acc_orig=piv_c[cells[0]].mean(),
                         acc_all_orders_right=piv_c.all(axis=1).mean(), acc_any_order_right=piv_c.any(axis=1).mean(),
                         acc_mean_over_orders=piv_c.values.mean(),
                         right_in_some_wrong_in_others=(piv_c.any(axis=1) & ~piv_c.all(axis=1)).mean()))
    return pd.DataFrame(rows)

def letter_bias(df, cell):
    """Share of each predicted letter next to the share of each gold letter, per dataset, for one cell."""
    g = df[df.cell == cell]
    out = pd.DataFrame({"pred_share": g.groupby("dataset").pred.value_counts(normalize=True),
                        "gold_share": g.groupby("dataset").gold.value_counts(normalize=True)}).fillna(0).round(3)
    return out.unstack(0)

def item_groups(df):
    """One row per item; boolean columns per condition, then behaviour group."""
    need = {"R": BASELINE, "N": cell_id("noimage", "orig", "orig", "text"), "B": cell_id("black", "orig", "orig", "base"),
            "MW": cell_id("mismatch", "wrong", "orig", "base"), "OO": cell_id("noimage", "none", "orig", "text")}
    p = {k: df[df.cell == c].set_index("item_id").correct for k, c in need.items()}
    first = df.drop_duplicates("item_id").set_index("item_id")
    t = pd.DataFrame(p).dropna(subset=["R"]); t["dataset"] = first.dataset.reindex(t.index)
    for k in ["N", "B", "MW", "OO"]:
        if k not in t: t[k] = np.nan
    def grp(r):
        """Assign an item to its group by correctness with the real image, with no image and with a black image."""
        no_img = bool(r.N) if pd.notna(r.N) else False
        blk = bool(r.B) if pd.notna(r.B) else False
        if r.R and not no_img and not blk: return "needs the image"
        if r.R and (no_img or blk): return "right, but also right without image"
        if (not r.R) and (no_img or blk): return "wrong with image, right without"
        return "wrong in all three"
    t["group"] = t.apply(grp, axis=1)
    return t

def breakdown(df, col, cells, min_n=8):
    """Accuracy by a metadata column (modality, question type...) for several cells side by side."""
    d = df[df.cell.isin(cells)]
    t = d.groupby([col, "cell"]).correct.agg(["mean", "size"]).reset_index()
    piv = t.pivot(index=col, columns="cell", values="mean"); n = t.groupby(col)["size"].max()
    piv["n"] = n; return piv[piv.n >= min_n].sort_values(cells[0], ascending=False)

def format_mc(r):
    """Format one multiple-choice row (question, options with gold and model marks, confidence) for printing."""
    opts = "\n".join(f"   {LETTERS[i]}. {t}" + ("   <- gold" if LETTERS[i] == r["gold"] else "") + ("   <- model" if LETTERS[i] == r["pred"] else "")
                     for i, t in enumerate(r["options_shown"]))
    return (f"[{r['item_id']}] {r['cell']}\nQ shown: {r['question_shown']}\n{opts}\n"
            f"Expected: {r['gold']}, Extracted: {r['pred']} (confidence {r['conf']:.2f})\nCorrect: {r['correct']}\n" + "-" * 20)

def print_mc(df, cell, n=6, dataset=None, only_wrong=False, seed=0):
    """Print up to n seeded example rows of one multiple-choice cell."""
    g = df[df.cell == cell]
    if dataset: g = g[g.dataset == dataset]
    if only_wrong: g = g[~g.correct]
    for _, r in g.sample(min(n, len(g)), random_state=seed).iterrows(): print(format_mc(r))

def print_mc_flips(df, cell_a, cell_b, dataset=None, n=6, seed=0):
    """Print items whose chosen option (by original option index) differs between two cells."""
    a = df[df.cell == cell_a].set_index("item_id"); b = df[df.cell == cell_b].set_index("item_id")
    if dataset: a = a[a.dataset == dataset]
    common = a.index.intersection(b.index); flips = [i for i in common if a.loc[i, "pred_orig_idx"] != b.loc[i, "pred_orig_idx"]]
    print(f"{len(flips)} of {len(common)} items choose a different option between\n  A: {cell_a}\n  B: {cell_b}\n")
    random.Random(seed).shuffle(flips)
    for i in flips[:n]:
        print(f"[{i}] Q: {a.loc[i, 'question']} | gold text: {a.loc[i, 'gold_text']}")
        print(f"   A chose: {a.loc[i, 'pred_text']!r} (conf {a.loc[i, 'conf']:.2f}, correct={a.loc[i, 'correct']})")
        print(f"   B chose: {b.loc[i, 'pred_text']!r} (conf {b.loc[i, 'conf']:.2f}, correct={b.loc[i, 'correct']})")
        print("-" * 20)

def parse_reason_answer(text, n_opts):
    """Extract the last 'Answer: X' letter from a free-text reasoning answer, or None if absent or out of range."""
    m = re.findall(r"answer\s*[:\-]?\s*\(?([A-E])\b", text, flags=re.I)
    if m and LETTERS.index(m[-1].upper()) < n_opts: return m[-1].upper()
    return None

# ------------------------------------------------------------------ card body for MC items (options with markers)
def mc_body(r):
    """Short text body (options with gold and model marks, confidence) used under example images in galleries."""
    opts = "\n".join(f"{LETTERS[i]}. {t}" + ("  [gold]" if LETTERS[i] == r["gold"] else "") + ("  [model]" if LETTERS[i] == r["pred"] else "")
                     for i, t in enumerate(r["options_shown"]))
    return f"{opts}\nExpected {r['gold']}, got {r['pred']} (conf {r['conf']:.2f})\n{'CORRECT' if r['correct'] else 'WRONG'}"
