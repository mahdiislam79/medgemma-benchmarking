# exp_utils.py: Core yes/no audit: image perturbations, prompts, cell grid, first-token scoring, per-row logger.
# Used by: every notebook.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""Shared helpers for the MedGemma ablation experiments.
Saved on Drive as exp_utils.py so every notebook can do:  sys.path.append(BASE_DIR); from exp_utils import *
Contents: image perturbations, prompt variants, ablation cells, per-example logger (RunLog), experiment diary,
statistics (Wilson, McNemar), analysis tables, and example viewers.
"""
import os, json, time, platform, datetime, math, hashlib, random
import numpy as np, pandas as pd
from PIL import Image, ImageFilter
from scipy.stats import binomtest

# ------------------------------------------------------------------ image conditions
# mismatch = partner draw 1, mismatch2 / mismatch3 = further prespecified partner draws (different partner image per draw)
IMAGE_CONDS = ["real", "noimage", "black", "white", "noise", "blur", "shuffle", "hflip", "mismatch", "mismatch2", "mismatch3"]

def _seed(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)

def perturb_image(img, cond, key="", other=None):
    """Image to show for a condition. 'noimage' returns None (no image given to the model at all).
    'mismatch' returns `other` (an image from a different case). Everything else is derived from `img`."""
    if cond == "noimage":
        return None
    img = img.convert("RGB"); w, h = img.size
    if cond == "real":
        return img
    if cond.startswith("mismatch"):
        if other is None: raise ValueError("mismatch needs `other`")
        return other.convert("RGB")
    if cond == "black":
        return Image.new("RGB", (w, h), (0, 0, 0))
    if cond == "white":
        return Image.new("RGB", (w, h), (255, 255, 255))
    if cond == "noise":     # uniform random pixels, different for every item but reproducible
        rng = np.random.RandomState(_seed("noise", key))
        return Image.fromarray(rng.randint(0, 256, (h, w, 3), dtype=np.uint8))
    if cond == "blur":      # heavy blur: coarse shapes stay, details go
        return img.filter(ImageFilter.GaussianBlur(radius=max(w, h) / 20))
    if cond == "hflip":     # left-right mirror image (same content, laterality swapped)
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    if cond == "shuffle":   # 4x4 tiles in random order: same pixels, anatomy scrambled
        g = 4; tw, th = w // g, h // g
        tiles = [img.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)) for r in range(g) for c in range(g)]
        order = np.random.RandomState(_seed("shuffle", key)).permutation(len(tiles))
        out = img.copy()
        for i, j in enumerate(order):
            r, c = divmod(i, g); out.paste(tiles[j], (c * tw, r * th))
        return out
    raise ValueError("unknown image condition: " + cond)

# ------------------------------------------------------------------ prompts
HIDDEN_Q = "(The question is not shown. Give your best guess.)"
_BASE_TEXT = "Look at this medical image and answer the question with only Yes or No.\nQuestion: {q}"
PROMPTS = {
    "base":    dict(system="You are an expert radiologist.", text=_BASE_TEXT, options=["Yes", "No"]),
    "norole":  dict(system=None, text=_BASE_TEXT, options=["Yes", "No"]),
    "plain":   dict(system=None, text="{q}\nAnswer Yes or No.", options=["Yes", "No"]),
    "imgfirst": dict(system="You are an expert radiologist.", text=_BASE_TEXT, options=["Yes", "No"], image_first=True),   # image placed before the question
    "abstain": dict(system="You are an expert radiologist.",
                    text=("Look at this medical image and answer the question. Reply with exactly one word: "
                          "Yes, No, or Cannot (use Cannot if the image does not show what is needed to answer).\nQuestion: {q}"),
                    options=["Yes", "No", "Cannot"]),
}

# ------------------------------------------------------------------ ablation cells
def cell_id(image, question, prompt):
    """Build the yes/no cell name 'img=<image>|q=<question>|p=<prompt>'."""
    return f"img={image}|q={question}|p={prompt}"

def parse_cell(cell):
    """Split a yes/no cell name into (image, question, prompt)."""
    d = dict(x.split("=", 1) for x in cell.split("|"))
    return d["img"], d["q"], d["p"]

BASELINE = cell_id("real", "orig", "base")

def build_cells(image_conds=IMAGE_CONDS, prompt_variants=("norole", "plain", "abstain", "imgfirst"), prompt_images=("real", "black", "mismatch")):
    """One-factor-at-a-time design. q = question shown: orig | wrong (another item's) | none (hidden)."""
    cells = [(im, "orig", "base") for im in image_conds]                                   # E1 image ablation
    cells += [("real", "wrong", "base"), ("real", "none", "base")]                          # E2 question ablation
    cells += [("mismatch", "wrong", "base"), ("black", "none", "base"), ("mismatch", "none", "base")]   # E3 joint
    for p in prompt_variants:                                                               # E4 prompt wording
        cells += [(im, "orig", p) for im in prompt_images]
    out = []
    for c in cells:
        if c not in out: out.append(c)
    return [cell_id(*c) for c in out]

def experiment_of(cell):
    """Name the experiment family (E1 image, E2 question, E3 joint, E4 prompt) that a yes/no cell belongs to."""
    im, q, p = parse_cell(cell)
    if q == "orig" and p == "base": return "E1 image ablation"
    if im == "real" and p == "base": return "E2 question ablation"
    if p == "base": return "E3 wrong question + wrong image"
    return "E4 prompt wording"

# ------------------------------------------------------------------ logging
def now():
    """Current local time as 'YYYY-MM-DD HH:MM:SS' (used in logs and provenance)."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)

def _versions():
    v = {}
    for name in ("torch", "transformers", "datasets", "numpy", "pandas"):
        try: v[name] = __import__(name).__version__
        except Exception: v[name] = "?"
    try:
        import torch
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:
        v["gpu"] = "?"
    return v

class RunLog:
    """One run = one folder  <base_dir>/runs/<run_name>/  with
         config.json      settings + library versions + every session start (resumes are recorded)
         examples.jsonl   one line per (model, item, cell): prompt, outputs, probabilities, correctness
       Re-running the same run_name resumes: finished (model, item, cell) triples are skipped."""
    def __init__(self, base_dir, run_name, config):
        self.base_dir, self.run_name = base_dir, run_name
        self.dir = os.path.join(base_dir, "runs", run_name); os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "examples.jsonl")
        cfg_path = os.path.join(self.dir, "config.json")
        sessions = json.load(open(cfg_path)).get("sessions", []) if os.path.exists(cfg_path) else []
        sessions.append(dict(start=now(), python=platform.python_version(), **_versions()))
        json.dump(dict(run_name=run_name, config=config, sessions=sessions), open(cfg_path, "w"), indent=2, default=_json_default)
        self.done = set()
        if os.path.exists(self.path):
            for line in open(self.path):
                r = json.loads(line); self.done.add((r["model"], r["item_id"], r["cell"]))
        self._f = None
    def is_done(self, model, item_id, cell):
        """True if this (model, item, cell) row is already in the log (used to skip finished work on restart)."""
        return (model, item_id, cell) in self.done
    def write(self, row):
        """Append one row to examples.jsonl, flush it, and mark it done."""
        if self._f is None: self._f = open(self.path, "a")
        self._f.write(json.dumps(row, default=_json_default) + "\n"); self._f.flush()
        self.done.add((row["model"], row["item_id"], row["cell"]))
    def write_failure(self, model, item_id, cell, error):
        """A (model, item, cell) that raised an error. Kept in failures.jsonl so the completion matrix can show it as 'failed'."""
        with open(os.path.join(self.dir, "failures.jsonl"), "a") as f:
            f.write(json.dumps(dict(time=now(), model=model, item_id=item_id, cell=cell, error=str(error)[:300])) + "\n")
    def close(self):
        """Close the log file."""
        if self._f: self._f.close(); self._f = None
    def load(self):
        """Read this run's examples.jsonl (see load_examples)."""
        return load_examples(self.dir)

def load_examples(run_dir):
    """Read a run's examples.jsonl into a DataFrame with a boolean 'correct' column."""
    df = pd.read_json(os.path.join(run_dir, "examples.jsonl"), lines=True)
    df["correct"] = df["correct"].astype(bool)
    return df

def diary_add(base_dir, title, what="", settings=None, result="", decision="", run_name=""):
    """Append one entry to <base_dir>/DIARY.md (the lab notebook across all experiments)."""
    p = os.path.join(base_dir, "DIARY.md"); new = not os.path.exists(p)
    with open(p, "a") as f:
        if new: f.write("# Experiment diary\n\n")
        f.write(f"## {now()} | {title}\n")
        if run_name: f.write(f"- run: `{run_name}`\n")
        if what: f.write(f"- what: {what}\n")
        if settings: f.write("- settings: " + ", ".join(f"{k}={v}" for k, v in settings.items()) + "\n")
        if result: f.write(f"- result: {result}\n")
        if decision: f.write(f"- decision / next: {decision}\n")
        f.write("\n")

# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.96):
    """Wilson score interval (lo, hi) for k successes out of n at the given z (default 95%)."""
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h

def mcnemar(a, b):
    """Exact McNemar on two paired boolean arrays. Returns (only_a_right, only_b_right, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    return x, y, (binomtest(x, x + y, 0.5).pvalue if x + y > 0 else 1.0)

def floor_of(df):
    """Accuracy of always giving the most common correct answer (works for yes/no and for letters)."""
    share = df.drop_duplicates("item_id").gold.value_counts(normalize=True)
    return float(share.max())

# ------------------------------------------------------------------ analysis tables
def cell_table(df, split="test"):
    """Accuracy, Wilson CI and answer shares for every (model, cell) of one split."""
    rows = []
    for (model, cell), g in df[df.split == split].groupby(["model", "cell"]):
        k, n = int(g.correct.sum()), len(g); lo, hi = wilson(k, n)
        vc = g.pred.value_counts(normalize=True)
        rows.append(dict(model=model, experiment=experiment_of(cell), cell=cell, n=n, acc=k / n, ci_lo=lo, ci_hi=hi,
                         floor=floor_of(g), most_common_answer=vc.index[0], its_share=float(vc.iloc[0]), mean_conf=g.conf.mean(),
                         abstain_rate=(g["abstain"].mean() if "abstain" in g and g["abstain"].notna().any() else float("nan"))))
    return pd.DataFrame(rows)

def compare_to_baseline(df, baseline=BASELINE, split="test"):
    """Every cell against the baseline cell, paired by item: accuracy change, McNemar p, and flip rate
    (share of items whose answer differs from the baseline answer)."""
    rows = []
    for model, g in df[df.split == split].groupby("model"):
        base = g[g.cell == baseline].set_index("item_id")
        for cell, h in g.groupby("cell"):
            if cell == baseline: continue
            h = h.set_index("item_id"); common = base.index.intersection(h.index)
            if len(common) == 0: continue
            b, o = base.loc[common], h.loc[common]
            x, y, p = mcnemar(b.correct.values, o.correct.values)
            rows.append(dict(model=model, experiment=experiment_of(cell), cell=cell, n=len(common),
                             acc_base=b.correct.mean(), acc_cell=o.correct.mean(),
                             change_points=100 * (o.correct.mean() - b.correct.mean()),
                             only_base_right=x, only_cell_right=y, p=p,
                             flip_rate=float((b.pred.values != o.pred.values).mean())))
    return pd.DataFrame(rows)

def exposure_table(df, cells):
    """Accuracy on test items whose near-duplicate is in the training split ('exposed') vs not."""
    rows = []
    t = df[(df.split == "test") & df.cell.isin(cells)]
    for (model, cell, ex), g in t.groupby(["model", "cell", "exposed"]):
        k, n = int(g.correct.sum()), len(g); lo, hi = wilson(k, n)
        rows.append(dict(model=model, cell=cell, exposed=bool(ex), n=n, acc=k / n, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ looking at examples
def format_example(r):
    """Format one recorded row (question shown, gold, prediction, confidence) for printing."""
    ab = ", would abstain" if (r.get("abstain") == True) else ""
    return (f"[{r['item_id']}] {r['cell']}\n"
            f"Q shown: {r['question_shown']}\n"
            f"Expected: {r['gold']}, Predicted: {r['pred']} (confidence {r['conf']:.2f}{ab})\n"
            f"Correct: {r['correct']}\n" + "-" * 20)

def print_examples(df, cell, n=10, model=None, only_wrong=False, split="test", seed=0):
    """Print up to n seeded example rows of one cell, optionally only one model or only wrong answers."""
    g = df[(df.cell == cell) & (df.split == split)]
    if model: g = g[g.model == model]
    if only_wrong: g = g[~g.correct]
    g = g.sample(min(n, len(g)), random_state=seed) if len(g) else g
    for _, r in g.iterrows(): print(format_example(r))

def print_flips(df, cell_a, cell_b, model, n=10, split="test", seed=0):
    """Items where the answer differs between two cells, side by side."""
    a = df[(df.cell == cell_a) & (df.model == model) & (df.split == split)].set_index("item_id")
    b = df[(df.cell == cell_b) & (df.model == model) & (df.split == split)].set_index("item_id")
    common = a.index.intersection(b.index); flips = [i for i in common if a.loc[i, "pred"] != b.loc[i, "pred"]]
    print(f"{len(flips)} of {len(common)} answers differ between\n  A: {cell_a}\n  B: {cell_b}\n")
    random.Random(seed).shuffle(flips)
    for i in flips[:n]:
        print(f"[{i}] Q: {a.loc[i, 'question_shown']}  | gold: {a.loc[i, 'gold']}")
        print(f"   A -> {a.loc[i, 'pred']} (conf {a.loc[i, 'conf']:.2f}, correct={a.loc[i, 'correct']})")
        print(f"   B -> {b.loc[i, 'pred']} (conf {b.loc[i, 'conf']:.2f}, correct={b.loc[i, 'correct']})")
        print("-" * 20)

def gallery(df, item_ids, cells, image_fn, model, out=None):
    """Rows = items, columns = cells. image_fn(item_id, cell) -> PIL image or None (no image)."""
    import matplotlib.pyplot as plt, textwrap
    fig, axes = plt.subplots(len(item_ids), len(cells), figsize=(2.6 * len(cells), 3.2 * len(item_ids)), squeeze=False)
    for i, it in enumerate(item_ids):
        for j, c in enumerate(cells):
            ax = axes[i][j]; ax.axis("off")
            im = image_fn(it, c)
            if im is None: ax.text(0.5, 0.5, "(no image)", ha="center", va="center")
            else: ax.imshow(im)
            r = df[(df.item_id == it) & (df.cell == c) & (df.model == model)]
            if len(r):
                r = r.iloc[0]
                ax.set_title(f"{textwrap.fill(c.replace('|', ' '), 28)}\n{r['pred']} ({r['conf']:.2f}) {'OK' if r['correct'] else 'WRONG'}", fontsize=6.5)
        q = df[df.item_id == it].iloc[0]
        axes[i][0].text(0, -0.08, textwrap.shorten(f"{it} | Q: {q['question']} | gold: {q['gold']}", 110), transform=axes[i][0].transAxes, fontsize=7, va="top")
    plt.tight_layout()
    if out: plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.show()

# ------------------------------------------------------------------ model scoring + generic runner (needs torch; imported lazily)
def build_scorer(processor, model):
    """score(image_or_None, system_or_None, text, options) -> dict(probs, mass, top5, margin)
    probs = first-token probability of each option, renormalised over the options; mass = share of all next-token
    probability that lies on the options (low mass = model wanted to say something else)."""
    import torch
    tok = processor.tokenizer
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    ids = {o: sorted({first(o), first(o.lower())}) for o in ["Yes", "No", "Cannot", "A", "B", "C", "D", "E"]}

    @torch.inference_mode()
    def score(image, system, text, options, image_first=False):
        """First-token scoring: next-token probabilities after the prompt, renormalized over the valid answers."""
        content = [{"type": "text", "text": text}]
        if image is not None: content.insert(0, {"type": "image", "image": image}) if image_first else content.append({"type": "image", "image": image})
        messages = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt").to(model.device, dtype=torch.bfloat16)
        lp = torch.log_softmax(model(**inputs).logits[0, -1].float(), -1)
        per = {o: torch.logsumexp(lp[ids[o]], 0) for o in options}
        stack = torch.stack([per[o] for o in options]); norm = torch.softmax(stack, 0)
        top = torch.topk(lp, 5)
        top5 = [(tok.decode([int(i)]), round(float(v.exp()), 4)) for v, i in zip(top.values, top.indices)]
        return dict(probs={o: float(p) for o, p in zip(options, norm)}, mass=float(torch.logsumexp(stack, 0).exp()), top5=top5,
                    margin=(float(per["Yes"] - per["No"]) if "Yes" in per and "No" in per else None))
    return score

def generate_text(processor, model, image, system, text, max_new_tokens=100, image_first=False):
    """Greedy-generate text for one input (system message, text, optional image before or after the text)."""
    import torch
    content = [{"type": "text", "text": text}]
    if image is not None: content.insert(0, {"type": "image", "image": image}) if image_first else content.append({"type": "image", "image": image})
    messages = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def run_cells(run, model_name, score, items, cells, get_img, get_other_img, get_wrong_q, prompts=PROMPTS, progress=True):
    """Run every (item x cell) not yet logged. `items` = list of dicts with item_id, split, question, gold, exposed.
       get_img(item)->PIL  get_other_img(item, draw)->(PIL, source_item_id)  get_wrong_q(item)->str (another item's question).
       A failed pass is written to failures.jsonl (status 'failed' in the completion matrix) and the run continues."""
    todo = [(it, c) for it in items for c in cells if not run.is_done(model_name, it["item_id"], c)]
    print(f"{model_name}: {len(todo)} to do, {len(run.done)} already logged")
    it_iter = todo
    if progress:
        from tqdm.auto import tqdm; it_iter = tqdm(todo, desc=model_name)
    for it, cell in it_iter:
        im_c, q_c, p_c = parse_cell(cell); P = prompts[p_c]
        is_mm = im_c.startswith("mismatch"); draw = (int(im_c[8:] or 1) - 1) if is_mm else 0
        try:
            if is_mm: img, src = get_other_img(it, draw)
            else: img, src = get_img(it), it["item_id"]
        except Exception as e:
            run.write_failure(model_name, it["item_id"], cell, "image: " + repr(e)); continue
        shown = img if is_mm else perturb_image(img, im_c, key=it["item_id"])
        q_shown = {"orig": it["question"], "wrong": get_wrong_q(it) if q_c == "wrong" else None, "none": HIDDEN_Q}[q_c]
        text = P["text"].format(q=q_shown); t0 = time.time()
        try:
            o = score(shown, P["system"], text, P["options"], image_first=P.get("image_first", False))
        except Exception as e:
            run.write_failure(model_name, it["item_id"], cell, repr(e))
            try:
                import torch; torch.cuda.empty_cache()
            except Exception: pass
            continue
        pred = max(o["probs"], key=o["probs"].get).lower()
        run.write(dict(model=model_name, split=it["split"], item_id=it["item_id"], cell=cell, img=im_c, q_mode=q_c, prompt_id=p_c,
                       exposed=bool(it.get("exposed", False)), question=it["question"], question_shown=q_shown, gold=it["gold"],
                       image_draw=draw, image_first=bool(P.get("image_first", False)), image_from=src, system=P["system"], prompt_text=text, pred=pred, conf=o["probs"][pred.capitalize()],
                       probs=o["probs"], mass=o["mass"], margin=o["margin"], top5=o["top5"],
                       abstain=(pred == "cannot") if "Cannot" in P["options"] else None,
                       correct=bool(pred == it["gold"]), seconds=round(time.time() - t0, 3)))
    run.close()

# ------------------------------------------------------------------ card viewers: question + image + answer together
def _wrap(s, w): 
    import textwrap
    return "\n".join(textwrap.fill(p, w) for p in str(s).split("\n"))

def default_body(r):
    """Short text body (gold, prediction, confidence, correct) used under example images in galleries."""
    ab = " (abstains)" if r.get("abstain") == True else ""
    return f"Expected: {r['gold']}\nPredicted: {r['pred']}{ab}   conf {r['conf']:.2f}\n{'CORRECT' if r['correct'] else 'WRONG'}"

def _card(ax_img, ax_txt, img, title, body, ok, wrap=38, fs=8.5):
    ax_img.axis("off"); ax_txt.axis("off")
    if img is None: ax_img.text(0.5, 0.5, "(no image shown)", ha="center", va="center", fontsize=9)
    else: ax_img.imshow(img)
    ax_img.set_title(_wrap(title, wrap), fontsize=fs, loc="left")
    color = {True: "#1b7a3d", False: "#b3261e", None: "#333333"}[ok]
    ax_txt.text(0, 1, _wrap(body, wrap + 8), fontsize=fs, va="top", family="monospace", color=color, transform=ax_txt.transAxes)

def show_item(df, item_id, cells, image_fn, model=None, body_fn=default_body, col_w=3.6):
    """One big figure for one item: the question at the top, then one column per cell with the exact image the model saw
    and its answer underneath. Use it to compare conditions (real / black / mismatch / wrong question ...) on the same item."""
    import matplotlib.pyplot as plt
    g = df[df.item_id == item_id]
    if model: g = g[g.model == model]
    cols = [c for c in cells if len(g[g.cell == c])]
    fig, axes = plt.subplots(2, len(cols), figsize=(col_w * len(cols), 6.2), gridspec_kw=dict(height_ratios=[3, 2]), squeeze=False)
    r0 = g.iloc[0]
    fig.suptitle(f"{item_id} | original question: {r0['question']} | gold: {r0['gold']}", fontsize=10, x=0.01, ha="left")
    for j, c in enumerate(cols):
        r = g[g.cell == c].iloc[0]
        im_c, q_c = c.split("|")[0].replace("img=", ""), c.split("|")[1].replace("q=", "")
        title = f"{c}" + (f"\nquestion shown: {r['question_shown']}" if q_c != "orig" else "")
        _card(axes[0][j], axes[1][j], image_fn(item_id, c), title, body_fn(r), bool(r["correct"]))
    plt.tight_layout(); plt.show()

def show_cards(df, cell, image_fn, n=6, model=None, only_wrong=False, only_right=False, split="test", seed=0, cols=3, body_fn=default_body):
    """Grid of cards for one cell: each card = image, question above it, expected/predicted/correct below it."""
    import matplotlib.pyplot as plt
    g = df[(df.cell == cell)]
    if "split" in g: g = g[g.split == split]
    if model: g = g[g.model == model]
    if only_wrong: g = g[~g.correct]
    if only_right: g = g[g.correct]
    g = g.sample(min(n, len(g)), random_state=seed) if len(g) else g
    rows = max(1, -(-len(g) // cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(4.4 * cols, 5.2 * rows), gridspec_kw=dict(height_ratios=[3, 2] * rows), squeeze=False)
    for ax in axes.ravel(): ax.axis("off")
    for k, (_, r) in enumerate(g.iterrows()):
        i, j = divmod(k, cols)
        qs = r["question_shown"]
        _card(axes[2 * i][j], axes[2 * i + 1][j], image_fn(r["item_id"], cell), f"[{r['item_id']}] Q: {qs}", body_fn(r), bool(r["correct"]), wrap=42)
    fig.suptitle(cell, fontsize=11, x=0.01, ha="left"); plt.tight_layout(); plt.show()

def show_flips_cards(df, cell_a, cell_b, image_fn, model=None, n=4, split="test", seed=0, body_fn=default_body):
    """Items whose answer differs between two cells, each shown as one figure with both cells side by side."""
    a = df[(df.cell == cell_a) & (df.split == split)]; b = df[(df.cell == cell_b) & (df.split == split)]
    if model: a, b = a[a.model == model], b[b.model == model]
    a, b = a.set_index("item_id"), b.set_index("item_id"); common = a.index.intersection(b.index)
    pcol = "pred_orig_idx" if "pred_orig_idx" in a else "pred"
    flips = [i for i in common if a.loc[i, pcol] != b.loc[i, pcol]]
    print(f"{len(flips)} of {len(common)} items change answer between\n  A: {cell_a}\n  B: {cell_b}")
    random.Random(seed).shuffle(flips)
    for i in flips[:n]: show_item(df, i, [cell_a, cell_b], image_fn, model=model, body_fn=body_fn, col_w=5.5)

def show_reasons(rs, image_fn, n_items=6, start=0, conds=("real", "black", "mismatch"), body_chars=46):
    """rs: DataFrame with item_id, img (condition), question, gold, output (+ optional correct, parsed, options).
    One figure per item: columns = image conditions, image on top, the model's explanation underneath."""
    import matplotlib.pyplot as plt
    ids = list(dict.fromkeys(rs.item_id))[start:start + n_items]
    for iid in ids:
        g = rs[rs.item_id == iid]; r0 = g.iloc[0]
        cs = [c for c in conds if len(g[g.img == c])]
        fig, axes = plt.subplots(2, len(cs), figsize=(4.8 * len(cs), 6.6), gridspec_kw=dict(height_ratios=[3, 2.4]), squeeze=False)
        opts = ("\noptions: " + " | ".join(f"{'ABCDE'[i]}. {t}" for i, t in enumerate(r0["options"]))) if "options" in g and isinstance(r0.get("options"), list) else ""
        fig.suptitle(_wrap(f"{iid} | Q: {r0['question']} | gold: {r0['gold']}{opts}", 150), fontsize=10, x=0.01, ha="left")
        for j, c in enumerate(cs):
            r = g[g.img == c].iloc[0]
            if "correct" in r and pd.notna(r["correct"]): ok = bool(r["correct"])
            else: ok = str(r["output"]).strip().lower().startswith(str(r["gold"]).lower())
            tag = {"real": "REAL image", "black": "BLACK image (no information)", "mismatch": "MISMATCHED image (another patient)"}.get(c, c)
            _card(axes[0][j], axes[1][j], image_fn(iid, c), tag, f"{'CORRECT' if ok else 'WRONG'}\n{r['output']}", ok, wrap=body_chars - 6)
        plt.tight_layout(); plt.show()
