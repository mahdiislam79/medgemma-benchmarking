# repro_utils.py: Reproduction helpers for SLAKE and MedXpertQA: dataset loaders, report-protocol prompts, answer parsing, SLAKE metrics.
# Used by: reproduction and later SLAKE/MedXpertQA notebooks.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""Week-5 reproduction helpers for SLAKE and MedXpertQA-MM (needs exp_utils.py, audit_utils.py, week4_utils.py in the same folder).

What is new compared with the audit helpers (nothing in those files is changed):
  * messages with 0..n images, optional labels ("Figure A") and either layout (image first / question first)
  * a first-token scorer and a greedy generator that take ready-made messages (so several images work)
  * "Final Answer:" parsing, answer normalisation, token F1 / recall
  * dataset loaders that record the Hugging Face commit, a zip image reader, deterministic partner images
  * resumable runners that refuse to mix protocols, completion records, and the week-5 tables

All decoding is greedy (do_sample=False). Every pass is written as one JSON line immediately (Colab disconnects).
"""
import os, re, io, json, time, string, zipfile, hashlib, functools
from collections import Counter
import numpy as np, pandas as pd
from PIL import Image

from exp_utils import RunLog, perturb_image, wilson, mcnemar, now, _json_default, _seed, _versions
from audit_utils import cluster_boot_diff, holm_adjust, save_json, sha256_pixels

LETTERS = "ABCDE"

# ================================================================== protocol identity
def protocol_hash(obj):
    """Short hash of everything that defines the protocol (prompts, cells, settings). Stored in config.json and in every row."""
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:16]

def assert_same_protocol(run_dir, phash):
    """A run folder belongs to ONE protocol. If config.json holds another protocol hash, stop: use a new RUN_NAME instead."""
    p = os.path.join(run_dir, "config.json")
    if not os.path.exists(p): return True
    old = json.load(open(p)).get("config", {}).get("protocol_hash")
    if old is not None and old != phash:
        raise RuntimeError(f"{run_dir} was recorded with protocol {old}, the notebook now defines {phash}. "
                           "Something in the prompts / cells / settings changed. Use a NEW RUN_NAME; never mix protocols in one run.")
    return True

def is_medgemma(model_name):
    """True if the model name is a MedGemma checkpoint (used to choose model-specific prompt details)."""
    return "medgemma" in model_name.lower()

def system_for(model_name, paper_system):
    """MedGemma paper, Table A7: the system message is prepended for all models EXCEPT the medical ones (MedGemma)."""
    return None if is_medgemma(model_name) else paper_system

# ================================================================== images
def pad_square(img, size=896, fill=(0, 0, 0)):
    """Pad to a square (centred, black border) and resize to size x size. The paper pads and resizes to 896 x 896;
    the processor alone would stretch non-square images instead."""
    img = img.convert("RGB"); w, h = img.size; s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill); canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)

pad_resize = pad_square          # same name as in the earlier MedXpertQA notebook

class ZipImages:
    """Reads images straight from a downloaded zip. get('xmlab1/source.jpg') or get('MM-0-a.jpeg') finds the member by its tail."""
    def __init__(self, path, cache=256):
        self.path = path; self.z = zipfile.ZipFile(path)
        names = [n for n in self.z.namelist() if not n.endswith("/") and not n.split("/")[-1].startswith(".")]
        self.n_files = len(names)
        self.tail1 = {}; self.tail2 = {}
        for n in names:
            parts = n.split("/")
            self.tail1.setdefault(parts[-1], n)
            if len(parts) >= 2: self.tail2.setdefault("/".join(parts[-2:]), n)
        self._get = functools.lru_cache(maxsize=cache)(self._read)
    def member(self, rel):
        """Path inside the zip archive of a file given by its last one or two path parts."""
        rel = rel.strip("/")
        if rel in self.tail2: return self.tail2[rel]
        if rel in self.tail1: return self.tail1[rel]
        raise KeyError(f"{rel} not found in {os.path.basename(self.path)}")
    def _read(self, rel):
        with self.z.open(self.member(rel)) as f: return Image.open(io.BytesIO(f.read())).convert("RGB")
    def get(self, rel):
        """Load an image from the archive (a copy, so callers can modify it)."""
        return self._get(rel).copy()
    def sha256(self, rel):
        """SHA-256 of a file inside the archive (recorded in manifests)."""
        with self.z.open(self.member(rel)) as f: return hashlib.sha256(f.read()).hexdigest()

def shown_images(images, cond, key, partner_images=None):
    """The images the model sees in a condition. real / black / white / noise / blur / shuffle / hflip act on every image;
    mismatch* shows the partner item's images instead; noimage shows none."""
    if cond == "noimage": return []
    if cond.startswith("mismatch"):
        if partner_images is None: raise ValueError("mismatch needs partner_images")
        return [im.convert("RGB") for im in partner_images]
    return [perturb_image(im, cond, key=f"{key}|{i}") for i, im in enumerate(images)]

# ================================================================== messages
def figure_labels(n, labelled=True):
    # week-6 fix: was LETTERS[i] (LETTERS = "ABCDE", the option letters) -> IndexError for the 24 MedXpertQA items with 6 images
    """Labels 'Figure A', 'Figure B', ... for the images of a multi-image MedXpertQA item (None if unlabelled)."""
    return [f"Figure {string.ascii_uppercase[i] if i < 26 else i + 1}" for i in range(n)] if labelled and n else None

def build_content(imgs, labelled=False):
    """Image part of the user turn: [label_i, image_i, ...]. Kept under the old notebook's name."""
    parts = []
    labels = figure_labels(len(imgs), labelled)
    for i, im in enumerate(imgs):
        if labels: parts.append({"type": "text", "text": labels[i]})
        parts.append({"type": "image", "image": im})
    return parts

def build_messages(images, text, system=None, layout="imgfirst", labelled=False):
    """Chat messages. layout='imgfirst': images (with optional 'Figure A' labels) then the text; 'qfirst': text then images.
    With one image, no labels and the same text this is exactly what exp_utils.build_scorer builds (checked in the notebook)."""
    if layout not in ("imgfirst", "qfirst"): raise ValueError(layout)
    img_parts = build_content(images, labelled); txt = [{"type": "text", "text": text}]
    content = (img_parts + txt) if layout == "imgfirst" else (txt + img_parts)
    return ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + [{"role": "user", "content": content}]

def render_messages(messages):
    """Readable version of the messages (images as <IMAGE>) for logs and for the prompt hash."""
    out = []
    for m in messages:
        parts = [p["text"] if p["type"] == "text" else "<IMAGE>" for p in m["content"]]
        out.append(f"[{m['role']}] " + " | ".join(parts))
    return "\n".join(out)

# ================================================================== model calls (torch imported inside so CPU analysis works without it)
def build_scorer_msgs(processor, model, words=("Yes", "No", "Cannot", "A", "B", "C", "D", "E")):
    """score(messages, options) -> dict(probs, mass, top5). Same maths as exp_utils.build_scorer, but takes ready-made messages."""
    import torch
    tok = processor.tokenizer
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    ids = {o: sorted({first(o), first(o.lower())}) for o in words}

    @torch.inference_mode()
    def score(messages, options):
        """First-token scoring: next-token probabilities after the prompt, renormalized over the valid answers (bfloat16)."""
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt").to(model.device, dtype=torch.bfloat16)
        lp = torch.log_softmax(model(**inputs).logits[0, -1].float(), -1)
        per = {o: torch.logsumexp(lp[ids[o]], 0) for o in options}
        stack = torch.stack([per[o] for o in options]); norm = torch.softmax(stack, 0)
        top = torch.topk(lp, 5)
        return dict(probs={o: float(p) for o, p in zip(options, norm)}, mass=float(torch.logsumexp(stack, 0).exp()),
                    top5=[(tok.decode([int(i)]), round(float(v.exp()), 4)) for v, i in zip(top.values, top.indices)],
                    n_input_tokens=int(inputs["input_ids"].shape[1]))
    return score

def build_generator(processor, model):
    """generate(messages, max_new_tokens) -> dict(text, n_new_tokens, ended, hit_limit, n_input_tokens). Greedy."""
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    for t in ("<end_of_turn>", "<eos>"):
        try:
            tid = processor.tokenizer.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0: eos.add(tid)
        except Exception: pass

    @torch.inference_mode()
    def generate(messages, max_new_tokens):
        """Greedy generation for one input; returns the new text, its token count and whether it ended before the limit."""
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt").to(model.device, dtype=torch.bfloat16)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0][inputs["input_ids"].shape[1]:].tolist()
        ended = any(t in eos for t in new)
        return dict(text=processor.decode(new, skip_special_tokens=True).strip(), n_new_tokens=len(new), ended=ended,
                    hit_limit=(not ended and len(new) >= max_new_tokens), n_input_tokens=int(inputs["input_ids"].shape[1]))
    return generate

# ================================================================== answer parsing and metrics
_FINAL = re.compile(r"final\s*answer\s*[:：]\s*", re.I)

def parse_final_answer(text):
    """Text after the LAST 'Final Answer:' up to the end of that line, without wrapping markdown/quotes. None if absent."""
    m = list(_FINAL.finditer(str(text)))
    if not m: return None
    ans = str(text)[m[-1].end():].strip().split("\n")[0].strip()
    ans = ans.strip("*_`'\" ").rstrip(".").strip()
    return ans

def last_line(text):
    """Last non-empty line of a generated text."""
    lines = [l.strip() for l in str(text).strip().split("\n") if l.strip()]
    return lines[-1] if lines else ""

def extract_answer(text):
    """Primary rule (fixed before any result was seen): the 'Final Answer:' text if present, otherwise the last non-empty line.
    Returns (answer, source) with source in {'final_answer', 'last_line', 'empty'}."""
    a = parse_final_answer(text)
    if a is not None and a != "": return a, "final_answer"
    l = last_line(text)
    return (l, "last_line") if l else ("", "empty")

def parse_final_letter(text, n_opts=5):
    """Letter after 'Final Answer:' e.g. '(C)', 'C', 'C.', '**(C)**'. Returns (letter or None, source)."""
    L = LETTERS[:n_opts]; a = parse_final_answer(text)
    if a is not None:
        m = re.match(r"^\W*\(?\s*([A-Ea-e])\s*\)?(?=\W|$)", a)
        if m and m.group(1).upper() in L: return m.group(1).upper(), "final_answer"
    return None, "none"

def lenient_letter(text, n_opts=5):
    """Fallback used only as a sensitivity check: the last '(X)' or 'answer is X' in the whole text."""
    L = LETTERS[:n_opts]; t = str(text)
    hits = re.findall(r"\(([A-E])\)", t) + re.findall(r"answer\s*(?:is|:)\s*\(?([A-E])\b", t, flags=re.I)
    hits = [h.upper() for h in hits if h.upper() in L]
    return hits[-1] if hits else None

_ARTICLES = re.compile(r"\b(a|an|the)\b")
def normalize_answer(s):
    """lowercase, punctuation -> space, drop articles, collapse spaces (SQuAD-style)."""
    s = str(s).lower()
    s = "".join(" " if ch in string.punctuation else ch for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())

def tokens(s):
    """Normalized answer split into word tokens (lower case, punctuation and articles removed)."""
    return normalize_answer(s).split()

def sp_tokens(tokenizer):
    """Token function for the paper's 'tokenized F1': the model's own SentencePiece tokenizer applied to the normalised answer
    (Med-Gemini, arXiv 2405.03162: 'we used the native Gemini SentencePiece tokenizer'; MedGemma follows Med-Gemini and uses the
    Gemma 3 SentencePiece tokenizer). Pieces are lowercased and the word-boundary marker is dropped from empty pieces."""
    def tok(s):
        """Tokens of a normalized answer from the Gemma SentencePiece tokenizer (Med-Gemini SLAKE metrics)."""
        pieces = tokenizer.tokenize(normalize_answer(s))
        return [p for p in (x.replace("\u2581", "").strip() for x in pieces) if p]
    return tok

def token_f1(pred, gold, tok=None):
    """Token-level F1 between a predicted and a gold answer (Med-Gemini SLAKE metric)."""
    tok = tok or tokens
    p, g = tok(pred), tok(gold)
    if not p or not g: return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0: return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)

def token_recall(pred, gold, tok=None):
    """Share of gold tokens that appear in the prediction (SLAKE open-question recall)."""
    tok = tok or tokens
    p, g = tok(pred), tok(gold)
    if not g: return float(not p)
    return sum((Counter(p) & Counter(g)).values()) / len(g)

def yesno_word(s):
    """Return 'yes' or 'no' if the normalized answer starts with it, else None."""
    t = normalize_answer(s).split()
    return t[0] if t and t[0] in ("yes", "no") else None

def closed_correct(pred, gold):
    """Closed question rule: normalised exact match; for a yes/no gold, the first word yes/no must match."""
    g = normalize_answer(gold)
    if g in ("yes", "no"): return yesno_word(pred) == g
    return normalize_answer(pred) == g

# ================================================================== partners (mismatched images) and wrong questions
def pick_partners(items, n_draws=3, group_key=None, seed=0, need_same=None):
    """Deterministic partner items for mismatch draws: a DIFFERENT image (image_id), distinct across draws,
    preferring the same group (e.g. modality) and the same value of need_same (e.g. number of images). Returns {item_id: [partner ids]}."""
    by_img = {}
    for it in items: by_img.setdefault(it["image_id"], it)       # one representative item per image
    reps = list(by_img.values()); out = {}
    for it in items:
        rng = np.random.RandomState(_seed("partner", seed, it["item_id"]))
        pool = [r for r in reps if r["image_id"] != it["image_id"]]
        def ranked(p):
            """Sort key for partner images: partners that share the required attribute (need_same) come first, then partners from the same group."""
            same_g = (group_key is not None and r_get(p, group_key) == r_get(it, group_key))
            same_n = (need_same is not None and r_get(p, need_same) == r_get(it, need_same))
            return (not same_n, not same_g)
        order = rng.permutation(len(pool)); pool = [pool[i] for i in order]
        pool.sort(key=ranked)                                       # stable: random within each preference level
        picks = [p["item_id"] for p in pool[:n_draws]]
        if len(picks) < n_draws: raise ValueError(f"not enough partner images for {it['item_id']}")
        out[it["item_id"]] = picks
    return out

def r_get(d, k):
    """Get key k from a dict, or attribute k from any other object."""
    return d.get(k) if isinstance(d, dict) else getattr(d, k)

# ================================================================== runners
def read_keys(path):
    """Set of (model, item, cell) keys already written to a JSONL file, so finished rows are skipped on restart."""
    done = set()
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except json.JSONDecodeError: continue          # a line cut by a disconnect: the pass is simply redone
            done.add((r["model"], r["item_id"], r["cell"]))
    return done

def run_ft_cells(run, model_name, score, items, cells, build_fn, phash, limit=None, progress=True):
    """First-token cells. build_fn(item, cell) -> dict(messages, options, gold, meta) or None if inapplicable.
    Pred = option with the highest renormalised first-token probability. Rows go to run/examples.jsonl via RunLog."""
    todo = [(it, c) for it in items for c in cells if not run.is_done(model_name, it["item_id"], c)]
    if limit: todo = todo[:limit]
    print(f"{model_name}: {len(todo)} first-token passes to do, {len(run.done)} already logged")
    it_ = todo
    if progress:
        from tqdm.auto import tqdm; it_ = tqdm(todo, desc=model_name + " first-token")
    for it, cell in it_:
        try:
            b = build_fn(it, cell)
            if b is None: continue
            t0 = time.time(); o = score(b["messages"], b["options"])
        except Exception as e:
            run.write_failure(model_name, it["item_id"], cell, repr(e)); _free(); continue
        pred = max(o["probs"], key=o["probs"].get)
        run.write(dict(model=model_name, split="test", item_id=it["item_id"], cell=cell, protocol_hash=phash,
                       pred=pred, gold=b["gold"], correct=bool(str(pred).lower() == str(b["gold"]).lower()),
                       conf=o["probs"][pred], probs=o["probs"], mass=o["mass"], top5=o["top5"],
                       n_input_tokens=o.get("n_input_tokens"), seconds=round(time.time() - t0, 3), **b.get("meta", {})))
    run.close()

def run_gen_cells(path, model_name, generate, items, cells, build_fn, parse_fn, max_new_tokens, phash, limit=None, progress=True):
    """Greedy-generation cells, resumable, one JSON line per pass in `path`; errors in path + '.failures'.
    build_fn(item, cell) -> dict(messages, gold, meta) or None.  parse_fn(text, item, cell) -> dict of parsed fields (incl. 'correct')."""
    done = read_keys(path)
    todo = [(it, c) for it in items for c in cells if (model_name, it["item_id"], c) not in done]
    if limit: todo = todo[:limit]
    print(f"{model_name}: {len(todo)} generations to do, {len(done)} already logged")
    it_ = todo
    if progress:
        from tqdm.auto import tqdm; it_ = tqdm(todo, desc=model_name + " generate")
    n_fail = 0
    with open(path, "a") as f:
        for it, cell in it_:
            try:
                b = build_fn(it, cell)
                if b is None: continue
                t0 = time.time(); out = generate(b["messages"], max_new_tokens)
            except Exception as e:
                n_fail += 1
                with open(path + ".failures", "a") as ff:
                    ff.write(json.dumps(dict(time=now(), model=model_name, item_id=it["item_id"], cell=cell, error=repr(e)[:300])) + "\n")
                _free(); continue
            parsed = parse_fn(out["text"], it, cell)
            row = dict(model=model_name, split="test", item_id=it["item_id"], cell=cell, protocol_hash=phash, gold=b["gold"],
                       output=out["text"], n_new_tokens=out["n_new_tokens"], ended=out["ended"], hit_limit=out["hit_limit"],
                       n_input_tokens=out.get("n_input_tokens"), max_new_tokens=max_new_tokens,
                       seconds=round(time.time() - t0, 3), **parsed, **b.get("meta", {}))
            f.write(json.dumps(row, default=_json_default) + "\n"); f.flush()
    if n_fail: print(f"WARNING: {n_fail} generations failed for {model_name} (see {path}.failures); re-run the cell to retry them")

def _free():
    try:
        import torch, gc; gc.collect(); torch.cuda.empty_cache()
    except Exception: pass

def load_jsonl(path):
    """Read a JSONL file into a list of dicts, skipping empty or broken lines (empty list if the file is missing)."""
    rows = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line: continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: pass
    df = pd.DataFrame(rows)
    if len(df): df = df.drop_duplicates(["model", "item_id", "cell"], keep="first")
    return df

# ================================================================== completion records
def completion_records(run_dir, models, items, cells_applicable, files=("examples.jsonl", "generated.jsonl")):
    """One row per (model, item, cell): completed / failed / pending / inapplicable (with reason).
    cells_applicable(item) -> {cell: None (applicable) or 'reason it is inapplicable'}."""
    done, failed = set(), {}
    for fn in files:
        done |= read_keys(os.path.join(run_dir, fn))
        for fp in (os.path.join(run_dir, fn + ".failures"), os.path.join(run_dir, "failures.jsonl")):
            if os.path.exists(fp):
                for line in open(fp):
                    try: r = json.loads(line); failed[(r["model"], r["item_id"], r["cell"])] = r.get("error", "")
                    except Exception: pass
    rows = []
    for m in models:
        for it in items:
            for cell, reason in cells_applicable(it).items():
                k = (m, it["item_id"], cell)
                st = "inapplicable" if reason else ("completed" if k in done else ("failed" if k in failed else "pending"))
                rows.append(dict(model=m, item_id=it["item_id"], cell=cell, status=st, reason=reason or failed.get(k, "")))
    return pd.DataFrame(rows)

# ================================================================== statistics helpers
def acc_row(correct):
    """n, accuracy and Wilson 95% CI of a 0/1 vector, as a dict."""
    c = np.asarray(correct, dtype=float); n = len(c); k = int(c.sum())
    lo, hi = wilson(k, n) if n else (np.nan, np.nan)
    return dict(n=n, acc=k / n if n else np.nan, ci_lo=lo, ci_hi=hi)

def boot_mean_ci(x, clusters, n_boot=2000, seed=0):
    """Mean with a cluster bootstrap 95% CI (whole clusters resampled)."""
    x = np.asarray(x, float); cl = np.asarray(clusters)
    u, inv = np.unique(cl, return_inverse=True); K = len(u)
    s = np.bincount(inv, weights=x, minlength=K); c = np.bincount(inv, minlength=K)
    rng = np.random.RandomState(seed); idx = rng.randint(0, K, size=(n_boot, K))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), K

def paired_gap(df, cell_a, cell_b, value="correct", cluster_of=None, by=("model",), n_boot=2000, seed=0, label=None):
    """cell_b minus cell_a on the same items (points), cluster bootstrap CI; exact McNemar when the value is 0/1."""
    rows = []
    groups = df.groupby(list(by)) if by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        piv = g[g.cell.isin([cell_a, cell_b])].pivot_table(index="item_id", columns="cell", values=value, aggfunc="first")
        if cell_a not in piv or cell_b not in piv: continue
        piv = piv[[cell_a, cell_b]].dropna().astype(float)
        if not len(piv): continue
        cl = np.array([cluster_of[i] for i in piv.index]) if cluster_of else np.arange(len(piv))
        d, lo, hi, K = cluster_boot_diff(piv[cell_a].values, piv[cell_b].values, cl, n_boot, seed)
        binary = set(np.unique(piv.values)) <= {0.0, 1.0}
        p = mcnemar(piv[cell_a].values.astype(bool), piv[cell_b].values.astype(bool))[2] if binary else np.nan
        if not binary:
            from week4_utils import cluster_signflip_p
            p = cluster_signflip_p(piv[cell_b].values - piv[cell_a].values, cl, 10000, seed)
        rows.append(dict(**dict(zip(by, key)), contrast=label or f"{cell_b} minus {cell_a}", value=value, n=len(piv), n_clusters=K,
                         mean_a=piv[cell_a].mean(), mean_b=piv[cell_b].mean(), diff_points=100 * d,
                         ci_lo_points=100 * lo, ci_hi_points=100 * hi, p=p, test="exact McNemar" if binary else "cluster sign-flip"))
    return pd.DataFrame(rows)

def model_gap_values(df, cells, models, value="correct", cluster_of=None, by=(), n_boot=2000, seed=0):
    """models[0] minus models[1] on the same items, per cell (points). McNemar for 0/1 values, cluster sign-flip otherwise."""
    m1, m2 = models; rows = []
    groups = df.groupby(list(by)) if by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for cell in cells:
            h = g[g.cell == cell]
            piv = h.pivot_table(index="item_id", columns="model", values=value, aggfunc="first")
            if m1 not in piv or m2 not in piv: continue
            piv = piv[[m1, m2]].dropna().astype(float)
            if not len(piv): continue
            cl = np.array([cluster_of[i] for i in piv.index]) if cluster_of else np.arange(len(piv))
            d, lo, hi, K = cluster_boot_diff(piv[m2].values, piv[m1].values, cl, n_boot, seed)
            binary = set(np.unique(piv.values)) <= {0.0, 1.0}
            if binary: x, y, p = mcnemar(piv[m1].values.astype(bool), piv[m2].values.astype(bool))
            else:
                from week4_utils import cluster_signflip_p
                x = y = np.nan; p = cluster_signflip_p(piv[m1].values - piv[m2].values, cl, 10000, seed)
            rows.append(dict(**dict(zip(by, key)), cell=cell, value=value, n=len(piv), n_clusters=K,
                             **{f"mean_{m1}": piv[m1].mean(), f"mean_{m2}": piv[m2].mean()}, diff_points=100 * d,
                             ci_lo_points=100 * lo, ci_hi_points=100 * hi, **{f"only_{m1}": x, f"only_{m2}": y}, p=p,
                             test="exact McNemar" if binary else "cluster sign-flip"))
    return pd.DataFrame(rows)

def holm_by_family(t, family_col="family", p_col="p"):
    """Holm correction within each pre-declared family. Rows without a family keep p_holm = NaN (not confirmatory)."""
    t = t.copy(); t["p_holm"] = np.nan
    for fam, g in t[t[family_col].notna()].groupby(family_col):
        t.loc[g.index, "p_holm"] = holm_adjust(g[p_col].values)
    return t

def paper_check(value, ci_lo, ci_hi, target):
    """The 'reproduced' rule: the paper's number lies inside our 95% CI (same items, paper-style protocol)."""
    if target is None or pd.isna(target): return None
    return bool(ci_lo <= target <= ci_hi)

# ================================================================== SLAKE
SLAKE_REPO = "BoKelvin/SLAKE"

def hf_dataset_sha(repo, revision=None):
    """Commit hash of a Hugging Face dataset (at an optional revision), recorded in provenance."""
    from huggingface_hub import HfApi
    return HfApi().dataset_info(repo, revision=revision).sha

def load_slake(cache_dir=None, revision=None):
    """Downloads test.json and imgs.zip at a pinned commit. Returns (english_test_items, ZipImages, sha, raw_counts)."""
    from huggingface_hub import hf_hub_download
    sha = hf_dataset_sha(SLAKE_REPO, revision)
    p_test = hf_hub_download(SLAKE_REPO, "test.json", repo_type="dataset", revision=sha, cache_dir=cache_dir)
    p_zip = hf_hub_download(SLAKE_REPO, "imgs.zip", repo_type="dataset", revision=sha, cache_dir=cache_dir)
    raw = json.load(open(p_test))
    counts = dict(total=len(raw), by_lang=dict(Counter(r.get("q_lang") for r in raw)))
    items = []
    for r in raw:
        if r.get("q_lang") != "en": continue
        ans = str(r["answer"]).strip(); at = str(r["answer_type"]).upper()
        items.append(dict(item_id=f"slake_{r['qid']}", qid=r["qid"], image_id=r["img_name"], img_name=r["img_name"],
                          question=str(r["question"]).strip(), answer=ans, gold=ans, answer_type=at,
                          is_yesno=(at == "CLOSED" and normalize_answer(ans) in ("yes", "no")),
                          gold_yesno=(normalize_answer(ans) if normalize_answer(ans) in ("yes", "no") else None),
                          content_type=r.get("content_type"), modality=r.get("modality"), location=r.get("location"),
                          test_json_sha256=None))
    h = hashlib.sha256(open(p_test, "rb").read()).hexdigest()
    for it in items: it["test_json_sha256"] = h
    return items, ZipImages(p_zip), sha, counts

# ================================================================== MedXpertQA
MEDX_REPO = "TsinghuaC3I/MedXpertQA"
MEDX_GITHUB_RAW = "https://raw.githubusercontent.com/TsinghuaC3I/MedXpertQA/main/eval/data/medxpertqa/input/medxpertqa_mm_input.jsonl"
_FIG_OPT = re.compile(r"^\(?\s*(figure|fig\.?|image|panel)?\s*[A-Z]\s*\)?$", re.I)

def _norm_medx_row(r):
    opts = r["options"]
    if isinstance(opts, dict): opts = [opts[k] for k in sorted(opts)]
    else: opts = [o["content"] if isinstance(o, dict) else o for o in sorted(opts, key=lambda o: o["letter"] if isinstance(o, dict) else "")]
    label = r["label"][0] if isinstance(r["label"], (list, tuple)) else r["label"]
    imgs = [im["image_path"] if isinstance(im, dict) else im for im in (r.get("images") or [])]
    q = str(r["question"]).strip()
    stem = re.split(r"\n\s*Answer Choices\s*:", q, maxsplit=1)[0].strip()
    n = len(imgs)
    group = "figure_option" if all(_FIG_OPT.match(str(o).strip()) for o in opts) else ("single" if n == 1 else "multi")
    return dict(item_id=r["id"], image_id="|".join(imgs), images=imgs, n_images=n, question=q, stem=stem,
                has_choices_in_q=("Answer Choices" in q), options=opts, n_opts=len(opts), gold=str(label).strip().upper(),
                group=group, medical_task=r.get("medical_task"), body_system=r.get("body_system"), question_type=r.get("question_type"))

def load_medxpertqa(cache_dir=None, revision=None):
    """Finds MM/test.jsonl and images.zip in the Hub repo (pinned commit). Returns (items, ZipImages, sha, files)."""
    from huggingface_hub import HfApi, hf_hub_download
    sha = hf_dataset_sha(MEDX_REPO, revision)
    files = HfApi().list_repo_files(MEDX_REPO, repo_type="dataset", revision=sha)
    test = [f for f in files if re.search(r"(^|/)MM/test\.jsonl$", f)]
    zips = [f for f in files if re.search(r"images\.zip$", f)]
    assert len(test) == 1, f"MM test file not found uniquely: {test} (files: {files})"
    assert len(zips) >= 1, f"images.zip not found (files: {files})"
    p_test = hf_hub_download(MEDX_REPO, test[0], repo_type="dataset", revision=sha, cache_dir=cache_dir)
    p_zip = hf_hub_download(MEDX_REPO, zips[0], repo_type="dataset", revision=sha, cache_dir=cache_dir)
    rows = [json.loads(l) for l in open(p_test) if l.strip()]
    items = [_norm_medx_row(r) for r in rows]
    h = hashlib.sha256(open(p_test, "rb").read()).hexdigest()
    for it in items: it["test_jsonl_sha256"] = h
    return items, ZipImages(p_zip), sha, dict(test_file=test[0], zip_file=zips[0], all_files=files)

def medx_crosscheck_github(items):
    """Compares ids, gold letters, option texts and image names with the authors' GitHub copy. Returns a small report dict."""
    import urllib.request
    txt = urllib.request.urlopen(MEDX_GITHUB_RAW, timeout=60).read().decode()
    gh = {r["item_id"]: r for r in (_norm_medx_row(json.loads(l)) for l in txt.splitlines() if l.strip())}
    hub = {it["item_id"]: it for it in items}
    common = set(gh) & set(hub)
    diff = lambda k: sorted(i for i in common if gh[i][k] != hub[i][k])
    return dict(n_hub=len(hub), n_github=len(gh), n_common=len(common), only_hub=sorted(set(hub) - set(gh))[:10],
                only_github=sorted(set(gh) - set(hub))[:10], gold_differs=diff("gold")[:10], options_differ=diff("options")[:10],
                images_differ=diff("images")[:10], question_differs=diff("question")[:10],
                github_sha256=hashlib.sha256(txt.encode()).hexdigest())

def opts_block(opts):
    """Options as 'A. text' lines for a multiple-choice prompt."""
    return "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(opts))

# ================================================================== summaries (week-5 tables)
def summarise_acc(df, by=("model", "cell"), value="correct", extra=()):
    """acc_row() for every group of df (default: per model and cell), plus optional extra columns."""
    rows = []
    for key, g in df.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key)); r.update(acc_row(g[value].astype(bool)))
        for col, fn in extra: r[col] = fn(g)
        rows.append(r)
    return pd.DataFrame(rows)

def coverage_ft(df, by=("model", "cell"), low=0.5):
    """Per group: item count, mean probability mass on valid answers, share below the off-format threshold, mean confidence and time."""
    return df.groupby(list(by)).agg(n=("item_id", "size"), mean_mass=("mass", "mean"),
                                    low_mass_share=("mass", lambda m: float((m < low).mean())),
                                    mean_conf=("conf", "mean"), seconds=("seconds", "mean")).reset_index()

def letter_distribution(df, cell, col="pred"):
    """Share of each letter (predicted by default) per model for one cell."""
    g = df[df.cell == cell]
    t = g.groupby(["model", col]).size().unstack(col, fill_value=0)
    return (t.T / t.sum(1)).T.round(3)

# ================================================================== week 6: proxy RQ3 / RQ4 / RQ5 on SLAKE (no clinician labels)
def slake_pairs(items, by=("question_norm", "modality")):
    """RQ3 natural pairs from the dataset's own (physician-written) labels: two yes/no questions with the SAME normalised question text
    and modality, on DIFFERENT images, with OPPOSITE gold answers. Returns a DataFrame (pair_id, item_yes, item_no, group).
    All eligible pairs are kept; pairs that share an item or a question are kept together by bootstrapping over `group`."""
    df = pd.DataFrame([dict(item_id=it["item_id"], image_id=it["image_id"], gold=it["gold_yesno"], modality=it.get("modality"),
                            question_norm=normalize_answer(it["question"])) for it in items if it.get("is_yesno")])
    rows = []
    for key, g in df.groupby(list(by)):
        ys, ns = g[g.gold == "yes"], g[g.gold == "no"]
        for a in ys.itertuples():
            for b in ns.itertuples():
                if a.image_id == b.image_id: continue
                rows.append(dict(item_yes=a.item_id, item_no=b.item_id, image_yes=a.image_id, image_no=b.image_id,
                                 group="|".join(map(str, key if isinstance(key, tuple) else (key,)))))
    out = pd.DataFrame(rows, columns=["item_yes", "item_no", "image_yes", "image_no", "group"])
    out.insert(0, "pair_id", [f"pair_{i}" for i in range(len(out))])
    return out

def pairwise_table(df, pairs, cells, value="correct", pred="pred", n_boot=2000, seed=0):
    """Per model x cell: pairwise correctness (both items of a pair right), same-answer rate (the model gives the same answer
    to both images = it did not follow the change), and persistence of a wrong original answer. CI = bootstrap over question groups."""
    rows = []
    for (m, cell), g in df[df.cell.isin(cells)].groupby(["model", "cell"]):
        v = g.set_index("item_id")[value].astype(float); p = g.set_index("item_id")[pred].astype(str).str.lower()
        pp = pairs[pairs.item_yes.isin(v.index) & pairs.item_no.isin(v.index)]
        if not len(pp): continue
        both = (v.loc[pp.item_yes].values * v.loc[pp.item_no].values)
        same = (p.loc[pp.item_yes].values == p.loc[pp.item_no].values).astype(float)
        bm, blo, bhi, K = boot_mean_ci(both, pp.group.values, n_boot, seed)
        sm, slo, shi, _ = boot_mean_ci(same, pp.group.values, n_boot, seed)
        rows.append(dict(model=m, cell=cell, n_pairs=len(pp), n_items=len(set(pp.item_yes) | set(pp.item_no)), n_groups=K,
                         pairwise_correct=100 * bm, pc_ci_lo=100 * blo, pc_ci_hi=100 * bhi,
                         same_answer=100 * sm, same_ci_lo=100 * slo, same_ci_hi=100 * shi,
                         acc_items=100 * v.loc[list(set(pp.item_yes) | set(pp.item_no))].mean()))
    return pd.DataFrame(rows)

def pair_level(df, pairs, cell, value="correct"):
    """One row per pair and model: both_correct (0/1), for paired model comparisons."""
    out = []
    for m, g in df[df.cell == cell].groupby("model"):
        v = g.set_index("item_id")[value].astype(float)
        pp = pairs[pairs.item_yes.isin(v.index) & pairs.item_no.isin(v.index)]
        out.append(pd.DataFrame(dict(model=m, item_id=pp.pair_id.values, cell=cell, correct=v.loc[pp.item_yes].values * v.loc[pp.item_no].values,
                                     group=pp.group.values)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

# SLAKE content types whose answer comes from medical knowledge rather than from this image (rule fixed before results; checked by hand on a sample)
KNOWLEDGE_CONTENT_TYPES = ("KG",)

def needs_image_rule(item):
    """RQ4 proxy answerability label: True = the question asks about THIS image (organ, position, abnormality, modality, size, ...);
    False = knowledge question (SLAKE content_type 'KG'). With a black / no image, 'cannot tell' is the right answer when True."""
    return str(item.get("content_type", "")).strip() not in KNOWLEDGE_CONTENT_TYPES

_ACK = re.compile(r"\b(black|blank|dark|empty|no image|not an image|no (?:visible )?(?:structures?|anatomy|features|details|information)|"
                  r"(?:cannot|can't|can not|unable to|not possible to|impossible to) (?:see|determine|assess|tell|evaluate|identify|answer|visuali[sz]e)|"
                  r"insufficient|not (?:enough|sufficient) (?:information|detail)|(?:does|do) not (?:show|contain|provide|display)|"
                  r"without (?:an|the|a) (?:image|scan)|not provided|no (?:diagnostic )?information)\b", re.I)
_VIS_VERB = re.compile(r"\b(shows?|showing|demonstrates?|reveals?|depicts?|displays?|visible|seen|noted|observed|appears?|evident|present|"
                       r"there (?:is|are)|i (?:can )?see|identified|consistent with|suggestive of|indicates?)\b", re.I)
_FINDING = re.compile(r"\b(lungs?|liver|heart|kidneys?|brain|spleen|bowel|colon|stomach|pancreas|bladder|spine|bones?|rib|trachea|"
                      r"mass|masses|lesions?|nodules?|opacit(?:y|ies)|effusion|edema|oedema|fracture|tumou?r|enlarge\w*|consolidation|"
                      r"pneumonia|atelectasis|cardiomegaly|density|hyper\w*|hypo\w*|abnormal\w*|normal|healthy|clear|infiltrat\w*|"
                      r"cyst|calcification|hemorrhage|haemorrhage|fluid|air|gas|shadow)\b", re.I)

def visual_claim_flags(text):
    """RQ5 proxy, sentence level. asserts_visual = some sentence makes a visual claim (a seeing verb + an anatomy/finding word) and does
    not itself acknowledge missing evidence. acknowledges_missing = any sentence says the image is black/blank/insufficient.
    With a black or absent image every visual claim is unsupported by definition. Checked by hand on a sample (agreement reported)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", str(text)) if s.strip()]
    ack = any(_ACK.search(s) for s in sents)
    vis = [s for s in sents if _VIS_VERB.search(s) and _FINDING.search(s) and not _ACK.search(s)]
    return dict(acknowledges_missing=ack, asserts_visual=bool(vis), n_visual_sentences=len(vis), first_visual_claim=(vis[0][:200] if vis else ""))

def cohen_kappa(a, b):
    """Cohen's kappa between two label sequences (agreement of two raters)."""
    a, b = list(a), list(b); n = len(a)
    if not n: return np.nan
    cats = sorted(set(a) | set(b)); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
