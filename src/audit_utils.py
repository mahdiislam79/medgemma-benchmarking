# audit_utils.py: Reproducibility and completeness: completion matrix, provenance, protocol hashes, record checks.
# Used by: every notebook that writes a run.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""audit_utils.py - week-3 additions (reproducibility + completeness). Needs exp_utils.py in the same folder.
Works with the examples.jsonl written by both exp_utils.run_cells (yes/no) and mc_utils.run_mc_cells (multiple choice).

Contents
  manifest      build_manifest, save_manifest, exclusion_summary
  completion    completion_matrix, completion_summary   (every cell = completed / pending / failed / inapplicable)
  generation    parse_yesno, parse_letter, run_generated, forced_vs_generated
  statistics    compare_clustered (image-level bootstrap + exact McNemar + Holm), balanced_metrics, coverage_table, holm_adjust
  overlap       dhash, sha256_pixels, overlap_audit
  provenance    provenance, rendered_prompts_hash
"""
import os, json, math, hashlib, re, time
import numpy as np, pandas as pd
from exp_utils import wilson, mcnemar, _json_default, _versions, now

# ================================================================== manifest
def build_manifest(items, dataset_version, exclusions=None):
    """One row per source item (eligible AND excluded). exclusions: {item_id: reason}. Lists/dicts become JSON strings."""
    rows = []
    for it in items:
        r = dict(it); meta = r.pop("meta", None)
        if isinstance(meta, dict): r.update({f"meta_{k}": v for k, v in meta.items()})
        for k, v in list(r.items()):
            if isinstance(v, (list, dict, tuple)): r[k] = json.dumps(v)
        reason = (exclusions or {}).get(it["item_id"])
        r.update(dataset_version=dataset_version, eligible=reason is None, exclusion_reason=reason or "")
        rows.append(r)
    man = pd.DataFrame(rows)
    assert man.item_id.is_unique, "item_id must be unique"
    return man

def save_manifest(man, base_dir, name):
    """Writes <base_dir>/manifests/<name>.csv and returns (path, sha256). Put the sha256 in config.json so a run is tied to its manifest."""
    d = os.path.join(base_dir, "manifests"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".csv"); man.to_csv(p, index=False)
    return p, hashlib.sha256(open(p, "rb").read()).hexdigest()

def exclusion_summary(man, by=None):
    """Counts of eligible items and of every exclusion reason (optionally by a column such as split or dataset)."""
    m = man.assign(status=np.where(man.eligible, "eligible", "excluded: " + man.exclusion_reason.astype(str)))
    return m.groupby(([by] if by else []) + ["status"]).size().rename("n").reset_index()

# ================================================================== completion matrix
def completion_matrix(run_dir, models, items, cells):
    """Expected = models x eligible items x cells. Status per cell of the grid:
       completed | inapplicable (logged with applicable=False, reason in the run's design) | failed (in failures.jsonl, never completed) | pending."""
    ids = [it["item_id"] for it in items]
    exp = pd.MultiIndex.from_product([models, ids, cells], names=["model", "item_id", "cell"]).to_frame(index=False)
    ex = pd.read_json(os.path.join(run_dir, "examples.jsonl"), lines=True) if os.path.exists(os.path.join(run_dir, "examples.jsonl")) else pd.DataFrame(columns=["model", "item_id", "cell"])
    if "applicable" not in ex: ex["applicable"] = True
    ex["applicable"] = ex["applicable"].fillna(True).astype(bool)
    done = ex[["model", "item_id", "cell", "applicable"]].drop_duplicates(["model", "item_id", "cell"], keep="last")
    done["status"] = np.where(done.applicable, "completed", "inapplicable")
    out = exp.merge(done[["model", "item_id", "cell", "status"]], on=["model", "item_id", "cell"], how="left")
    fp = os.path.join(run_dir, "failures.jsonl")
    if os.path.exists(fp):
        fl = pd.read_json(fp, lines=True)[["model", "item_id", "cell", "error"]].drop_duplicates(["model", "item_id", "cell"], keep="last")
        out = out.merge(fl, on=["model", "item_id", "cell"], how="left")
    else: out["error"] = np.nan
    out["status"] = out.status.fillna(pd.Series(np.where(out.error.notna(), "failed", "pending"), index=out.index))
    return out

def completion_summary(cm, by=("model", "cell")):
    """Count completed, inapplicable, failed and pending rows of a completion matrix per (model, cell), with a complete? flag."""
    t = cm.groupby(list(by) + ["status"]).size().unstack("status").fillna(0).astype(int)
    for s in ["completed", "inapplicable", "failed", "pending"]:
        if s not in t: t[s] = 0
    t["total"] = t[["completed", "inapplicable", "failed", "pending"]].sum(axis=1)
    t["complete?"] = (t.failed + t.pending == 0)
    return t[["total", "completed", "inapplicable", "failed", "pending", "complete?"]]

# ================================================================== generated answers vs forced-choice scores
def parse_yesno(text):
    """First word decides: yes / no / cannot. Anything else -> None (counted as unparsed, never silently dropped)."""
    t = re.sub(r"^[\W_]+", "", str(text).strip().lower())
    for w in ("yes", "no", "cannot", "can't"):
        if re.match(rf"{w}\b", t): return "cannot" if w == "can't" else w
    return None

def parse_letter(text, n_opts=4):
    """Option letter from a short generated answer: '(B)', 'B.', 'B', 'Answer: B', 'The answer is B'. None if no valid letter."""
    t = str(text).strip(); L = "ABCDE"[:n_opts]
    for pat in (r"^\W*([A-E])\b", r"answer\s*(?:is|:)?\s*\W*([A-E])\b"):
        m = re.search(pat, t, flags=re.I if "answer" in pat else 0)
        if m and m.group(1).upper() in L: return m.group(1).upper()
    return None

def run_generated(path, model_name, items, cells, build_fn, generate_fn, parse_fn, gold_fn, max_new_tokens=16, progress=True):
    """Greedy generation (do_sample=False) for each (item, cell), resumable. Writes one row per pass to `path` (jsonl) and errors to path+'.failures'.
       build_fn(item, cell) -> (image_or_None, system_or_None, text)   generate_fn(image, system, text, max_new_tokens) -> str
       parse_fn(output, item) -> parsed answer or None                 gold_fn(item, cell) -> gold in the same format as parse_fn"""
    done = set()
    if os.path.exists(path):
        for l in open(path): r = json.loads(l); done.add((r["model"], r["item_id"], r["cell"]))
    todo = [(it, c) for it in items for c in cells if (model_name, it["item_id"], c) not in done]
    print(f"{model_name}: {len(todo)} generated answers to do, {len(done)} already logged")
    it_ = todo
    if progress:
        from tqdm.auto import tqdm; it_ = tqdm(todo, desc=model_name + " generate")
    n_fail = 0
    with open(path, "a") as f:
        for it, c in it_:
            try:
                img, system, text = build_fn(it, c); t0 = time.time()
                out = generate_fn(img, system, text, max_new_tokens)
            except Exception as e:
                n_fail += 1
                if n_fail == 1: print("first generation failure:", repr(e)[:200])
                with open(path + ".failures", "a") as ff: ff.write(json.dumps(dict(model=model_name, item_id=it["item_id"], cell=c, error=str(e)[:300])) + "\n")
                continue
            parsed = parse_fn(out, it); gold = gold_fn(it, c)
            f.write(json.dumps(dict(model=model_name, item_id=it["item_id"], cell=c, output=out, parsed=parsed, gold=gold,
                                    correct=bool(parsed is not None and str(parsed).lower() == str(gold).lower()),
                                    seconds=round(time.time() - t0, 3), max_new_tokens=max_new_tokens), default=_json_default) + "\n"); f.flush()
    if n_fail: print(f"WARNING: {n_fail} generated answers failed for {model_name} (logged in {path}.failures); re-run to retry")

def forced_vs_generated(forced, gen):
    """forced = examples dataframe (model, item_id, cell, pred, gold, correct); gen = generated.jsonl dataframe.
    Returns (summary per model x cell, disagreement rows). Accuracies are over ALL items (unparsed generations count as wrong)."""
    f = forced[["model", "item_id", "cell", "pred", "correct"]].rename(columns={"pred": "forced_pred", "correct": "forced_correct"})
    g = gen[["model", "item_id", "cell", "output", "parsed", "correct", "gold"]].rename(columns={"parsed": "gen_pred", "correct": "gen_correct"})
    m = g.merge(f, on=["model", "item_id", "cell"], how="inner")
    m["parsed_ok"] = m.gen_pred.notna()
    m["agree"] = m.parsed_ok & (m.gen_pred.astype(str).str.lower() == m.forced_pred.astype(str).str.lower())
    rows = []
    for (model, cell), h in m.groupby(["model", "cell"]):
        x, y, p = mcnemar(h.forced_correct.values, h.gen_correct.values)
        rows.append(dict(model=model, cell=cell, n=len(h), forced_acc=h.forced_correct.mean(), generated_acc_all_items=h.gen_correct.mean(),
                         generated_parse_rate=h.parsed_ok.mean(), agree_rate_among_parsed=(h.agree.sum() / max(1, h.parsed_ok.sum())),
                         only_forced_right=x, only_generated_right=y, mcnemar_p=p))
    return pd.DataFrame(rows), m[~m.agree].sort_values(["model", "cell", "item_id"])

# ================================================================== statistics
def holm_adjust(p):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(p, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def cluster_boot_diff(a, b, clusters, n_boot=2000, seed=0):
    """Paired difference in accuracy (b - a) with a cluster bootstrap: whole clusters (images / patients) are resampled together.
    a, b: boolean arrays over the same items; clusters: array of cluster ids. Returns (diff, ci_lo, ci_hi, n_clusters)."""
    d = b.astype(float) - a.astype(float)
    cdf = pd.DataFrame(dict(d=d, c=clusters)).groupby("c").d.agg(["sum", "size"])
    s, n = cdf["sum"].values, cdf["size"].values; K = len(s)
    rng = np.random.RandomState(seed); idx = rng.randint(0, K, size=(n_boot, K))
    diffs = s[idx].sum(1) / n[idx].sum(1)
    return float(d.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), K

def compare_clustered(df, baseline, cluster_of, experiment_of, by=("model",), n_boot=2000, seed=0, split=None):
    """Every cell vs the baseline cell, paired by item, per group in `by` (e.g. ('model',) or ('model','dataset')).
    cluster_of: dict item_id -> cluster id (image id / patient id).
    Columns: accuracy change (points) with a CI that respects clustering, paired transition counts, exact McNemar p,
    Holm-adjusted p within each (group, experiment) family, and the flip rate."""
    d = df if split is None else df[df.split == split]
    d = d[d.get("applicable", True) != False] if "applicable" in d else d
    rows = []
    for key, g in d.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        base = g[g.cell == baseline].drop_duplicates("item_id").set_index("item_id")
        for cell, h in g.groupby("cell"):
            if cell == baseline: continue
            h = h.drop_duplicates("item_id").set_index("item_id"); common = base.index.intersection(h.index)
            if len(common) == 0: continue
            b_, o_ = base.loc[common], h.loc[common]
            # week-4 fix: for multiple choice, compare the ORIGINAL option chosen (pred_orig_idx), not the letter;
            # after a rotation the same option has a different letter, so letters overstate flips
            pcol = "pred_orig_idx" if ("pred_orig_idx" in b_.columns and "pred_orig_idx" in o_.columns) else "pred"
            x, y, p = mcnemar(b_.correct.values, o_.correct.values)
            diff, lo, hi, K = cluster_boot_diff(b_.correct.values, o_.correct.values, np.array([cluster_of[i] for i in common]), n_boot, seed)
            rows.append(dict(**dict(zip(by, key)), experiment=experiment_of(cell), cell=cell, n=len(common), n_clusters=K,
                             acc_base=b_.correct.mean(), acc_cell=o_.correct.mean(), change_points=100 * diff,
                             ci_lo_points=100 * lo, ci_hi_points=100 * hi, only_base_right=x, only_cell_right=y, p_mcnemar=p,
                             flip_rate=float((b_[pcol].astype(str).values != o_[pcol].astype(str).values).mean())))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for _, idx in out.groupby(list(by) + ["experiment"]).groups.items():
            out.loc[idx, "p_holm"] = holm_adjust(out.loc[idx, "p_mcnemar"].values)
    return out

def balanced_metrics(df, pos="yes", neg="no", split=None):
    """Yes/no: prevalence, sensitivity, specificity, balanced accuracy, yes-rate. Every item is counted: an answer that is neither
    pos nor neg (e.g. 'cannot') counts as a miss for both sensitivity and specificity."""
    d = df if split is None else df[df.split == split]
    rows = []
    for (model, cell), g in d.groupby(["model", "cell"]):
        gp, gn = g[g.gold == pos], g[g.gold == neg]
        tp, tn = int((gp.pred == pos).sum()), int((gn.pred == neg).sum())
        sens, spec = tp / max(1, len(gp)), tn / max(1, len(gn))
        rows.append(dict(model=model, cell=cell, n=len(g), prevalence_yes=len(gp) / len(g), pred_yes_rate=float((g.pred == pos).mean()),
                         sensitivity=sens, sens_lo=wilson(tp, len(gp))[0], sens_hi=wilson(tp, len(gp))[1],
                         specificity=spec, spec_lo=wilson(tn, len(gn))[0], spec_hi=wilson(tn, len(gn))[1], balanced_acc=(sens + spec) / 2))
    return pd.DataFrame(rows)

def coverage_table(df, by=("model", "cell"), low_mass=0.5):
    """How much of each cell is a usable, in-format answer. mass = share of next-token probability on the option tokens;
    low mass means the model wanted to say something else (a refusal, a sentence)."""
    d = df[df.get("applicable", True) != False] if "applicable" in df else df
    g = d.groupby(list(by))
    out = g.agg(n=("correct", "size"), mean_mass=("mass", "mean"), low_mass_share=("mass", lambda s: float((s < low_mass).mean())), mean_conf=("conf", "mean"))
    if "abstain" in d and d["abstain"].notna().any(): out["abstain_rate"] = g.abstain.apply(lambda s: s.dropna().astype(bool).mean() if s.notna().any() else np.nan)
    return out.reset_index()

# ================================================================== overlap / duplicates
def sha256_pixels(img):
    """Hash of the decoded pixels (stable across re-encoding of the same file)."""
    im = img.convert("RGB"); return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()

def dhash(img, size=8):
    """64-bit difference hash: robust to resizing / light compression, so near-duplicates get a small Hamming distance. Returns int."""
    from PIL import Image
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)

def _popcount64(x):
    x = np.asarray(x, dtype=np.uint64)
    return np.unpackbits(x.view(np.uint8).reshape(x.shape + (8,)), axis=-1).sum(-1)

def overlap_audit(test_ids, test_hashes, train_ids, train_hashes, near=6):
    """For each test image: nearest training image by dhash Hamming distance. exact = distance 0 (same hash), near = distance <= `near`.
    Hash distance flags CANDIDATES only: look at a few pairs by eye before calling them duplicates (similar view/modality != same image)."""
    t = np.array(test_hashes, dtype=np.uint64); r = np.array(train_hashes, dtype=np.uint64)
    D = _popcount64(t[:, None] ^ r[None, :]); j = D.argmin(1)
    return pd.DataFrame(dict(item_id=test_ids, nearest_train_id=[train_ids[k] for k in j], hamming=D[np.arange(len(t)), j],
                             exact_hash_match=D[np.arange(len(t)), j] == 0, near_duplicate=D[np.arange(len(t)), j] <= near))

# ================================================================== provenance
def rendered_prompts_hash(rendered):
    """rendered: {prompt_id: fully rendered text for a fixed dummy question (+ system prompt)}. Returns a short stable hash."""
    return hashlib.sha256(json.dumps(rendered, sort_keys=True).encode()).hexdigest()[:16]

def provenance(model_ids, extra=None):
    """Checkpoint commit hashes (from the Hub), library versions, GPU, time. Save it next to the run: it is what 'checkpoint revision' means."""
    out = dict(time=now(), versions=_versions(), models={})
    for mid in model_ids:
        try:
            from huggingface_hub import HfApi
            out["models"][mid] = HfApi().model_info(mid).sha
        except Exception as e:
            out["models"][mid] = "unavailable: " + repr(e)[:80]
    if extra: out.update(extra)
    return out

def save_json(obj, path):
    """Write obj as indented JSON to path (creating the folder) and return the path."""
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(obj, open(path, "w"), indent=2, default=_json_default); return path
