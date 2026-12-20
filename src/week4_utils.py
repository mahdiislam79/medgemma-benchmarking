# week4_utils.py: Analyses on recorded runs: paired tests, image-clustered bootstrap, DiD, Holm, calibration, exposure.
# Used by: analysis notebooks and later runs.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""week4_utils.py - week-4 checks and analyses on the EXISTING run records (no GPU needed).
Needs exp_utils.py and audit_utils.py in the same folder. Works for both runs (VQA-RAD yes/no and MC-VQA).

Contents
  records      read_jsonl_robust, session_versions, dup_determinism, audit_rows, manifest_check, provenance_check
  statistics   cluster_signflip_p, pooled_contrast, revised_family
  models       model_gap, image_dependence_did
  analyses     circular_eval, abstention_table, risk_coverage, calibration_table, source_balanced, subgroup_gap, natural_pairs

Only the names in __all__ are exported, so `from week4_utils import *` never overwrites cell_id / parse_cell / BASELINE
from exp_utils or mc_utils.
"""
import os, json, hashlib
import numpy as np, pandas as pd
from exp_utils import wilson, mcnemar, now
from audit_utils import cluster_boot_diff, holm_adjust

__all__ = ["read_jsonl_robust", "session_versions", "dup_determinism", "audit_rows", "manifest_check", "provenance_check",
           "cluster_signflip_p", "pooled_contrast", "revised_family", "model_gap", "image_dependence_did",
           "circular_eval", "abstention_table", "risk_coverage", "calibration_table", "source_balanced", "subgroup_gap", "natural_pairs"]


def _groups(df, by):
    """groupby that also works with by=() (whole table = one group). Yields (key_tuple, sub_df)."""
    by = list(by)
    if not by:
        yield (), df; return
    for k, g in df.groupby(by):
        yield (k if isinstance(k, tuple) else (k,)), g


# ================================================================== records
def read_jsonl_robust(path):
    """Reads a jsonl file line by line; corrupt lines (e.g. from a Colab disconnect) are counted, not fatal. Returns (DataFrame, n_bad_lines)."""
    rows, bad = [], 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: rows.append(json.loads(line))
            except Exception: bad += 1
    return pd.DataFrame(rows), bad


def session_versions(run_dir):
    """Every session recorded in config.json, and whether library versions / GPU changed during the run."""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    s = pd.DataFrame(cfg.get("sessions", []))
    cols = [c for c in ["start", "python", "torch", "transformers", "datasets", "numpy", "pandas", "gpu"] if c in s]
    s = s[cols]
    ver_cols = [c for c in cols if c != "start"]
    distinct = s.drop_duplicates(ver_cols) if len(s) else s
    return s, distinct, len(distinct) <= 1


def _num_diff(a, b):
    a = pd.to_numeric(a, errors="coerce"); b = pd.to_numeric(b, errors="coerce")
    d = (a - b).abs()
    return float(d.max()) if d.notna().any() else 0.0


def dup_determinism(path, key=("model", "item_id", "cell")):
    """Same (model, item, cell) scored twice (in two Colab sessions): are the results identical?
    `path` should be the file from BEFORE de-duplication (examples.jsonl.dup_bak). Returns (summary dict, rows that differ)."""
    d, bad = read_jsonl_robust(path)
    key = list(key)
    d["_k"] = d.groupby(key).cumcount()
    later, first = d[d._k > 0], d[d._k == 0]
    out = dict(file=os.path.basename(path), rows=len(d), corrupt_lines=bad, duplicate_rows=len(later))
    if not len(later):
        out["note"] = "no duplicates in this file: it is probably the file AFTER de-duplication, so it cannot be used for this test"
        return out, later
    m = later.merge(first, on=key, suffixes=("", "_first"))
    same_pred = m.pred.astype(str).values == m.pred_first.astype(str).values
    pdiff = []
    for a, b in zip(m.get("probs", pd.Series([None] * len(m))), m.get("probs_first", pd.Series([None] * len(m)))):
        if isinstance(a, dict) and isinstance(b, dict):
            pdiff.append(max(abs(a[k] - b.get(k, np.nan)) for k in a) if a else 0.0)
        else: pdiff.append(np.nan)
    m["max_prob_diff"] = pdiff
    arr = np.asarray(pdiff, float)
    out.update(same_pred_share=float(same_pred.mean()), n_pred_differs=int((~same_pred).sum()),
               max_abs_conf_diff=_num_diff(m.get("conf"), m.get("conf_first")), max_abs_mass_diff=_num_diff(m.get("mass"), m.get("mass_first")),
               max_abs_option_prob_diff=float(np.nanmax(arr)) if np.isfinite(arr).any() else float("nan"))
    keep = key + ["pred", "pred_first", "conf", "conf_first", "max_prob_diff"]
    diff_rows = m[(~same_pred) | (m.max_prob_diff > 1e-3)][[c for c in keep if c in m]]
    return out, diff_rows


def audit_rows(df, expected_fn, check_image=True):
    """Row-level audit. expected_fn(row_dict) -> (expected_prompt_text, expected_image_from).
    Checks that every logged row used the prompt and the partner image the design says it should.
    Returns (summary dict, mismatching rows)."""
    cols = [c for c in ["model", "item_id", "cell", "prompt_text", "image_from"] if c in df]
    bad = []
    n = 0
    for r in df[cols].to_dict("records"):
        n += 1
        try:
            text, img_from = expected_fn(r)
        except Exception as e:
            bad.append(dict(**{k: r.get(k) for k in ("model", "item_id", "cell")}, problem="could not rebuild: " + repr(e)[:120])); continue
        if text is not None and r.get("prompt_text") != text:
            bad.append(dict(**{k: r.get(k) for k in ("model", "item_id", "cell")}, problem="prompt text differs"))
        if check_image and img_from is not None and str(r.get("image_from")) != str(img_from):
            bad.append(dict(**{k: r.get(k) for k in ("model", "item_id", "cell")}, problem=f"image_from {r.get('image_from')} != expected {img_from}"))
    bad = pd.DataFrame(bad, columns=["model", "item_id", "cell", "problem"])
    return dict(rows_checked=n, rows_with_problems=int(bad[["model", "item_id", "cell"]].drop_duplicates().shape[0]) if len(bad) else 0,
                all_ok=len(bad) == 0), bad


def manifest_check(stored_csv, rebuilt_items, recorded_sha=None, id_col="item_id"):
    """Is the item list rebuilt today the same as the one the run used?
    Compares the stored manifest (written when the run started) with today's eligible items: same ids and same gold."""
    out = dict(stored_manifest=stored_csv, stored_exists=os.path.exists(stored_csv))
    if not out["stored_exists"]: out["note"] = "stored manifest not found: cannot check"; return out
    raw = open(stored_csv, "rb").read(); out["stored_sha256"] = hashlib.sha256(raw).hexdigest()
    if recorded_sha: out["sha_matches_config"] = out["stored_sha256"] == recorded_sha
    st = pd.read_csv(stored_csv)
    elig = st[st.eligible.astype(str).str.lower().isin(["true", "1"])] if st.eligible.dtype == object else st[st.eligible.astype(bool)]
    stored_ids = set(elig[id_col].astype(str))
    new_ids = set(str(it[id_col]) for it in rebuilt_items)
    out.update(n_stored_eligible=len(stored_ids), n_rebuilt=len(new_ids), only_in_stored=sorted(stored_ids - new_ids)[:20],
               only_in_rebuilt=sorted(new_ids - stored_ids)[:20], same_item_ids=stored_ids == new_ids)
    gold_col = next((c for c in ("gold", "gold_idx") if c in elig), None)
    if gold_col:
        g_old = dict(zip(elig[id_col].astype(str), elig[gold_col].astype(str)))
        diff = [i for it in rebuilt_items for i in [str(it[id_col])] if i in g_old and str(it.get(gold_col)) != g_old[i]]
        out.update(gold_column=gold_col, n_gold_differs=len(diff), gold_differs_examples=diff[:10])
    return out


def provenance_check(model_ids, recorded_path, out_path, dataset_ids=()):
    """Compares today's Hub commit hash of each checkpoint (and dataset repo) with the hash recorded in provenance.json.
    Writes a NEW file (out_path) and never overwrites the recorded provenance."""
    from huggingface_hub import HfApi
    rec = json.load(open(recorded_path)) if os.path.exists(recorded_path) else {}
    api = HfApi(); rows = []
    for mid in model_ids:
        try: cur = api.model_info(mid).sha
        except Exception as e: cur = "unavailable: " + repr(e)[:60]
        old = rec.get("models", {}).get(mid)
        rows.append(dict(kind="model", repo=mid, recorded=old, today=cur, same=(old == cur)))
    for did in dataset_ids:
        try: cur = api.dataset_info(did).sha
        except Exception as e: cur = "unavailable: " + repr(e)[:60]
        old = rec.get("datasets", {}).get(did)
        rows.append(dict(kind="dataset", repo=did, recorded=old, today=cur, same=(old == cur) if old else None))
    t = pd.DataFrame(rows)
    json.dump(dict(time=now(), checked_against=recorded_path, rows=rows), open(out_path, "w"), indent=2, default=str)
    return t


# ================================================================== statistics
def cluster_signflip_p(d, clusters, n_perm=10000, seed=0, chunk=1000):
    """Two-sided paired permutation test that respects clustering: the per-cluster sums of the item differences d
    get random signs. Use it for contrasts McNemar cannot handle (e.g. the mean over three partner draws)."""
    d = np.asarray(d, float)
    s = pd.Series(d).groupby(np.asarray(clusters)).sum().values
    if not np.any(s): return 1.0
    obs = abs(s.sum()); rng = np.random.RandomState(seed); hits = 0; done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        perm = np.abs((rng.choice([-1.0, 1.0], size=(k, len(s))) * s).sum(1))
        hits += int((perm >= obs - 1e-12).sum()); done += k
    return float((1 + hits) / (n_perm + 1))


def pooled_contrast(df, baseline, cells, cluster_of, by=("model",), label="pooled", n_boot=2000, n_perm=10000, seed=0):
    """Baseline vs the MEAN over several cells (e.g. mismatch, mismatch2, mismatch3), paired by item.
    Only items that have all the cells are used. CI = cluster bootstrap, p = cluster sign-flip permutation test."""
    rows = []
    for key, g in _groups(df, by):
        b = g[g.cell == baseline].drop_duplicates("item_id").set_index("item_id").correct.astype(float)
        sub = g[g.cell.isin(cells)].drop_duplicates(["item_id", "cell"])
        if not len(sub) or not len(b): continue
        cnt = sub.groupby("item_id").cell.nunique()
        m = sub.assign(c=sub.correct.astype(float)).groupby("item_id").c.mean()
        ids = b.index.intersection(cnt.index[cnt == len(cells)])
        if not len(ids): continue
        cl = np.array([cluster_of[i] for i in ids])
        diff, lo, hi, K = cluster_boot_diff(b[ids].values, m[ids].values, cl, n_boot, seed)
        p = cluster_signflip_p(m[ids].values - b[ids].values, cl, n_perm, seed)
        rows.append(dict(**dict(zip(by, key)), contrast=label, n=len(ids), n_clusters=K, acc_base=float(b[ids].mean()), acc_cell=float(m[ids].mean()),
                         change_points=100 * diff, ci_lo_points=100 * lo, ci_hi_points=100 * hi, p=p, test="cluster sign-flip"))
    return pd.DataFrame(rows)


def revised_family(cmp_df, keep_cells, pooled_df, by=("model",)):
    """Revised Holm family: the single-cell contrasts in keep_cells (from compare_clustered, McNemar p) plus the pooled
    contrast(s) (sign-flip p). Holm is re-applied within each group of `by`. The original p_holm is kept for comparison."""
    by = list(by)
    a = cmp_df[cmp_df.cell.isin(keep_cells)].copy()
    a = a.assign(contrast=a.cell, p=a.p_mcnemar, test="exact McNemar", p_holm_original=a.p_holm)
    cols = by + ["contrast", "n", "acc_base", "acc_cell", "change_points", "ci_lo_points", "ci_hi_points", "p", "test", "p_holm_original"]
    b = pooled_df.assign(p_holm_original=np.nan)
    t = pd.concat([a[cols], b[[c for c in cols if c in b]]], ignore_index=True)
    t["p_holm_revised"] = np.nan
    if by:
        for _, idx in t.groupby(by).groups.items(): t.loc[idx, "p_holm_revised"] = holm_adjust(t.loc[idx, "p"].values)
    else: t["p_holm_revised"] = holm_adjust(t.p.values)
    return t


# ================================================================== model comparisons
def model_gap(df, cells, models, cluster_of, by=(), n_boot=2000, seed=0):
    """Paired model comparison on the same items, per cell: models[0] minus models[1] (points), cluster CI, exact McNemar."""
    m1, m2 = models; rows = []
    for key, g in _groups(df, by):
        for cell in cells:
            h = g[g.cell == cell]
            piv = h.assign(c=h.correct.astype(float)).pivot_table(index="item_id", columns="model", values="c", aggfunc="first")
            if m1 not in piv or m2 not in piv: continue
            piv = piv[[m1, m2]].dropna()
            if not len(piv): continue
            x, y, p = mcnemar(piv[m1].values.astype(bool), piv[m2].values.astype(bool))
            d, lo, hi, K = cluster_boot_diff(piv[m2].values, piv[m1].values, np.array([cluster_of[i] for i in piv.index]), n_boot, seed)
            rows.append(dict(**dict(zip(by, key)), cell=cell, n=len(piv), n_clusters=K, **{f"acc_{m1}": piv[m1].mean(), f"acc_{m2}": piv[m2].mean()},
                             diff_points=100 * d, ci_lo_points=100 * lo, ci_hi_points=100 * hi,
                             **{f"only_{m1}_right": x, f"only_{m2}_right": y}, p_mcnemar=p))
    return pd.DataFrame(rows)


def image_dependence_did(df, real_cell, other_cells, models, cluster_of, by=(), label=None, n_boot=2000, n_perm=10000, seed=0):
    """Does models[0] depend on the image MORE than models[1]? Per item: image gap = correct(real) - mean correct(other_cells),
    then models[0] gap minus models[1] gap (difference in differences), cluster CI + cluster sign-flip p."""
    m1, m2 = models; rows = []
    other_cells = list(other_cells)
    for key, g in _groups(df, by):
        g = g.assign(c=g.correct.astype(float))
        r = g[g.cell == real_cell].pivot_table(index="item_id", columns="model", values="c", aggfunc="first")
        o_ = g[g.cell.isin(other_cells)].drop_duplicates(["model", "item_id", "cell"])
        if not len(o_) or not len(r): continue
        cnt = o_.groupby(["item_id", "model"]).cell.nunique().unstack("model")
        o = o_.groupby(["item_id", "model"]).c.mean().unstack("model").where(cnt == len(other_cells))
        if any(m not in r or m not in o for m in models): continue
        gap = (r[[m1, m2]] - o[[m1, m2]]).dropna()
        if not len(gap): continue
        cl = np.array([cluster_of[i] for i in gap.index])
        d, lo, hi, K = cluster_boot_diff(gap[m2].values, gap[m1].values, cl, n_boot, seed)
        p = cluster_signflip_p(gap[m1].values - gap[m2].values, cl, n_perm, seed)
        rows.append(dict(**dict(zip(by, key)), contrast=label or ("real vs " + " + ".join(other_cells)), n=len(gap), n_clusters=K,
                         **{f"image_gap_{m1}_points": 100 * gap[m1].mean(), f"image_gap_{m2}_points": 100 * gap[m2].mean()},
                         did_points=100 * d, ci_lo_points=100 * lo, ci_hi_points=100 * hi, p=p))
    return pd.DataFrame(rows)


# ================================================================== analyses
def circular_eval(df, cells, by=("model", "dataset")):
    """Circular evaluation: an item counts as correct only if it is correct under EVERY option order in `cells`
    (e.g. orig, rot1, rot2, rot3). Items without all orders (fewer options) are left out and counted in n_left_out."""
    rows = []
    for key, g in _groups(df, by):
        g = g.assign(c=g.correct.astype(float))
        piv = g[g.cell.isin(cells)].pivot_table(index="item_id", columns="cell", values="c", aggfunc="first").reindex(columns=cells)
        n_all = int(piv[cells[0]].notna().sum()); piv = piv.dropna()
        if not len(piv): continue
        k = int((piv == 1).all(axis=1).sum()); lo, hi = wilson(k, len(piv)); lo, hi = max(0.0, lo), min(1.0, hi)
        rows.append(dict(**dict(zip(by, key)), n=len(piv), n_left_out=n_all - len(piv), acc_orig=float(piv[cells[0]].mean()),
                         acc_mean_over_orders=float(piv.values.mean()), acc_circular=k / len(piv), circ_ci_lo=lo, circ_ci_hi=hi,
                         drop_points=100 * (k / len(piv) - piv[cells[0]].mean())))
    return pd.DataFrame(rows)


def abstention_table(df, cells, by=("model",), state_of=None):
    """Cells that offer an abstention option ('Cannot' / 'I cannot tell from the image').
    abstain_rate, coverage (= answered share), accuracy over all items (abstention counts as wrong), and accuracy among answered items.
    On an intact real image every abstention is UNNECESSARY only if the item is answerable: answerability is not validated yet."""
    rows = []
    for key, g in _groups(df[df.cell.isin(cells)], by):
        for cell, h in g.groupby("cell"):
            ab = h["abstain"].fillna(False).astype(bool) if "abstain" in h else pd.Series(False, index=h.index)
            ans = h[~ab]; k = int(ans.correct.sum()); lo, hi = (max(0.0, wilson(k, len(ans))[0]), min(1.0, wilson(k, len(ans))[1])) if len(ans) else (np.nan, np.nan)
            rows.append(dict(**dict(zip(by, key)), cell=cell, state=(state_of(cell) if state_of else ""), n=len(h), abstain_rate=float(ab.mean()),
                             coverage=float(1 - ab.mean()), acc_all_items=float(h.correct.mean()), n_answered=len(ans),
                             acc_answered=(k / len(ans)) if len(ans) else np.nan, acc_answered_ci_lo=lo, acc_answered_ci_hi=hi))
    return pd.DataFrame(rows)


def risk_coverage(df, cells, by=("model",), levels=(0.2, 0.4, 0.6, 0.8, 1.0)):
    """Selective answering by confidence: keep the most confident X% of items and report accuracy (risk = 1 - accuracy)."""
    rows = []
    for key, g in _groups(df[df.cell.isin(cells)], by):
        for cell, h in g.groupby("cell"):
            h = h.dropna(subset=["conf"]).sort_values("conf", ascending=False)
            for lv in levels:
                k = max(1, int(round(lv * len(h)))); top = h.head(k)
                rows.append(dict(**dict(zip(by, key)), cell=cell, coverage=lv, n=k, accuracy=float(top.correct.mean()), min_conf=float(top.conf.min())))
    return pd.DataFrame(rows)


def calibration_table(df, cells, by=("model",), n_bins=10):
    """Top-label calibration of the normalised first-token score: Brier = mean (conf - correct)^2; ECE with equal-width bins.
    conf is the renormalised probability of the chosen option, NOT clinical certainty."""
    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    for key, g in _groups(df[df.cell.isin(cells)], by):
        for cell, h in g.groupby("cell"):
            h = h.dropna(subset=["conf"]); c = h.conf.values.astype(float); y = h.correct.values.astype(float)
            if not len(h): continue
            b = np.clip(np.digitize(c, edges[1:-1]), 0, n_bins - 1); ece = 0.0
            for j in range(n_bins):
                m = b == j
                if m.any(): ece += m.mean() * abs(y[m].mean() - c[m].mean())
            rows.append(dict(**dict(zip(by, key)), cell=cell, n=len(h), accuracy=y.mean(), mean_conf=c.mean(),
                             overconfidence=c.mean() - y.mean(), brier=float(((c - y) ** 2).mean()), ece=float(ece)))
    return pd.DataFrame(rows)


def source_balanced(df, cells, source_col="source", by=("model", "dataset")):
    """Pooled accuracy vs source-balanced accuracy (plain mean over source datasets, so big sources do not dominate)."""
    rows = []
    for key, g in _groups(df[df.cell.isin(cells)], by):
        for cell, h in g.groupby("cell"):
            per = h.groupby(source_col).correct.agg(["mean", "size"])
            rows.append(dict(**dict(zip(by, key)), cell=cell, n=len(h), n_sources=len(per), smallest_source_n=int(per["size"].min()),
                             acc_pooled=float(h.correct.mean()), acc_source_balanced=float(per["mean"].mean())))
    return pd.DataFrame(rows)


def subgroup_gap(df, col, real_cell, other_cell, cluster_of, by=("model", "dataset"), min_n=20, n_boot=2000, seed=0):
    """Image gap (real minus other cell, e.g. black) within each value of a metadata column (modality, question type, source),
    with a cluster bootstrap CI. Groups with fewer than min_n paired items are skipped (listed with n only)."""
    rows = []
    for key, g in _groups(df[df.cell.isin([real_cell, other_cell])], by):
        for val, h in g.groupby(col):
            h = h.assign(c=h.correct.astype(float))
            piv = h.pivot_table(index="item_id", columns="cell", values="c", aggfunc="first").reindex(columns=[real_cell, other_cell]).dropna()
            r = dict(**dict(zip(by, key)), **{col: val}, n=len(piv))
            if len(piv) >= min_n:
                d, lo, hi, K = cluster_boot_diff(piv[other_cell].values, piv[real_cell].values, np.array([cluster_of[i] for i in piv.index]), n_boot, seed)
                r.update(acc_real=float(piv[real_cell].mean()), acc_other=float(piv[other_cell].mean()), gap_points=100 * d,
                         ci_lo_points=100 * lo, ci_hi_points=100 * hi, n_clusters=K)
            rows.append(r)
    return pd.DataFrame(rows)


def natural_pairs(df, baseline, cluster_of, question_col="question"):
    """VQA-RAD yes/no: CANDIDATE natural pairs = same normalised question text, opposite gold answers, different images.
    pair_correct = both items right on the real-image baseline. Candidates only: a clinician must confirm modality / view / anatomy.
    Returns (pairs with model results, summary per model, review list WITHOUT model results)."""
    t = df[df.cell == baseline].copy()
    t["qn"] = t[question_col].astype(str).str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.split().str.join(" ")
    pairs = []
    for (m_, q_), g in t.groupby(["model", "qn"]):
        ys, ns = g[g.gold == "yes"], g[g.gold == "no"]
        for a in ys.itertuples():
            for b in ns.itertuples():
                if cluster_of[a.item_id] != cluster_of[b.item_id]:
                    pairs.append(dict(model=m_, question=q_, yes_item=a.item_id, no_item=b.item_id, yes_right=bool(a.correct), no_right=bool(b.correct),
                                      pair_correct=bool(a.correct and b.correct)))
    pairs = pd.DataFrame(pairs, columns=["model", "question", "yes_item", "no_item", "yes_right", "no_right", "pair_correct"])
    if not len(pairs): return pairs, pd.DataFrame(), pd.DataFrame()
    summ = pairs.groupby("model").agg(n_pairs=("pair_correct", "size"), n_questions=("question", "nunique"), pairwise_correct=("pair_correct", "mean"),
                                      yes_side_right=("yes_right", "mean"), no_side_right=("no_right", "mean")).reset_index()
    review = pairs[["question", "yes_item", "no_item"]].drop_duplicates().reset_index(drop=True)
    return pairs, summ, review
