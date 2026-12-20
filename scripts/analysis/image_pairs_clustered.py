"""Image pairs that need opposite answers (Section 4.1, Appendix I.2): paired-correctness with question-group clustering.

A pair is two test items with the same question text and opposite gold answers ("yes" for one image, "no" for the other).
For each model and cell, a pair counts as solved if both items are answered correctly. The model contrast is
MedGemma minus Gemma 3 in the share of solved pairs. Pairs that share a question are not independent, so CIs are
bootstrapped over question groups and p-values come from a cluster sign-flip test over question groups (Monte Carlo).
The exact McNemar test on pairs, which ignores the grouping, is printed for comparison only.

Inputs (read only): the pair lists written by the SLAKE and PathVQA notebooks and the recorded examples.jsonl.
    AUDIT_RUNS=<Drive>/runs python image_pairs_clustered.py
Output: image_pairs_clustered.csv in the current folder (or OUT). Post hoc.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import binomtest

RUNS = os.environ.get("AUDIT_RUNS", "runs")
OUT = os.environ.get("OUT", ".")
M, G = "medgemma-4b-it", "gemma-3-4b-it"
N_BOOT = 10_000
N_FLIP = int(os.environ.get("N_FLIP", 400_000))
SETS = [  # dataset, pair list, examples file, cells
    ("SLAKE", f"{RUNS}/slake_rq345_week6/rq3_pairs_week6.csv", f"{RUNS}/slake_repro_week5/examples.jsonl",
     ["img=real|q=orig|p=base", "img=real|q=orig|p=imgfirst"]),
    ("PathVQA", f"{RUNS}/pathvqa_full_week7/rq3_pairs_week7.csv", f"{RUNS}/pathvqa_layout_week7/examples.jsonl",
     ["img=real|q=orig|p=base", "img=real|q=orig|p=imgfirst"]),
]


def load_correct(path, cells):
    """{(model, cell): {item_id: correct}} for the requested cells."""
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("cell") in cells and r.get("model") in (M, G):
                out.setdefault((r["model"], r["cell"]), {})[r["item_id"]] = bool(r["correct"])
    return out


def cluster_test(diff, groups, seed=0):
    """Mean of per-pair differences (x100), group-bootstrap 95% CI and two-sided cluster sign-flip p."""
    d = pd.DataFrame(dict(v=diff, c=groups))
    g = d.groupby("c").v.agg(["sum", "count"]); s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    est = 100 * s.sum() / n.sum(); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (N_BOOT, len(s))); boot = 100 * s[idx].sum(1) / n[idx].sum(1)
    hits = 0; done = 0
    while done < N_FLIP:                               # in chunks to keep memory small
        k = min(50_000, N_FLIP - done)
        null = 100 * (rng.choice([-1, 1], (k, len(s))) * s).sum(1) / n.sum()
        hits += int(np.sum(np.abs(null) >= abs(est) - 1e-12)); done += k
    return est, np.percentile(boot, 2.5), np.percentile(boot, 97.5), (hits + 1) / (N_FLIP + 1), len(s), int(np.sum(s > 0)), int(np.sum(s < 0))


rows = []
for ds, pair_file, ex_file, cells in SETS:
    pairs = pd.read_csv(pair_file); C = load_correct(ex_file, cells)
    for cell in cells:
        both = {}
        for m in (M, G):
            c = C[(m, cell)]
            both[m] = np.array([c.get(a, False) and c.get(b, False) for a, b in zip(pairs.item_yes, pairs.item_no)], float)
        est, lo, hi, p, k, npos, nneg = cluster_test(both[M] - both[G], pairs.group.values)
        b01 = int(((both[M] == 1) & (both[G] == 0)).sum()); b10 = int(((both[M] == 0) & (both[G] == 1)).sum())
        rows.append(dict(dataset=ds, cell=cell, n_pairs=len(pairs), n_groups=k, mg_both_correct=100 * both[M].mean(),
                         g3_both_correct=100 * both[G].mean(), diff=est, ci_lo=lo, ci_hi=hi, p_signflip=p,
                         groups_pos=npos, groups_neg=nneg,
                         p_mcnemar_ignores_groups=binomtest(b01, b01 + b10).pvalue if b01 + b10 else np.nan))
T = pd.DataFrame(rows)
# Holm within dataset over the cells tested here (the paper's SLAKE family also includes the generated-answer protocol)
for ds, idx in T.groupby("dataset").groups.items():
    p = T.loc[idx, "p_signflip"].values; o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    T.loc[idx, "p_holm_within_dataset"] = adj
os.makedirs(OUT, exist_ok=True); T.round(4).to_csv(os.path.join(OUT, "image_pairs_clustered.csv"), index=False)
print(T.round(3).to_string(index=False))
