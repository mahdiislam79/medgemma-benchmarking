import numpy as np, pandas as pd
M, G = "medgemma-4b-it", "gemma-3-4b-it"
L = "ABCDEFGH"
B_ = 10_000
def contrast(v, cl, seed=0):
    """Copied from the week-10 notebook: cluster bootstrap CI and cluster sign-flip p for a mean of per-item values (x100)."""
    rng = np.random.default_rng(seed); d = pd.DataFrame(dict(v=v, c=cl)).dropna()
    g = d.groupby("c").v.agg(["sum", "count"]); s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    est = 100 * s.sum() / n.sum(); idx = rng.integers(0, len(s), (B_, len(s)))
    boot = 100 * s[idx].sum(1) / n[idx].sum(1); null = 100 * (rng.choice([-1, 1], (B_, len(s))) * s).sum(1) / n.sum()
    return est, np.percentile(boot, 2.5), np.percentile(boot, 97.5), (np.sum(np.abs(null) >= abs(est) - 1e-12) + 1) / (B_ + 1), len(s), int(n.sum())
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj
def clusters(D):
    """Image id per item (PMC-VQA, OmniMedVQA: recorded image_id of the week-10 rows); MedXpertQA: one cluster per item."""
    out = {}
    for ds, h in D.groupby("dataset"):
        if ds == "MedXpertQA": out[ds] = pd.Series(h.item_id.unique(), index=h.item_id.unique())
        else:
            x = h[h.image_id.notna()].drop_duplicates("item_id").set_index("item_id").image_id; out[ds] = x
    return out
