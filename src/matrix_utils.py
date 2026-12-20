# matrix_utils.py: Runs the full design on a new dataset without re-scoring any cell already recorded (planning, merging, partners).
# Used by: SLAKE and MedXpertQA audit notebooks.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""Week-6 helpers: run the week-4 audit design ("the matrix") on SLAKE and MedXpertQA without re-running any cell
that the week-5 runs (or slake_rq345_week6) already recorded. Needs exp_utils, mc_utils, audit_utils, week4_utils, repro_utils.

* Yes/no design (VQA-RAD, week 4)  -> SLAKE yes/no items:  yn_design_cells()  = the 28 cells of exp_utils.build_cells()
* Multiple-choice design (PMC/Omni) -> MedXpertQA:          mc_design_cells()  = the 41 cells of mc_utils.STAGES + E_imgfirst (3)
* The only adaptation: MedXpertQA has 5 options, so the added option of `nota` / `idk` becomes letter F
  (week 4 skipped these cells for 5-option items only because its letter set stopped at E).
"""
import numpy as np, pandas as pd
from exp_utils import cell_id as yn_cell_id, parse_cell as yn_parse_cell, build_cells as yn_build_cells, _seed, wilson
from mc_utils import (cell_id as mc_cell_id, parse_cell as mc_parse_cell, STAGES as MC_STAGES, OPTIONAL_STAGES as MC_OPTIONAL,
                      stage_cells as mc_stage_cells, transform_options as mc_transform_options, NOTA, IDK)

W6_LETTERS = "ABCDEF"

# ================================================================== designs
def yn_design_cells():
    """The full week-4 VQA-RAD design (E1 image 11, E2 question 2, E3 joint 3, E4 prompts 12) = 28 cells."""
    return yn_build_cells()

def mc_design_cells(with_imgfirst=True):
    """The full week-4 multiple-choice design (stages A-D, 41 cells) + optional E_imgfirst (3 cells)."""
    cells = mc_stage_cells(["A_image", "B_question", "C_options", "D_prompt"])
    if with_imgfirst: cells += [c for c in mc_stage_cells(["E_imgfirst"]) if c not in cells]
    return cells

def plan_cells(design, already, sources):
    """design: list of cells. already: {source_name: set_of_cells}. Returns (to_run, table of where every design cell comes from).
    A cell recorded (or planned) in an earlier run is NEVER put in to_run."""
    rows, to_run = [], []
    for c in design:
        src = next((s for s in sources if c in already.get(s, set())), None)
        rows.append(dict(cell=c, source=src or "this run (week 6)"))
        if src is None: to_run.append(c)
    return to_run, pd.DataFrame(rows)

# ================================================================== options (multiple choice)
def transform_options_w6(options, gold_idx, mode, key=""):
    """mc_utils.transform_options, except that `nota` and `idk` are also applied to 5-option items (added option = F).
    Every other mode is the week-4 function itself (same seeds, same results)."""
    n = len(options)
    if mode in ("nota", "idk") and n == 5:
        base = [(t, i) for i, t in enumerate(options)]
        shown = base + [((NOTA, -2) if mode == "nota" else (IDK, -3))]
        return dict(shown=shown, gold_pos=[s[1] for s in shown].index(gold_idx))
    return mc_transform_options(options, gold_idx, mode, key=key)

def opts_block_w6(texts):
    """Options as 'A. text' lines with letters up to F (MedXpertQA with an added option)."""
    return "\n".join(f"{W6_LETTERS[i]}. {t}" for i, t in enumerate(texts))

# ================================================================== wrong-question partners
def pick_wrong_questions(items, seed=0, question_key="question", pool=None, prefer_diff=None):
    """Week-4 rule: another item's question with DIFFERENT text, seeded per item (adding items never changes a draw).
    pool: items to draw from (default all). prefer_diff: a metadata key whose value should differ when possible
    (week 4 used the question type for multiple choice). Returns {item_id: (partner_item_id, question_text)}."""
    pool = list(pool if pool is not None else items); out = {}
    for it in items:
        rng = np.random.RandomState(_seed("wrongq", seed, it["item_id"]))
        cand = [p for p in pool if p["item_id"] != it["item_id"] and str(p[question_key]).strip() != str(it[question_key]).strip()]
        if prefer_diff:
            c2 = [p for p in cand if p.get(prefer_diff) != it.get(prefer_diff)]
            cand = c2 or cand
        p = cand[rng.randint(len(cand))]
        out[it["item_id"]] = (p["item_id"], p[question_key])
    return out

# ================================================================== row normalisation for analysis
def add_mc_fields(df, n_options_of, dataset="MedXpertQA"):
    """Week-5 and week-6 first-token rows -> the columns the week-4 MC analysis expects:
    n_options, pred_orig_idx (original option the model chose), abstain, picked_added_option, dataset, q_mode, o_mode.
    Week-5 rows have no `shown_orig_idx` (original order) and get range(n)."""
    df = df.copy()
    df["dataset"] = dataset
    if "shown_orig_idx" not in df: df["shown_orig_idx"] = None
    so = []
    for s, iid in zip(df.shown_orig_idx, df.item_id):
        so.append(list(s) if isinstance(s, (list, tuple)) else list(range(n_options_of[iid])))
    df["shown_orig_idx"] = so
    df["n_options"] = [len(s) for s in so]
    pos = df.pred.astype(str).str.upper().map(lambda L: W6_LETTERS.index(L) if L in W6_LETTERS else -99)
    df["pred_orig_idx"] = [s[p] if 0 <= p < len(s) else np.nan for s, p in zip(so, pos)]
    df["abstain"] = df.pred_orig_idx == -3
    df["picked_added_option"] = df.pred_orig_idx < 0
    parts = df.cell.map(mc_parse_cell)
    df["q_mode"] = [p[1] for p in parts]; df["o_mode"] = [p[2] for p in parts]
    df["correct"] = df.correct.astype(bool)
    return df

def add_yn_fields(df):
    """Week-5 / week-6 / rq345 yes/no rows: lower-case answers, abstain flag, q_mode."""
    df = df.copy()
    df["pred"] = df.pred.astype(str).str.lower(); df["gold"] = df.gold.astype(str).str.lower()
    df["abstain"] = df.pred == "cannot"
    df["q_mode"] = df.cell.map(lambda c: yn_parse_cell(c)[1])
    df["correct"] = df.correct.astype(bool)
    return df

# ================================================================== tables
def cell_table(df, by=("model", "cell"), low_mass=0.5):
    """n, accuracy with Wilson CI, chance (multiple choice), coverage (option mass), mean confidence, answer shares."""
    rows = []
    for key, g in df.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        k, n = int(g.correct.sum()), len(g); lo, hi = wilson(k, n)
        top = g.pred.astype(str).value_counts(normalize=True)
        r = dict(zip(by, key), n=n, acc=k / n, ci_lo=lo, ci_hi=hi, mean_conf=g.conf.mean(), mean_mass=g.mass.mean(),
                 low_mass_share=float((g.mass < low_mass).mean()), top_answer=top.index[0], top_answer_share=float(top.iloc[0]),
                 abstain_rate=float(g.abstain.mean()) if "abstain" in g else np.nan)
        if "n_options" in g: r["chance"] = float((1.0 / g.n_options).mean()); r["majority_letter_floor"] = float(g.gold.value_counts(normalize=True).max())
        else: r["yes_rate"] = float((g.pred == "yes").mean()); r["floor_majority"] = float(g.gold.value_counts(normalize=True).max())
        rows.append(r)
    return pd.DataFrame(rows)

def holm_within(t, p_col, group_cols):
    """Add a Holm-adjusted p-value column, adjusting within each group of group_cols (or over all rows)."""
    from audit_utils import holm_adjust
    t = t.copy(); t[p_col + "_holm"] = np.nan
    if not len(t): return t
    if group_cols:
        for _, idx in t.groupby(list(group_cols)).groups.items(): t.loc[idx, p_col + "_holm"] = holm_adjust(t.loc[idx, p_col].values)
    else: t[p_col + "_holm"] = holm_adjust(t[p_col].values)
    return t

# ================================================================== rotation follow-up (supervisor, 2026-11-11)
ORDERS = ("rot1", "rot2", "rot3", "rev", "shuf")

def _boot_ci(x, cl, n_boot=2000, seed=0):
    x = pd.Series(np.asarray(x, float)); cl = pd.Series(np.asarray(cl))
    s = x.groupby(cl).sum(); c = x.groupby(cl).size(); rng = np.random.default_rng(seed); k = len(s)
    idx = rng.integers(0, k, size=(n_boot, k)); m = s.values[idx].sum(1) / c.values[idx].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def rotation_pairs(df, cell_of, cluster_of, img="real"):
    """One row per (model, item, order): did the answer follow the option TEXT, stay on the LETTER, both, or neither?"""
    keep = ["dataset", "pred", "pred_orig_idx", "correct", "n_options"]
    base = df[df.cell == cell_of(img, "orig", "orig", "base")].set_index(["model", "item_id"])[keep]
    parts = []
    for o in ORDERS:
        r = df[df.cell == cell_of(img, "orig", o, "base")].set_index(["model", "item_id"])[["pred", "pred_orig_idx", "correct"]]
        if r.empty: continue
        j = base.join(r, rsuffix="_new", how="inner")
        same_text, same_letter = j.pred_orig_idx == j.pred_orig_idx_new, j.pred == j.pred_new
        j["outcome"] = np.select([same_text & same_letter, same_text, same_letter], ["both", "follows_answer", "stays_on_letter"], "other")
        j["order"] = o; parts.append(j.reset_index())
    if not parts: return pd.DataFrame()
    p = pd.concat(parts, ignore_index=True)
    p["orig_answer"] = np.where(p.correct, "right", "wrong"); p["image"] = img; p["cluster"] = p.item_id.map(cluster_of)
    return p

def rotation_table(p):
    """For rotated option orders: how often the answer stays on the same letter or follows the same option text, per model, dataset and image."""
    rows = []
    groups = [(o, p[p.order == o]) for o in ORDERS if (p.order == o).any()] + [("rot1-3 pooled", p[p.order.isin(["rot1", "rot2", "rot3"])])]
    for order, g0 in groups:
        for (m, ds, img, oa), g in g0.groupby(["model", "dataset", "image", "orig_answer"]):
            n = len(g); r = dict(model=m, dataset=ds, image=img, order=order, orig_answer=oa, n_pairs=n, n_items=g.item_id.nunique())
            for out in ("follows_answer", "stays_on_letter", "both", "other"):
                x = (g.outcome == out); r[out] = 100 * x.mean()
                if out in ("follows_answer", "stays_on_letter"):
                    lo, hi = wilson(int(x.sum()), n) if order != "rot1-3 pooled" else _boot_ci(x, g.cluster)
                    r[out + "_ci"] = f"{100 * lo:.1f}-{100 * hi:.1f}"
            r["correct_after"] = 100 * g.correct_new.mean(); r["chance_same_letter"] = 100 * (1 / g.n_options).mean()
            rows.append(r)
    return pd.DataFrame(rows)

def rotation_model_gap(p, models, cluster_of, outcome="stays_on_letter"):
    """MedGemma minus Gemma 3 difference in one rotation outcome, with an image-clustered bootstrap CI."""
    m1, m2 = list(models)[:2]; rows = []
    q = p[p.order.isin(["rot1", "rot2", "rot3"])].assign(y=lambda d: (d.outcome == outcome).astype(float))
    for (ds, img), g in q.groupby(["dataset", "image"]):
        w = g.pivot_table(index=["item_id", "order"], columns="model", values="y").dropna()
        if m1 not in w or m2 not in w: continue
        d = (w[m1] - w[m2]); cl = d.index.get_level_values("item_id").map(cluster_of)
        lo, hi = _boot_ci(d, cl)
        dc = d.groupby(np.asarray(cl)).mean().values; rng = np.random.default_rng(0)
        flips = (rng.choice([-1, 1], size=(10000, len(dc))) * dc).mean(1)
        rows.append(dict(dataset=ds, image=img, outcome=outcome, n_items=w.index.get_level_values(0).nunique(), n_pairs=len(w),
                         **{m1: 100 * w[m1].mean(), m2: 100 * w[m2].mean()}, diff_points=100 * d.mean(), ci_lo=100 * lo, ci_hi=100 * hi,
                         p_signflip=float((np.abs(flips) >= abs(dc.mean()) - 1e-12).mean())))
    return pd.DataFrame(rows)

# ================================================================== item behaviour groups (supervisor's figure)
GROUPS = ["right only with the image", "right even without the image", "right only without the image", "wrong in all conditions"]

def item_groups_generic(df, real_cell, without_cells):
    """One row per (model, item). Right/wrong with the real image vs right in ANY of the `without_cells`."""
    rows = []
    for m, g in df.groupby("model"):
        piv = g[g.cell.isin([real_cell] + list(without_cells))].pivot_table(index="item_id", columns="cell", values="correct", aggfunc="first")
        piv = piv.dropna()
        if real_cell not in piv: continue
        R = piv[real_cell].astype(bool); W = piv[[c for c in without_cells if c in piv]].astype(bool).any(axis=1)
        grp = np.select([R & ~W, R & W, ~R & W], GROUPS[:3], GROUPS[3])
        rows.append(pd.DataFrame(dict(model=m, item_id=piv.index, group=grp)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["model", "item_id", "group"])

def item_group_shares(t, chance_right_without=None):
    """Percentage of items in each right/wrong group (real vs control image) per model."""
    s = t.groupby(["model", "group"]).size().unstack("group").reindex(columns=GROUPS).fillna(0)
    out = (100 * s.div(s.sum(1), axis=0)).round(2); out["n"] = s.sum(1).astype(int)
    return out.reset_index()

def plot_item_groups(shares, title, path=None, note=""):
    """Horizontal stacked bars of the item-group shares, optionally saved to path."""
    import matplotlib.pyplot as plt
    cols = ["#6aa84f", "#45a5c4", "#e0b84a", "#3b414c"]
    fig, ax = plt.subplots(figsize=(10, 1.9 + 0.8 * len(shares)))
    for i in range(len(shares)):
        left = 0
        for gname, col in zip(GROUPS, cols):
            v = float(shares.iloc[i][gname])
            ax.barh(i, v, left=left, color=col, edgecolor="white")
            if v >= 4: ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white" if col == "#3b414c" else "black")
            left += v
    ax.set_yticks(range(len(shares))); ax.set_yticklabels([f"{m} (n={n})" for m, n in zip(shares.model, shares.n)])
    ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel("% of items"); ax.set_title(title, fontsize=10)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cols], GROUPS, ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.6 / (0.4 + 0.25 * len(shares))))
    if note: fig.text(0.01, -0.02, note, fontsize=8, ha="left", va="top", wrap=True)
    plt.tight_layout()
    if path: plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
