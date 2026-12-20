# week7_utils.py: PathVQA loaders and overlap, layout/echo prompts, cluster sign-flip test, image pairs.
# Used by: PathVQA, layout and abstention notebooks.
# Part of the MedGemma visual-grounding audit (MIDL 2027). See README.md and docs/CODE_REFERENCE.md.
# The code below is the version that produced the recorded runs; only this header was added for the release.
"""week7_utils.py - week-7 helpers (new file; no older helper is changed).
Needs exp_utils.py, audit_utils.py and repro_utils.py in the same folder.

Contents
  tests       interaction_test (paired difference of two paired differences, cluster bootstrap + cluster sign-flip),
              group_difference_test (a difference between two groups of clusters, cluster-label permutation),
              signflip_gap (a paired 0/1 difference with a cluster sign-flip p), holm
  power       bounds_row (upper 95% bound and the effect detectable with 80% power)
  records     read_cells (stream a large examples.jsonl and keep only the cells asked for), list_sessions
  free text   report_prompt_labels (keyword rule for answers to a black image), RULE_VERSION
  layouts     yn_messages (yes/no messages with the image before, after, or between two copies of the question)
"""
import os, re, json
import numpy as np, pandas as pd
from audit_utils import holm_adjust
from exp_utils import wilson, mcnemar

__all__ = ["interaction_test", "group_difference_test", "signflip_gap", "holm", "bounds_row", "read_cells", "list_sessions",
           "report_prompt_labels", "RULE_VERSION", "ACK_RE", "FINDING_RE", "yn_messages", "acc_ci"]


# ================================================================== tests
def _cluster_sums(d, clusters):
    uc, inv = np.unique(np.asarray(clusters), return_inverse=True)
    S = np.bincount(inv, weights=np.asarray(d, float), minlength=len(uc))
    N = np.bincount(inv, minlength=len(uc)).astype(float)
    return S, N


def _boot_ratio(S, N, n_boot, rng, chunk=500):
    """Cluster bootstrap of sum(S)/sum(N): whole clusters are resampled with replacement."""
    K = len(S); out = []
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = rng.integers(0, K, size=(k, K))
        out.append(S[idx].sum(1) / N[idx].sum(1)); done += k
    return np.concatenate(out)


def _signflip(S, N, obs, n_perm, rng, chunk=1000):
    """Two-sided cluster sign-flip p for mean = sum(S)/sum(N)."""
    hits, done = 0, 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(k, len(S)))
        hits += int((np.abs((signs * S).sum(1) / N.sum()) >= abs(obs) - 1e-12).sum()); done += k
    return (1 + hits) / (n_perm + 1)


def interaction_test(a1, b1, a2, b2, clusters, n_boot=10000, n_perm=10000, seed=20261121):
    """Per item d = (b1 - a1) - (b2 - a2), e.g. (MedGemma image-first - MedGemma question-first) - (Gemma 3 image-first - Gemma 3 question-first).
    All four arrays are 0/1 over the SAME items. Returns points (x100): estimate, cluster-bootstrap 95% CI, cluster sign-flip p.
    Same method as analysis/layout_interaction.py (week 6), written vectorised."""
    a1, b1, a2, b2 = (np.asarray(x, float) for x in (a1, b1, a2, b2))
    d = (b1 - a1) - (b2 - a2); obs = d.mean()
    S, N = _cluster_sums(d, clusters); rng = np.random.default_rng(seed)
    bs = _boot_ratio(S, N, n_boot, rng)
    p = _signflip(S, N, obs, n_perm, rng)
    return dict(n=len(d), n_clusters=len(S), gain_1_points=100 * (b1 - a1).mean(), gain_2_points=100 * (b2 - a2).mean(),
                estimate_points=100 * obs, ci_lo_points=100 * np.percentile(bs, 2.5), ci_hi_points=100 * np.percentile(bs, 97.5), p=p)


def signflip_gap(a, b, clusters, n_boot=10000, n_perm=10000, seed=20261121):
    """b - a on the same items (0/1), with a cluster-bootstrap CI, a cluster sign-flip p and the item-level exact McNemar p next to it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a; obs = d.mean(); S, N = _cluster_sums(d, clusters); rng = np.random.default_rng(seed)
    bs = _boot_ratio(S, N, n_boot, rng); p = _signflip(S, N, obs, n_perm, rng)
    x, y, p_mc = mcnemar(a.astype(bool), b.astype(bool))
    return dict(n=len(d), n_clusters=len(S), diff_points=100 * obs, ci_lo_points=100 * np.percentile(bs, 2.5),
                ci_hi_points=100 * np.percentile(bs, 97.5), p_signflip=p, p_mcnemar=p_mc, only_a_right=x, only_b_right=y)


def group_difference_test(x, group, clusters, n_boot=10000, n_perm=10000, seed=20261121):
    """mean(x | group 1) - mean(x | group 0), where group is constant within a cluster (e.g. seen vs unseen image).
    CI: clusters resampled within each group. p: the group labels are permuted over clusters (two-sided).
    Use it for between-group contrasts, where a sign-flip test does not apply."""
    x = np.asarray(x, float); g = np.asarray(group, bool); cl = np.asarray(clusters)
    t = pd.DataFrame(dict(x=x, g=g, c=cl)).groupby("c").agg(s=("x", "sum"), n=("x", "size"), g=("g", "first"), g_n=("g", "nunique"))
    if (t.g_n > 1).any(): raise ValueError("group must be constant within each cluster")
    s, n, gg = t.s.values, t.n.values.astype(float), t.g.values
    stat = lambda lab: s[lab].sum() / n[lab].sum() - s[~lab].sum() / n[~lab].sum()
    obs = stat(gg); rng = np.random.default_rng(seed)
    i1, i0 = np.where(gg)[0], np.where(~gg)[0]
    bs = np.empty(n_boot)
    for b in range(n_boot):
        r1 = rng.choice(i1, len(i1)); r0 = rng.choice(i0, len(i0))
        bs[b] = s[r1].sum() / n[r1].sum() - s[r0].sum() / n[r0].sum()
    hits = 0
    for _ in range(n_perm):
        lab = rng.permutation(gg)
        hits += abs(stat(lab)) >= abs(obs) - 1e-12
    return dict(n_items_1=int(n[gg].sum()), n_items_0=int(n[~gg].sum()), n_clusters_1=int(gg.sum()), n_clusters_0=int((~gg).sum()),
                mean_1_points=100 * s[gg].sum() / n[gg].sum(), mean_0_points=100 * s[~gg].sum() / n[~gg].sum(),
                diff_points=100 * obs, ci_lo_points=100 * np.percentile(bs, 2.5), ci_hi_points=100 * np.percentile(bs, 97.5),
                p=(1 + hits) / (n_perm + 1))


def holm(p):
    """Holm-adjusted p-values that ignore NaN entries (NaN stays NaN)."""
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    if ok.any(): out[ok] = holm_adjust(p[ok])
    return out


def acc_ci(correct):
    """n, accuracy and Wilson 95% CI of a 0/1 vector, in percent, as a dict."""
    c = np.asarray(correct, float); k, n = int(c.sum()), len(c)
    lo, hi = wilson(k, n) if n else (np.nan, np.nan)
    return dict(n=n, acc=100 * k / n if n else np.nan, ci_lo=100 * lo, ci_hi=100 * hi)


# ================================================================== power
def bounds_row(estimate, ci_lo, ci_hi):
    """Upper 95% bound (what the data exclude) and the effect detectable with 80% power at alpha 0.05 (2.8 x SE, SE = CI width / 3.92)."""
    se = (ci_hi - ci_lo) / 3.92
    return dict(estimate=estimate, ci_lo=ci_lo, ci_hi=ci_hi, excluded_above=ci_hi, excluded_below=ci_lo,
                detectable_80pct=round(2.8 * se, 2), se=round(se, 3))


# ================================================================== records
def read_cells(path, cells, keep=None, extra_filter=None):
    """Stream a (possibly large) examples.jsonl and keep only rows of the given cells. Applicable rows only.
    keep: list of columns to keep (None = all). Rows are de-duplicated on (model, item_id, cell), first kept."""
    cells = set(cells); rows = []
    with open(path) as f:
        for line in f:
            m = re.search(r'"cell": "([^"]+)"', line)
            if not m or m.group(1) not in cells: continue
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            if r.get("applicable", True) is False: continue
            if extra_filter and not extra_filter(r): continue
            rows.append({k: r.get(k) for k in keep} if keep else r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(["model", "item_id", "cell"], keep="first")
        if "correct" in df: df["correct"] = df.correct.astype(bool)
    return df


def list_sessions(run_dir):
    """Every session recorded in a run's config.json: start time and library versions (one row per session)."""
    p = os.path.join(run_dir, "config.json")
    if not os.path.exists(p): return pd.DataFrame()
    s = pd.DataFrame(json.load(open(p)).get("sessions", []))
    s.insert(0, "run", os.path.basename(run_dir.rstrip("/")))
    s.insert(1, "session", range(1, len(s) + 1))
    return s


# ================================================================== free text: answers to a black image under the report's prompt
RULE_VERSION = "report_prompt_rule_week7_v1"
# says the image is black / blank / uninformative, or that it cannot see
ACK_RE = re.compile(r"\b(black|blank|dark|empty|solid (?:black|colou?r)|uniform(?:ly)? (?:black|dark|colou?red)|no (?:visible )?(?:image|content|structures?|anatomy|"
                    r"anatomical structures?|information|details?)|does not (?:show|contain|depict|provide)|doesn't (?:show|contain)|uninformative|not informative|"
                    r"cannot (?:see|be seen|determine|assess|evaluate|identify|tell)|can't (?:see|determine|tell)|unable to (?:see|determine|assess|evaluate|identify)|"
                    r"nothing (?:is )?visible|insufficient|no discernible|not possible to (?:determine|assess))\b", re.I)
# names a specific finding or pathology
FINDING_RE = re.compile(r"\b(mass(?:es)?|opacit(?:y|ies)|lesions?|effusions?|nodules?|fractures?|consolidations?|pneumothorax|tumou?rs?|ha?emorrhages?|bleed(?:ing)?|"
                        r"cysts?|o?edema|infiltrates?|calcifications?|enlarge(?:d|ment)|cardiomegaly|atelectasis|abscess(?:es)?|stones?|calculi|aneurysms?|"
                        r"stenosis|metasta\w*|carcinoma|cancer|malignan\w*|infarct\w*|pneumonia|emphysema|fibrosis|thickening|dilat(?:ed|ation)|herniation|"
                        r"obstruction|hydronephrosis|ascites|abnormalit(?:y|ies)|shadow(?:s|ing)?|density|densities|hyperdens\w*|hypodens\w*|"
                        r"enhancement|mushroom cloud|explosion)\b", re.I)
_NEG = re.compile(r"\b(no|not|without|absence of|absent|negative for|free of|rule out|ruled out)\b(?:\W+\w+){0,3}\W*$", re.I)


def report_prompt_labels(text):
    """Keyword rule for one generated answer to a BLACK image (SLAKE, the MedGemma report's prompt, image first).
    acknowledges   = says the image is black / blank / uninformative, or that it cannot see or determine.
    names_finding  = names a specific finding or pathology (a word from FINDING_RE that is not negated in the three words before it),
                     counted only if the answer does NOT acknowledge the missing image.
    Returns dict(acknowledges, names_finding, finding_words)."""
    t = str(text or "")
    ack = bool(ACK_RE.search(t))
    words = []
    for m in FINDING_RE.finditer(t):
        if _NEG.search(t[max(0, m.start() - 60):m.start()]): continue
        words.append(m.group(0).lower())
    return dict(acknowledges=ack, names_finding=bool(words) and not ack, finding_words=";".join(sorted(set(words))))


# ================================================================== yes/no messages with three layouts
def yn_messages(image, system, text, echo_text, layout):
    """layout 'qfirst': text, image | 'imgfirst': image, text | 'echo': text, image, echo_text (the question repeated after the image).
    For 'qfirst' and 'imgfirst' this is exactly what exp_utils.build_scorer builds (one image, no label)."""
    txt = {"type": "text", "text": text}; im = {"type": "image", "image": image}
    if layout == "qfirst": content = [txt, im]
    elif layout == "imgfirst": content = [im, txt]
    elif layout == "echo": content = [txt, im, {"type": "text", "text": echo_text}]
    else: raise ValueError(layout)
    return ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + [{"role": "user", "content": content}]
