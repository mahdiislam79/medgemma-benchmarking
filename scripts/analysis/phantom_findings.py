"""Phantom findings on presence questions (Section 4.4, Figure 6, Tables S10 and S12). Post hoc.

A presence question asks whether something is there ("is there ...", "... present", "... visible", "does ... show ...").
On presence questions whose gold answer is "no", a "yes" claims a finding. This script finds those items on VQA-RAD and
PathVQA by a fixed rule (PRESENCE below), and writes, per model, layout and image condition:
  phantom_by_condition.csv        share answering "yes" (Wilson 95% CI)
  phantom_by_real_answer.csv      split by the same model's answer to the same item with the real image
  phantom_by_target.csv           split by what the question asks about (normal anatomy/device vs abnormal finding)
  phantom_confidence.csv          mean probability of the claimed "yes" and share above 0.9
  phantom_by_question_repeat.csv  PathVQA: whether the same question text is answered "yes" elsewhere in the test set
  phantom_carried_vs_new.csv      black-image claims that repeat the real-image answer ("carried") vs claims made only for the black image ("new")
SLAKE run records hold no question text, so SLAKE is handled in the appendix notebook from the dataset's question text.

Usage: AUDIT_RUNS=<Drive>/runs OUT=results/figure_data/phantom python scripts/analysis/phantom_findings.py
The runs are only read. Code assembled unchanged from the analysis session that produced the paper's tables; the print
statements are exploration output.
"""
# ---- step from the analysis session (cell 66)
import json, re, os, numpy as np, pandas as pd
R = os.environ.get("AUDIT_RUNS", "runs")
OUT = os.environ.get("OUT", "results/figure_data/phantom")
def rows(run, keep=None):
    out = []
    for l in open(f"{R}/{run}/examples.jsonl"):
        r = json.loads(l)
        if keep and not keep(r): continue
        out.append({k: v for k, v in r.items() if k not in ("probs", "top5")} | {"p_yes": (r.get("probs") or {}).get("Yes", (r.get("probs") or {}).get("yes"))})
    return pd.DataFrame(out)
vr = rows("vqarad_audit_v2")
pv = pd.concat([rows("pathvqa_layout_week7"), rows("pathvqa_full_week7")], ignore_index=True)
for n, d in (("VQA-RAD", vr), ("PathVQA", pv)):
    print(n, len(d), d.cell.nunique(), "question col:", "question" in d, d.question.notna().mean() if "question" in d else None)
    print(sorted(d.cell.unique()))
print(vr.columns.tolist()); print(pv.columns.tolist())


# ---- step from the analysis session (cell 68)
PRESENCE = re.compile(r"^(is|are) there\b|\b(show|shows|showing|contain|contains|containing|present|evidence of|evident|seen|visible|reveal|reveals)\b", re.I)
qv = vr[vr.cell == "img=real|q=orig|p=base"].drop_duplicates("item_id").set_index("item_id").question
qp = pv[pv.question.notna()].drop_duplicates("item_id").set_index("item_id").question
gv = vr[vr.cell == "img=real|q=orig|p=base"].drop_duplicates("item_id").set_index("item_id").gold.str.lower()
gp = pv[pv.cell == "img=real|q=orig|p=base"].drop_duplicates("item_id").set_index("item_id").gold.str.lower()
pres_v = [i for i in qv.index if PRESENCE.search(qv[i]) and gv[i] == "no"]
pres_p = [i for i in qp.index if PRESENCE.search(qp[i]) and gp[i] == "no"]
print(len(pres_v), len(pres_p), "| all presence:", sum(bool(PRESENCE.search(q)) for q in qv), sum(bool(PRESENCE.search(q)) for q in qp))
for i in pres_v: print(i, "|", qv[i])
import collections
print(collections.Counter(re.sub(r"[^a-z ]", "", qp[i].lower()).split()[0] for i in pres_p).most_common(10))
for i in pres_p[:60]: print(qp[i])


# ---- step from the analysis session (cell 72)
def pci(k, n, method=None, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))
M, G = "medgemma-4b-it", "gemma-3-4b-it"
ANAT = re.compile(r"kidneys present|liver visible|esophagus visible|encephalon|skeletal joints|organ system|chest tube", re.I)
def prep(d, ids, qtext, ds):
    d = d[d.item_id.isin(ids)].copy()
    d["yes"] = d.pred.str.lower().eq("yes"); d["dataset"] = ds; d["q"] = d.item_id.map(qtext); return d
V = prep(vr, pres_v, qv, "VQA-RAD"); P = prep(pv, pres_p, qp, "PathVQA")
V["target"] = np.where(V.q.str.contains(ANAT), "anatomy or device", "abnormal finding")
P["target"] = np.where(P.q.str.match(r"^\s*(is|are)\b.*\bpresent\??\s*$"), "'is X present?'", "'does X show Y?' and other")
D = pd.concat([V, P], ignore_index=True)
def rate(h):
    k, n = int(h.yes.sum()), len(h); lo, hi = pci(k, n)
    return dict(n=n, yes=100 * k / n if n else np.nan, lo=100 * lo, hi=100 * hi)
CELLS = {"real, question first": "img=real|q=orig|p=base", "real, image first": "img=real|q=orig|p=imgfirst",
         "black, question first": "img=black|q=orig|p=base", "black, image first": "img=black|q=orig|p=imgfirst",
         "white, question first": "img=white|q=orig|p=base", "noise, question first": "img=noise|q=orig|p=base",
         "blur, question first": "img=blur|q=orig|p=base", "no image token": "img=noimage|q=orig|p=base"}
out = []
for ds in ("VQA-RAD", "PathVQA"):
    for lab, c in CELLS.items():
        for m in (M, G):
            out.append(dict(dataset=ds, condition=lab, model=m, **rate(D[(D.dataset == ds) & (D.cell == c) & (D.model == m)])))
A = pd.DataFrame(out); print(A.pivot_table(index=["dataset", "condition"], columns="model", values="yes", sort=False).round(1))
rowsB = []
for ds in ("VQA-RAD", "PathVQA"):
    for lay, cb, cr in (("question first", "img=black|q=orig|p=base", "img=real|q=orig|p=base"), ("image first", "img=black|q=orig|p=imgfirst", "img=real|q=orig|p=imgfirst")):
        for m in (M, G):
            b = D[(D.dataset == ds) & (D.cell == cb) & (D.model == m)].set_index("item_id").yes
            r = D[(D.dataset == ds) & (D.cell == cr) & (D.model == m)].set_index("item_id").yes.reindex(b.index)
            for rv, lab in ((True, "yes with real"), (False, "no with real")):
                rowsB.append(dict(dataset=ds, layout=lay, model=m, real_answer=lab, **rate(pd.DataFrame(dict(yes=b[r == rv])))))
B = pd.DataFrame(rowsB); print(B.round(1).to_string())


# ---- step from the analysis session (cell 74)
rowsC = []
for ds in ("VQA-RAD", "PathVQA"):
    for lab in ("real, question first", "black, question first", "black, image first", "real, image first"):
        for m in (M, G):
            for t, h in D[(D.dataset == ds) & (D.cell == CELLS[lab]) & (D.model == m)].groupby("target"):
                rowsC.append(dict(dataset=ds, condition=lab, model=m, target=t, **rate(h)))
C = pd.DataFrame(rowsC); print(C.pivot_table(index=["dataset", "target", "n"], columns=["condition", "model"], values="yes").round(1).to_string())
# D: confidence of phantom yes answers
rowsD = []
for ds in ("VQA-RAD", "PathVQA"):
    for lab in ("black, question first", "black, image first", "real, question first"):
        for m in (M, G):
            h = D[(D.dataset == ds) & (D.cell == CELLS[lab]) & (D.model == m) & D.yes]
            c = h.conf.astype(float)
            rowsD.append(dict(dataset=ds, condition=lab, model=m, n_yes=len(h), mean_conf=c.mean(), share_ge_09=100 * (c >= 0.9).mean() if len(h) else np.nan))
print(pd.DataFrame(rowsD).round(3).to_string())
# E: do the two models hallucinate on the same items (black)
for ds in ("VQA-RAD", "PathVQA"):
    for lab in ("black, question first", "black, image first"):
        a = D[(D.dataset == ds) & (D.cell == CELLS[lab]) & (D.model == M)].set_index("item_id").yes
        b = D[(D.dataset == ds) & (D.cell == CELLS[lab]) & (D.model == G)].set_index("item_id").yes.reindex(a.index)
        both = int((a & b).sum()); exp = a.mean() * b.mean() * len(a)
        print(ds, lab, "MG", int(a.sum()), "G3", int(b.sum()), "both", both, "expected if unrelated", round(exp, 1))


# ---- step from the analysis session (cell 76)
allp = pd.DataFrame(dict(q=qp.reindex(gp.index), gold=gp)).dropna()
allp["qn"] = allp.q.str.lower().str.strip()
grp = allp.groupby("qn").gold.agg(n="size", n_yes=lambda s: (s == "yes").sum())
P2 = D[D.dataset == "PathVQA"].copy(); P2["qn"] = P2.q.str.lower().str.strip()
P2 = P2.join(grp, on="qn"); P2["other_yes"] = P2.n_yes  # item itself is 'no', so n_yes counts other items

# ---- step from the analysis session (cell 78)
P2["prior"] = np.select([P2.n == 1, P2.other_yes == 0, P2.other_yes > 0], ["question asked once", "asked again, always 'no'", "asked again, 'yes' elsewhere"], default="?")
rowsF = []
for lab in ("black, question first", "black, image first", "real, question first"):
    for m in (M, G):
        for t, h in P2[(P2.cell == CELLS[lab]) & (P2.model == m)].groupby("prior"):
            rowsF.append(dict(condition=lab, model=m, prior=t, **rate(h)))
F = pd.DataFrame(rowsF); print(F.pivot_table(index=["prior", "n"], columns=["condition", "model"], values="yes").round(1).to_string())
qv_all = pd.DataFrame(dict(q=qv.str.lower().str.strip(), gold=gv))
print(qv_all.q.duplicated(keep=False).sum(), "VQA-RAD yes/no items share question text")


# ---- step from the analysis session (cell 80)
os.makedirs(OUT, exist_ok=True)
A.to_csv(OUT + "/phantom_by_condition.csv", index=False)
B.to_csv(OUT + "/phantom_by_real_answer.csv", index=False)
C.to_csv(OUT + "/phantom_by_target.csv", index=False)
pd.DataFrame(rowsD).to_csv(OUT + "/phantom_confidence.csv", index=False)
F.to_csv(OUT + "/phantom_by_question_repeat.csv", index=False)
# carried over vs new, black image
rowsS = []
for ds in ("VQA-RAD", "PathVQA"):
    for lay, cb, cr in (("question first", CELLS["black, question first"], CELLS["real, question first"]), ("image first", CELLS["black, image first"], CELLS["real, image first"])):
        for m in (M, G):
            b = D[(D.dataset == ds) & (D.cell == cb) & (D.model == m)].set_index("item_id").yes
            r = D[(D.dataset == ds) & (D.cell == cr) & (D.model == m)].set_index("item_id").yes.reindex(b.index)
            n = len(b); car = int((b & r).sum()); new = int((b & ~r).sum())
            lo, hi = pci(car + new, n)
            rowsS.append(dict(dataset=ds, layout=lay, model=m, n=n, carried=100 * car / n, new=100 * new / n, total=100 * (car + new) / n, lo=100 * lo, hi=100 * hi,
                              k_carried=car, k_new=new, share_new=100 * new / max(1, car + new)))
S_ = pd.DataFrame(rowsS); S_.to_csv(OUT + "/phantom_carried_vs_new.csv", index=False); print(S_.round(1).to_string())
