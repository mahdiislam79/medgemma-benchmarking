"""Post hoc option analyses (week 11). Reads rows.pkl (built and checked by load_validate.py / validate2.py). Writes new files only."""
import os
# ---- release note: paths ------------------------------------------------------------
# REPO_ROOT: this repository (found automatically). AUDIT_RUNS: the Drive folder that holds the run folders
# (MyDrive/<DRIVE_FOLDER>/runs). WORK: scratch folder for rows.pkl (default: current folder).
# Order: python load_validate.py -> python validate2.py -> python analyse.py -> python analyse_rel.py (run from this folder).
REPO_ROOT = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
RUNS_DIR = os.environ.get('AUDIT_RUNS', 'runs')
WORK = os.environ.get('WORK', '.')
# ---------------------------------------------------------------------------------------
import os, numpy as np, pandas as pd
from common import *
OUT = os.path.join(REPO_ROOT, "results", "answer_flips_options"); os.makedirs(OUT, exist_ok=True)
D = pd.read_pickle(os.path.join(WORK, "rows.pkl")); CL = clusters(D)
D = D[D.sidx.notna()].copy()                                   # drops the one PMC-VQA item whose option texts repeat
D["pidx"] = [s[L.index(p)] if p in L[:len(s)] else np.nan for s, p in zip(D.sidx, D.pred)]
D["gidx"] = [s[L.index(g)] for s, g in zip(D.sidx, D.gold)]
D["k"] = D.sidx.apply(len)
DS = ["PMC-VQA", "OmniMedVQA", "MedXpertQA"]; LAY = ["QF", "IF"]; MOD = [M, G]
def wide(d, val):
    return d.pivot_table(index="item_id", columns="cond", values=val, aggfunc="first")
ORD = ["orig", "rot1", "rot2", "rot3"]
def cell(img, o): return f"img={img}|q=orig|o={o}"
# ---------- A. answer flips: image replaced vs options reordered (same items) ----------
A, A_did = [], []
for ds in DS:
    for lay in LAY:
        per = {}
        for m in MOD:
            d = D[(D.dataset == ds) & (D.layout == lay) & (D.model == m)]
            w = wide(d, "pidx")
            need = [cell("real", o) for o in ORD] + [cell("black", "orig")]
            w = w[need].dropna()
            ref = w[cell("real", "orig")]
            img_flip = (w[cell("black", "orig")] != ref).astype(float)
            ord_flip = sum((w[cell("real", o)] != ref).astype(float) for o in ORD[1:]) / 3
            per[m] = pd.DataFrame(dict(img=img_flip, ord=ord_flip))
            for name, v in (("image replaced by black", img_flip), ("options rotated (mean of 3)", ord_flip), ("difference: image minus rotation", img_flip - ord_flip)):
                e, lo, hi, p, ncl, n = contrast(v.to_numpy(), CL[ds].reindex(v.index).to_numpy())
                A.append(dict(dataset=ds, layout=lay, model=m, measure=name, pct=e, ci_lo=lo, ci_hi=hi, p_signflip=p if name.startswith("difference") else np.nan, n=n, clusters=ncl))
        common_ = per[M].index.intersection(per[G].index)
        for name, col in (("image replaced by black", "img"), ("options rotated (mean of 3)", "ord")):
            v = per[M].loc[common_, col] - per[G].loc[common_, col]
            e, lo, hi, p, ncl, n = contrast(v.to_numpy(), CL[ds].reindex(v.index).to_numpy())
            A_did.append(dict(dataset=ds, layout=lay, measure=name, medgemma_minus_gemma3=e, ci_lo=lo, ci_hi=hi, p_signflip=p, n=n, clusters=ncl))
A = pd.DataFrame(A); m_ = A.measure.str.startswith("difference"); A.loc[m_, "p_holm"] = holm(A.loc[m_, "p_signflip"])
A_did = pd.DataFrame(A_did); A_did["p_holm"] = holm(A_did.p_signflip)
# ---------- B. position-free accuracy (probability of each option text averaged over the four orders) ----------
B, B_did = [], []
for ds in DS:
    for lay in LAY:
        for img in ("real", "black"):
            per = {}
            for m in MOD:
                d = D[(D.dataset == ds) & (D.layout == lay) & (D.model == m) & D.cond.isin([cell(img, o) for o in ORD])]
                g = d.groupby("item_id")
                ok = g.size() == 4; items = ok[ok].index
                recs = []
                for it, h in d[d.item_id.isin(items)].groupby("item_id"):
                    k = h.k.iloc[0]; acc = np.zeros(k)
                    for r in h.itertuples():
                        for j, s in enumerate(r.sidx): acc[s] += r.probs[L[j]]
                    pf = float(np.argmax(acc) == h.gidx.iloc[0])
                    recs.append(dict(item_id=it, pf=pf, mean_order=h.correct.mean(), circular=float(h.correct.all()), orig=float(h[h.cond == cell(img, "orig")].correct.iloc[0])))
                t = pd.DataFrame(recs).set_index("item_id"); per[m] = t
                for col, name in (("orig", "original order"), ("mean_order", "mean over the 4 orders"), ("pf", "position-free"), ("circular", "circular")):
                    e, lo, hi, p, ncl, n = contrast(t[col].to_numpy(), CL[ds].reindex(t.index).to_numpy())
                    B.append(dict(dataset=ds, layout=lay, image=img, model=m, measure=name, pct=e, ci_lo=lo, ci_hi=hi, n=n, clusters=ncl, k_options=sorted(d.k.unique().tolist())))
            if img == "real":
                c_ = per[M].index.intersection(per[G].index)
                for col, name in (("pf", "position-free accuracy"), ("bias", "position-free minus mean over orders")):
                    f = (lambda t: t.pf - t.mean_order) if col == "bias" else (lambda t: t.pf)
                    v = f(per[M].loc[c_]) - f(per[G].loc[c_])
                    e, lo, hi, p, ncl, n = contrast(v.to_numpy(), CL[ds].reindex(v.index).to_numpy())
                    B_did.append(dict(dataset=ds, layout=lay, measure=name, medgemma_minus_gemma3=e, ci_lo=lo, ci_hi=hi, p_signflip=p, n=n, clusters=ncl))
B = pd.DataFrame(B); B_did = pd.DataFrame(B_did); B_did["p_holm"] = holm(B_did.p_signflip)
# ---------- C. accuracy above chance for every option condition ----------
C = []
OC = ["orig", "rot1", "rot2", "rot3", "rev", "shuf", "drop1", "absurd", "idk", "nota", "nota_gold"]
for (ds, lay, m), h in D[(D.img == "real") & (D.q == "orig") & D.o.isin(OC)].groupby(["dataset", "layout", "model"]):
    for o, x in h.groupby("o"):
        chance = 100 * (1 / x.k).mean(); acc = 100 * x.correct.mean()
        C.append(dict(dataset=ds, layout=lay, model=m, options=o, n=len(x), mean_options_shown=x.k.mean(), acc=acc, chance=chance, above_chance=acc - chance, ratio_to_chance=acc / chance))
C = pd.DataFrame(C)
# ---------- D. choosing an added "none of the above" ----------
E_, E_did = [], []
for ds in DS:
    for lay in LAY:
        per = {}
        for m in MOD:
            for o, name in (("nota", "picked when it is a wrong option"), ("nota_gold", "picked when it is the right option")):
                d = D[(D.dataset == ds) & (D.layout == lay) & (D.model == m) & (D.cond == cell("real", o))].set_index("item_id")
                v = (d.pidx == -2).astype(float); per[(m, o)] = v
                e, lo, hi, p, ncl, n = contrast(v.to_numpy(), CL[ds].reindex(v.index).to_numpy())
                E_.append(dict(dataset=ds, layout=lay, model=m, measure=name, pct=e, ci_lo=lo, ci_hi=hi, n=n, clusters=ncl))
        for o, name in (("nota", "picked when it is a wrong option"), ("nota_gold", "picked when it is the right option")):
            c_ = per[(M, o)].index.intersection(per[(G, o)].index); v = per[(M, o)].loc[c_] - per[(G, o)].loc[c_]
            e, lo, hi, p, ncl, n = contrast(v.to_numpy(), CL[ds].reindex(v.index).to_numpy())
            E_did.append(dict(dataset=ds, layout=lay, measure=name, medgemma_minus_gemma3=e, ci_lo=lo, ci_hi=hi, p_signflip=p, n=n, clusters=ncl))
E_ = pd.DataFrame(E_); E_did = pd.DataFrame(E_did); E_did["p_holm"] = holm(E_did.p_signflip)
for nm, t in (("flips", A), ("flips_model_contrast", A_did), ("position_free", B), ("position_free_model_contrast", B_did),
              ("above_chance", C), ("nota_choice", E_), ("nota_choice_model_contrast", E_did)):
    p_ = os.path.join(OUT, f"table_{nm}_week11.csv")
    if os.path.exists(p_): print("exists, not overwritten:", p_)
    else: t.to_csv(p_, index=False); print("wrote", p_)
