"""Post hoc (week 11): does MedGemma's lower image-flip rate exceed its lower rotation-flip rate?
Per item: (MG image flip - MG rotation flip) - (G3 image flip - G3 rotation flip). Same rows, clusters and contrast as analyse.py."""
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
OUT = os.path.join(REPO_ROOT, "results", "answer_flips_options")
D = pd.read_pickle(os.path.join(WORK, "rows.pkl")); CL = clusters(D); D = D[D.sidx.notna()].copy()
D["pidx"] = [s[L.index(p)] if p in L[:len(s)] else np.nan for s, p in zip(D.sidx, D.pred)]
ORD = ["orig", "rot1", "rot2", "rot3"]; cell = lambda i, o: f"img={i}|q=orig|o={o}"
R = []
for ds in ["PMC-VQA", "OmniMedVQA", "MedXpertQA"]:
    for lay in ["QF", "IF"]:
        x = {}
        for m in (M, G):
            w = D[(D.dataset == ds) & (D.layout == lay) & (D.model == m)].pivot_table(index="item_id", columns="cond", values="pidx", aggfunc="first")
            w = w[[cell("real", o) for o in ORD] + [cell("black", "orig")]].dropna(); ref = w[cell("real", "orig")]
            x[m] = (w[cell("black", "orig")] != ref).astype(float) - sum((w[cell("real", o)] != ref).astype(float) for o in ORD[1:]) / 3
        c_ = x[M].index.intersection(x[G].index); v = x[M].loc[c_] - x[G].loc[c_]
        e, lo, hi, p, ncl, n = contrast(v.to_numpy(), CL[ds].reindex(v.index).to_numpy())
        R.append(dict(dataset=ds, layout=lay, measure="(image flip - rotation flip), MedGemma minus Gemma 3", estimate=e, ci_lo=lo, ci_hi=hi, p_signflip=p, n=n, clusters=ncl))
R = pd.DataFrame(R); R["p_holm"] = holm(R.p_signflip)
p_ = os.path.join(OUT, "table_flips_relative_model_contrast_week11.csv")
if os.path.exists(p_): print("exists, not overwritten")
else: R.to_csv(p_, index=False); print(R.round(3).to_string())
