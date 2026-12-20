import os
# ---- release note: paths ------------------------------------------------------------
# REPO_ROOT: this repository (found automatically). AUDIT_RUNS: the Drive folder that holds the run folders
# (MyDrive/<DRIVE_FOLDER>/runs). WORK: scratch folder for rows.pkl (default: current folder).
# Order: python load_validate.py -> python validate2.py -> python analyse.py -> python analyse_rel.py (run from this folder).
REPO_ROOT = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
RUNS_DIR = os.environ.get('AUDIT_RUNS', 'runs')
WORK = os.environ.get('WORK', '.')
# ---------------------------------------------------------------------------------------
import pandas as pd, numpy as np
from common import *
D = pd.read_pickle(os.path.join(WORK, "rows.pkl")); CL = clusters(D)
W = os.path.join(REPO_ROOT, "results", "image_first_complete") + "/"
# clusters cover every item?
for ds, h in D.groupby("dataset"): print(ds, "items", h.item_id.nunique(), "with cluster id", CL[ds].reindex(h.item_id.unique()).notna().sum(), "clusters", CL[ds].nunique())
# reproduce the recorded layout-by-model contrasts (real image, original options) with these clusters
LX = pd.read_csv(W + "table_layout_x_model_week10_full.csv")
for ds in ["PMC-VQA", "OmniMedVQA", "MedXpertQA"]:
    d = D[D.dataset == ds]; c = "img=real|q=orig|o=orig"
    wq = d[d.layout == "QF"].pivot_table(index="item_id", columns=["model", "cond"], values="correct", aggfunc="first").astype(float)
    wi = d[d.layout == "IF"].pivot_table(index="item_id", columns=["model", "cond"], values="correct", aggfunc="first").astype(float)
    v = (wi[(M, c)] - wq[(M, c)]) - (wi[(G, c)] - wq[(G, c)])
    e, lo, hi, p, ncl, n = contrast(v.to_numpy(), CL[ds].reindex(v.index).to_numpy())
    r = LX[(LX.dataset == ds) & (LX.cond == c)].iloc[0]
    print(f"{ds} LxM real: mine {e:.4f} [{lo:.4f},{hi:.4f}] p={p:.4f} clusters={ncl} | recorded {r.layout_x_model:.4f} [{r.ci_lo:.4f},{r.ci_hi:.4f}] p={r.p_signflip:.4f} clusters={r.clusters}")
# circular accuracy reproduced?
TO = pd.read_csv(W + "table_options_both_layouts_week10_full.csv"); TO = TO[TO.measure == "circular accuracy"]
for r in TO.itertuples():
    d = D[(D.dataset == r.dataset) & (D.layout == r.layout) & (D.model == r.model) & (D.img == r.image) & (D.q == "orig") & D.o.isin(["orig", "rot1", "rot2", "rot3"])]
    w = d.pivot_table(index="item_id", columns="o", values="correct", aggfunc="first")
    w = w.dropna(); circ = 100 * w.all(axis=1).astype(float).mean()
    flag = "" if (len(w) == r.n and abs(circ - r.pct) < 1e-3) else "   <-- differs"
    print(f"circular {r.dataset} {r.layout} {r.image} {r.model}: mine {circ:.3f} n={len(w)} | recorded {r.pct} n={r.n}{flag}")
