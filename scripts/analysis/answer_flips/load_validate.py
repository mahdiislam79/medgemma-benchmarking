"""Load the recorded multiple-choice rows exactly as the week-10 notebook does (same runs, same priority, same filters),
add the original option index of every shown letter, and check against the recorded week-10 tables. Read-only on run files."""
import os
# ---- release note: paths ------------------------------------------------------------
# REPO_ROOT: this repository (found automatically). AUDIT_RUNS: the Drive folder that holds the run folders
# (MyDrive/<DRIVE_FOLDER>/runs). WORK: scratch folder for rows.pkl (default: current folder).
# Order: python load_validate.py -> python validate2.py -> python analyse.py -> python analyse_rel.py (run from this folder).
REPO_ROOT = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
RUNS_DIR = os.environ.get('AUDIT_RUNS', 'runs')
WORK = os.environ.get('WORK', '.')
# ---------------------------------------------------------------------------------------
import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
RUNS = {"mcvqa_audit_v2": os.path.join(RUNS_DIR, "mcvqa_audit_v2"), "mcvqa_imgfirst_week6": os.path.join(RUNS_DIR, "mcvqa_imgfirst_week6"),
        "medxpertqa_repro_week5": os.path.join(RUNS_DIR, "medxpertqa_repro_week5"), "medxpertqa_matrix_week6": os.path.join(RUNS_DIR, "medxpertqa_matrix_week6"),
        "medxpertqa_abstain_imgfirst_week7": os.path.join(RUNS_DIR, "medxpertqa_abstain_imgfirst_week7"),
        "pmcvqa_imgfirst_week10": os.path.join(RUNS_DIR, "pmcvqa_imgfirst_week10"), "omnimedvqa_imgfirst_week10": os.path.join(RUNS_DIR, "omnimedvqa_imgfirst_week10"),
        "medxpertqa_imgfirst_week10": os.path.join(RUNS_DIR, "medxpertqa_imgfirst_week10")}
QF = {"PMC-VQA": ["mcvqa_audit_v2"], "OmniMedVQA": ["mcvqa_audit_v2"], "MedXpertQA": ["medxpertqa_repro_week5", "medxpertqa_matrix_week6"]}
IF = {"PMC-VQA": ["mcvqa_imgfirst_week6"], "OmniMedVQA": ["mcvqa_imgfirst_week6"], "MedXpertQA": ["medxpertqa_repro_week5", "medxpertqa_abstain_imgfirst_week7"]}
NEW = {"PMC-VQA": "pmcvqa_imgfirst_week10", "OmniMedVQA": "omnimedvqa_imgfirst_week10", "MedXpertQA": "medxpertqa_imgfirst_week10"}
FAM = {"PMC-VQA": "mc", "OmniMedVQA": "mc", "MedXpertQA": "medx"}
KEEP = ("model", "item_id", "cell", "pred", "gold", "correct", "probs", "mass", "n_options", "shown_orig_idx", "options_shown", "image_id", "applicable", "dataset")
def read(ds, run, filt):
    out = []
    for l in open(os.path.join(RUNS[run], "examples.jsonl")):
        r = json.loads(l)
        if FAM[ds] == "mc" and r.get("dataset") != ds: continue
        if not filt(r["cell"]): continue
        if str(r.get("applicable", True)) == "False": continue
        d = {k: r.get(k) for k in KEEP}; d["_run"] = run; out.append(d)
    return pd.DataFrame(out)
def rows(ds):
    qf = pd.concat([read(ds, r, lambda c: c.endswith("|p=base")) for r in QF[ds]], ignore_index=True)
    if_ = pd.concat([read(ds, r, lambda c: c.endswith("|p=imgfirst")) for r in IF[ds]], ignore_index=True)
    new = read(ds, NEW[ds], lambda c: True)
    d = pd.concat([qf, if_, new], ignore_index=True).drop_duplicates(["model", "item_id", "cell"])
    d["correct"] = d.correct.astype(str).str.lower().eq("true")
    d["layout"] = np.where(d.cell.str.endswith("|p=imgfirst"), "IF", "QF")
    d["cond"] = d.cell.str.replace("|p=imgfirst", "", regex=False).str.replace("|p=base", "", regex=False)
    d["img"] = d.cond.str.extract(r"img=(\w+)")[0]; d["o"] = d.cond.str.extract(r"o=(\w+)")[0]; d["q"] = d.cond.str.extract(r"q=(\w+)")[0]
    d["dataset"] = ds
    return d
L = "ABCDEFGH"
def add_orig_idx(d):
    """shown_orig_idx where recorded; for the week-4 rows (none recorded) rebuilt from the option texts against the o=orig row of the
    same item and model. Added options (none of the above, I don't know, absurd) get -2; ambiguous texts make the row NaN."""
    orig = {}
    for r in d[(d.o == "orig") & d.options_shown.notna()].itertuples():
        orig.setdefault((r.model, r.item_id), list(r.options_shown))
    idx, amb = [], 0
    for r in d.itertuples():
        s = r.shown_orig_idx
        if isinstance(s, list): idx.append(s); continue
        if r.options_shown is None or (isinstance(r.options_shown, float)):
            idx.append(list(range(len(r.probs))) if r.o == "orig" else None); continue
        base = orig.get((r.model, r.item_id))
        if base is None: idx.append(None); continue
        m = []
        for t in r.options_shown:
            k = [i for i, b in enumerate(base) if b == t]
            m.append(k[0] if len(k) == 1 else (-2 if len(k) == 0 else None))
        if any(x is None for x in m) or len(base) != len(set(base)): amb += 1; idx.append(None)
        else: idx.append(m)
    d["sidx"] = idx
    return d, amb
if __name__ == "__main__":
    W = os.path.join(REPO_ROOT, "results", "image_first_complete") + "/"
    TC = pd.read_csv(W + "table_cells_both_layouts_week10_full.csv")
    TO = pd.read_csv(W + "table_options_both_layouts_week10_full.csv")
    from exp_utils import wilson
    allr = []
    for ds in QF:
        d = rows(ds); d, amb = add_orig_idx(d); allr.append(d)
        print(f"{ds}: {len(d)} rows, ambiguous option texts: {amb}")
        # 1) every recorded week-10 cell accuracy reproduced
        t = TC[TC.dataset == ds]; bad = 0
        for r in t.itertuples():
            lay = "IF" if r.layout in ("IF", "image first") else "QF"
            h = d[(d.model == r.model) & (d.layout == lay) & (d.cond == r.cond)]
            if len(h) != r.n or abs(100 * h.correct.mean() - r.acc) > 1e-3: bad += 1; print("   mismatch", r.model, lay, r.cond, len(h), r.n, 100 * h.correct.mean(), r.acc)
        print(f"   week-10 cell table: {len(t)} cells checked, {bad} mismatches")
        # 2) gold letter maps to the same original option in every order cell
        g = d[d.o.isin(["orig", "rot1", "rot2", "rot3", "rev", "shuf"]) & d.sidx.notna()].copy()
        g["gold_orig"] = [s[L.index(x)] for s, x in zip(g.sidx, g.gold)]
        nun = g.groupby(["model", "item_id"]).gold_orig.nunique()
        print(f"   gold maps to one original option in all order cells: {(nun == 1).mean():.4f} of {len(nun)} item-model pairs")
    D = pd.concat(allr, ignore_index=True); D.to_pickle(os.path.join(WORK, "rows.pkl")); print("saved rows", len(D))
