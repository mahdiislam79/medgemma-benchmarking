"""One table, same rows for every dataset: VQA-RAD, SLAKE, PMC-VQA, OmniMedVQA, MedXpertQA.
Reads the recorded result tables (read only) and, where a dataset has no table for a row, computes it from the raw records the same way.

Usage: python analysis/cross_dataset_tables.py <runs_dir> <slake_matrix_dir> <slake_rq345_dir> <medxpertqa_matrix_dir> <out_dir> [mcvqa_imgfirst_dir]
The optional last argument is the PMC-VQA / OmniMedVQA image-first run (mcvqa_imgfirst_week6); without it those rows stay "pending".
Writes <out_dir>/cross_dataset_week6.csv (long format) and cross_dataset_week6.md (the tables in the results log).
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest

RUNS, SLAKE_M, SLAKE_R, MEDX_M, OUT = sys.argv[1:6]; IMGF = sys.argv[6] if len(sys.argv) > 6 else None
MG, G3 = "medgemma-4b-it", "gemma-3-4b-it"; MODELS = [MG, G3]
rows = []
def add(dataset, section, metric, model, value, ci_lo=np.nan, ci_hi=np.nan, p=np.nan, p_holm=np.nan, n=np.nan, test="", source="", note=""):
    rows.append(dict(dataset=dataset, section=section, metric=metric, model=model, value=value, ci_lo=ci_lo, ci_hi=ci_hi, p=p, p_holm=p_holm,
                     n=n, test=test, source=source, note=note))
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - s) / d, (c + s) / d
def mcnemar(a, b):
    x = int((a & ~b).sum()); y = int((~a & b).sum()); return x, y, (binomtest(x, x + y, 0.5).pvalue if x + y else 1.0)
def boot(diff, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(diff); m = [diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)]; return np.percentile(m, [2.5, 97.5])
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj
P = lambda *a: os.path.join(RUNS, *a)
def read_cells(path, cells, ds_tag=None):
    out = {}
    for line in open(path):
        if not any(c in line for c in cells): continue
        r = json.loads(line)
        if r["cell"] not in cells or r.get("applicable", True) is False: continue
        if ds_tag is not None and r.get("dataset") != ds_tag: continue
        out.setdefault((r["model"], r["cell"]), {})[r["item_id"]] = r
    return out

IMG_ORDER = ["black", "white", "noise", "blur", "shuffle", "hflip", "mismatch (pooled, 3 draws)"]
def img_key(contrast):
    if contrast.startswith("mismatch (pooled"): return "mismatch (pooled, 3 draws)"
    return contrast.split("|")[0][4:]

# ------------------------------------------------------------------ VQA-RAD and SLAKE (yes/no; same table layout)
YN = {"VQA-RAD": dict(dir=P("vqarad_audit_v2"), sfx="v2fix", fam="table_image_family_revised_v2fix.csv", gap="table_model_paired_v2fix.csv",
                      did="table_image_dependence_did_v2fix.csv", cal="table_calibration_v2fix.csv", cells="table_cells_v2fix.csv"),
      "SLAKE":   dict(dir=SLAKE_M, sfx="week6", fam="table_image_family_week6.csv", gap="table_model_gap_week6.csv",
                      did="table_image_dependence_did_week6.csv", cal="table_calibration_week6.csv", cells="table_cells_week6.csv")}
for ds, f in YN.items():
    d = f["dir"]
    cells = pd.read_csv(os.path.join(d, f["cells"]))
    for m in MODELS:
        r = cells[(cells.model == m) & (cells.cell == "img=real|q=orig|p=base")].iloc[0]
        add(ds, "1 baseline", "accuracy, real image, question first (%)", m, 100 * r.acc, 100 * r.ci_lo, 100 * r.ci_hi, n=r.n, test="Wilson", source=f["cells"])
        r = cells[(cells.model == m) & (cells.cell == "img=black|q=orig|p=base")].iloc[0]
        add(ds, "1 baseline", "accuracy, black image, question first (%)", m, 100 * r.acc, 100 * r.ci_lo, 100 * r.ci_hi, n=r.n, test="Wilson", source=f["cells"])
    fam = pd.read_csv(os.path.join(d, f["fam"]))
    for _, r in fam.iterrows():
        add(ds, "2 image ablation (change vs real, question first)", img_key(r.contrast), r.model, r.change_points, r.ci_lo_points, r.ci_hi_points, r.p,
            r.p_holm_revised, r.n, r.test + "; Holm per model over 6 conditions + pooled mismatch", f["fam"])
    did = pd.read_csv(os.path.join(d, f["did"]))
    if "p_holm" not in did: did["p_holm"] = holm(did.p)
    for _, r in did.iterrows():
        c = r.contrast.lower()
        if not any(k in c for k in ("black", "mismatch")): continue
        lay = "image first" if c.startswith("image") else "question first"
        add(ds, "3 DiD (MedGemma minus Gemma 3 image gap)", f"{lay}: real vs {'black' if 'black' in c else 'mismatch (3 draws)' if '3' in c else 'mismatch (1 draw)'}",
            "MG-G3", r.did_points, r.ci_lo_points, r.ci_hi_points, r.p, r.p_holm, r.n, f"cluster sign-flip; Holm over {len(did)} rows", f["did"])
    gap = pd.read_csv(os.path.join(d, f["gap"]))
    for cell, lab in (("img=real|q=orig|p=base", "question first"), ("img=real|q=orig|p=imgfirst", "image first")):
        g = gap[gap.cell == cell]
        if len(g):
            g = g.iloc[0]; add(ds, "4 model gap (real image)", lab, "MG-G3", g.diff_points, g.ci_lo_points, g.ci_hi_points, g.p_mcnemar,
                               g.get("p_mcnemar_holm", np.nan), g.n, "exact McNemar; image-clustered CI", f["gap"])
    # layout effect from the cells / vs-baseline tables
    lay = cells[cells.cell == "img=real|q=orig|p=imgfirst"] if ds == "VQA-RAD" else pd.read_csv(os.path.join(d, "table_vs_baseline_week6.csv")).query("cell == 'img=real|q=orig|p=imgfirst'")
    for _, r in lay.iterrows():
        add(ds, "5 layout effect (image first minus question first, real image)", "accuracy change", r.model, r.change_points, r.ci_lo_points, r.ci_hi_points,
            r.p_mcnemar, r.p_holm, test="exact McNemar; Holm within E4 prompt family", source=f["cells"] if ds == "VQA-RAD" else "table_vs_baseline_week6.csv")
    cal = pd.read_csv(os.path.join(d, f["cal"]))
    for _, r in cal[cal.cell.isin(["img=real|q=orig|p=base", "img=black|q=orig|p=base"])].iterrows():
        add(ds, "7 calibration", f"ECE, {'real' if 'real' in r.cell else 'black'} image", r.model, r.ece, n=r.n, source=f["cal"], note=f"mean confidence {r.mean_conf:.3f}")

# abstention: VQA-RAD recorded table; SLAKE from the rq345 records (same columns, all 355 items)
ab = pd.read_csv(P("vqarad_audit_v2", "table_abstention_v2fix.csv"))
for _, r in ab.iterrows():
    lo, hi = wilson(round(r.abstain_rate * r.n), r.n)
    add("VQA-RAD", "6 abstention (Cannot / 'I cannot tell' offered)", f"{r.state}, question first", r.model, 100 * r.abstain_rate, 100 * lo, 100 * hi, n=r.n, test="Wilson",
        source="table_abstention_v2fix.csv", note=f"accuracy among answered {100 * r.acc_answered:.1f}")
ex = pd.read_json(os.path.join(SLAKE_R, "examples.jsonl"), lines=True); ex["abst"] = ex.pred.astype(str).str.lower().eq("cannot")
for (m, cell), h in ex.groupby(["model", "cell"]):
    st = cell.split("|")[0][4:]; lay = "image first" if cell.endswith("imgfirst") else "question first"
    k = int(h.abst.sum()); lo, hi = wilson(k, len(h)); ans = h[~h.abst]
    add("SLAKE", "6 abstention (Cannot / 'I cannot tell' offered)", f"{st}, {lay}", m, 100 * k / len(h), 100 * lo, 100 * hi, n=len(h), test="Wilson",
        source="slake_rq345_week6/examples.jsonl", note=f"accuracy among answered {100 * ans.correct.astype(bool).mean():.1f}")
pass  # paired abstention tests: see the generic block below

# ------------------------------------------------------------------ PMC-VQA and OmniMedVQA (one run, dataset column)
for ds in ("PMC-VQA", "OmniMedVQA"):
    cells = pd.read_csv(P("mcvqa_audit_v2", "table_cells_clustered_v2fix.csv")); cells = cells[cells.dataset == ds]
    raw = read_cells(P("mcvqa_audit_v2", "examples.jsonl"), {"img=real|q=orig|o=orig|p=base", "img=black|q=orig|o=orig|p=base"}, ds)
    for m in MODELS:
        for im in ("real", "black"):
            v = raw[(m, f"img={im}|q=orig|o=orig|p=base")]; k = sum(bool(r["correct"]) for r in v.values()); lo, hi = wilson(k, len(v))
            add(ds, "1 baseline", f"accuracy, {im} image, question first (%)", m, 100 * k / len(v), 100 * lo, 100 * hi, n=len(v), test="Wilson", source="examples.jsonl")
    fam = pd.read_csv(P("mcvqa_audit_v2", "table_image_family_revised_v2fix.csv")); fam = fam[fam.dataset == ds]
    for _, r in fam.iterrows():
        add(ds, "2 image ablation (change vs real, question first)", img_key(r.contrast), r.model, r.change_points, r.ci_lo_points, r.ci_hi_points, r.p,
            r.p_holm_revised, r.n, r.test + "; Holm per model over 6 conditions + pooled mismatch", "table_image_family_revised_v2fix.csv")
    did = pd.read_csv(P("mcvqa_audit_v2", "table_image_dependence_did_v2fix.csv")); did["p_holm"] = holm(did.p); did = did[did.dataset == ds]
    for _, r in did.iterrows():
        add(ds, "3 DiD (MedGemma minus Gemma 3 image gap)", "question first: real vs " + ("black" if "black" in r.contrast else "mismatch (3 draws)"), "MG-G3",
            r.did_points, r.ci_lo_points, r.ci_hi_points, r.p, r.p_holm, r.n, "cluster sign-flip; Holm over 4 rows (both datasets)", "table_image_dependence_did_v2fix.csv")
    gap = pd.read_csv(P("mcvqa_audit_v2", "table_model_paired_v2fix.csv")); g = gap[(gap.dataset == ds) & (gap.cell == "img=real|q=orig|o=orig|p=base")].iloc[0]
    add(ds, "4 model gap (real image)", "question first", "MG-G3", g.diff_points, g.ci_lo_points, g.ci_hi_points, g.p_mcnemar, n=g.n,
        test="exact McNemar; image-clustered CI", source="table_model_paired_v2fix.csv")
    if IMGF:                                                       # image-first run (mcvqa_imgfirst_week6)
        g2 = pd.read_csv(os.path.join(IMGF, "table_model_gap_week6.csv")); g2 = g2[(g2.dataset == ds) & (g2.cell == "img=real|q=orig|o=orig|p=imgfirst")].iloc[0]
        add(ds, "4 model gap (real image)", "image first", "MG-G3", g2.diff_points, g2.ci_lo_points, g2.ci_hi_points, g2.p_mcnemar, g2.p_mcnemar_holm, g2.n,
            "exact McNemar; Holm over 4 cells (2 datasets x 2 layouts)", "mcvqa_imgfirst_week6/table_model_gap_week6.csv")
        lay_ = pd.read_csv(os.path.join(IMGF, "table_layout_effect_week6.csv")); lay_ = lay_[(lay_.dataset == ds) & (lay_.image == "real")]
        for _, r in lay_.iterrows():
            add(ds, "5 layout effect (image first minus question first, real image)", "accuracy change", r.model, r.change_points, r.ci_lo_points, r.ci_hi_points,
                r.p_mcnemar, r.p_mcnemar_holm, r.n, "exact McNemar; Holm over 12 layout tests (2 models x 3 images x 2 datasets)", "mcvqa_imgfirst_week6/table_layout_effect_week6.csv")
        d2 = pd.read_csv(os.path.join(IMGF, "table_image_dependence_did_week6.csv")); d2 = d2[(d2.dataset == ds) & d2.contrast.str.startswith("image first")]
        for _, r in d2.iterrows():
            add(ds, "3 DiD (MedGemma minus Gemma 3 image gap)", "image first: real vs " + ("black" if "black" in r.contrast else "mismatch (3 draws)"), "MG-G3",
                r.did_points, r.ci_lo_points, r.ci_hi_points, r.p, r.p_holm, r.n, "cluster sign-flip; Holm over 4 rows (this dataset, both layouts)", "mcvqa_imgfirst_week6/table_image_dependence_did_week6.csv")
    else:
        add(ds, "4 model gap (real image)", "image first", "MG-G3", np.nan, note="pending: mcvqa_imgfirst_week6")
        add(ds, "5 layout effect (image first minus question first, real image)", "accuracy change", "both", np.nan, note="pending: mcvqa_imgfirst_week6")
    ab = pd.read_csv(P("mcvqa_audit_v2", "table_abstention_v2fix.csv")); ab = ab[ab.dataset == ds]
    for _, r in ab.iterrows():
        lo, hi = wilson(round(r.abstain_rate * r.n), r.n)
        add(ds, "6 abstention (Cannot / 'I cannot tell' offered)", f"{r.state}, question first", r.model, 100 * r.abstain_rate, 100 * lo, 100 * hi, n=r.n,
            test="Wilson", source="table_abstention_v2fix.csv", note=f"accuracy among answered {100 * r.acc_answered:.1f}")
    if IMGF:
        ab2 = pd.read_csv(os.path.join(IMGF, "table_abstention_week6.csv")); ab2 = ab2[(ab2.dataset == ds) & ab2.cell.str.endswith("imgfirst")]
        for _, r in ab2.iterrows():
            lo, hi = wilson(round(r.abstain_rate * r.n), r.n)
            add(ds, "6 abstention (Cannot / 'I cannot tell' offered)", f"{r.state}", r.model, 100 * r.abstain_rate, 100 * lo, 100 * hi, n=r.n, test="Wilson",
                source="mcvqa_imgfirst_week6/table_abstention_week6.csv", note=f"accuracy among answered {100 * r.acc_answered:.1f}")
    cal = pd.read_csv(P("mcvqa_audit_v2", "table_calibration_v2fix.csv")); cal = cal[cal.dataset == ds]
    for _, r in cal[cal.cell.isin(["img=real|q=orig|o=orig|p=base", "img=black|q=orig|o=orig|p=base"])].iterrows():
        add(ds, "7 calibration", f"ECE, {'real' if 'real' in r.cell else 'black'} image", r.model, r.ece, n=r.n, source="table_calibration_v2fix.csv", note=f"mean confidence {r.mean_conf:.3f}")

# ------------------------------------------------------------------ MedXpertQA (week-5 baseline cells + week-6 matrix tables)
ds = "MedXpertQA"; MX = P("medxpertqa_repro_week5")
want = {f"img={im}|q=orig|o=orig|p={p}" for im in ("real", "black", "mismatch", "mismatch2", "mismatch3") for p in ("base", "imgfirst")}
raw = read_cells(os.path.join(MX, "examples.jsonl"), want)
cor = lambda m, c: pd.Series({i: bool(r["correct"]) for i, r in raw[(m, c)].items()})
for m in MODELS:
    for im in ("real", "black"):
        v = cor(m, f"img={im}|q=orig|o=orig|p=base"); lo, hi = wilson(int(v.sum()), len(v))
        add(ds, "1 baseline", f"accuracy, {im} image, question first (%)", m, 100 * v.mean(), 100 * lo, 100 * hi, n=len(v), test="Wilson", source="examples.jsonl")
MXM = MEDX_M                                                     # week-6 matrix run (same table layout as SLAKE week 6)
fam = pd.read_csv(os.path.join(MXM, "table_image_family_week6.csv"))
for _, r in fam.iterrows():
    add(ds, "2 image ablation (change vs real, question first)", img_key(r.contrast), r.model, r.change_points, r.ci_lo_points, r.ci_hi_points, r.p,
        r.p_holm_revised, r.n, r.test + "; Holm per model over 6 conditions + pooled mismatch", "table_image_family_week6.csv")
did = pd.read_csv(os.path.join(MXM, "table_image_dependence_did_week6.csv"))
for _, r in did.iterrows():
    c = r.contrast.lower()
    if not any(k in c for k in ("black", "mismatch")): continue
    lay = "image first" if c.startswith("image") else "question first"
    add(ds, "3 DiD (MedGemma minus Gemma 3 image gap)", f"{lay}: real vs {'black' if 'black' in c else 'mismatch (3 draws)'}", "MG-G3",
        r.did_points, r.ci_lo_points, r.ci_hi_points, r.p, r.p_holm, r.n, f"cluster sign-flip; Holm over {len(did)} rows", "table_image_dependence_did_week6.csv")
gap = pd.read_csv(os.path.join(MXM, "table_model_gap_week6.csv"))
for cell, lab in (("img=real|q=orig|o=orig|p=base", "question first"), ("img=real|q=orig|o=orig|p=imgfirst", "image first")):
    g = gap[gap.cell == cell].iloc[0]
    add(ds, "4 model gap (real image)", lab, "MG-G3", g.diff_points, g.ci_lo_points, g.ci_hi_points, g.p_mcnemar, g.p_mcnemar_holm, g.n,
        f"exact McNemar; Holm over {len(gap)} cells", "table_model_gap_week6.csv")
vb = pd.read_csv(os.path.join(MXM, "table_vs_baseline_week6.csv"))
for _, r in vb[vb.cell == "img=real|q=orig|o=orig|p=imgfirst"].iterrows():
    add(ds, "5 layout effect (image first minus question first, real image)", "accuracy change", r.model, r.change_points, r.ci_lo_points, r.ci_hi_points,
        r.p_mcnemar, r.p_holm, r.n, "exact McNemar; Holm within E4 prompt family", "table_vs_baseline_week6.csv")
ab = pd.read_csv(os.path.join(MXM, "table_abstention_week6.csv"))
for _, r in ab.iterrows():
    lo, hi = wilson(round(r.abstain_rate * r.n), r.n)
    add(ds, "6 abstention (Cannot / 'I cannot tell' offered)", f"{r.state}, question first", r.model, 100 * r.abstain_rate, 100 * lo, 100 * hi, n=r.n,
        test="Wilson", source="table_abstention_week6.csv", note=f"accuracy among answered {100 * r.acc_answered:.1f}")
cal = pd.read_csv(os.path.join(MXM, "table_calibration_week6.csv"))
for _, r in cal[cal.cell.isin(["img=real|q=orig|o=orig|p=base", "img=black|q=orig|o=orig|p=base"])].iterrows():
    add(ds, "7 calibration", f"ECE, {'real' if 'real' in r.cell else 'black'} image", r.model, r.ece, n=r.n, source="table_calibration_week6.csv", note=f"mean confidence {r.mean_conf:.3f}")


# ------------------------------------------------------------------ paired abstention test, same way for every dataset (exact McNemar, item level)
def is_abst(r):
    if "abstain" in r and r["abstain"] is not None: return bool(r["abstain"])
    pr = str(r.get("pred", "")).strip()
    if pr.lower() == "cannot": return True
    soi = r.get("shown_orig_idx")
    if soi and len(pr) == 1 and pr in "ABCDEF" and "ABCDEF".index(pr) < len(soi): return soi["ABCDEF".index(pr)] == -3     # week-6 matrix rows: -3 marks the added 'I cannot tell' option
    opts = r.get("options_shown") or []
    return bool(opts) and pr in "ABCDEF" and len(pr) == 1 and "ABCDEF".index(pr) < len(opts) and opts["ABCDEF".index(pr)].lower().startswith("i cannot tell")
ABSRC = {"VQA-RAD": (P("vqarad_audit_v2", "examples.jsonl"), None, {f"img={i}|q=orig|p=abstain": f"{i}, question first" for i in ("real", "black", "mismatch")}),
         "SLAKE": (os.path.join(SLAKE_R, "examples.jsonl"), None, {f"img={i}|q=orig|p={p}": f"{i}, {'image' if p.endswith('imgfirst') else 'question'} first"
                                                                    for i in ("real", "black", "mismatch") for p in ("abstain", "abstain_imgfirst")} | {"img=noimage|q=orig|p=abstain": "noimage, question first"}),
         "PMC-VQA": (P("mcvqa_audit_v2", "examples.jsonl"), "PMC-VQA", {f"img={i}|q=orig|o=idk|p=base": f"{i}, question first" for i in ("real", "black", "mismatch")}),
         "OmniMedVQA": (P("mcvqa_audit_v2", "examples.jsonl"), "OmniMedVQA", {f"img={i}|q=orig|o=idk|p=base": f"{i}, question first" for i in ("real", "black", "mismatch")}),
         "MedXpertQA": (os.path.join(MEDX_M, "examples.jsonl"), None, {f"img={i}|q=orig|o=idk|p=base": f"{i}, question first" for i in ("real", "black", "mismatch")})}
for ds_, (path, tag, cmap) in ABSRC.items():
    rw = read_cells(path, set(cmap), tag)
    for cell, lab in cmap.items():
        if (MG, cell) not in rw or (G3, cell) not in rw: continue
        ids = sorted(set(rw[(MG, cell)]) & set(rw[(G3, cell)]))
        A = np.array([is_abst(rw[(MG, cell)][i]) for i in ids]); B = np.array([is_abst(rw[(G3, cell)][i]) for i in ids])
        x, y, p = mcnemar(A, B)
        add(ds_, "6 abstention (Cannot / 'I cannot tell' offered)", f"{lab}: MedGemma minus Gemma 3", "MG-G3", 100 * (A.mean() - B.mean()), p=p, n=len(ids),
            test="exact McNemar (item level)", source=os.path.basename(path), note=f"discordant {x}/{y}")

if IMGF:
    for ds_ in ("PMC-VQA", "OmniMedVQA"):
        cmap = {f"img={i}|q=orig|o=idk|p=imgfirst": f"{i}, image first" for i in ("real", "black", "mismatch")}
        rw = read_cells(os.path.join(IMGF, "examples.jsonl"), set(cmap), ds_)
        for cell, lab in cmap.items():
            ids = sorted(set(rw[(MG, cell)]) & set(rw[(G3, cell)]))
            A = np.array([is_abst(rw[(MG, cell)][i]) for i in ids]); B = np.array([is_abst(rw[(G3, cell)][i]) for i in ids]); x, y, p = mcnemar(A, B)
            add(ds_, "6 abstention (Cannot / 'I cannot tell' offered)", f"{lab}: MedGemma minus Gemma 3", "MG-G3", 100 * (A.mean() - B.mean()), p=p, n=len(ids),
                test="exact McNemar (item level)", source="mcvqa_imgfirst_week6/examples.jsonl", note=f"discordant {x}/{y}")

# ------------------------------------------------------------------ item groups (real vs black, same prompt), all datasets, from the raw records
def groups(r_, b_):
    ids = sorted(set(r_) & set(b_)); R = np.array([r_[i] for i in ids]); B = np.array([b_[i] for i in ids])
    return [100 * np.mean(R & ~B), 100 * np.mean(R & B), 100 * np.mean(~R & B), 100 * np.mean(~R & ~B), 100 * R.mean() * B.mean(), len(ids)]
GSRC = {"VQA-RAD": (P("vqarad_audit_v2", "examples.jsonl"), None, "img={}|q=orig|p={}"), "SLAKE": (P("slake_repro_week5", "examples.jsonl"), None, "img={}|q=orig|p={}"),
        "PMC-VQA": (P("mcvqa_audit_v2", "examples.jsonl"), "PMC-VQA", "img={}|q=orig|o=orig|p={}"), "OmniMedVQA": (P("mcvqa_audit_v2", "examples.jsonl"), "OmniMedVQA", "img={}|q=orig|o=orig|p={}"),
        "MedXpertQA": (os.path.join(MX, "examples.jsonl"), None, "img={}|q=orig|o=orig|p={}")}
for ds_, (path, tag, fmt) in GSRC.items():
    cs = {fmt.format(i, p) for i in ("real", "black") for p in ("base", "imgfirst")}
    rw = read_cells(path, cs, tag)
    if IMGF and ds_ in ("PMC-VQA", "OmniMedVQA"): rw |= read_cells(os.path.join(IMGF, "examples.jsonl"), {c for c in cs if c.endswith("imgfirst")}, tag)
    for m in MODELS:
        for p, lab in (("base", "question first"), ("imgfirst", "image first")):
            a, b = rw.get((m, fmt.format("real", p))), rw.get((m, fmt.format("black", p)))
            if not a or not b: continue
            g = groups({i: bool(r["correct"]) for i, r in a.items()}, {i: bool(r["correct"]) for i, r in b.items()})
            for name, v in zip(("right only with image", "right even without image", "right only without image", "wrong in both", "independence reference"), g[:5]):
                add(ds_, "8 item groups (real vs black, same prompt; % of items)", f"{lab}: {name}", m, v, n=g[5], source=os.path.basename(path))

# ------------------------------------------------------------------ write
df = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); df.to_csv(os.path.join(OUT, "cross_dataset_week6.csv"), index=False)
DS = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]
from decimal import Decimal, ROUND_HALF_UP
def r1(x, sign=False):
    """one decimal, half up (72.25 -> 72.3, as in the results log), proper minus sign"""
    v = Decimal(repr(round(float(x), 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if v == 0: v = abs(v)
    out = (f"{v:+}" if sign else f"{v}"); return out.replace("-", "−")
def fmt_v(r, pct=False):
    if pd.isna(r.value): return "pending" if "pending" in str(r.note) else "–"
    s = r1(r.value, sign=True) if (r.section[0] in "2345" or r.model == "MG-G3") else (f"{r.value:.3f}" if r.section[0] == "7" else r1(r.value))
    if not pd.isna(r.ci_lo): s += f" ({r1(max(r.ci_lo, 0) if r.section[0] in '16' else r.ci_lo)}, {r1(r.ci_hi)})"
    ph = r.p_holm if not pd.isna(r.p_holm) else np.nan
    if not pd.isna(ph): s += f"; H {'<0.001' if ph < 0.001 else f'{ph:.3f}' if ph < 0.01 else f'{ph:.2f}'}"
    elif not pd.isna(r.p): s += f"; p {'<0.001' if r.p < 0.001 else f'{r.p:.3f}' if r.p < 0.01 else f'{r.p:.2f}'}"
    return s
md = []
for sec in sorted(df.section.unique()):
    md.append(f"\n#### {sec}\n"); s = df[df.section == sec]
    whos = [w for w in (MG, G3, "MG-G3", "both") if w in set(s.model)]
    for who in whos:
        t_ = s[s.model == who]; mets = list(dict.fromkeys(t_.metric))
        if sec.startswith("2"): mets = [m_ for m_ in IMG_ORDER if m_ in mets]
        if sec.startswith("6"): mets = sorted(mets, key=lambda m_: (("image first" in m_), ("noimage" in m_), ["real", "black", "mismatch", "noimage", "all"].index(next((k for k in ["real", "black", "mismatch", "noimage", "all"] if m_.startswith(k)), "all"))))
        lab = {MG: "MedGemma", G3: "Gemma 3", "MG-G3": "MedGemma minus Gemma 3", "both": "both models"}[who]
        md.append(f"\n{lab}\n\n| | " + " | ".join(DS) + " |\n|---|" + "---|" * len(DS))
        for met in mets:
            cells_ = []
            for ds_ in DS:
                r = t_[(t_.metric == met) & (t_.dataset == ds_)]
                cells_.append(fmt_v(r.iloc[0]) if len(r) else "n/a")
            md.append(f"| {met} | " + " | ".join(cells_) + " |")
open(os.path.join(OUT, "cross_dataset_week6.md"), "w").write("\n".join(md) + "\n")
print(len(df), "rows ->", OUT)
