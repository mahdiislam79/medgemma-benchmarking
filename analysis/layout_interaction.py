"""Layout x model interaction: (MG image-first - MG question-first) - (G3 image-first - G3 question-first), real image.
Image-clustered bootstrap CI (10,000) and cluster sign-flip test (10,000); Holm over the five datasets. Reads only.
Usage: python layout_interaction.py <runs_dir> <mcvqa_imgfirst_dir> <mc_manifest.csv> <vqarad_manifest.csv> <out.csv>"""
import csv, json, sys
import numpy as np
RUNS, IF, MCMAN, VRMAN, OUT = sys.argv[1:6]
M, G = "medgemma-4b-it", "gemma-3-4b-it"
YB, YI = "img=real|q=orig|p=base", "img=real|q=orig|p=imgfirst"
MB, MI = "img=real|q=orig|o=orig|p=base", "img=real|q=orig|o=orig|p=imgfirst"
def load(path, cell, ds=None):
    out = {}
    for line in open(path):
        if cell not in line: continue
        r = json.loads(line)
        if r["cell"] != cell or r.get("applicable", True) is False or (ds and r.get("dataset") != ds): continue
        out.setdefault(r["model"], {})[r["item_id"]] = int(r["correct"])
    return out
mc_img = {r["item_id"]: r["dataset"] + "/" + r["image_id"] for r in csv.DictReader(open(MCMAN))}
vr_img = {r["item_id"]: r["img_key"] for r in csv.DictReader(open(VRMAN))}
def slake_blocks(ids, n_blocks=48):
    # SLAKE images are not stored in the run records; each image's questions have consecutive ids,
    # so items are grouped into 48 blocks of consecutive question ids (coarser than the 96 images).
    s = sorted(ids, key=lambda x: int(x.split("_")[1])); k = len(s) / n_blocks
    return {i: int(j // k) for j, i in enumerate(s)}
E = lambda *a: "/".join([RUNS, *a, "examples.jsonl"]) if a[-1] != "IF" else IF + "/examples.jsonl"
sets = {
    "VQA-RAD": (load(E("vqarad_audit_v2"), YB), load(E("vqarad_audit_v2"), YI), lambda ids: vr_img, "image"),
    "SLAKE": (load(E("slake_repro_week5"), YB), load(E("slake_repro_week5"), YI), slake_blocks, "48 blocks of consecutive question ids"),
    "PMC-VQA": (load(E("mcvqa_audit_v2"), MB, "PMC-VQA"), load(IF + "/examples.jsonl", MI, "PMC-VQA"), lambda ids: mc_img, "image"),
    "OmniMedVQA": (load(E("mcvqa_audit_v2"), MB, "OmniMedVQA"), load(IF + "/examples.jsonl", MI, "OmniMedVQA"), lambda ids: mc_img, "image"),
    "MedXpertQA": (load(E("medxpertqa_repro_week5"), MB), load(E("medxpertqa_repro_week5"), MI), lambda ids: {i: i for i in ids}, "item (as in the week-5/6 tables)"),
}
rng = np.random.default_rng(20261120); B = 10000; rows = []
for ds, (qf, imf, clus, cl_label) in sets.items():
    ids = sorted(set(qf[M]) & set(imf[M]) & set(qf[G]) & set(imf[G]))
    cmap = clus(ids); cl = np.array([cmap[i] for i in ids]); uc, inv = np.unique(cl, return_inverse=True)
    gm = np.array([imf[M][i] - qf[M][i] for i in ids], float); gg = np.array([imf[G][i] - qf[G][i] for i in ids], float); d = gm - gg
    S = np.bincount(inv, weights=d, minlength=len(uc)); N = np.bincount(inv, minlength=len(uc)).astype(float)
    obs = d.mean()
    bs = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc)); bs.append((w * S).sum() / (w * N).sum())
    flips = np.array([(rng.choice([-1, 1], len(uc)) * S).sum() / N.sum() for _ in range(B)])
    p = (1 + (np.abs(flips) >= abs(obs) - 1e-12).sum()) / (B + 1)
    rows.append(dict(dataset=ds, n=len(ids), n_clusters=len(uc), cluster_unit=cl_label, mg_gain_points=100 * gm.mean(), g3_gain_points=100 * gg.mean(),
                     interaction_points=100 * obs, ci_lo_points=100 * np.percentile(bs, 2.5), ci_hi_points=100 * np.percentile(bs, 97.5), p=p))
ps = np.array([r["p"] for r in rows]); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for k, j in enumerate(order): run = max(run, min(1, (len(ps) - k) * ps[j])); adj[j] = run
for r, a in zip(rows, adj): r["p_holm"] = a
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
