# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Week 9: PathVQA added as the sixth dataset (full run, both models complete). Build the paper figures from the recorded runs folder. Reads only; writes PDF + PNG + source-data CSV per figure.

Usage:  python figures/make_figures.py <runs_dir> <out_dir>
Every plotted number is also written to <out_dir>/<figure>_data.csv so it can be checked against the result tables.
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(__file__))
import style as S

RUNS, OUT = sys.argv[1], sys.argv[2]
MODELS = ["medgemma-4b-it", "gemma-3-4b-it"]
S.use()

def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - s) / d, (c + s) / d

def read_cells(path, cells):
    """{(model, dataset, cell): {item_id: correct}} for the named cells only (streams large files)."""
    out = {}
    with open(path) as f:
        for line in f:
            if not any(c in line for c in cells): continue
            r = json.loads(line)
            if r["cell"] not in cells or r.get("applicable", True) is False: continue
            out.setdefault((r["model"], r.get("dataset", ""), r["cell"]), {})[r["item_id"]] = bool(r["correct"])
    return out

# ---------------------------------------------------------------- data sources
P = lambda *a: os.path.join(RUNS, *a)
YN_REAL, YN_BLACK = "img=real|q=orig|p=base", "img=black|q=orig|p=base"
YN_REAL_IF, YN_BLACK_IF = "img=real|q=orig|p=imgfirst", "img=black|q=orig|p=imgfirst"
MC_REAL, MC_BLACK = "img=real|q=orig|o=orig|p=base", "img=black|q=orig|o=orig|p=base"
MC_REAL_IF, MC_BLACK_IF = "img=real|q=orig|o=orig|p=imgfirst", "img=black|q=orig|o=orig|p=imgfirst"

SRC = {  # dataset -> (file, dataset tag inside file, real qf, black qf, real if, black if, floor, floor label)
    "VQA-RAD":    (P("vqarad_audit_v2", "examples.jsonl"), "", YN_REAL, YN_BLACK, YN_REAL_IF, YN_BLACK_IF),
    "SLAKE":      (P("slake_repro_week5", "examples.jsonl"), "", YN_REAL, YN_BLACK, YN_REAL_IF, YN_BLACK_IF),
    "PMC-VQA":    (P("mcvqa_audit_v2", "examples.jsonl"), "PMC-VQA", MC_REAL, MC_BLACK, MC_REAL_IF, MC_BLACK_IF),
    "OmniMedVQA": (P("mcvqa_audit_v2", "examples.jsonl"), "OmniMedVQA", MC_REAL, MC_BLACK, MC_REAL_IF, MC_BLACK_IF),
    "MedXpertQA": (P("medxpertqa_repro_week5", "examples.jsonl"), "", MC_REAL, MC_BLACK, MC_REAL_IF, MC_BLACK_IF),
    "PathVQA":    (P("pathvqa_layout_week7", "examples.jsonl"), "", YN_REAL, YN_BLACK, YN_REAL_IF, YN_BLACK_IF),
}
FLOOR = {"VQA-RAD": (53.0, "always “no”"), "SLAKE": (50.7, "always “no”"), "MedXpertQA": (21.2, "always “E”"),
         "PMC-VQA": (31.9, "always “B”"), "OmniMedVQA": (27.5, "chance"), "PathVQA": (54.0, "always “yes”")}

cache = {}
for ds, (path, tag, *cells) in SRC.items():
    key = path
    if key not in cache: cache[key] = read_cells(path, {c for d_, v in SRC.items() if v[0] == path for c in v[2:] if c and not (d_ in ("PMC-VQA", "OmniMedVQA") and "imgfirst" in c)})
# image-first cells of PMC-VQA / OmniMedVQA come from the week-6 run (base cells stay in the week-4 file)
IF_PATH = P("mcvqa_imgfirst_week6", "examples.jsonl")
IF_DS = ("PMC-VQA", "OmniMedVQA")
cache[IF_PATH] = read_cells(IF_PATH, {MC_REAL_IF, MC_BLACK_IF})
def item_correct(ds, model, cell):
    path, tag = SRC[ds][0], SRC[ds][1]
    if ds in IF_DS and cell in (MC_REAL_IF, MC_BLACK_IF): path = IF_PATH
    return cache[path].get((model, tag, cell))

# ================================================================ Fig: DiD forest
def did_rows():
    rows = []
    v = pd.read_csv(P("vqarad_audit_v2", "table_image_dependence_did_v2fix.csv")); v["p_holm"] = holm(v.p)
    for _, r in v.iterrows():
        rows.append(dict(dataset="VQA-RAD", layout="image first" if r.contrast.startswith("image-first") else "question first",
                         contrast="black" if "black" in r.contrast else "wrong image", did=r.did_points, lo=r.ci_lo_points, hi=r.ci_hi_points,
                         p=r.p, p_holm=r.p_holm, family="VQA-RAD, 3 rows"))
    s = pd.read_csv(P("slake_matrix_week6", "table_image_dependence_did_week6.csv"))
    for _, r in s.iterrows():
        if not any(k in r.contrast for k in ("black", "mismatch")): continue
        rows.append(dict(dataset="SLAKE", layout="image first" if r.contrast.startswith("image first") else "question first",
                         contrast="black" if "black" in r.contrast else "wrong image", did=r.did_points, lo=r.ci_lo_points, hi=r.ci_hi_points,
                         p=r.p, p_holm=r.p_holm, family="SLAKE, 9 rows"))
    m = pd.read_csv(P("mcvqa_imgfirst_week6", "table_image_dependence_did_week6.csv"))   # question-first rows repeat week 4; Holm per dataset, 4 rows
    for _, r in m.iterrows():
        rows.append(dict(dataset=r.dataset, layout="image first" if r.contrast.startswith("image first") else "question first",
                         contrast="black" if "black" in r.contrast else "wrong image", did=r.did_points, lo=r.ci_lo_points, hi=r.ci_hi_points,
                         p=r.p, p_holm=r.p_holm, family=r.dataset + ", 4 rows"))
    x = pd.read_csv(P("medxpertqa_matrix_week6", "table_image_dependence_did_week6.csv"))   # Holm over 9 rows
    x = x[x.contrast.str.contains("black|mismatch")]
    for _, r in x.iterrows():
        rows.append(dict(dataset="MedXpertQA", layout="image first" if r.contrast.startswith("image first") else "question first",
                         contrast="black" if "black" in r.contrast else "wrong image", did=r.did_points, lo=r.ci_lo_points, hi=r.ci_hi_points,
                         p=r.p, p_holm=r.p_holm, family="MedXpertQA, 9 rows"))
    t = pd.read_csv(P("pathvqa_full_week7", "table_image_dependence_did_week7.csv"))   # Holm over its 9 rows (in the file)
    t = t[t.contrast.str.contains("black|mismatch")]
    for _, r in t.iterrows():
        rows.append(dict(dataset="PathVQA", layout="image first" if r.contrast.startswith("image first") else "question first",
                         contrast="black" if "black" in r.contrast else "wrong image", did=r.did_points, lo=r.ci_lo_points, hi=r.ci_hi_points,
                         p=r.p, p_holm=r.p_holm, family="PathVQA, 9 rows"))
    return pd.DataFrame(rows)

def fig_did():
    d = did_rows(); d.to_csv(os.path.join(OUT, "fig_did_data.csv"), index=False)
    order_ds = ["VQA-RAD", "SLAKE", "PathVQA", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]
    order_row = [("black", "question first"), ("black", "image first"), ("wrong image", "question first"), ("wrong image", "image first")]
    fig, (ax, at) = plt.subplots(1, 2, figsize=(S.TEXT_W, 3.35), sharey=True, gridspec_kw=dict(width_ratios=[2.2, 1.0], wspace=0.0))
    ticks, labels, bold, y = [], [], [], 0
    for ds in order_ds:
        sub = d[d.dataset == ds]
        ticks.append(y); labels.append(ds); bold.append(True); y += 1
        none_if = not len(sub[sub.layout == "image first"])      # no image-first cells at all: one "not run" row
        for c, l in (order_row if not none_if else [order_row[0], order_row[2], order_row[3]]):
            r = sub[(sub.contrast == c) & (sub.layout == l)]
            if none_if and l == "image first" and c == "black": continue          # drawn once, after the question-first rows
            ticks.append(y); labels.append((f"{'black' if c == 'black' else 'wrong'} image · {l}") if not (none_if and l == "image first") else "image first (both)"); bold.append(False)
            if not len(r):                                   # cell was not run: say so
                ax.text(0.8, y, "not run", ha="left", va="center", fontsize=7.2, style="italic", color=S.INK2)
                y += 1; continue
            r = r.iloc[0]; det = r.p_holm < 0.05; shape = "D" if l == "image first" else "o"
            ax.plot([r.lo, r.hi], [y, y], color=S.INK, lw=1.2, solid_capstyle="butt", zorder=2)
            ax.plot(r.did, y, marker=shape, ms=5.2, mfc=S.INK if det else "white", mec=S.INK, mew=1.2, zorder=3)
            p_txt = "<0.001" if r.p_holm < 0.001 else (f"{r.p_holm:.3f}" if r.p_holm < 0.01 else f"{r.p_holm:.2f}") + ("" if det else "†")
            at.text(0.03, y, f"{r.did:+.1f}  [{r.lo:.1f}, {r.hi:.1f}]".replace("-", "−"), va="center", ha="left", fontsize=7.2, color=S.INK, transform=at.get_yaxis_transform())
            at.text(0.99, y, p_txt, va="center", ha="right", fontsize=7.2, color=S.INK, transform=at.get_yaxis_transform())
            y += 1
        y += 0.3
    ax.axvline(0, color=S.FLOOR, lw=0.8, zorder=1)
    ax.set_yticks(ticks); ax.set_yticklabels(labels); ax.set_ylim(y - 0.55, -1.3)
    for t, b_ in zip(ax.get_yticklabels(), bold):
        t.set_fontsize(7.5); t.set_color(S.INK)
        if b_: t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(-12, 34); ax.set_xlabel("MedGemma minus Gemma 3: accuracy lost without the image (points, 95% CI)", fontsize=7.5)
    ax.text(-0.6, -0.95, "← Gemma 3 loses more", ha="right", va="center", fontsize=7.2, color=S.INK2)
    ax.text(0.6, -0.95, "MedGemma loses more →", ha="left", va="center", fontsize=7.2, color=S.INK2)
    at.axis("off")
    at.text(0.03, -0.95, "DiD [95% CI]", ha="left", va="center", fontsize=7.2, color=S.INK2, transform=at.get_yaxis_transform())
    at.text(0.99, -0.95, "Holm p", ha="right", va="center", fontsize=7.2, color=S.INK2, transform=at.get_yaxis_transform())
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=S.INK, mec=S.INK, label="question first"),
                        Line2D([], [], marker="D", ls="", mfc=S.INK, mec=S.INK, label="image first (MedGemma's layout)"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=S.INK, mew=1.2, label="open, †: not detected after Holm")],
               loc="outside lower center", ncol=3, fontsize=7.2)
    S.save(fig, OUT, "fig_did")

# ================================================================ Fig: image position
def acc(ds, model, cell):
    c = item_correct(ds, model, cell)
    if c is None: return None
    k, n = sum(c.values()), len(c); lo, hi = wilson(k, n); return 100 * k / n, 100 * lo, 100 * hi, n

def fig_layout():
    dsets = ["VQA-RAD", "SLAKE", "PathVQA", "MedXpertQA"]; rows = []
    MARK = {"medgemma-4b-it": "o", "gemma-3-4b-it": "s"}; DODGE = {"medgemma-4b-it": -0.045, "gemma-3-4b-it": 0.045}
    fig, axes = plt.subplots(1, 4, figsize=(S.TEXT_W, 1.95), sharey=False, gridspec_kw=dict(wspace=0.38, right=0.97))
    for ax, ds in zip(axes, dsets):
        _, _, rq, bq, ri, bi = SRC[ds]; n_ = None
        for m in MODELS:
            for img, (cq, ci), ls in (("real", (rq, ri), "-"), ("black", (bq, bi), (0, (3, 2)))):
                a = [acc(ds, m, cq), acc(ds, m, ci)]; n_ = a[0][3]
                for lay, v in zip(("question first", "image first"), a):
                    rows.append(dict(dataset=ds, model=m, image=img, layout=lay, acc=v[0], lo=v[1], hi=v[2], n=v[3]))
                xs = [0 + DODGE[m], 1 + DODGE[m]]; ys = [a[0][0], a[1][0]]; col = S.MODEL_COLOR[m]
                ax.plot(xs, ys, color=col, ls=ls, lw=1.5 if img == "real" else 1.0, marker=MARK[m], ms=4.6,
                        mfc=col if img == "real" else "white", mec=col, mew=1.1, zorder=3)
                for x_, v in zip(xs, a): ax.plot([x_, x_], [v[1], v[2]], color=col, lw=0.8, alpha=0.7, zorder=2)
        lo_ = {"VQA-RAD": 45, "SLAKE": 45, "PathVQA": 45, "MedXpertQA": 0}[ds]
        ax.set_ylim(lo_, lo_ + 45)                                   # same 45-point span in every panel
        ax.axhline(FLOOR[ds][0], color=S.FLOOR, lw=0.8, ls=(0, (1, 2)), zorder=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["question\nfirst", "image\nfirst"]); ax.set_xlim(-0.3, 1.3)
        ax.set_title(f"{ds}\n(n={n_:,})", loc="left", fontweight="bold", fontsize=7.5)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        if ax is axes[0]: ax.set_ylabel("Accuracy (%)")
    handles = [Line2D([], [], color=S.MG, lw=1.5, marker="o", ms=4.6, label="MedGemma 4B, real image"),
               Line2D([], [], color=S.MG, lw=1.0, ls=(0, (3, 2)), marker="o", ms=4.6, mfc="white", label="MedGemma 4B, black image"),
               Line2D([], [], color=S.G3, lw=1.5, marker="s", ms=4.6, label="Gemma 3 4B, real image"),
               Line2D([], [], color=S.G3, lw=1.0, ls=(0, (3, 2)), marker="s", ms=4.6, mfc="white", label="Gemma 3 4B, black image"),
               Line2D([], [], color=S.FLOOR, lw=0.8, ls=(0, (1, 2)), label="most common answer")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=7.2)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig_layout_data.csv"), index=False)
    S.save(fig, OUT, "fig_layout")

# ================================================================ Fig: item groups
GROUPS = ["right only with image", "right even without image", "right only without image", "wrong in both"]
def groups(ds, model, real_cell, black_cell):
    r, b = item_correct(ds, model, real_cell), item_correct(ds, model, black_cell)
    ids = sorted(set(r) & set(b)); n = len(ids)
    g = [sum(r[i] and not b[i] for i in ids), sum(r[i] and b[i] for i in ids), sum(b[i] and not r[i] for i in ids), sum(not r[i] and not b[i] for i in ids)]
    ar, ab = np.mean([r[i] for i in ids]), np.mean([b[i] for i in ids])
    return [100 * x / n for x in g], n, 100 * ar * ab   # last: expected "right even without" if the two answers were independent

GCOL = {"right only with image": ("#2b2b2b", None, "white"), "right even without image": ("#8f8f8f", None, S.INK),
        "right only without image": ("#d9d9d9", "////", S.INK), "wrong in both": ("#f4f4f4", None, S.INK)}
def fig_groups():
    rows = []; dsets = ["VQA-RAD", "SLAKE", "PathVQA", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]
    panels = [("a  Question first (base prompt)", 2, 3), ("b  Image first (MedGemma's own layout)", 4, 5)]
    MARK = {"medgemma-4b-it": "o", "gemma-3-4b-it": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(S.TEXT_W, 2.95), sharey=True, gridspec_kw=dict(wspace=0.04))
    for ax, (title, ir, ib) in zip(axes, panels):
        y = 0; yt, yl = [], []
        for ds in dsets:
            have = SRC[ds][ir] is not None
            ax.text(0, y - 0.05, ds, fontsize=7.5, fontweight="bold", va="center", ha="left", color=S.INK); y += 1.0
            for m in MODELS:
                if have:
                    g, n, indep = groups(ds, m, SRC[ds][ir], SRC[ds][ib])
                    rows.append(dict(panel=title[0], dataset=ds, model=S.MODEL_NAME[m], n=n, **dict(zip(GROUPS, g)), independent_both_right=indep))
                    left = 0
                    for name, w in zip(GROUPS, g):
                        fc, hatch, tc = GCOL[name]
                        ax.barh(y, w, left=left, height=0.84, color=fc, edgecolor="white" if hatch is None else "#7a7a7a", linewidth=0.8 if hatch is None else 0.3, hatch=hatch)
                        if w >= 6: ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7, color=tc,
                                           bbox=dict(fc="#d9d9d9", ec="none", pad=0.4) if hatch else None)
                        left += w
                    ax.plot(g[0] + indep, y - 0.46, marker="v", ms=5.2, mfc=S.INK, mec="white", mew=0.8, zorder=5, clip_on=False)
                elif m == MODELS[0]:
                    ax.text(2, y + 0.5, "not run", fontsize=7.2, style="italic", va="center", color=S.INK2)
                yt.append(y); yl.append(f"{S.MODEL_NAME[m].replace(' 4B', '')}"); y += 1
            y += 0.3
        ax.set_xlim(0, 100); ax.set_yticks(yt); ax.set_yticklabels(yl)
        if ax is not axes[0]: ax.tick_params(labelleft=False)
        ax.set_ylim(y - 0.3, -0.6)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Share of items (%)", fontsize=7.5)
    handles = [Patch(fc=GCOL[g_][0], hatch=GCOL[g_][1], ec="#7a7a7a" if GCOL[g_][1] else "#bbbbbb", lw=0.4, label=g_) for g_ in GROUPS] + \
              [Line2D([], [], marker="v", ls="", mfc=S.INK, mec="white", ms=5.5, label="expected if independent")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, columnspacing=1.0, handlelength=1.4, fontsize=7.2)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig_groups_data.csv"), index=False)
    S.save(fig, OUT, "fig_groups")

# ================================================================ Fig: answering without evidence
def fig_noevidence():
    rows = []
    v = pd.read_csv(P("vqarad_audit_v2", "table_abstention_v2fix.csv")); v["dataset"] = "VQA-RAD"
    m = pd.read_csv(P("mcvqa_audit_v2", "table_abstention_v2fix.csv"))
    mx = pd.read_csv(P("medxpertqa_matrix_week6", "table_abstention_week6.csv")); mx["dataset"] = "MedXpertQA"
    pv = pd.read_csv(P("pathvqa_full_week7", "table_abstention_week7.csv")); pv["dataset"] = "PathVQA"
    pv_if = pv[pv.cell.str.endswith("abstain_imgfirst")]; pv = pv[pv.cell.str.endswith("p=abstain")]
    ab = pd.concat([v, m, mx, pv])[["model", "dataset", "state", "n", "abstain_rate"]]
    sl = [json.loads(l) for l in open(P("slake_rq345_week6", "examples.jsonl"))]
    for mm in MODELS:
        for st in ("real", "black", "mismatch"):
            rr = [r for r in sl if r["model"] == mm and r["cell"] == f"img={st}|q=orig|p=abstain"]
            if rr: ab = pd.concat([ab, pd.DataFrame([dict(model=mm, dataset="SLAKE", state=st, n=len(rr), abstain_rate=np.mean([r["pred"] == "Cannot" for r in rr]))])])
    ab.to_csv(os.path.join(OUT, "fig_noevidence_abstain_data.csv"), index=False)
    # confidence of the forced answer, real vs black (no abstain option)
    conf = []
    for ds, (path, tag, rq, bq, *_rest) in SRC.items():
        with open(path) as f:
            acc_ = {}
            for line in f:
                if rq not in line and bq not in line: continue
                r = json.loads(line)
                if r["cell"] not in (rq, bq) or r.get("dataset", "") != tag or r.get("applicable", True) is False: continue
                acc_.setdefault((r["model"], "real" if r["cell"] == rq else "black"), []).append(r["conf"])
        for (mm, st), cs in acc_.items():
            conf.append(dict(dataset=ds, model=mm, image=st, mean_conf=float(np.mean(cs)), n=len(cs)))
    conf = pd.DataFrame(conf); conf.to_csv(os.path.join(OUT, "fig_noevidence_conf_data.csv"), index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(S.TEXT_W, 2.3), gridspec_kw=dict(width_ratios=[1.75, 1]))
    MARK = {"medgemma-4b-it": "o", "gemma-3-4b-it": "s"}
    dsets = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "PathVQA", "MedXpertQA"]
    # image-first black-image abstention: SLAKE from the RQ3-5 run, PMC-VQA / OmniMedVQA from the week-6 run
    w6 = pd.read_csv(P("mcvqa_imgfirst_week6", "table_abstention_week6.csv")); IFB = {}
    for _, r in w6[w6.state == "black, image first"].iterrows(): IFB[(r.dataset, r.model)] = 100 * r.abstain_rate
    for mm in MODELS:
        rr = [r for r in sl if r["model"] == mm and r["cell"] == "img=black|q=orig|p=abstain_imgfirst"]
        IFB[("SLAKE", mm)] = 100 * np.mean([r["pred"] == "Cannot" for r in rr])
    for _, r in pv_if[pv_if.state == "black"].iterrows(): IFB[("PathVQA", r.model)] = 100 * r.abstain_rate
    # VQA-RAD and MedXpertQA image-first abstention (week-7 runs)
    for run, ds_, cell in (("vqarad_abstain_imgfirst_week7", "VQA-RAD", "img=black|q=orig|p=abstain_imgfirst"),
                           ("medxpertqa_abstain_imgfirst_week7", "MedXpertQA", None)):
        f_ = P(run, "examples.jsonl")
        if not os.path.exists(f_): continue
        rr = [json.loads(l) for l in open(f_)]
        for mm in MODELS:
            if cell:
                x_ = [r for r in rr if r["model"] == mm and r["cell"] == cell]
                if x_: IFB[(ds_, mm)] = 100 * np.mean([str(r.get("abstain")) == "True" or str(r["pred"]).lower().startswith("cannot") for r in x_])
            else:
                x_ = [r for r in rr if r["model"] == mm and r["cell"].startswith("img=black") and "o=idk" in r["cell"] and "imgfirst" in r["cell"]]
                def idk(r):
                    soi = r.get("shown_orig_idx") or []
                    return any(v < 0 and "ABCDEFGH"[k] == r["pred"] for k, v in enumerate(soi))
                if x_: IFB[(ds_, mm)] = 100 * np.mean([idk(r) for r in x_])
    pd.DataFrame([dict(dataset=k[0], model=k[1], black_image_first_abstain_pct=v) for k, v in IFB.items()]).to_csv(os.path.join(OUT, "fig_noevidence_abstain_imgfirst_data.csv"), index=False)
    w = 0.19; real_max = 0
    for i, ds in enumerate(dsets):
        for j, mm in enumerate(MODELS):
            x = i + (j - 1.5) * w; xi = i + (j + 0.5) * w
            r = ab[(ab.dataset == ds) & (ab.model == mm)]
            b = 100 * r[r.state == "black"].abstain_rate.iloc[0]; re_ = 100 * r[r.state == "real"].abstain_rate.iloc[0]; real_max = max(real_max, re_)
            a1.bar(x, b, width=w * 0.92, color=S.MODEL_COLOR[mm], zorder=2)
            a1.plot(x, re_, marker="D", ms=4.6, mfc="white", mec=S.INK, mew=1.0, zorder=4, clip_on=False)
            a1.text(x, b + 1.2, f"{b:.0f}", ha="center", va="bottom", fontsize=7.2, color=S.INK)
            if (ds, mm) in IFB:
                a1.bar(xi, IFB[(ds, mm)], width=w * 0.92, color="white", edgecolor=S.MODEL_COLOR[mm], hatch="////", linewidth=1.0, zorder=2)
                a1.text(xi, IFB[(ds, mm)] + 1.2, f"{IFB[(ds, mm)]:.0f}", ha="center", va="bottom", fontsize=7.2, color=S.INK)
    print("max abstention with the real image (a):", round(real_max, 1))
    a1.set_xticks(range(len(dsets))); a1.set_xticklabels(["VQA-\nRAD", "SLAKE", "PMC-\nVQA", "Omni-\nMedVQA", "Path-\nVQA", "MedX-\npertQA"], fontsize=7.2); a1.set_ylim(0, 88)
    a1.set_ylabel("“Cannot tell” (%)"); a1.yaxis.grid(True); a1.set_axisbelow(True)
    a1.set_title("a)  “Cannot tell” with a black image", loc="left", fontweight="bold", fontsize=8)
    dsets2 = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "PathVQA", "MedXpertQA"]
    for i, ds in enumerate(dsets2):
        for j, mm in enumerate(MODELS):
            y = i + (j - 0.5) * 0.34
            c = conf[(conf.dataset == ds) & (conf.model == mm)].set_index("image").mean_conf; col = S.MODEL_COLOR[mm]
            a2.plot([c["real"], c["black"]], [y, y], color=col, lw=0.8, zorder=2)
            a2.plot(c["real"], y, marker=MARK[mm], ms=4.6, mfc="white", mec=col, mew=1.2, ls="", zorder=3)
            a2.plot(c["black"], y, marker=MARK[mm], ms=4.6, mfc=col, mec=col, ls="", zorder=3)
    a2.set_yticks(range(len(dsets2))); a2.set_yticklabels(dsets2, fontsize=7.2); a2.invert_yaxis(); a2.set_xlim(0.88, 1.0)
    a2.set_xticks([0.9, 0.95, 1.0]); a2.set_xlabel("Mean probability of the chosen answer", fontsize=7.5); a2.xaxis.grid(True); a2.set_axisbelow(True)
    a2.set_title("b)  Confidence of the answer", loc="left", fontweight="bold", fontsize=8)
    fig.legend(handles=[Patch(color=S.MG, label="MedGemma 4B"), Patch(color=S.G3, label="Gemma 3 4B"),
                        Patch(fc=S.INK2, label="(a) question first (solid)"), Patch(fc="white", ec=S.INK2, hatch="////", label="(a) image first (hatched)"),
                        Line2D([], [], marker="D", ls="", mfc="white", mec=S.INK, ms=4.6, label="(a) real image, same model"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=S.INK2, mew=1.2, label="(b) real image (open)"),
                        Line2D([], [], marker="o", ls="", mfc=S.INK2, mec=S.INK2, label="(b) black image (filled)")],
               loc="outside lower center", ncol=3, fontsize=7.2, columnspacing=1.0)
    S.save(fig, OUT, "fig_noevidence_v7")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_noevidence()
    print("done ->", OUT)
