"""Build the paper figures from the recorded runs folder. Reads only; writes PDF + PNG + source-data CSV per figure.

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
    "PMC-VQA":    (P("mcvqa_audit_v2", "examples.jsonl"), "PMC-VQA", MC_REAL, MC_BLACK, None, None),
    "OmniMedVQA": (P("mcvqa_audit_v2", "examples.jsonl"), "OmniMedVQA", MC_REAL, MC_BLACK, None, None),
    "MedXpertQA": (P("medxpertqa_repro_week5", "examples.jsonl"), "", MC_REAL, MC_BLACK, MC_REAL_IF, MC_BLACK_IF),
}
FLOOR = {"VQA-RAD": (53.0, "always “no”"), "SLAKE": (50.7, "always “no”"), "MedXpertQA": (21.2, "always “E”"),
         "PMC-VQA": (31.9, "always “B”"), "OmniMedVQA": (27.5, "chance")}

cache = {}
for ds, (path, tag, *cells) in SRC.items():
    key = path
    if key not in cache: cache[key] = read_cells(path, {c for v in SRC.values() if v[0] == path for c in v[2:] if c})
def item_correct(ds, model, cell):
    path, tag = SRC[ds][0], SRC[ds][1]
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
    m = pd.read_csv(P("mcvqa_audit_v2", "table_image_dependence_did_v2fix.csv")); m["p_holm"] = holm(m.p)
    for _, r in m.iterrows():
        rows.append(dict(dataset=r.dataset, layout="question first", contrast="black" if "black" in r.contrast else "wrong image",
                         did=r.did_points, lo=r.ci_lo_points, hi=r.ci_hi_points, p=r.p, p_holm=r.p_holm, family="PMC-VQA + OmniMedVQA, 4 rows"))
    x = pd.read_csv(P("medxpertqa_repro_week5", "table_medx_tests_week5.csv")); x = x[x.family == "F3_did"]
    for _, r in x.iterrows():
        rows.append(dict(dataset="MedXpertQA", layout="image first" if r.contrast.startswith("imgfirst") else "question first",
                         contrast="black" if "black" in r.contrast else "wrong image", did=r.diff_points, lo=r.ci_lo_points, hi=r.ci_hi_points,
                         p=r.p, p_holm=r.p_holm, family="MedXpertQA, 4 rows"))
    return pd.DataFrame(rows)

def fig_did():
    d = did_rows(); d.to_csv(os.path.join(OUT, "fig_did_data.csv"), index=False)
    order_ds = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]
    order_row = [("black", "question first"), ("black", "image first"), ("wrong image", "question first"), ("wrong image", "image first")]
    fig, (ax, at) = plt.subplots(1, 2, figsize=(S.TEXT_W, 3.15), sharey=True, gridspec_kw=dict(width_ratios=[2.45, 1.0], wspace=0.0))
    ticks, labels, bold, y = [], [], [], 0
    for ds in order_ds:
        sub = d[d.dataset == ds]
        ticks.append(y); labels.append(ds); bold.append(True); y += 1
        for c, l in order_row:
            r = sub[(sub.contrast == c) & (sub.layout == l)]
            if not len(r): continue
            r = r.iloc[0]; col = S.INK if r.p_holm < 0.05 else S.MUTED; filled = l == "image first"
            ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.3, solid_capstyle="round", zorder=2)
            ax.plot(r.did, y, marker="D" if filled else "o", ms=5, mfc=col if filled else "white", mec=col, mew=1.2, zorder=3)
            p_txt = "<0.001" if r.p_holm < 0.001 else (f"{r.p_holm:.3f}" if r.p_holm < 0.01 else f"{r.p_holm:.2f}")
            at.text(0.04, y, f"{r.did:+.1f}  [{r.lo:.1f}, {r.hi:.1f}]".replace("-", "−"), va="center", ha="left", fontsize=7.5, color=col, transform=at.get_yaxis_transform())
            at.text(0.98, y, p_txt, va="center", ha="right", fontsize=7.5, color=col, transform=at.get_yaxis_transform())
            ticks.append(y); labels.append(f"{'black' if c == 'black' else 'wrong'} image, {l}"); bold.append(False); y += 1
        y += 0.4
    ax.axvline(0, color=S.FLOOR, lw=0.8, zorder=1)
    ax.set_yticks(ticks); ax.set_yticklabels(labels); ax.set_ylim(y - 0.6, -1.2)
    for t, b_ in zip(ax.get_yticklabels(), bold):
        if b_: t.set_fontweight("bold"); t.set_color(S.INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-12, 34); ax.set_xlabel("MedGemma minus Gemma 3: accuracy lost without the image (points, 95% CI)")
    ax.text(-0.6, -0.9, "← Gemma 3 loses more", ha="right", va="center", fontsize=7.5, color=S.INK2)
    ax.text(0.6, -0.9, "MedGemma loses more →", ha="left", va="center", fontsize=7.5, color=S.INK2)
    at.axis("off")
    at.text(0.04, -0.9, "DiD [95% CI]", ha="left", va="center", fontsize=7.5, color=S.INK2, transform=at.get_yaxis_transform())
    at.text(0.98, -0.9, "Holm p", ha="right", va="center", fontsize=7.5, color=S.INK2, transform=at.get_yaxis_transform())
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=S.INK, label="question first (base prompt)"),
                        Line2D([], [], marker="D", ls="", mfc=S.INK, mec=S.INK, label="image first (MedGemma's layout)"),
                        Line2D([], [], color=S.MUTED, lw=1.3, label="not detected after Holm")],
               loc="outside lower center", ncol=3)
    S.save(fig, OUT, "fig_did")

# ================================================================ Fig: image position
def acc(ds, model, cell):
    c = item_correct(ds, model, cell)
    if c is None: return None
    k, n = sum(c.values()), len(c); lo, hi = wilson(k, n); return 100 * k / n, 100 * lo, 100 * hi, n

def fig_layout():
    dsets = ["VQA-RAD", "SLAKE", "MedXpertQA"]; rows = []
    fig, axes = plt.subplots(1, 3, figsize=(S.TEXT_W, 2.0), sharey=False)
    for ax, ds in zip(axes, dsets):
        _, _, rq, bq, ri, bi = SRC[ds]
        for m in MODELS:
            for img, (cq, ci), ls in (("real", (rq, ri), "-"), ("black", (bq, bi), (0, (3, 2)))):
                a = [acc(ds, m, cq), acc(ds, m, ci)]
                for lay, v in zip(("question first", "image first"), a):
                    rows.append(dict(dataset=ds, model=m, image=img, layout=lay, acc=v[0], lo=v[1], hi=v[2], n=v[3]))
                xs = [0, 1]; ys = [a[0][0], a[1][0]]
                ax.plot(xs, ys, color=S.MODEL_COLOR[m], ls=ls, lw=1.6 if img == "real" else 1.1,
                        marker="o", ms=4, mfc=S.MODEL_COLOR[m] if img == "real" else "white", mec=S.MODEL_COLOR[m], mew=1.1, zorder=3)
                for x_, v in zip(xs, a):
                    ax.plot([x_, x_], [v[1], v[2]], color=S.MODEL_COLOR[m], lw=0.7, alpha=0.6, zorder=2)
        ax.set_ylim(*{"VQA-RAD": (45, 90), "SLAKE": (45, 90), "MedXpertQA": (15, 30)}[ds])
        f, flab = FLOOR[ds]
        ax.axhline(f, color=S.FLOOR, lw=0.7, ls=(0, (1, 2)), zorder=1)
        ax.text(-0.22, f - 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0]), flab, fontsize=7, color=S.INK2, va="top", ha="left", zorder=4)
        if ds == "MedXpertQA": ax.set_yticks([15, 20, 25, 30])
        ax.set_xticks([0, 1]); ax.set_xticklabels(["question\nfirst", "image\nfirst"]); ax.set_xlim(-0.25, 1.3)
        ax.set_title(ds + (" (5 options)" if ds == "MedXpertQA" else ""), loc="left", fontweight="bold")
        ax.yaxis.grid(True); ax.set_axisbelow(True)
    axes[0].set_ylabel("Accuracy (%)")
    handles = [Line2D([], [], color=S.MG, lw=1.6, marker="o", ms=4, label="MedGemma 4B, real image"),
               Line2D([], [], color=S.MG, lw=1.1, ls=(0, (3, 2)), marker="o", ms=4, mfc="white", label="MedGemma 4B, black image"),
               Line2D([], [], color=S.G3, lw=1.6, marker="o", ms=4, label="Gemma 3 4B, real image"),
               Line2D([], [], color=S.G3, lw=1.1, ls=(0, (3, 2)), marker="o", ms=4, mfc="white", label="Gemma 3 4B, black image")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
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

def fig_groups():
    rows = []
    panels = [("a  Question first (base prompt)", ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "MedXpertQA"], 2, 3),
              ("b  Image first (MedGemma's own layout)", ["VQA-RAD", "SLAKE", "MedXpertQA"], 4, 5)]
    fig, axes = plt.subplots(2, 1, figsize=(S.TEXT_W, 3.35), gridspec_kw=dict(height_ratios=[5 * 2 + 2, 3 * 2 + 1.2]))
    for ax, (title, dsets, ir, ib) in zip(axes, panels):
        y = 0; yt, yl = [], []
        for ds in dsets:
            for m in MODELS:
                real_cell, black_cell = SRC[ds][ir], SRC[ds][ib]
                g, n, indep = groups(ds, m, real_cell, black_cell)
                rows.append(dict(panel=title[0], dataset=ds, model=m, n=n, **dict(zip(GROUPS, g)), independent_both_right=indep))
                left = 0
                for name, w in zip(GROUPS, g):
                    ax.barh(y, w, left=left, height=0.78, color=S.GROUP_COLORS[name], edgecolor="white", linewidth=1.0)
                    if w >= 7: ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=6.3,
                                      color="white" if name == "right only with image" else S.INK)
                    left += w
                ax.plot([g[0] + indep] * 2, [y - 0.42, y + 0.42], color=S.INK, lw=1.0)
                yt.append(y); yl.append(f"{ds} · {S.MODEL_NAME[m].replace(' 4B', '')}")
                y += 1
            y += 0.5
        ax.set_yticks(yt); ax.set_yticklabels(yl); ax.invert_yaxis(); ax.set_xlim(0, 100)
        for t in ax.get_yticklabels():
            t.set_color(S.MG if "MedGemma" in t.get_text() else S.G3)
        ax.set_title(title, loc="left", fontweight="bold"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("Share of items (%): real image vs. black image, same prompt")
    handles = [Patch(color=S.GROUP_COLORS[g_], label=g_) for g_ in GROUPS] + [Line2D([], [], color=S.INK, lw=1.0, label="expected if answers were independent")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, columnspacing=1.0, handlelength=1.4, fontsize=7.2)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig_groups_data.csv"), index=False)
    S.save(fig, OUT, "fig_groups")

# ================================================================ Fig: answering without evidence
def fig_noevidence():
    rows = []
    v = pd.read_csv(P("vqarad_audit_v2", "table_abstention_v2fix.csv")); v["dataset"] = "VQA-RAD"
    m = pd.read_csv(P("mcvqa_audit_v2", "table_abstention_v2fix.csv"))
    ab = pd.concat([v, m])[["model", "dataset", "state", "n", "abstain_rate"]]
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

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(S.TEXT_W, 2.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    dsets = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA"]
    w = 0.36
    for i, ds in enumerate(dsets):
        for j, mm in enumerate(MODELS):
            x = i + (j - 0.5) * w
            r = ab[(ab.dataset == ds) & (ab.model == mm)]
            if not len(r[r.state == "black"]):
                a1.text(x, 1.5, "pending", rotation=90, ha="center", va="bottom", fontsize=7, color=S.MUTED); continue
            b = 100 * r[r.state == "black"].abstain_rate.iloc[0]; re_ = 100 * r[r.state == "real"].abstain_rate.iloc[0]
            a1.bar(x, b, width=w * 0.92, color=S.MODEL_COLOR[mm], zorder=2)
            a1.plot([x - w * 0.42, x + w * 0.42], [re_, re_], color=S.INK, lw=1.0, zorder=3)
            a1.text(x, b + 1.2, f"{b:.0f}", ha="center", va="bottom", fontsize=7, color=S.INK)
    a1.set_xticks(range(len(dsets))); a1.set_xticklabels([d_.replace("OmniMedVQA", "Omni-\nMedVQA") for d_ in dsets]); a1.set_ylim(0, 85)
    a1.set_ylabel("Chooses “cannot tell” (%)"); a1.yaxis.grid(True); a1.set_axisbelow(True)
    a1.set_title("a  Black image, abstain option offered", loc="left", fontweight="bold")
    fig.legend(handles=[Patch(color=S.MG, label="MedGemma 4B"), Patch(color=S.G3, label="Gemma 3 4B"),
                        Line2D([], [], color=S.INK, lw=1.0, label="(a) same model, real image")], loc="outside lower center", ncol=3)
    dsets2 = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]
    chance = {"VQA-RAD": 0.5, "SLAKE": 0.5, "PMC-VQA": 0.25, "OmniMedVQA": None, "MedXpertQA": 0.2}
    for i, ds in enumerate(dsets2):
        for j, mm in enumerate(MODELS):
            y = i + (j - 0.5) * 0.32
            c = conf[(conf.dataset == ds) & (conf.model == mm)].set_index("image").mean_conf
            a2.plot([c["real"], c["black"]], [y, y], color=S.MODEL_COLOR[mm], lw=0.8, zorder=2)
            a2.plot(c["real"], y, "o", ms=4, mfc="white", mec=S.MODEL_COLOR[mm], mew=1.1, zorder=3)
            a2.plot(c["black"], y, "o", ms=4.2, color=S.MODEL_COLOR[mm], zorder=3)
        if chance[ds]: a2.plot([chance[ds]] * 2, [i - 0.4, i + 0.4], color=S.FLOOR, lw=1.0)
    a2.set_yticks(range(len(dsets2))); a2.set_yticklabels(dsets2); a2.invert_yaxis(); a2.set_xlim(0.15, 1.0)
    a2.set_xlabel("Mean probability of the chosen answer"); a2.xaxis.grid(True); a2.set_axisbelow(True)
    a2.set_title("b  Confidence without the option", loc="left", fontweight="bold")
    a2.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=S.INK2, label="real image"),
                       Line2D([], [], marker="o", ls="", color=S.INK2, label="black image"),
                       Line2D([], [], color=S.FLOOR, lw=1.0, label="uniform guess (1/k)")], loc="center left", bbox_to_anchor=(0.3, 0.5))
    S.save(fig, OUT, "fig_noevidence")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_did(); fig_layout(); fig_groups(); fig_noevidence()
    print("done ->", OUT)
