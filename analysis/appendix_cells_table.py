"""Appendix C: accuracy (%) of every condition, both models, five datasets, from the recorded result tables (reads only).
Usage: python appendix_cells_table.py <runs_dir> <mcvqa_imgfirst_dir> <medx_matrix_dir> <out.tex> <out.csv>"""
import sys, numpy as np, pandas as pd
R, IF, MX, OUT, OUTCSV = sys.argv[1:6]
MG, G3 = "medgemma-4b-it", "gemma-3-4b-it"
acc = {}   # (dataset, model, cell) -> acc in %
v = pd.read_csv(f"{R}/vqarad_audit_v2/table_cells_v2fix.csv")
for r in v.itertuples(): acc[("VQA-RAD", r.model, r.cell)] = 100 * r.acc
s = pd.read_csv(f"{R}/slake_matrix_week6/table_cells_week6.csv")
for r in s.itertuples(): acc[("SLAKE", r.model, r.cell)] = 100 * r.acc
m = pd.read_csv(f"{R}/mcvqa_audit_v2/table_cells_clustered_v2fix.csv")
for r in m.itertuples():
    acc[(r.dataset, r.model, r.cell)] = 100 * r.acc_cell; acc[(r.dataset, r.model, "img=real|q=orig|o=orig|p=base")] = 100 * r.acc_base
f = pd.read_csv(f"{IF}/table_cells_week6.csv")
for r in f.itertuples(): acc[(r.dataset, r.model, r.cell)] = 100 * r.acc
x = pd.read_csv(f"{MX}/table_cells_week6.csv")
for r in x.itertuples(): acc[("MedXpertQA", r.model, r.cell)] = 100 * r.acc
DS = ["VQA-RAD", "SLAKE", "PMC-VQA", "OmniMedVQA", "MedXpertQA"]; YN = {"VQA-RAD", "SLAKE"}
def c(ds, img="real", q="orig", o="orig", p="base"):
    if ds in YN: return f"img={img}|q={q}|p={p}" if o == "orig" else f"o={o}"
    return f"img={img}|q={q}|o={o}|p={p}"
from decimal import Decimal, ROUND_HALF_UP
def r1(v): return str(Decimal(repr(round(v, 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
OPT_ROWS = set()
def val(ds, mo, cells):
    if ds in YN and any("|o=" in k or "o=" in k for k in cells): return None
    xs = [acc.get((ds, mo, k)) for k in cells]
    return None if any(v is None for v in xs) else float(np.mean(xs))
MM = ["mismatch", "mismatch2", "mismatch3"]
rows = [("Image (question first)", None),
    ("real", lambda d: [c(d)]), ("no image token", lambda d: [c(d, "noimage")]), ("black", lambda d: [c(d, "black")]),
    ("white", lambda d: [c(d, "white")]), ("noise", lambda d: [c(d, "noise")]), ("blur", lambda d: [c(d, "blur")]),
    ("patch shuffle", lambda d: [c(d, "shuffle")]), ("mirror", lambda d: [c(d, "hflip")]),
    ("wrong image (3 draws)", lambda d: [c(d, k) for k in MM]),
    ("Question", None),
    ("hidden", lambda d: [c(d, q="none")]), ("placeholder", lambda d: [c(d, q="ph")]), ("from another item", lambda d: [c(d, q="wrong")]),
    ("black image, hidden", lambda d: [c(d, "black", "none")]), ("wrong image and question", lambda d: [c(d, "mismatch", "wrong")]),
    ("text only, no image", lambda d: [c(d, "noimage", p="text")]), ("options only", lambda d: [c(d, "noimage", "none", p="text")]),
    ("Options", None),
    ("rotated (3 rotations)", lambda d: [c(d, o=k) for k in ("rot1", "rot2", "rot3")]), ("reversed", lambda d: [c(d, o="rev")]),
    ("shuffled", lambda d: [c(d, o="shuf")]), ("one wrong option dropped", lambda d: [c(d, o="drop1")]),
    ("absurd option added", lambda d: [c(d, o="absurd")]), ("``none of the above'' added", lambda d: [c(d, o="nota")]),
    ("``none'' replaces gold, last", lambda d: [c(d, o="nota_gold")]), ("``none'' replaces gold, random", lambda d: [c(d, o="nota_gold_pos")]),
    ("Prompt", None),
    ("no role", lambda d: [c(d, p="norole")]), ("plain", lambda d: [c(d, p="plain")]),
    ("Image first", None),
    ("real", lambda d: [c(d, p="imgfirst")]), ("black", lambda d: [c(d, "black", p="imgfirst")]),
    ("wrong image (3 draws)", lambda d: [c(d, k, p="imgfirst") for k in MM] if d != "VQA-RAD" else [c(d, "mismatch", p="imgfirst")]),
]
lines, csvrows = [], []
for name, fn in rows:
    if fn is None:
        lines.append(f"\\multicolumn{{11}}{{l}}{{\\itshape {name}}}\\\\"); continue
    cells = []
    for d in DS:
        for mo in (MG, G3):
            vv = val(d, mo, fn(d)); cells.append("--" if vv is None else r1(vv))
            csvrows.append(dict(condition=name, dataset=d, model=mo, acc=vv))
    lines.append(f"\\quad {name} & " + " & ".join(cells) + "\\\\")
open(OUT, "w").write("\n".join(lines) + "\n"); pd.DataFrame(csvrows).to_csv(OUTCSV, index=False); print("\n".join(lines))
