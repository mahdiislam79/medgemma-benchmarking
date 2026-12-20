"""Post hoc: PathVQA report-protocol accuracy with "Final Answer: Y/N" accepted (week 9).
Reads runs/pathvqa_full_week7/freetext.jsonl and pathvqa_layout_week7/examples.jsonl; writes analysis_week9/pathvqa_report_lenient_week9.csv.
Usage: python pathvqa_report_lenient_week9.py <BASE_DIR>"""
import json, os, sys
import pandas as pd
from scipy.stats import binomtest
BASE = sys.argv[1] if len(sys.argv) > 1 else "."
R = os.path.join(BASE, "runs"); OUT = os.path.join(BASE, "analysis_week9"); os.makedirs(OUT, exist_ok=True)
d = pd.DataFrame([json.loads(l) for l in open(os.path.join(R, "pathvqa_full_week7", "freetext.jsonl"))])
d = d[d.cell.str.contains("paper")]
norm = lambda a: {"y": "yes", "n": "no", "yes": "yes", "no": "no"}.get(str(a).strip().strip(".*()").lower())
d["yn_lenient"] = d.answer.map(norm); d["correct_lenient"] = d.yn_lenient == d.gold.str.lower()
d["correct_recorded"] = d.correct.astype(str).eq("True")
rows = []
for cell, h in d.groupby("cell"):
    w = h.pivot(index="item_id", columns="model", values="correct_lenient")
    a = int((w["medgemma-4b-it"] & ~w["gemma-3-4b-it"]).sum()); b = int((~w["medgemma-4b-it"] & w["gemma-3-4b-it"]).sum())
    for m, g in h.groupby("model"):
        rows.append(dict(cell=cell, model=m, n=len(g), acc_recorded=100 * g.correct_recorded.mean(), acc_lenient=100 * g.correct_lenient.mean(),
                         no_yes_no_lenient=100 * g.yn_lenient.isna().mean(), final_answer_Y=int((g.answer.astype(str).str.strip() == "Y").sum()),
                         mg_only=a, g3_only=b, mcnemar_p=binomtest(min(a, b), a + b).pvalue if a + b else 1.0))
items = set(d.item_id); ft = {}
for l in open(os.path.join(R, "pathvqa_layout_week7", "examples.jsonl")):
    r = json.loads(l)
    if r["item_id"] in items and r["cell"] in ("img=real|q=orig|p=base", "img=real|q=orig|p=imgfirst"):
        ft[(r["model"], r["cell"])] = ft.get((r["model"], r["cell"]), []) + [r["correct"]]
for (m, c), v in ft.items(): rows.append(dict(cell="first-token " + c, model=m, n=len(v), acc_recorded=100 * sum(v) / len(v)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "pathvqa_report_lenient_week9.csv"), index=False)
print(pd.DataFrame(rows).round(2).to_string())
