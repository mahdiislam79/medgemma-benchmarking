"""Write a small, shareable log for every recorded run: logs/runs/<run_name>.json.

Each log holds the run's config.json, provenance.json and analysis_plan.json (where present) and a count of the
completion matrix by status. Keys that look like secrets (token, email, password) are dropped and any string that
contains an e-mail address or a Hugging Face / GitHub token is replaced by "[removed]". The run folders are only read.

Usage (Colab, after mounting Drive):
    python scripts/export_run_logs.py /content/drive/MyDrive/<DRIVE_FOLDER>/runs logs/runs
Runs whose names end in _smoke, or that start with an exploratory v1 name, are skipped.
"""
import glob, json, os, re, sys
import pandas as pd

SKIP = re.compile(r"(_smoke$|_ablation_v1$|^_)")


def scrub(o):
    """Remove secret-looking keys and strings from a JSON object."""
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if not re.search(r"token|email|secret|password", k, re.I)}
    if isinstance(o, list):
        return [scrub(v) for v in o]
    if isinstance(o, str) and (re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", o) or re.search(r"hf_[A-Za-z0-9]{10,}|gh[ps]_[A-Za-z0-9]{10,}|github_pat_", o)):
        return "[removed]"
    return o


def export(runs_dir, out_dir):
    """Write one scrubbed JSON log per run folder in runs_dir to out_dir; return the run names written."""
    os.makedirs(out_dir, exist_ok=True); done = []
    for rd in sorted(p for p in glob.glob(os.path.join(runs_dir, "*")) if os.path.isdir(p)):
        name = os.path.basename(rd)
        if SKIP.search(name):
            continue
        out = {"run_name": name}
        for fn in ("config.json", "provenance.json", "analysis_plan.json"):
            p = os.path.join(rd, fn)
            if os.path.exists(p):
                out[fn[:-5]] = scrub(json.load(open(p)))
        comp = sorted(glob.glob(os.path.join(rd, "completion_matrix*.csv")))
        if comp:
            cm = pd.read_csv(comp[-1])
            out["completion"] = {"file": os.path.basename(comp[-1]), "rows": int(len(cm)),
                                 "status_counts": {str(k): int(v) for k, v in cm["status"].value_counts().items()} if "status" in cm else None}
        json.dump(out, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1, default=str)
        done.append(name)
    return done


if __name__ == "__main__":
    runs_dir = sys.argv[1] if len(sys.argv) > 1 else "runs"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join("logs", "runs")
    names = export(runs_dir, out_dir)
    print(f"wrote {len(names)} logs to {out_dir}:", ", ".join(names))
