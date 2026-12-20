# Logs

What a reviewer needs to see how each result was produced, without the full run files.

| File | What it holds |
|---|---|
| `run_index.csv` | One row per run behind the paper (paper Table S4): purpose, cells, scored rows, greedy generations, what the run is used for, `transformers` / `torch` versions, GPU, and the notebook that wrote it. Totals: 19 runs, 306 cells, 1,016,646 rows, 68,678 generations. |
| `runs/<run_name>.json` | The run's `config.json` (protocol: dataset revision, cells, prompts, seeds, decoding), `provenance.json` (model revisions, library versions, GPU, protocol and prompt hashes, manifest SHA-256), `analysis_plan.json` where one was saved before model outputs (for example the pre-registered PathVQA test), and the completion matrix counted by status. |
| `ENVIRONMENT.md` | Software and hardware used, in one place. |

**How a run is recorded.** Every notebook that scores a model writes, per run folder: `config.json` (written once, never
changed), `examples.jsonl` (one row per model, item and cell), `completion_matrix*.csv` (every model-item-cell with status
completed / inapplicable / failed / pending), `provenance.json` and, where used, `rendered_prompts.json`. A row already in
`examples.jsonl` is never scored again. A protocol hash stops a notebook from writing into a run folder recorded with
different settings. See `src/audit_utils.py`.

**Coverage.** `runs/` has a log for every run whose folder was available when this release was prepared. Logs for the six
`*_imgfirst_week10` runs are written with `python scripts/export_run_logs.py <Drive>/runs logs/runs` *(release TODO)*.
Secrets are removed by that script: keys named like token, email or password are dropped, and strings that contain an
e-mail address or a token are replaced by `[removed]`.
