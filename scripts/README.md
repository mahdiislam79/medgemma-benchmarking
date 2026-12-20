# Scripts

| Script | What it does | Paper |
|---|---|---|
| `analysis/answer_flips/` | Answer flips under image removal vs option rotation, position-free accuracy, NOTA choice. Run `load_validate.py`, `validate2.py`, `analyse.py`, `analyse_rel.py` in that order (paths in each file's header). | Sec. 4.3, Fig. 4, Table S8 |
| `analysis/image_pairs_clustered.py` | Pairs with the same question and opposite answers: both-correct rate per model, MedGemma minus Gemma 3, CIs and sign-flip test clustered by question group. | Sec. 4.1, App. I.2 |
| `analysis/phantom_findings.py` | Presence questions with ground truth "no" answered "yes": by condition, by real-image answer, by target, confidence, carried over vs new. | Sec. 4.4, Fig. 6, Tables S10, S12 |
| `analysis/pathvqa_report_lenient.py` | PathVQA report-protocol accuracy accepting "Final Answer: Y/N". | App. J.4 |
| `export_run_logs.py` | Writes `logs/runs/<run>.json` from the Drive run folders, with secrets removed. | Table S4 |
| `figures/` | One script per paper figure; see `docs/FIGURES.md`. | all figures |

All scripts only read the run folders (`AUDIT_RUNS` or `AUDIT_BASE` = your Drive folder) and write new files.
`image_pairs_clustered.py` and `phantom_findings.py` were checked before release: they reproduce the paper's values
(pairs: same point estimates and p-values; phantom tables: identical).
