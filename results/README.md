# Derived results

Tables computed from the recorded runs; every number in the paper is in one of them. They are outputs, not inputs:
re-running the code below rewrites them. [`../docs/RESULTS_MAP.md`](../docs/RESULTS_MAP.md) lists which file holds which
table or figure of the paper. CSV conventions: MG = MedGemma 4B, G3 = Gemma 3 4B; QF = question first, IF = image first;
accuracies in percent unless the column says otherwise; `*_holm` columns are Holm-adjusted within the family named in the
folder's README or the paper's Appendix E.

| Folder | What it holds | Written by |
|---|---|---|
| `image_first_complete/` | Every cell under both layouts: accuracies, DiD, layout-by-model, model gaps, options, item groups, answer persistence, confidence AUROC, "yes" share, phantom findings. The main source for Sections 4.1 to 4.4. | `notebooks/03_prompt_layout/image_first_all_conditions.ipynb` |
| `answer_flips_options/` | Answer flips under image removal vs option rotation, position-free accuracy, NOTA choice (RQ3, post hoc). Has its own README with the checks done before the analysis. | `scripts/analysis/answer_flips/` |
| `reproduction/` | SLAKE and MedXpertQA against the published numbers (Table S1), forced vs generated answers. | `notebooks/01_reproduction/` |
| `pathvqa_layout_preregistered/` | The pre-registered PathVQA layout-by-model test and its secondary contrasts (Table S6). | `notebooks/03_prompt_layout/pathvqa_layout_preregistered.ipynb` |
| `image_pairs/` | Item pairs with the same question and opposite answers (SLAKE, PathVQA) and the clustered test (Section 4.1). | `notebooks/02_audit_question_first/` (pair lists), `scripts/analysis/image_pairs_clustered.py` (test) |
| `abstention_slake/`, `abstention_image_first/` | "Cannot tell" on SLAKE, and with the image first on VQA-RAD and MedXpertQA (Table S13). | `slake_abstention_and_pairs.ipynb`, `abstention_image_first.ipynb` |
| `same_session_control/` | Re-scoring check across library versions (Appendix H note i). | `mcvqa_same_session_control.ipynb` |
| `appendix_analyses/` | One table per appendix analysis, and `numbers_week8.json` with numbers quoted in the appendix text. | `notebooks/04_analysis/appendix_analyses.ipynb`, `scripts/analysis/pathvqa_report_lenient.py` |
| `figure_data/` | The values plotted in figures that are not plain copies of a table above. | figure scripts and the notebooks named in `docs/FIGURES.md` |

File names keep the suffix of the run or analysis that wrote them (for example `_week10`) so they can be traced to the notebook
output and the run logs. `appendix_analyses/slake_report_labels_week8.csv` (1.5 MB, per-item labels) is not included; it is
rewritten by the appendix notebook.
