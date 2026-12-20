# From the paper to the files (level 1: numbers)

Every table and figure of the paper, with the derived table that holds its numbers, the code that wrote that table, and the
runs it reads. Paths are relative to the repository root. Run logs are in [`../logs/runs/`](../logs/runs/).
Abbreviations in the CSVs: MG = MedGemma 4B, G3 = Gemma 3 4B, QF = question first (`p=base`), IF = image first (`p=imgfirst`).

## Main text

| Paper | Numbers in | Written by | Runs read |
|---|---|---|---|
| Table 1 (test sets) | [`DATA.md`](DATA.md) | dataset loaders in the notebooks | all |
| Sec. 3.4, Table S1 (reproduction) | `results/reproduction/slake_repro_week5__table_slake_paper_compare_week5.csv`, `..._paper_metrics_week5.csv`, `results/reproduction/medxpertqa_repro_week5__*.csv` | `notebooks/01_reproduction/*` | `slake_repro_week5`, `medxpertqa_repro_week5` |
| Fig. 2, Table S5 (DiD, both layouts) | `results/image_first_complete/table_did_both_layouts_week10_full.csv`, `table_did_mismatch_pooled_both_layouts_week10.csv` | `notebooks/03_prompt_layout/image_first_all_conditions.ipynb` | all question-first and image-first runs |
| Sec. 4.1, image pairs (SLAKE, PathVQA) | output of `scripts/analysis/image_pairs_clustered.py`; pair lists in `results/image_pairs/` | that script (post hoc) | `slake_rq345_week6`, `slake_repro_week5`, `pathvqa_full_week7`, `pathvqa_layout_week7` |
| Fig. 3a, Table S2 (model gap by protocol) | `results/image_first_complete/table_model_gap_both_layouts_week10.csv`; report-protocol points in `results/reproduction/` and `results/appendix_analyses/pathvqa_report_lenient_week9.csv`; plotted values in `results/figure_data/main_figures/fig_layout_data.csv` | image-first notebook; reproduction notebooks; `scripts/analysis/pathvqa_report_lenient.py` | as listed |
| Fig. 3b-c (layout gain, layout-by-model) | `results/image_first_complete/table_layout_x_model_week10_full.csv`; PathVQA pre-registered test in `results/pathvqa_layout_preregistered/pathvqa_layout_week7__table_primary_week7.csv` | image-first notebook; `pathvqa_layout_preregistered.ipynb` | as listed |
| Sec. 4.2, gain on "no" items, Table S7 | `results/appendix_analyses/layout_flips_week8.csv` | `notebooks/04_analysis/appendix_analyses.ipynb` | question-first and image-first runs |
| Sec. 4.2, memorization checks | `analysis_week7/` tables of `notebooks/04_analysis/cross_run_analyses.ipynb` (seen vs unseen SLAKE images, PMC-VQA overlap) | that notebook | all |
| Fig. 4, Table S8 (answer flips) | `results/answer_flips_options/table_flips_week11.csv`, `table_flips_relative_model_contrast_week11.csv` | `scripts/analysis/answer_flips/` (post hoc) | multiple-choice runs, both layouts |
| Sec. 4.3, circular accuracy, NOTA | `results/image_first_complete/table_options_both_layouts_week10_full.csv`, `table_options_layout_change_week10.csv`; `results/answer_flips_options/table_position_free_week11.csv`, `table_nota_choice_week11.csv` | image-first notebook; answer-flip scripts | multiple-choice runs |
| Sec. 4.4, Tables S10-S11 (phantom findings) | `results/image_first_complete/table_phantom_both_layouts_week10_full.csv`; `results/appendix_analyses/phantom_findings_week8.csv`, `phantom_findings_model_gap_week8.csv` | image-first notebook; appendix notebook | yes/no runs |
| Fig. 5 (examples) | `examples/qualitative_examples_v1__sample.json` (first rows) | `notebooks/04_analysis/qualitative_examples.ipynb` | `qualitative_examples_v1` |
| Fig. 6, Table S12 (where phantom findings come from) | `results/figure_data/phantom/phantom_carried_vs_new.csv`, `phantom_confidence.csv`, `phantom_by_target.csv` | `scripts/analysis/phantom_findings.py` (post hoc) | `vqarad_*`, `pathvqa_*` |
| Sec. 4.4, abstention, Table S13 | `results/appendix_analyses/abstention_both_layouts_week8.csv`; `results/abstention_image_first/*`; `results/abstention_slake/slake_rq345_week6__table_rq4_abstention_week6.csv` | appendix notebook; `abstention_image_first.ipynb` | abstention cells of all runs |
| Sec. 4.4, confidence | `results/appendix_analyses/confidence_auroc_week8.csv`, `results/image_first_complete/table_confidence_auroc_both_layouts_week10.csv`, `results/appendix_analyses/confident_answers_week8.csv` | appendix notebook; image-first notebook | all |

## Appendix

| Paper | Numbers in | Written by |
|---|---|---|
| Table S3 (every condition) | `results/image_first_complete/table_cells_both_layouts_week10_full.csv` | image-first notebook |
| Table S4 (runs) | [`../logs/run_index.csv`](../logs/run_index.csv) | from each run's provenance |
| Appendix D (scoring checks) | `table_forced_vs_generated*.csv` in `results/reproduction/` and `results/pathvqa_layout_preregistered/` | run notebooks |
| Table S6 (PathVQA layout) | `results/pathvqa_layout_preregistered/*` | `pathvqa_layout_preregistered.ipynb` |
| Appendix J.3 (same-session control) | `results/same_session_control/*` | `mcvqa_same_session_control.ipynb` |
| Appendix J.4 (PathVQA report protocol) | `results/appendix_analyses/pathvqa_report_lenient_week9.csv`, `pathvqa_freetext_week8.csv` | `scripts/analysis/pathvqa_report_lenient.py`; appendix notebook |
| Table S9 (answer persistence) | `results/image_first_complete/table_answer_persistence_both_layouts_week10.csv` | image-first notebook |
| Fig. S1 (item groups) | `results/figure_data/main_figures/fig_groups_data.csv`, `results/image_first_complete/table_item_groups_both_layouts_week10.csv` | `scripts/figures/make_fig_did_groups_v7.py` |
| Fig. S2 (information ladder) | `results/figure_data/ladder_both_layouts_week10.csv`, `results/appendix_analyses/information_ladder_week8.csv` | `scripts/figures/make_fig_ladder_grid_v15.py` |
| Fig. S3 (abstention, confidence) | `results/figure_data/main_figures/fig_noevidence_*_data.csv` | `scripts/figures/make_fig_noevidence_v7.py` |
| Fig. S4 (layout decides how Gemma 3 fails) | computed from the run folders by the script | `scripts/figures/make_fig_order_failure_v7.py` |
| Figs. S5-S7 | `results/appendix_analyses/default_answer_week8.csv`, `confidence_auroc_week8.csv`, `confident_answers_week8.csv` | appendix notebook |
| Appendix L.7 (MedXpertQA reasoning text) | `results/appendix_analyses/medx_reasoning_text_week8.csv` | appendix notebook |

## Notes

1. **Image pairs.** `scripts/analysis/image_pairs_clustered.py` reproduces the paper's pair results from the recorded rows:
   SLAKE question first 64.5% vs 36.1% (+28.4 points, sign-flip p = 0.07, 28 question groups), PathVQA 27.4% vs 40.5% (−13.1, p = 0.014,
   Holm over the two layouts 0.028), PathVQA image first +2.6 (p = 0.68). Bootstrap CIs vary in the first decimal with the random seed.
   The paper's SLAKE Holm value (0.18) is over three cells, including the generated-answer protocol, which the script does not include.
2. **Phantom findings.** `scripts/analysis/phantom_findings.py` rewrites all six tables in `results/figure_data/phantom/`
   exactly from the recorded VQA-RAD and PathVQA rows (checked before release). SLAKE phantom rates come from the image-first
   notebook, because SLAKE run records hold no question text.
3. Numbers quoted in the appendix text are collected in `results/appendix_analyses/numbers_week8.json`.
