> Release note: this folder was `results/week10/` before the release restructure. File names keep their original suffix so they match the notebook outputs and run logs. Code that was in `code/` is now in `scripts/analysis/answer_flips/`; documents named `docs/results_log_*` are in `docs/development_history/`.

# Week 10: every condition with the image first (derived tables)

Computed on 2026-12-11 from the raw run records (`runs/*_imgfirst_week10/examples.jsonl` plus the recorded question-first and image-first runs they mirror; Drive). Run records stay on Drive; these are derived tables only. Write-up: `docs/results_log_section10_imgfirst_complete.md`.

Layout codes: `QF` = question first (`p=base`), `IF` = image first (`p=imgfirst`). MG = `medgemma-4b-it`, G3 = `gemma-3-4b-it`.
CIs: image-clustered bootstrap (10,000; MedXpertQA clustered by item); p: cluster sign-flip (10,000) or exact McNemar; Holm families as named in each file.

| File | Content |
|---|---|
| `table_cells_both_layouts_week10_full.csv` | accuracy (Wilson CI) and off-format share of every shared cell, both models and layouts |
| `table_did_both_layouts_week10_full.csv` | DiD (MG image gap − G3 image gap) for 9 image conditions × 2 layouts × 6 datasets; Holm within dataset × layout |
| `table_did_mismatch_pooled_both_layouts_week10.csv` | DiD for the wrong image pooled over 3 draws; Holm over 12 |
| `table_layout_x_model_week10_full.csv` | (MG IF − MG QF) − (G3 IF − G3 QF) for every shared cell; Holm within dataset |
| `table_model_gap_both_layouts_week10.csv` | MG − G3 per cell and layout, exact McNemar, Holm within dataset × layout |
| `table_options_both_layouts_week10_full.csv` | circular accuracy and option-change cells, both layouts (multiple choice) |
| `table_options_layout_change_week10.csv` | layout change in circular accuracy and NOTA-replacement accuracy, exact McNemar, Holm over 12 |
| `table_item_groups_both_layouts_week10.csv` | item groups, real vs black, same prompt |
| `table_answer_persistence_both_layouts_week10.csv` | same answer with real and black image, with the share expected if unrelated |
| `table_confidence_auroc_both_layouts_week10.csv` | AUROC of the chosen answer's probability, real vs black |
| `table_yes_share_both_layouts_week10.csv` | share of "yes" answers per cell (yes/no sets) |
| `table_phantom_both_layouts_week10_full.csv` | presence questions with ground truth "no" answered "yes", per image condition and layout, split by the real-image answer (post hoc; SLAKE rows from the notebook) |
