> Release note: this folder was `results/options_week11/` before the release restructure. File names keep their original suffix so they match the notebook outputs and run logs. Code that was in `code/` is now in `scripts/analysis/answer_flips/`; documents named `docs/results_log_*` are in `docs/development_history/`.

# Week 11: option analyses for RQ3 (post hoc, derived tables only)

Computed on 2026-12-12 from the recorded run files, read-only; no model was run. Every analysis here is **post hoc**.

**Sources** are the same runs and the same priority as `notebooks/imgfirst_complete_week10.ipynb`:
- Question first: `mcvqa_audit_v2` (PMC-VQA, OmniMedVQA); `medxpertqa_repro_week5` and `medxpertqa_matrix_week6`.
- Image first: `mcvqa_imgfirst_week6`; `medxpertqa_repro_week5` and `medxpertqa_abstain_imgfirst_week7`; and the three `*_imgfirst_week10` runs.

**Filters:** rows with `applicable == False` are dropped, and duplicates keep the first source.

## Checks before any analysis (`code/load_validate.py`, `code/validate2.py`)
- **Cell accuracies:** all 384 multiple-choice cells in `results/week10/table_cells_both_layouts_week10_full.csv` are reproduced. The n match exactly, and the accuracy matches to within the CSV's rounding.
- **Circular accuracy:** all 24 values in `results/week10/table_options_both_layouts_week10_full.csv` are reproduced exactly, including the n.
- **Clusters:** the recorded layout-by-model contrasts for the real image are reproduced to 4 decimals with the same cluster ids. These are PMC-VQA 0.40 [−2.33, 3.13] (1440 clusters), OmniMedVQA 1.00 (398) and MedXpertQA 2.25 (2000). So the cluster ids and bootstrap are the week-10 ones.
- **Option mapping:** the gold letter maps to the same original option in every order cell for 100% of item-model pairs.
- **Exclusion:** one PMC-VQA item has two identical option texts, so its letters cannot be mapped back to options. It is excluded, giving n = 1999 in the PMC-VQA question-first analyses.
- **Independent recount:** PMC-VQA question-first flip rates were recounted from the raw file by answer text, using a different code path. The results are MedGemma 23.0% (image) and 41.7% (rotation), and Gemma 3 42.25% and 46.55%, over 2000 items. These agree with the table values over 1999 items.

## Tables
| File | What it holds |
|---|---|
| `table_flips_week11.csv` | Share of items whose chosen answer (option text) changes. Image: real → black. Order: original → each of rot1–3 (mean). Also image minus rotation per model, with Holm over 12. |
| `table_flips_model_contrast_week11.csv` | MedGemma − Gemma 3 for each flip rate (Holm over 12). |
| `table_flips_relative_model_contrast_week11.csv` | (image flip − rotation flip), MedGemma − Gemma 3: does MedGemma ignore the image more than its general answer stability explains? (Holm over 6.) |
| `table_position_free_week11.csv` | Accuracy in the original order, mean over the 4 orders, position-free accuracy, and circular accuracy. Position-free accuracy averages each option text's probability over the 4 orders and takes the highest. |
| `table_position_free_model_contrast_week11.csv` | MedGemma − Gemma 3 for position-free accuracy and for (position-free − mean over orders) (Holm over 12). |
| `table_above_chance_week11.csv` | Accuracy minus chance (100 × mean 1/number of options shown) for every option condition. Descriptive only. |
| `table_nota_choice_week11.csv`, `table_nota_choice_model_contrast_week11.csv` | How often an added "none of the above" is chosen, when it is a wrong option and when it replaces the correct one (Holm over 12). |

**Items included:**
- Flips and position-free accuracy use items that have all four orders and the black-image cell: PMC-VQA 1999 or 2000, OmniMedVQA 351 (the items with 4 options), and MedXpertQA 2000.
- MedXpertQA has 5 options but only 4 recorded orders, so position-free averaging there leaves one position out for each option.

**Statistics:**
- CIs come from an image-clustered bootstrap with 10,000 resamples. MedXpertQA is clustered by item.
- p-values come from a cluster sign-flip test with 10,000 permutations.
- The bootstrap and sign-flip code is copied from the week-10 notebook.
