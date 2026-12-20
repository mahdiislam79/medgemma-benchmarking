# Notebooks

In the order the study runs. Every notebook starts with a header cell (purpose, paper section, runs written and read, size,
compute) and was committed with outputs cleared. Code cells are as they were when the runs were recorded.
How to run them: [`../docs/REPRODUCE.md`](../docs/REPRODUCE.md). Old file names: [`../docs/CODE_MAP.csv`](../docs/CODE_MAP.csv).

| Folder | Notebook | What it does | Writes run |
|---|---|---|---|
| `01_reproduction/` | `slake_reproduction.ipynb` | SLAKE against the published MedGemma numbers; first-token cells in both layouts | `slake_repro_week5` |
| | `medxpertqa_reproduction.ipynb` | MedXpertQA-MM against the published numbers | `medxpertqa_repro_week5` |
| `02_audit_question_first/` | `vqarad_audit_analysis.ipynb` | analysis of the VQA-RAD audit (run made by `archive/.../medgemma_vqarad_audit_v2.ipynb`) | (reads `vqarad_audit_v2`) |
| | `mcvqa_audit_analysis.ipynb` | analysis of the PMC-VQA/OmniMedVQA audit (run made by `archive/.../medgemma_mcvqa_audit_v2.ipynb`) | (reads `mcvqa_audit_v2`) |
| | `slake_audit.ipynb` | full yes/no design on SLAKE | `slake_matrix_week6` |
| | `medxpertqa_audit.ipynb` | full multiple-choice design on MedXpertQA | `medxpertqa_matrix_week6` |
| | `slake_abstention_and_pairs.ipynb` | SLAKE image pairs, "cannot tell", explanations | `slake_rq345_week6` |
| | `pathvqa_audit.ipynb` | full yes/no design on PathVQA, overlap, pairs | `pathvqa_full_week7` |
| `03_prompt_layout/` | `pathvqa_layout_preregistered.ipynb` | pre-registered layout test on PathVQA | `pathvqa_layout_week7` |
| | `mcvqa_image_first.ipynb` | image-first block for PMC-VQA and OmniMedVQA | `mcvqa_imgfirst_week6` |
| | `mcvqa_same_session_control.ipynb` | same-session re-scoring control | `mcvqa_samesession_week7` |
| | `abstention_image_first.ipynb` | "cannot tell" with the image first (VQA-RAD, MedXpertQA) | `*_abstain_imgfirst_week7` |
| | `image_first_all_conditions.ipynb` | every condition with the image first, all six datasets; both-layout tables | six `*_imgfirst_week10` |
| `04_analysis/` | `cross_run_analyses.ipynb` | layout tests with true clusters, bounds, memorization checks | (derived tables) |
| | `appendix_analyses.ipynb` | appendix tables and Figures S5 to S7 | (derived tables) |
| | `qualitative_examples.ipynb` | Figure 5 examples | `qualitative_examples_v1` |
| `supplementary/` | | checks and drafts that are not reported in the paper; kept for completeness | |

Notebooks read and write `<DRIVE_FOLDER>/runs/<run_name>/`. A notebook never edits a run folder written by another notebook.
