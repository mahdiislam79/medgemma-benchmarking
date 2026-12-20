# Reproducing the runs (level 3: model outputs)

This page re-creates the run folders that the paper's numbers come from. If you only want to check numbers or redraw
figures, see [`RESULTS_MAP.md`](RESULTS_MAP.md) and [`FIGURES.md`](FIGURES.md); they need no GPU.

## 1. What you need

- A Google Colab session with an **L4** (what we used) or A100 GPU, and about 15 GB of Google Drive space.
- A Hugging Face account that has accepted the terms of `google/medgemma-4b-it` and `google/gemma-3-4b-it`,
  and a read token stored in **Colab Secrets** as `HF_TOKEN` (key icon in the left bar; turn on notebook access).
- Library versions: [`../requirements.txt`](../requirements.txt) pins the versions used by most runs; the exact versions of
  every session are in each run's log ([`../logs/runs/`](../logs/runs/)) and summarised in [`../logs/ENVIRONMENT.md`](../logs/ENVIRONMENT.md).

## 2. Every session

1. Open the notebook from GitHub in Colab (File → Open notebook → GitHub).
2. Run the setup cell from the [README](../README.md#reproducing-the-results). It mounts Drive, copies `src/*.py` to your Drive
   folder (the notebooks import the helpers from there) and prints the code commit.
3. In the notebook's settings cell, set `DRIVE_FOLDER` to the same folder. Leave `RUN_NAME` as it is: the analysis code reads
   runs by these names.
4. Run all cells. GPU cells write to `<DRIVE_FOLDER>/runs/<run_name>/`. If the session disconnects, run again: rows already in
   `examples.jsonl` are skipped (the completion matrix records what is done).

Analysis-only notebooks and sections have `RUN_MODELS = False` and run on CPU.

## 3. Order

Later notebooks read earlier runs (never write them), so run in this order. Times are for one L4.

| Step | Notebook | Writes | Reads | Time |
|---|---|---|---|---|
| 1 | `archive/2026-11-05_snapshot/v2/medgemma_vqarad_audit_v2.ipynb` | `vqarad_audit_v2` | | see notebook |
| 2 | `archive/2026-11-05_snapshot/v2/medgemma_mcvqa_audit_v2.ipynb` | `mcvqa_audit_v2` | | see notebook |
| 3 | `notebooks/02_audit_question_first/vqarad_audit_analysis.ipynb`, `mcvqa_audit_analysis.ipynb` | derived tables | 1, 2 | CPU |
| 4 | `notebooks/01_reproduction/slake_reproduction.ipynb` | `slake_repro_week5` | | a few h |
| 5 | `notebooks/01_reproduction/medxpertqa_reproduction.ipynb` | `medxpertqa_repro_week5` | | long; chunked |
| 6 | `notebooks/02_audit_question_first/slake_abstention_and_pairs.ipynb` | `slake_rq345_week6` | 4 | 2-4 h |
| 7 | `notebooks/02_audit_question_first/slake_audit.ipynb` | `slake_matrix_week6` | 4, 6 | 1-1.5 h |
| 8 | `notebooks/02_audit_question_first/medxpertqa_audit.ipynb` | `medxpertqa_matrix_week6` | 5 | 13-15 h |
| 9 | `notebooks/03_prompt_layout/mcvqa_image_first.ipynb` | `mcvqa_imgfirst_week6` | 2 | ~4 h |
| 10 | `notebooks/03_prompt_layout/pathvqa_layout_preregistered.ipynb` | `pathvqa_layout_week7` | | see notebook |
| 11 | `notebooks/02_audit_question_first/pathvqa_audit.ipynb` | `pathvqa_full_week7` | 10 | see notebook |
| 12 | `notebooks/03_prompt_layout/mcvqa_same_session_control.ipynb` | `mcvqa_samesession_week7` | 2, 9 | short |
| 13 | `notebooks/03_prompt_layout/abstention_image_first.ipynb` | `vqarad_abstain_imgfirst_week7`, `medxpertqa_abstain_imgfirst_week7` | 1, 5, 8 | short |
| 14 | `notebooks/03_prompt_layout/image_first_all_conditions.ipynb` | six `*_imgfirst_week10` runs and `results/image_first_complete/` | all above | long |
| 15 | `notebooks/04_analysis/cross_run_analyses.ipynb`, `appendix_analyses.ipynb` | derived tables | all above | CPU |
| 16 | `scripts/analysis/answer_flips/` (see its header), `scripts/analysis/image_pairs_clustered.py`, `scripts/analysis/pathvqa_report_lenient.py` | derived tables | all above | CPU |
| 17 | `notebooks/04_analysis/qualitative_examples.ipynb` | `qualitative_examples_v1` | | short |

Totals: 19 runs, 306 cells, 1,016,646 scored rows, 68,678 greedy generations ([`../logs/run_index.csv`](../logs/run_index.csv)).

## 4. Checking that a re-run matches

- **Completion.** Every run writes `completion_matrix*.csv`; all rows should be `completed` or `inapplicable`
  (compare with `completion.status_counts` in [`../logs/runs/`](../logs/runs/)).
- **Protocol.** Each run's `provenance.json` holds a `protocol_hash` and `prompts_hash`. The same notebook with the same settings
  gives the same hashes as in the logs.
- **Accuracy per cell.** Compare your per-cell accuracies with
  [`../results/image_first_complete/table_cells_both_layouts_week10_full.csv`](../results/image_first_complete/table_cells_both_layouts_week10_full.csv),
  which holds every cell of both layouts for both models.
- **What to expect.** Greedy first-token scoring is deterministic for a fixed GPU type and library version. Within our study,
  re-scoring the same rows in another session gave the same answer on every checked item (paper Appendix H, notes ii and iv).
  A different GPU or library version can change a few probabilities in the last digits and, rarely, an answer.

## 5. Things to know

- The two runs in `archive/` were produced with the helper versions stored next to them; later runs use `src/`. `src/mc_utils.py`
  only adds option modes and stages used from step 9 on.
- Datasets are downloaded from Hugging Face at the revisions in [`DATA.md`](DATA.md). The first PMC-VQA and OmniMedVQA run did not
  record its revisions; see paper Appendix H note (i) for the check against later revisions.
- Never point a notebook at an existing run folder with different settings: the protocol hash check stops it, by design.
