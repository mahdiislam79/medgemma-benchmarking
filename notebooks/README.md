# Current notebooks

| Notebook | What it does | Default |
|---|---|---|
| `medgemma_vqarad_audit_v2_week4.ipynb` | Week-4 analysis of the recorded `vqarad_audit_v2` run: record checks, paired model test, image-dependence DiD, pooled mismatch, abstention, calibration, exposure, natural-pair candidates | `RUN_MODELS = False` (CPU, nothing re-scored) |
| `medgemma_mcvqa_audit_v2_week4.ipynb` | Week-4 analysis of the recorded `mcvqa_audit_v2` run: revised Holm families, corrected flip rate, paired model test, DiD, circular evaluation, abstention, calibration, source-balanced, subgroup gaps, PMC exposure, record checks; optional `E_imgfirst` stage | `RUN_MODELS = False` (CPU, nothing re-scored) |
| `slake_repro_week5.ipynb` | Week 5: SLAKE English test (1,061). Paper-style generation (Table A7 prompt) to reproduce 72.3/40.2 token F1, 63.3/33.3 open recall, 87.6/53.0 closed accuracy; audit first-token cells (real / black / 3 mismatched x question-first / image-first) on yes/no questions | `RUN_MODELS = False`; GPU for scoring (a few hours) |
| `medxpertqa_repro_week5.ipynb` | Week 5: MedXpertQA-MM test (2,000, 1-6 images). Paper-style chain of thought (labelled images first) to reproduce 24.4/22.3; direct generated answers; audit first-token cells incl. no image | `RUN_MODELS = False`; GPU; the long cell runs in chunks (`COT_CHUNK`) |
| `slake_rq345_week6.ipynb` | Week 6 (run after `slake_repro_week5`): proxy RQ3 (natural pairs from SLAKE labels, pairwise correctness), RQ4 ("Cannot" offered; rule-based answerability), RQ5 (explanations with black / no image; unsupported visual claims). Two hand-check sheets for two people | `RUN_MODELS = False`; GPU about 2-4 h |
| `slake_matrix_week6.ipynb` | Week 6: SLAKE yes/no (355) gets the full week-4 VQA-RAD design (28 cells). Runs only the 17 missing first-token cells + 6 generated cells; reads the 8 week-5 cells and the 3 rq345 abstain cells. Same tables as the VQA-RAD notebook + item-group figure | `RUN_MODELS = False`; GPU about 1-1.5 h |
| `medxpertqa_matrix_week6.ipynb` | Week 6: MedXpertQA (2,000) gets the full week-4 multiple-choice design (41 + 3 image-first cells). Runs only the 35 missing first-token cells + 3 generated cells; reads the 9 week-5 cells. Circular accuracy, NOTA, "cannot tell" (option F), rotation follow-up, item-group figure | `RUN_MODELS = False`; GPU about 13-15 h (`N_LIMIT` for sessions) |
| `mcvqa_imgfirst_week6.ipynb` | Week 6: PMC-VQA + OmniMedVQA image-first block in a NEW run `mcvqa_imgfirst_week6` (5 image-first cells, 3 "cannot tell" image-first cells, NOTA at a random position, generated check). Reads `mcvqa_audit_v2` only; checks partners and prompts against it; analysis joins both runs | `RUN_MODELS = True`; GPU about 4 h |


Week-5 notebooks are generated from `notebooks/src/*.py` (jupytext, percent format): edit the `.py`, then `jupytext --to ipynb -o notebooks/<name>.ipynb notebooks/src/<name>.py`. Their default `DRIVE_FOLDER` is `MedGemma/Week5` (put the helpers there with the README first cell).

## Provenance: REBUILT, not original files

The original week-4 `.ipynb` files were not found (2026-11-06). These two notebooks and the week-4 helpers were rebuilt on 2026-11-06 from the text exports stored in the claude.ai project "MedGemma Benchmarking":

- `helpers/mc_utils.py`, `helpers/audit_utils.py`: the v2 originals (`archive/2026-11-05_snapshot/v2/`) with only the week-4 changes applied (see CHANGELOG). No retyping.
- `helpers/exp_utils.py`: identical to the v2 original.
- `helpers/week4_utils.py` and both notebooks: retyped from the text exports. Checks done: Python syntax of every cell; every notebook cell that also exists in v2 was compared with the real v2 notebook (34/58 and 38/76 cells identical; all other differences are the intended week-4 changes); helper functions smoke-tested on synthetic data.
- Not yet checked: a run on the real data. **First run:** the rebuilt notebooks must reproduce the v2 baseline numbers exactly (VQA-RAD 68.9 / 64.5; OmniMedVQA 72.3 / 60.3; PMC-VQA 40.8 / 43.1) before any new week-4 number is trusted.

The v2 notebooks that produced the recorded runs are in `archive/2026-11-05_snapshot/v2/`.
