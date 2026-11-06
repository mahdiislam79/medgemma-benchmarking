# Current notebooks

| Notebook | What it does | Default |
|---|---|---|
| `medgemma_vqarad_audit_v2_week4.ipynb` | Week-4 analysis of the recorded `vqarad_audit_v2` run: record checks, paired model test, image-dependence DiD, pooled mismatch, abstention, calibration, exposure, natural-pair candidates | `RUN_MODELS = False` (CPU, nothing re-scored) |
| `medgemma_mcvqa_audit_v2_week4.ipynb` | Week-4 analysis of the recorded `mcvqa_audit_v2` run: revised Holm families, corrected flip rate, paired model test, DiD, circular evaluation, abstention, calibration, source-balanced, subgroup gaps, PMC exposure, record checks; optional `E_imgfirst` stage | `RUN_MODELS = False` (CPU, nothing re-scored) |

## Provenance: REBUILT, not original files

The original week-4 `.ipynb` files were not found (2026-11-06). These two notebooks and the week-4 helpers were rebuilt on 2026-11-06 from the text exports stored in the claude.ai project "MedGemma Benchmarking":

- `helpers/mc_utils.py`, `helpers/audit_utils.py`: the v2 originals (`archive/2026-11-05_snapshot/v2/`) with only the week-4 changes applied (see CHANGELOG). No retyping.
- `helpers/exp_utils.py`: identical to the v2 original.
- `helpers/week4_utils.py` and both notebooks: retyped from the text exports. Checks done: Python syntax of every cell; every notebook cell that also exists in v2 was compared with the real v2 notebook (34/58 and 38/76 cells identical; all other differences are the intended week-4 changes); helper functions smoke-tested on synthetic data.
- Not yet checked: a run on the real data. **First run:** the rebuilt notebooks must reproduce the v2 baseline numbers exactly (VQA-RAD 68.9 / 64.5; OmniMedVQA 72.3 / 60.3; PMC-VQA 40.8 / 43.1) before any new week-4 number is trusted.

The v2 notebooks that produced the recorded runs are in `archive/2026-11-05_snapshot/v2/`.
