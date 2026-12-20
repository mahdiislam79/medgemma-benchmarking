# Changelog

One dated line per change. Newest first. Details of week-4 fixes: `docs/audit_fixes_week4.md`.

## 2026-12-11
- Week-10 image-first completion added: `notebooks/imgfirst_complete_week10.ipynb` (outputs stripped; the copy with outputs stays on Drive). It mirrors every recorded question-first cell with the image first on all six datasets (runs `*_imgfirst_week10` on Drive; 291,204 records). It imports helpers that are not yet in `helpers/` (`repro_utils`, `matrix_utils`, `week7_utils`).
- `results/week10/`: derived tables recomputed from the raw records (the notebook's own CSVs on Drive were written once in the first session and cover only VQA-RAD and SLAKE, except the options table).
- `docs/results_log_section10_imgfirst_complete.md`: results and run checks for week 10.
- `experiments.csv`: six week-10 rows.

## 2026-11-06
- Week-4 code added as the current working copies, REBUILT from the project's text exports (originals not found; details in `notebooks/README.md`):
  - `helpers/mc_utils.py`: v2 + `EXTRA_PROMPTS`/`get_prompt` (image-first prompt), `OPTIONAL_STAGES["E_imgfirst"]`, `holm_family_of`, `target_of`; runner passes `image_first` to the scorer and logs it.
  - `helpers/audit_utils.py`: v2 + flip rate on `pred_orig_idx` (the chosen option) instead of the letter.
  - `helpers/week4_utils.py`: new.
  - `notebooks/medgemma_vqarad_audit_v2_week4.ipynb`, `notebooks/medgemma_mcvqa_audit_v2_week4.ipynb`: new (analysis only by default).
  - v2 notebook copies removed from `notebooks/` (they remain in `archive/`).
- `docs/handoff_week4_addendum.md` added.
- Note: the Drive copies of `mc_utils.py` / `audit_utils.py` are still the v2 versions, so the README first cell will report "DIFFERS"; set `OVERWRITE_HELPERS = True` once (a backup is kept).

## 2026-11-05
- Snapshot added (tag `snapshot-2026-11-05`): v2 notebooks with outputs, and the pre-week-4 `exp_utils.py`, `mc_utils.py`, `audit_utils.py` in `archive/2026-11-05_snapshot/v2/` (byte-identical, sha256 listed in its README). Same files copied to `notebooks/` and `helpers/` as the current working copies. `docs/handoff.md` added.
- Missing from the snapshot: v1 notebooks and all week-4 files (listed in `archive/2026-11-05_snapshot/README.md`).
- README first cell no longer overwrites a Drive helper that differs from the repo's (set `OVERWRITE_HELPERS = True` to replace it; a backup is kept).
- Repo created: README, CHANGELOG, experiments registry, .gitignore, docs.

## Week 4 (before the repo; summarised from `docs/handoff_week4_addendum.md`)
- New `week4_utils.py`: record checks (manifest, row audit, determinism, session versions, provenance), pooled contrast and sign-flip test, paired model test, image-dependence DiD, circular evaluation, abstention, risk–coverage, calibration, source-balanced accuracy, subgroup gaps, natural-pair candidates.
- `audit_utils.py`: flip rate compares the original option (`pred_orig_idx`), not the letter.
- `mc_utils.py`: `holm_family_of` (stage C split into order / black-image order / content / availability), `target_of`, optional `E_imgfirst` stage.
- `exp_utils.py`: unchanged.
- New notebooks `medgemma_vqarad_audit_v2_week4` and `medgemma_mcvqa_audit_v2_week4`: analysis only by default (`RUN_MODELS = False`), never overwrite recorded files, outputs `*_v2fix.csv` / `*_week4.*`. Tested on a synthetic copy only; not yet run on the real data.

## Week 3 (summarised from `docs/handoff.md`)
- v2 runs complete: `vqarad_audit_v2` (251 items x 28 cells x 2 models = 14,056) and `mcvqa_audit_v2` (2,400 items x 41 cells x 2 models = 196,440 + 360 inapplicable).
- MC-VQA `examples.jsonl` repaired: 2 corrupt lines dropped (`.bak`), 35,999 duplicate stage-C rows removed, first row per key kept (`.dup_bak`).
- Fixes: `RUN_DIR` defined early; zips read with `hf_hub_download` + `zipfile` (RemoteZip failed on HF CDN 503); transformers 5.x uses `dtype=`.

## 2026-12-20: release structure for MIDL 2027
- Files grouped by purpose (notebooks/01-04, src/, scripts/, results/, figures/, logs/, examples/); old names in docs/CODE_MAP.csv.
- Header cell in every notebook (outputs cleared); one-line docstrings for every public helper function (code unchanged).
- Added run logs, record samples, paper figures, results map, reproduction guide.
