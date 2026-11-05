# Changelog

One dated line per change. Newest first. Details of week-4 fixes: `docs/audit_fixes_week4.md`.

## 2026-11-05
- Repo created. Snapshot of all notebooks and helpers as they were on Drive, in `archive/2026-11-05_snapshot/` (v1, v2, week4). Current copies in `notebooks/` and `helpers/`.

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
