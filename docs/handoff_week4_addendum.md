# Handoff addendum: week 4 (state as of 2026-11-05)

Read together with `handoff.md` (week 3). Where they differ, this file wins.

## New files
- **Notebooks (week-4 versions):** `medgemma_vqarad_audit_v2_week4` and `medgemma_mcvqa_audit_v2_week4`. In this project they are stored as `.py` text exports, with the same cells in the same order. The real `.ipynb` files live on Drive.
- **Helpers:**
  - `week4_utils.py` (new): record checks, pooled contrasts, paired-model tests and analyses.
  - `audit_utils.py`: flip rate now compares the original option, `pred_orig_idx`.
  - `mc_utils.py`: adds `holm_family_of`, `target_of`, and the optional `E_imgfirst` stage.
  - `exp_utils.py`: unchanged.
- **Plans:** `audit_fixes_week4.md` lists every fix with its cell location. `project_status_summary.md` is the one-page status.

## How the week-4 notebooks work
- `RUN_MODELS = False` (default): analysis only. They read the finished `vqarad_audit_v2` / `mcvqa_audit_v2` runs and need only a CPU runtime.
- They never overwrite recorded files. New outputs go to `*_v2fix.csv` and `*_week4.*`.
- `DRIVE_FOLDER` in the imports cell must point to the folder that contains `runs/`.
- The optional image-first MC run is `STAGES_TO_RUN = ["E_imgfirst"]` with `RUN_MODELS = True`. Run it only if the supervisor approves.
- The diary is off (`WRITE_DIARY = False`). Edit `DECISION` before turning it on.

## Status
- Week-4 notebooks were tested end to end on a synthetic copy of the runs only. **They have not been run on the real data yet.** Their real outputs are the next thing to interpret.
- Still to verify on the real data:
  - the manifest check (same items as the recorded run);
  - the row audit;
  - the determinism test, which needs `examples.jsonl.dup_bak` to be the file from before deduplication;
  - whether PMC figure names start with a PMC article id (needed for article clusters).
- Still open: supervisor questions (`project_status_summary.md`); the MedXpertQA 50-item comparison and full runs (user writes that code); methods draft; status workbook update.
