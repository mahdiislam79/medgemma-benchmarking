# Changelog

One dated line per change. Newest first. Details of week-4 fixes: `docs/audit_fixes_week4.md`.

## 2026-11-19
- Week 6: `notebooks/slake_matrix_week6.ipynb` and `notebooks/medxpertqa_matrix_week6.ipynb` (+ `src/`): the full week-4 audit design on the two week-5 datasets, so all five datasets have identical experiments. SLAKE gets the VQA-RAD design (28 cells; 17 new first-token + 6 generated cells), MedXpertQA the multiple-choice design (41 cells + 3 image-first; 35 new first-token + 3 generated cells). Cells already recorded in `slake_repro_week5`, `medxpertqa_repro_week5` or planned in `slake_rq345_week6` are read, never re-run; each notebook rebuilds those cells and requires character-identical prompts. Only adaptation: MedXpertQA's `nota` / `idk` cells add the option as letter F (week 4 skipped them for 5-option items because its letters stopped at E).
- `helpers/matrix_utils.py` (new): design cell lists, `plan_cells` (no cell run twice), `transform_options_w6`, wrong-question partners, row normalisation, rotation follow-up, item behaviour groups and figure.

## 2026-11-14
- `helpers/repro_utils.py` `figure_labels`: bug fix. Figure labels used the option-letter string "ABCDE", so the 24 MedXpertQA items with 6 images failed in every image cell (IndexError, logged in failures.jsonl; the text-only cell was unaffected). Labels for items with 1-5 images are unchanged, so recorded rows and the protocol hash stay valid; re-running the notebook fills only the missing 24 items.

## 2026-11-11
- Week-5/6 notebooks, section 5-6 `load_model` / `unload`: bug fix. The old `unload(model, processor)` only deleted its local names, so the previous model stayed on the GPU; the second model was then partly placed on CPU by `device_map="auto"` (about 160 s per SLAKE generation instead of ~20 s). `unload()` now drops every notebook variable that holds a model, `load_model` calls it first and stops if any part of the model lands on CPU or disk. Scoring and protocol unchanged (same protocol hash); recorded rows untouched.
- Week 6: `notebooks/slake_rq345_week6.ipynb` (+ `src/`): proxy RQ3 / RQ4 / RQ5 on SLAKE without clinicians. RQ3 natural pairs from SLAKE's own labels (reads slake_repro_week5, read-only); RQ4 "Cannot" offered with real / black / mismatched / no image and a fixed answerability rule (content type KG = knowledge); RQ5 short explanations with black / no image (any visual claim unsupported by definition), plus an evidence-reminder prompt. Two 100-row hand-check sheets with agreement (Cohen's kappa).
- `helpers/repro_utils.py`: added slake_pairs, pairwise_table, pair_level, needs_image_rule, visual_claim_flags, cohen_kappa (new functions only).
- Week-5 notebooks: no longer force-upgrade huggingface_hub (clashed with Colab's datasets).

## 2026-11-10
- Week 5: SLAKE and MedXpertQA reproduction notebooks (written by Claude at Mahdi's request; for MedXpertQA this replaces the "user writes the code" rule for this notebook only).
  - `helpers/repro_utils.py` (new): messages with several labelled images and either layout, message-based first-token scorer and greedy generator, "Final Answer:" parsing, token F1 / recall, SLAKE and MedXpertQA loaders (Hub commit recorded, GitHub cross-check for MedXpertQA), partner images, resumable runners that refuse to mix protocols, completion records, week-5 statistics. No existing helper changed.
  - `notebooks/slake_repro_week5.ipynb`, `notebooks/medxpertqa_repro_week5.ipynb` (+ `.py` sources in `notebooks/src/`). Paper prompts from the MedGemma technical report Table A7 (image first; no system message for MedGemma). Audit first-token cells on the same items.
  - Tested end to end on CPU with synthetic data and fake models (both RUN_MODELS modes, resume, protocol guard). Not yet run on real data or a GPU.
- SLAKE token F1 / recall now use the Gemma SentencePiece tokenizer (Med-Gemini definition, which MedGemma follows); whitespace versions kept as a check. SLAKE notebook checks the English split sizes against the official 4,919 / 1,053 / 1,061.
- Finding recorded: the MedGemma paper used image-first prompts for SLAKE, VQA-RAD and MedXpertQA (Table A7).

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

## 2026-11-20
- `notebooks/mcvqa_imgfirst_week6.ipynb` (new): image-first block for PMC-VQA + OmniMedVQA in a NEW run folder `runs/mcvqa_imgfirst_week6/`
  (E1 real/black/mismatch x3 image first; E2 "cannot tell" offered, image first; C4 "none of the above" at a random position; generated check).
  Reads `runs/mcvqa_audit_v2/` only; stops if a planned cell already exists there; checks partners and prompt text against the recorded rows.
- `helpers/mc_utils.py`: new option mode `nota_gold_pos` and optional stages `E_imgfirst_week6`, `C_nota_pos_week6` (week-4 cells, prompts and prompt hash unchanged).
- Paper figures restyled (Latin Modern, 6.0 in print width); results log updated after the runs-folder cross-check.
