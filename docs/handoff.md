# Medical VLM Audit: Project Handoff (state as of 2026-10-31)

Paste this into a new conversation and attach the files listed in section 12. It records what is done, what was decided, what the results are, and what is open.

## 1. Who and what
- User: Mahdi, ML researcher (Asia/Dhaka). Colab Pro (L4 / A100). Inference-only work, no training.
- Question: does MedGemma 4B (`google/medgemma-4b-it`) use the image, or does it answer from question/option priors or memorised data? Compared with Gemma 3 4B (`google/gemma-3-4b-it`, general base model).
- Supervisor: results are promising but incomplete. Focus on **reproducibility** and **complete analysis of existing datasets**; no new large-scale experiments or notebooks in week 3.
- Supervisor proposal (docx "Medical VLM Audit Project Proposal"): full-population evaluations, identical items and conditions for all models, completion records, clustered statistics with Holm correction, clinician-validated pairs / answerability / hallucination annotation, provenance, memorisation treated as a hypothesis, RQ1-RQ6.

## 2. Working rules agreed with the user
- MedXpertQA reproduction: the user writes **all the code**; the assistant gives step-by-step instructions. Give code only when explicitly asked.
- Drop email/LinkedIn-contact topics; research only.
- Wording: "no memorisation signal detected (low power)", never "no memorisation".
- Interpret results by reading the attached CSVs; first give the answer, then the numbers.
- Output rules for deliverables: a detailed report goes in a Doc, a compact summary in a .pptx; the user asked for both for the current results.

## 3. Models, scoring and statistics
- MedGemma 4B: SigLIP encoder (896x896, 256 image tokens), Gemma 3 4B decoder. VQA-RAD (RL only) and SLAKE are in its training data; MedXpertQA is out-of-distribution.
- Audit notebooks score the **first token** (Yes/No or letter), renormalised over the options. `mass` = share of next-token probability on the options; `low_mass_share` = items with mass < 0.5. A cell with low mass is not interpreted.
- Generated answers (greedy, `do_sample=False`, parsed with `parse_yesno` / `parse_letter`) are a validity check on selected cells (`GEN_CELLS`).
- The MedGemma paper uses greedy temperature-0 generation plus answer extraction: a known protocol difference.
- Statistics: Wilson CIs; exact McNemar on paired items; image-level cluster bootstrap CIs; Holm correction within (model, dataset, experiment) families; balanced accuracy, sensitivity, specificity; always-majority floor and chance.
- Cell name: `img=<cond>|q=<orig|wrong|none|ph>|[o=<option mode>|]p=<prompt>`. Image conditions: real, noimage, black, white, noise, blur, shuffle, hflip, mismatch, mismatch2, mismatch3 (three partner draws). Prompts: base, norole, plain, abstain, imgfirst (VQA-RAD), text (no-image MC). Option modes: orig, rot1-3, rev, shuf, drop1, absurd, nota, nota_gold, idk.

## 4. Environment and run layout (Colab)
- `BASE_DIR = /content/drive/MyDrive/MedGemma/Week2`; helper modules uploaded next to the notebooks.
- Runs write to `<BASE_DIR>/runs/<RUN_NAME>/`: `config.json` (settings, library versions, every session start), `examples.jsonl`, `generated.jsonl`, `failures.jsonl`, `completion_matrix.csv`, `provenance.json`, tables.
- Run names: `vqarad_audit_v2`, `mcvqa_audit_v2`. Old v1 runs (`vqarad_ablation_v1`, `mcvqa_ablation_v1`) are exploratory and must not be mixed in.
- MC cache: local `/content/mc_cache` with a Drive copy synced via `sync_missing`; `/content` is wiped on runtime reset.
- Resume key = (model, item_id, cell). Never run two sessions on the same run at once.
- Known problems fixed: Colab disconnects produced 2 corrupt JSONL lines and 35,999 duplicate stage-C rows in `examples.jsonl` (repair cell keeps a `.bak`; dedupe cell keeps the first row per key and writes `examples.jsonl.dup_bak`); `NameError: RUN_DIR` (define `RUN_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME)`); stale tables when `STAGES_TO_RUN` was not set to the stage being run; remotezip fails on HF CDN 503 (use `hf_hub_download` + `zipfile`); transformers 5.x uses `dtype=`.

## 5. Populations
- VQA-RAD: official HF split, closed yes/no test items = **251** (eligible); 200 open-ended test rows excluded with a recorded reason. Med-Gemini balanced split (2,248 total, image-disjoint) could not be obtained, so VQA-RAD is not a clean reproduction target.
- PMC-VQA: `xmcmic/PMC-VQA` test_clean, **2,000** items, 4 options.
- OmniMedVQA: open-access subset, **400**-item stratified subset (convenience; to confirm).
- MC-VQA total 2,400 items; manifest sha256 `57680b70...`; checkpoints MedGemma `290cda5e...`, Gemma 3 `093f9f38...`.

## 6. Completed experiments (both v2 runs are complete, no failures)
**VQA-RAD v2:** 251 items x 28 cells x 2 models = 14,056 completed. E1 image (11 cells), E2 question (2), E3 joint (3), E4 prompt wording (12, exploratory); generated answers on 6 cells (3,012 rows). Not included: explanations (`RUN_REASONS=False`), paraphrases, train-split comparison (`N_TRAIN=0`), answerability, natural pairs, calibration.

**MC-VQA v2:** 2,400 items x 41 cells x 2 models = 196,440 completed + 360 inapplicable (Omni items with fewer than 4 options cannot be rotated or have an option dropped). Stage A image (12 cells), B question (8), C options (15), D prompt (6). Generated answers on 4 cells.

**MedXpertQA-MM (user's notebook):** exploration, protocol design, helpers, 50-item debug run; full runs pending (section 9).

## 7. Results (v2; supersedes the v1 numbers in older handoffs)
**VQA-RAD** (n=251, always-"no" floor 53.0%, yes prevalence 47.0%):
- Real image: MedGemma 68.9, Gemma 3 64.5. Black: 59.0 / 55.4. Real vs black not significant after Holm (p_holm 0.082 / 0.062). Mismatch draws: 5 of 6 comparisons pass (Gemma 3 draw 2: 0.090).
- Hidden question 50.6 / 51.4; wrong question 53.0 / 53.8: both on the floor.
- MedGemma answers "yes" 62% (sens 0.83, spec 0.56, balanced 0.70); Gemma 3 "yes" 40% (sens 0.55, spec 0.73, balanced 0.64).
- **Image-before-question prompt: MedGemma real 68.9 -> 81.3 (+12.4, p_holm 0.0001); black 59.0, mismatch 59.4 stay; Gemma 3 +0.4.** Exploratory (one dataset, one variant).
- "Cannot" option on black image: Gemma 3 abstains 46.2%, MedGemma 11.6%; mismatch 15.1% vs 0.8%; real: MedGemma 0%.
- Unreliable: no-image base prompt (96% / 66% off-format), black + hidden question (always "no"), plain prompt (8-14% off-format; generated accuracy 4-8 points below first-token, p<0.004).

**MC-VQA** (baseline real image; OmniMedVQA n=400, PMC-VQA n=2000):
| | MedGemma | Gemma 3 | chance | floor |
|---|---|---|---|---|
| OmniMedVQA | 72.3 | 60.3 | ~27.5 | ~27.5 |
| PMC-VQA | 40.8 | 43.1 | 24.5 | 32 |
- Stage A: black / white / noise / blur / mismatch all cost 7-25 points, all significant after Holm. Black: Omni 57.5 / 48.3, PMC 33.0 / 32.1. Mismatch d1: Omni 53.5 / 36.3, PMC 34.2 / 31.9. On Omni MedGemma keeps ~74% of its score on a mismatched image (Gemma 3 ~60%). PMC image-free score (32-34%) = always-one-letter floor. Flip/shuffle small (MedGemma PMC flip -2.5, shuffle -3.1 significant; Gemma 3 Omni shuffle -6.5).
- Stage B: Gemma 3 on Omni barely needs the question (hidden 63.0, wrong 61.5, ns); MedGemma loses ~7 (65.8 / 65.3). PMC: wrong question hurts more than hidden (Gemma 3 -7.8 vs -3.4; MedGemma -7.75 vs -5.0). Black + hidden question: Omni 47.8-49.5% (chance 27.5), PMC ~27%.
- Stage C: reordering options on PMC costs MedGemma 4-7 pts (rot1 36.5, rot2 35.1, rot3 35.0, rev 33.7, shuf 35.8) and Gemma 3 3-6 (39.8, 37.3, 40.4, 39.7, 40.2); all pass Holm except Gemma 3 rot3 (0.073). Omni: no significant effect (low power). Black + rotated options on PMC: 26-29% (position prior). `nota_gold` (correct answer replaced by "None of the above"): PMC 1.6 / 3.5, Omni 30.4 / 18.7. `nota` (added as wrong option): MedGemma -5.3 (Omni), -1.7 (PMC), significant; Gemma 3 ns. `idk` abstain: black Omni 34.5 / 66.8, PMC 6.3 / 29.8; mismatch Omni 26.3 / 37.8, PMC 5.5 / 19.3; real Omni ~10%, PMC 1-2%. Drop-one and absurd raise accuracy 5-9 (sanity checks).
- Stage D: norole no effect on real images; plain prompt not interpretable (mass 0.48-0.78, 22-51% low-mass).
- Forced vs generated: parse rate >= 99.4%, agreement 99.6-99.9%, max accuracy gap 0.2, no significant McNemar (8 model-cell pairs).

**Safe conclusion:** the image is used (7-25 points lost without it on MC sets), but option position, question text and prompt layout move scores as much as the image. MedGemma wins on OmniMedVQA but not nominally on PMC-VQA; a paired MedGemma-vs-Gemma 3 test is not yet run.

## 8. Deliverables already produced
- Doc: "MedGemma vs Gemma 3: Inference-Only Visual-Grounding Audit (VQA-RAD, PMC-VQA, OmniMedVQA)" (claude.ai artifact, detailed report with code snippets and questions).
- Deck: `medvlm_audit_summary.pptx` (14 slides).
- Earlier: `handoff.md`, `medvlm_audit_status.xlsx` (26 experiments; not yet updated for the v2 runs), `week3_package.zip`, both v2 notebooks and helper modules.

## 9. MedXpertQA reproduction (user-coded, current state)
- Protocol proxy: MedXpertQA paper zero-shot CoT, system prompt "You are a helpful medical assistant.", two rounds (reasoning, then answer), Kojima-style answer cleansing. The MedGemma paper does not state image handling, max tokens or prompt.
- Helpers in the user's notebook: `chat_generate`, `build_content(imgs, labelled)`, `solve` (two-round CoT, 768 tokens), `solve_direct` (single letter, 8 tokens), `extract` (regex; "(F)" = no valid letter), `run_sample` (50 items, seed 0), `pad_resize(img, 896)`.
- Data: 2,000 items, 2,858 images, 337 multi-view, 82 figure-selection.
- **Pending:** the user's 50-item direct vs two-round output (accuracy, no-letter share, truncated share, s/item). Cost: two-round ~35 s/item, ~19 h for 2,000 on an L4; direct minutes to 1 h.
- Plan: full direct run -> two-round in chunks (~1,024 tokens) -> labelled-image variant on figure-selection -> report single / multi-view / figure groups separately -> compare with the paper (targets 24.4 MedGemma, 22.3 Gemma 3, tolerance ~2; **confirm against the paper table**).
- Could adopt: `build_manifest`, `RunLog` resume + completion matrix, `run_generated`, `compare_clustered` from `audit_utils.py`.

## 10. Open items
- Paired MedGemma-vs-Gemma 3 test per dataset (not run).
- Diary `decision` lines for VQA-RAD v2 and MC-VQA stages A-D (drafts for A and B were given).
- Update `medvlm_audit_status.xlsx` (v2 runs done; stage C/D done).
- Redraw the VQA-RAD E1 chart without the no-image bars.
- MedXpertQA: finish 50-item comparison, then full runs.
- Not covered by the proposal yet: paraphrased questions, natural near-miss pairs, answerability labels, explanation/hallucination annotation, calibration, open responses, extra model families, overlap audit.

## 11. Questions for the supervisor
1. Is MedXpertQA a selected dataset or only the reproduction anchor?
2. Which VQA-RAD split is the evaluation population (official 251 closed vs balanced)?
3. Is the 400-item OmniMedVQA subset acceptable, and PMC-VQA at 2,000?
4. Which prompt is primary: base or image-first?
5. Is first-token scoring acceptable as primary with generated answers as a check?
6. Which MedXpertQA protocol details and tolerance count as reproduced?
7. Are the Holm families (model, dataset, experiment) right?
8. Who provides clinical reviewers for RQ3-RQ5?
9. Which parts of the matrix come first? Add other model families?
10. Is an overlap audit expected for the memorisation hypothesis, and against which training data?

## 12. Files to attach in the new conversation
**Always (code and notebooks):**
- `handoff.md` (this file)
- `audit_utils.py`, `exp_utils.py`, `mc_utils.py`
- `medgemma_vqarad_audit_v2.ipynb`, `medgemma_mcvqa_audit_v2.ipynb`
- `Medical_VLM_Audit_Project_Proposal.docx` (supervisor proposal)

**For interpreting or re-analysing results (attach only if needed):**
- VQA-RAD v2: `table_cells.csv`, `table_balanced.csv`, `table_coverage.csv`, `table_forced_vs_generated.csv`, `config.json`, `provenance.json`
- MC-VQA v2: `table_cells_clustered.csv`, `table_coverage.csv`, `table_forced_vs_generated.csv`, `config.json`, `provenance.json`
- Large files only for new analysis (paired model test, consistency under reordering): `examples.jsonl` and `generated.jsonl` from each run (MC-VQA `examples.jsonl` is about 168k rows; attach the repaired, de-duplicated one, not the `.bak` or `.dup_bak`), `completion_matrix.csv`

**For MedXpertQA help:** your current notebook, and the output of the 50-item direct vs two-round comparison.

**Optional:** `medvlm_audit_summary.pptx`, the status workbook, the MedGemma paper PDF.

First message to send in the new conversation: "Continue from handoff.md; today I want to <task>", plus the files you need for that task.
