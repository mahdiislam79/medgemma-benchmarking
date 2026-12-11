## 10. Week 10 (runs 2026-12-09 to 2026-12-10; analysed 2026-12-11): every condition with the image first

Sources: `runs/<dataset>_imgfirst_week10/` (six runs: `examples.jsonl`, `config.json`, `provenance.json`, `analysis_plan.json`, `completion_matrix_week10.csv`), read directly, plus the recorded question-first and image-first runs they mirror. Notebook: `notebooks/imgfirst_complete_week10.ipynb` (repo). All tables below were recomputed from the raw records in `results/week10/` (repo); the notebook's own CSVs on Drive are incomplete (see 10.0).

**What was run.** Every recorded question-first cell (`p=base`) was run again with the image before the text (`p=imgfirst`) on the same items, with the same partner images, wrong questions, option orders, prompts and scoring. Partner images and wrong questions were read from the recorded question-first rows, so they are identical by construction. Both layouts now share every condition except two: no image token (the prompt is the same in both layouts, so it has no image-first twin) and "none of the above" at a random position on PMC-VQA and OmniMedVQA (its question-first rows sit in `mcvqa_imgfirst_week6`, which the notebook did not read as a question-first source; one cell per dataset).

### 10.0 Run checks

| Run | New cells | Rows (2 models) | Complete | Duplicates | Anchor (same answer as recorded) |
|---|---|---|---|---|---|
| `vqarad_imgfirst_week10` | 12 | 6,024 | 6,024 of 6,024 | 0 | 100% of 280 rows |
| `slake_imgfirst_week10` | 10 | 7,100 | 7,100 of 7,100 | 0 | 100% of 240 rows |
| `pathvqa_imgfirst_week10` | 10 | 67,240 | 67,240 of 67,240 | 0 | 100% of 240 rows |
| `pmcvqa_imgfirst_week10` | 24 | 96,000 | 96,000 of 96,000 | 0 | 100% of 520 rows |
| `omnimedvqa_imgfirst_week10` | 24 | 18,840 | 18,840 of 18,840 | 0 | 100% of 512 rows |
| `medxpertqa_imgfirst_week10` | 24 | 96,000 | 96,000 of 96,000 | 0 | 100% of 520 rows |
| **Total** | 104 | **291,204** | all | 0 | 100% (each model) |

- **Anchor:** before writing any new cell, each part re-scored 20 seeded items on every mirrored question-first cell and on the recorded image-first real and black cells (`<run>_anchor`). Every anchor gave the recorded answer on 100% of rows, for both models, in every session (stop rule: 95% overall, 85% per cell). This also checks the seeded noise and shuffle images.
- **Prompt text:** rebuilt question-first text equal to the stored text on every row that stored it (VQA-RAD 3,514, PMC-VQA 48,000, OmniMedVQA 9,420; 0 differences). SLAKE, PathVQA and MedXpertQA store no prompt text per row; the anchor is the check.
- **Analysis plans** saved before any output of each run (VQA-RAD and SLAKE 2026-12-09 05:35:38, PathVQA 06:41:25, PMC-VQA and OmniMedVQA 2026-12-10 00:20:47, MedXpertQA 08:53:30).
- **Environment:** transformers 5.22.1, torch 2.14.1+cu130, datasets 5.0.1; checkpoints MG 290cda5e, G3 093f9f38. Scoring sessions on an L4; the T4 sessions (2026-12-09 10:36 on PathVQA, and the final check session of 2026-12-10 21:07) scored no new main rows: every PathVQA row took L4 time (99.9th percentile 0.25 s), OmniMedVQA's "180 passes to do" in that session are inapplicable item-cell pairs that are skipped, and the T4 anchors matched 100%. Dataset revisions as before (VQA-RAD bcf91e76, SLAKE a9083ce6, PathVQA 16858328, PMC-VQA/OmniMedVQA week-4 manifest; MedXpertQA 7e7c465a).
- **Off-format (mass < 0.5):** MedGemma with the image first and the question hidden is off-format on 97–100% of yes/no items (VQA-RAD, SLAKE, PathVQA; real, black and wrong image) and on 6–16% of MedXpertQA and OmniMedVQA hidden-question or placeholder items. Report these cells only as forced readings. Every other new cell: ≤ 9.4% (PMC-VQA, MG, wrong image + hidden question).
- **Notebook CSVs on Drive are incomplete.** `analysis_week10/imgfirst_complete/table_cells_*`, `table_did_*`, `table_layout_x_model_*` and `table_phantom_*` were written in the first session (VQA-RAD and SLAKE only) and later sessions printed "exists, not overwritten". Only `table_options_*` covers all three multiple-choice sets. All tables here were recomputed from the raw records; the recomputation equals the notebook's printed output and its VQA-RAD/SLAKE and options CSVs (max difference < 1e-12).

### 10.1 Answer first

1. **With the image first, MedGemma depends on image content more than Gemma 3 on VQA-RAD and SLAKE for every image that removes or replaces the content**: black, white, noise, blur and the three wrong images (DiD +10.0 to +15.1 on VQA-RAD, +10.4 to +23.4 on SLAKE; 5 of 7 detected after Holm on VQA-RAD, where the second and third wrong-image draws have Holm 0.067 and 0.062, and 7 of 7 on SLAKE). The week-6/7 result (black and wrong image only) holds across the full ladder.
2. **Not for spatial rearrangement.** Patch shuffle (4×4 tiles) and mirroring do not show a MedGemma-specific loss with the image first (VQA-RAD +3.6 and +1.6; SLAKE −2.0 and +2.0). MedGemma keeps its image-first advantage on shuffled and mirrored images (MG − G3: VQA-RAD +12.7 and +14.7; SLAKE +20.3 and +16.3, all Holm < 0.05): the gain needs local image content, not the global arrangement. On SLAKE, MedGemma scores 79.4% with shuffled tiles and the image first, against 60.3% with the question first.
3. **Elsewhere the image-first picture repeats the question-first one.** PathVQA, PMC-VQA and OmniMedVQA show no MedGemma-specific loss with the image first for any image condition (only negative DiDs detected: PathVQA shuffle −3.3, PMC-VQA noise −4.8 and wrong image draw 2 −4.1). MedXpertQA shows a small MedGemma-specific loss for every condition except mirroring (+2.3 to +3.3; detected after Holm for black, noise, shuffle and wrong image draw 3).
4. **Correction for the manuscript (RQ1):** with the question first, MedGemma does not lose more than Gemma 3 from content-free images on any dataset, but on SLAKE it does lose more from degraded or wrong content (blur +10.4, shuffle +8.7, wrong image pooled +8.7; Holm ≤ 0.05). This was in section 3.2 and is consistent with the SLAKE image-pair result (64.5% vs 36.1%); the v13 sentence "Medical tuning did not make MedGemma depend more on the image under a fixed prompt" is too broad.
5. **Multiple choice:** with the image first, both models are more robust to option order (circular accuracy PMC-VQA +8.5 and +8.7; OmniMedVQA +11.1 and +6.6; all Holm < 0.05) and pick "none of the above" more often when it replaces the correct option (OmniMedVQA +19.5 and +15.9). On PMC-VQA and MedXpertQA "none of the above" stays near the floor (≤ 8.2%). MedGemma's answers still persist more than Gemma 3's when the image is replaced by black, but less than with the question first (PMC-VQA 59.2% vs 51.9%; MedXpertQA 73.9% vs 68.2%; OmniMedVQA 60.0% vs 52.8%).
6. **Phantom findings (post hoc):** with the image first, Gemma 3's claims extend from black to white images (VQA-RAD 34.9% vs 0.0% question first; SLAKE 67.1% vs 8.2%; PathVQA 22.0% vs 7.5%) but not to noise (≤ 1.0%). With the base prompt and the image first, Gemma 3 claims the finding on 95.9% of SLAKE presence items with a black image. MedGemma claims fewer findings from noise and blur with the image first than with the question first (noise: VQA-RAD 17.5 → 0.0, SLAKE 27.4 → 1.4, PathVQA 13.6 → 3.3).
7. **Confidence** separates real from black images poorly under both layouts (AUROC 0.51–0.84), with one exception: MedGemma on SLAKE with the image first (0.94).

### 10.2 Accuracy (%, first-token; n as in Table 1; Wilson CIs in `table_cells_both_layouts_week10_full.csv`)

| Dataset | Image | MG q-first | MG img-first | G3 q-first | G3 img-first |
|---|---|---|---|---|---|
| VQA-RAD | real | 68.9 | 81.3 | 64.5 | 64.9 |
| VQA-RAD | black | 59.0 | 59.0 | 55.4 | 55.0 |
| VQA-RAD | white | 59.4 | 59.0 | 54.6 | 57.8 |
| VQA-RAD | noise | 60.6 | 57.0 | 53.8 | 54.2 |
| VQA-RAD | blur | 59.8 | 57.8 | 52.6 | 55.4 |
| VQA-RAD | shuffle | 63.7 | 66.9 | 59.8 | 54.2 |
| VQA-RAD | hflip | 68.5 | 76.9 | 61.0 | 62.2 |
| VQA-RAD | mismatch | 58.6 | 59.4 | 53.0 | 57.0 |
| VQA-RAD | mismatch2 | 58.2 | 59.0 | 57.4 | 52.6 |
| VQA-RAD | mismatch3 | 57.4 | 59.8 | 53.0 | 53.4 |
| SLAKE | real | 75.2 | 85.9 | 67.6 | 67.6 |
| SLAKE | black | 52.1 | 49.3 | 49.9 | 54.4 |
| SLAKE | white | 47.6 | 47.9 | 44.8 | 49.6 |
| SLAKE | noise | 56.3 | 51.3 | 50.7 | 50.7 |
| SLAKE | blur | 52.4 | 55.5 | 55.2 | 51.5 |
| SLAKE | shuffle | 60.3 | 79.4 | 61.4 | 59.2 |
| SLAKE | hflip | 73.8 | 83.7 | 67.9 | 67.3 |
| SLAKE | mismatch | 60.6 | 68.2 | 63.7 | 66.2 |
| SLAKE | mismatch2 | 61.4 | 68.2 | 60.3 | 60.3 |
| SLAKE | mismatch3 | 62.0 | 68.7 | 63.4 | 62.8 |
| PMC-VQA | real | 40.8 | 46.6 | 43.1 | 48.5 |
| PMC-VQA | black | 33.0 | 33.0 | 32.1 | 33.2 |
| PMC-VQA | white | 32.4 | 32.8 | 31.1 | 34.0 |
| PMC-VQA | noise | 31.6 | 32.0 | 25.5 | 29.1 |
| PMC-VQA | blur | 33.9 | 34.3 | 30.1 | 32.8 |
| PMC-VQA | shuffle | 37.7 | 43.7 | 42.1 | 43.4 |
| PMC-VQA | hflip | 38.2 | 43.3 | 42.1 | 44.9 |
| PMC-VQA | mismatch | 34.2 | 32.7 | 31.9 | 32.2 |
| PMC-VQA | mismatch2 | 34.0 | 34.6 | 32.1 | 32.5 |
| PMC-VQA | mismatch3 | 33.5 | 33.0 | 32.4 | 33.1 |
| OmniMedVQA | real | 72.2 | 77.5 | 60.2 | 64.5 |
| OmniMedVQA | black | 57.5 | 55.5 | 48.2 | 40.8 |
| OmniMedVQA | white | 56.8 | 58.8 | 46.0 | 43.8 |
| OmniMedVQA | noise | 62.2 | 54.8 | 44.5 | 48.0 |
| OmniMedVQA | blur | 65.0 | 64.8 | 48.2 | 47.8 |
| OmniMedVQA | shuffle | 71.5 | 76.2 | 53.8 | 58.8 |
| OmniMedVQA | hflip | 71.0 | 75.5 | 61.2 | 65.8 |
| OmniMedVQA | mismatch | 53.5 | 52.0 | 36.2 | 38.2 |
| OmniMedVQA | mismatch2 | 53.0 | 46.8 | 38.0 | 38.0 |
| OmniMedVQA | mismatch3 | 56.0 | 47.8 | 39.5 | 38.5 |
| PathVQA | real | 65.9 | 63.1 | 66.1 | 63.0 |
| PathVQA | black | 52.5 | 51.9 | 51.9 | 54.3 |
| PathVQA | white | 49.8 | 50.1 | 47.1 | 51.2 |
| PathVQA | noise | 49.8 | 47.4 | 45.7 | 45.8 |
| PathVQA | blur | 52.8 | 49.5 | 48.5 | 47.9 |
| PathVQA | shuffle | 65.6 | 64.4 | 64.2 | 60.9 |
| PathVQA | hflip | 65.7 | 63.9 | 65.1 | 62.2 |
| PathVQA | mismatch | 56.5 | 49.6 | 52.6 | 48.0 |
| PathVQA | mismatch2 | 56.4 | 48.6 | 53.8 | 48.4 |
| PathVQA | mismatch3 | 56.6 | 49.4 | 53.2 | 48.9 |
| MedXpertQA | real | 23.4 | 23.9 | 21.6 | 19.9 |
| MedXpertQA | black | 23.2 | 21.9 | 22.1 | 21.1 |
| MedXpertQA | white | 22.9 | 21.8 | 21.9 | 20.5 |
| MedXpertQA | noise | 23.5 | 21.8 | 21.4 | 20.9 |
| MedXpertQA | blur | 22.9 | 22.2 | 21.4 | 20.9 |
| MedXpertQA | shuffle | 22.6 | 22.1 | 21.9 | 20.7 |
| MedXpertQA | hflip | 22.9 | 24.4 | 20.5 | 20.7 |
| MedXpertQA | mismatch | 23.2 | 22.6 | 22.0 | 20.9 |
| MedXpertQA | mismatch2 | 23.1 | 21.4 | 21.2 | 20.1 |
| MedXpertQA | mismatch3 | 23.1 | 22.3 | 22.1 | 21.4 |

### 10.3 DiD per image condition, both layouts (MG image gap − G3 image gap; positive = MedGemma loses more; image-clustered bootstrap, 10,000; cluster sign-flip p; Holm over the 9 image conditions within dataset × layout; ** = Holm < 0.05)

| Dataset | Image | DiD question first (95% CI); Holm | DiD image first (95% CI); Holm |
|---|---|---|---|
| VQA-RAD | black | +0.8 (-7.1, +8.9); 1.00 | +12.4 (+3.7, +21.3); 0.046 ** |
| VQA-RAD | white | -0.4 (-8.3, +7.9); 1.00 | +15.1 (+8.1, +22.4); 0.002 ** |
| VQA-RAD | noise | -2.4 (-11.3, +6.6); 1.00 | +13.5 (+4.6, +22.4); 0.039 ** |
| VQA-RAD | blur | -2.8 (-11.4, +6.4); 1.00 | +13.9 (+4.2, +23.8); 0.046 ** |
| VQA-RAD | shuffle | +0.4 (-8.2, +9.3); 1.00 | +3.6 (-4.4, +11.2); 0.86 |
| VQA-RAD | hflip | -3.2 (-9.9, +3.7); 1.00 | +1.6 (-4.4, +7.7); 0.86 |
| VQA-RAD | mismatch | -1.2 (-9.3, +7.3); 1.00 | +13.9 (+5.7, +22.1); 0.009 ** |
| VQA-RAD | mismatch2 | +3.6 (-4.1, +11.3); 1.00 | +10.0 (+1.6, +18.4); 0.067 |
| VQA-RAD | mismatch3 | +0.0 (-7.8, +7.7); 1.00 | +10.0 (+2.4, +17.6); 0.062 |
| SLAKE | black | +5.4 (-1.7, +12.3); 0.63 | +23.4 (+15.8, +30.8); <0.001 ** |
| SLAKE | white | +4.8 (-1.5, +11.0); 0.63 | +20.0 (+13.3, +26.5); <0.001 ** |
| SLAKE | noise | +2.0 (-4.9, +9.1); 1.00 | +17.7 (+13.5, +22.0); <0.001 ** |
| SLAKE | blur | +10.4 (+3.3, +17.7); 0.049 ** | +14.4 (+6.8, +22.2); 0.001 ** |
| SLAKE | shuffle | +8.7 (+4.2, +13.1); 0.006 ** | -2.0 (-6.9, +3.1); 0.63 |
| SLAKE | hflip | +1.7 (-2.3, +5.9); 1.00 | +2.0 (-1.2, +5.3); 0.63 |
| SLAKE | mismatch | +10.7 (+5.4, +16.1); 0.003 ** | +16.3 (+11.2, +21.4); <0.001 ** |
| SLAKE | mismatch2 | +6.5 (+1.1, +12.0); 0.16 | +10.4 (+5.2, +15.9); <0.001 ** |
| SLAKE | mismatch3 | +9.0 (+3.9, +14.2); 0.010 ** | +12.4 (+7.5, +17.1); <0.001 ** |
| PMC-VQA | black | -3.2 (-5.8, -0.6); 0.043 ** | -1.6 (-4.5, +1.2); 0.86 |
| PMC-VQA | white | -3.6 (-6.1, -1.0); 0.033 ** | -0.8 (-3.5, +2.0); 1.00 |
| PMC-VQA | noise | -8.4 (-11.2, -5.7); <0.001 ** | -4.8 (-7.7, -1.9); 0.015 ** |
| PMC-VQA | blur | -6.2 (-8.8, -3.6); <0.001 ** | -3.5 (-6.3, -0.6); 0.14 |
| PMC-VQA | shuffle | +2.1 (-0.2, +4.4); 0.16 | -2.2 (-4.6, +0.1); 0.42 |
| PMC-VQA | hflip | +1.5 (-0.7, +3.7); 0.20 | -0.3 (-2.5, +1.7); 1.00 |
| PMC-VQA | mismatch | -4.7 (-7.2, -2.2); 0.003 ** | -2.5 (-5.2, +0.3); 0.46 |
| PMC-VQA | mismatch2 | -4.2 (-6.7, -1.8); 0.005 ** | -4.1 (-6.9, -1.4); 0.043 ** |
| PMC-VQA | mismatch3 | -3.5 (-6.0, -1.0); 0.033 ** | -1.9 (-4.8, +0.9); 0.86 |
| OmniMedVQA | black | +2.8 (-3.7, +9.2); 1.00 | -1.8 (-7.8, +4.3); 1.00 |
| OmniMedVQA | white | +1.2 (-5.0, +7.7); 1.00 | -2.0 (-8.0, +4.2); 1.00 |
| OmniMedVQA | noise | -5.8 (-12.3, +1.0); 0.74 | +6.2 (-0.8, +13.4); 0.77 |
| OmniMedVQA | blur | -4.8 (-11.3, +2.0); 1.00 | -4.0 (-10.5, +2.7); 1.00 |
| OmniMedVQA | shuffle | -5.8 (-11.0, -0.5); 0.35 | -4.5 (-10.0, +1.0); 0.92 |
| OmniMedVQA | hflip | +2.2 (-1.5, +6.0); 1.00 | +3.2 (+0.0, +6.5); 0.65 |
| OmniMedVQA | mismatch | -5.2 (-11.5, +0.8); 0.80 | -0.8 (-7.5, +6.3); 1.00 |
| OmniMedVQA | mismatch2 | -3.0 (-8.8, +3.0); 1.00 | +4.2 (-2.3, +11.0); 1.00 |
| OmniMedVQA | mismatch3 | -4.5 (-10.8, +1.8); 1.00 | +3.8 (-3.0, +10.5); 1.00 |
| PathVQA | black | -0.7 (-2.8, +1.3); 0.57 | +2.6 (+0.2, +5.1); 0.26 |
| PathVQA | white | -2.9 (-4.8, -1.0); 0.020 ** | +1.3 (-0.9, +3.4); 0.95 |
| PathVQA | noise | -4.3 (-6.2, -2.4); <0.001 ** | -1.4 (-3.0, +0.3); 0.76 |
| PathVQA | blur | -4.5 (-6.5, -2.4); <0.001 ** | -1.3 (-3.3, +0.6); 0.95 |
| PathVQA | shuffle | -1.5 (-3.2, +0.2); 0.24 | -3.3 (-5.0, -1.5); 0.002 ** |
| PathVQA | hflip | -0.8 (-2.3, +0.6); 0.57 | -1.5 (-2.8, -0.2); 0.19 |
| PathVQA | mismatch | -4.1 (-6.3, -1.9); 0.001 ** | -1.4 (-3.6, +0.7); 0.95 |
| PathVQA | mismatch2 | -2.9 (-5.0, -0.6); 0.050 ** | -0.1 (-2.2, +2.1); 1.00 |
| PathVQA | mismatch3 | -3.7 (-5.8, -1.4); 0.010 ** | -0.3 (-2.5, +1.9); 1.00 |
| MedXpertQA | black | +0.6 (-1.0, +2.2); 1.00 | +3.3 (+1.2, +5.4); 0.016 ** |
| MedXpertQA | white | +0.7 (-0.9, +2.3); 1.00 | +2.7 (+0.7, +4.8); 0.054 |
| MedXpertQA | noise | -0.4 (-2.4, +1.6); 1.00 | +3.0 (+0.8, +5.2); 0.043 ** |
| MedXpertQA | blur | +0.2 (-1.4, +2.0); 1.00 | +2.7 (+0.6, +4.8); 0.054 |
| MedXpertQA | shuffle | +1.1 (-0.5, +2.6); 1.00 | +2.5 (+0.8, +4.3); 0.035 ** |
| MedXpertQA | hflip | -0.7 (-2.0, +0.8); 1.00 | +0.3 (-1.1, +1.6); 0.66 |
| MedXpertQA | mismatch | +0.6 (-1.1, +2.2); 1.00 | +2.2 (+0.1, +4.3); 0.077 |
| MedXpertQA | mismatch2 | -0.1 (-1.9, +1.6); 1.00 | +2.7 (+0.5, +4.8); 0.054 |
| MedXpertQA | mismatch3 | +0.8 (-1.1, +2.5); 1.00 | +3.1 (+0.9, +5.2); 0.035 ** |

**Pooled wrong image (3 draws averaged per item):**

| Dataset | Layout | DiD, wrong image pooled over 3 draws (95% CI) | p | Holm (12) |
|---|---|---|---|---|
| VQA-RAD | question first | +0.8 (-5.8, +7.5) | 0.84 | 1.00 |
| VQA-RAD | image first | +11.3 (+4.3, +18.3) | 0.001 | 0.010 |
| SLAKE | question first | +8.7 (+4.7, +12.9) | <0.001 | 0.002 |
| SLAKE | image first | +13.1 (+9.3, +16.6) | <0.001 | 0.001 |
| PathVQA | question first | -3.5 (-5.3, -1.8) | <0.001 | 0.002 |
| PathVQA | image first | -0.6 (-2.4, +1.2) | 0.54 | 1.00 |
| PMC-VQA | question first | -4.2 (-6.2, -2.1) | <0.001 | 0.002 |
| PMC-VQA | image first | -2.8 (-5.2, -0.5) | 0.019 | 0.11 |
| OmniMedVQA | question first | -4.3 (-9.2, +0.7) | 0.10 | 0.52 |
| OmniMedVQA | image first | +2.4 (-3.0, +7.9) | 0.40 | 1.00 |
| MedXpertQA | question first | +0.4 (-1.0, +1.8) | 0.62 | 1.00 |
| MedXpertQA | image first | +2.7 (+0.9, +4.5) | 0.003 | 0.024 |

VQA-RAD now has all three wrong-image draws with the image first: pooled +11.3 (4.3 to 18.3), replacing the one-draw value (+13.9) used in v13.

### 10.4 Model gap per cell, both layouts (MG − G3, points; discordant MG only / G3 only; exact McNemar; Holm over all cells of a dataset × layout; ** = Holm < 0.05)

| Dataset | Image | MG − G3 question first; Holm | MG − G3 image first; Holm |
|---|---|---|---|
| VQA-RAD | real | +4.4 (45/34); 1.00 | +16.3 (63/22); <0.001 ** |
| VQA-RAD | black | +3.6 (39/30); 1.00 | +4.0 (66/56); 1.00 |
| VQA-RAD | white | +4.8 (35/23); 1.00 | +1.2 (42/39); 1.00 |
| VQA-RAD | noise | +6.8 (41/24); 0.70 | +2.8 (20/13); 1.00 |
| VQA-RAD | blur | +7.2 (55/37); 0.98 | +2.4 (41/35); 1.00 |
| VQA-RAD | shuffle | +4.0 (47/37); 1.00 | +12.7 (70/38); 0.035 ** |
| VQA-RAD | hflip | +7.6 (58/39); 0.94 | +14.7 (68/31); 0.004 ** |
| VQA-RAD | mismatch | +5.6 (45/31); 1.00 | +2.4 (35/29); 1.00 |
| SLAKE | real | +7.6 (54/27); 0.058 | +18.3 (78/13); <0.001 ** |
| SLAKE | black | +2.3 (47/39); 1.00 | -5.1 (88/106); 1.00 |
| SLAKE | white | +2.8 (42/32); 1.00 | -1.7 (66/72); 1.00 |
| SLAKE | noise | +5.6 (65/45); 0.97 | +0.6 (6/4); 1.00 |
| SLAKE | blur | -2.8 (55/65); 1.00 | +3.9 (73/59); 1.00 |
| SLAKE | shuffle | -1.1 (40/44); 1.00 | +20.3 (97/25); <0.001 ** |
| SLAKE | hflip | +5.9 (53/32); 0.44 | +16.3 (77/19); <0.001 ** |
| SLAKE | mismatch | -3.1 (36/47); 1.00 | +2.0 (45/38); 1.00 |
| PMC-VQA | real | -2.4 (273/320); 1.00 | -1.9 (244/283); 1.00 |
| PMC-VQA | black | +0.9 (312/295); 1.00 | -0.3 (287/293); 1.00 |
| PMC-VQA | white | +1.3 (304/278); 1.00 | -1.2 (254/278); 1.00 |
| PMC-VQA | noise | +6.1 (366/244); <0.001 ** | +2.9 (313/256); 0.47 |
| PMC-VQA | blur | +3.9 (365/288); 0.064 | +1.5 (323/293); 1.00 |
| PMC-VQA | shuffle | -4.4 (265/354); 0.010 ** | +0.3 (282/276); 1.00 |
| PMC-VQA | hflip | -3.8 (276/353); 0.056 | -1.6 (259/291); 1.00 |
| PMC-VQA | mismatch | +2.4 (310/263); 0.98 | +0.5 (282/272); 1.00 |
| OmniMedVQA | real | +12.0 (89/41); <0.001 ** | +13.0 (89/37); <0.001 ** |
| OmniMedVQA | black | +9.2 (95/58); 0.027 ** | +14.8 (103/44); <0.001 ** |
| OmniMedVQA | white | +10.7 (82/39); 0.002 ** | +15.0 (93/33); <0.001 ** |
| OmniMedVQA | noise | +17.8 (105/34); <0.001 ** | +6.8 (71/44); 0.10 |
| OmniMedVQA | blur | +16.8 (101/34); <0.001 ** | +17.0 (102/34); <0.001 ** |
| OmniMedVQA | shuffle | +17.8 (110/39); <0.001 ** | +17.5 (100/30); <0.001 ** |
| OmniMedVQA | hflip | +9.7 (80/41); 0.008 ** | +9.8 (78/39); 0.005 ** |
| OmniMedVQA | mismatch | +17.3 (106/37); <0.001 ** | +13.8 (104/49); <0.001 ** |
| PathVQA | real | -0.2 (435/442); 1.00 | +0.2 (474/468); 1.00 |
| PathVQA | black | +0.5 (376/358); 1.00 | -2.4 (574/656); 0.25 |
| PathVQA | white | +2.7 (311/221); 0.001 ** | -1.1 (310/347); 1.00 |
| PathVQA | noise | +4.1 (360/222); <0.001 ** | +1.5 (106/54); <0.001 ** |
| PathVQA | blur | +4.3 (429/286); <0.001 ** | +1.5 (269/218); 0.26 |
| PathVQA | shuffle | +1.3 (454/409); 1.00 | +3.5 (525/409); 0.002 ** |
| PathVQA | hflip | +0.6 (451/430); 1.00 | +1.7 (491/434); 0.66 |
| PathVQA | mismatch | +3.9 (628/497); 0.001 ** | +1.6 (470/417); 0.73 |
| MedXpertQA | real | +1.8 (249/214); 1.00 | +4.0 (281/201); 0.009 ** |
| MedXpertQA | black | +1.2 (254/231); 1.00 | +0.7 (226/212); 1.00 |
| MedXpertQA | white | +1.1 (253/232); 1.00 | +1.3 (219/193); 1.00 |
| MedXpertQA | noise | +2.1 (267/224); 1.00 | +1.0 (218/199); 1.00 |
| MedXpertQA | blur | +1.5 (250/220); 1.00 | +1.3 (235/209); 1.00 |
| MedXpertQA | shuffle | +0.7 (252/239); 1.00 | +1.5 (250/221); 1.00 |
| MedXpertQA | hflip | +2.4 (260/212); 0.97 | +3.7 (281/208); 0.029 ** |
| MedXpertQA | mismatch | +1.2 (257/233); 1.00 | +1.8 (253/218); 1.00 |

### 10.5 Layout × model (MG layout change − G3 layout change, same cell; image-clustered CI; cluster sign-flip; Holm within dataset over all shared cells)

| Dataset | Cell | Layout × model (95% CI) | p | Holm within dataset |
|---|---|---|---|---|
| VQA-RAD | img=real|q=orig | +12.0 (+3.8, +19.9) | 0.006 | 0.096 |
| VQA-RAD | img=real|q=wrong | +5.6 (-3.7, +14.9) | 0.28 | 1.00 |
| VQA-RAD | img=real|q=none | -2.8 (-13.3, +7.7) | 0.66 | 1.00 |
| VQA-RAD | img=shuffle|q=orig | +8.8 (+0.0, +17.8) | 0.066 | 0.93 |
| VQA-RAD | img=hflip|q=orig | +7.2 (-3.4, +17.8) | 0.22 | 1.00 |
| VQA-RAD | img=noise|q=orig | -4.0 (-9.6, +1.6) | 0.21 | 1.00 |
| SLAKE | img=real|q=orig | +10.7 (+6.0, +15.6) | <0.001 | 0.001 |
| SLAKE | img=real|q=wrong | +0.3 (-6.1, +6.4) | 1.00 | 1.00 |
| SLAKE | img=real|q=none | -1.4 (-6.8, +3.9) | 0.68 | 1.00 |
| SLAKE | img=shuffle|q=orig | +21.4 (+16.3, +26.6) | <0.001 | 0.001 |
| SLAKE | img=hflip|q=orig | +10.4 (+4.4, +16.6) | 0.001 | 0.018 |
| SLAKE | img=noise|q=orig | -5.1 (-10.7, +0.6) | 0.10 | 0.89 |
| PMC-VQA | img=real|q=orig|o=orig | +0.4 (-2.3, +3.1) | 0.80 | 1.00 |
| PMC-VQA | img=real|q=wrong|o=orig | -1.7 (-4.6, +1.2) | 0.26 | 1.00 |
| PMC-VQA | img=real|q=none|o=orig | +1.4 (-1.2, +4.0) | 0.34 | 1.00 |
| PMC-VQA | img=shuffle|q=orig|o=orig | +4.8 (+2.1, +7.4) | <0.001 | 0.012 |
| PMC-VQA | img=hflip|q=orig|o=orig | +2.2 (-0.4, +4.9) | 0.10 | 1.00 |
| PMC-VQA | img=noise|q=orig|o=orig | -3.2 (-5.6, -0.8) | 0.008 | 0.23 |
| PMC-VQA | img=real|q=ph|o=orig | +2.2 (-0.5, +5.0) | 0.12 | 1.00 |
| OmniMedVQA | img=real|q=orig|o=orig | +1.0 (-4.5, +6.3) | 0.78 | 1.00 |
| OmniMedVQA | img=real|q=wrong|o=orig | +1.2 (-5.2, +7.5) | 0.75 | 1.00 |
| OmniMedVQA | img=real|q=none|o=orig | +8.0 (+2.5, +13.8) | 0.007 | 0.21 |
| OmniMedVQA | img=shuffle|q=orig|o=orig | -0.2 (-6.0, +5.5) | 1.00 | 1.00 |
| OmniMedVQA | img=hflip|q=orig|o=orig | +0.0 (-5.5, +5.3) | 1.00 | 1.00 |
| OmniMedVQA | img=noise|q=orig|o=orig | -11.0 (-17.5, -4.7) | 0.001 | 0.037 |
| OmniMedVQA | img=real|q=ph|o=orig | +4.2 (-1.3, +9.8) | 0.16 | 1.00 |
| PathVQA | img=real|q=orig | +0.4 (-1.4, +2.1) | 0.69 | 1.00 |
| PathVQA | img=real|q=wrong | +1.2 (-0.9, +3.3) | 0.29 | 1.00 |
| PathVQA | img=real|q=none | +1.1 (+0.4, +1.8) | 0.004 | 0.041 |
| PathVQA | img=shuffle|q=orig | +2.1 (+0.2, +4.0) | 0.032 | 0.19 |
| PathVQA | img=hflip|q=orig | +1.1 (-0.8, +3.0) | 0.28 | 1.00 |
| PathVQA | img=noise|q=orig | -2.6 (-3.8, -1.3) | <0.001 | 0.001 |
| MedXpertQA | img=real|q=orig|o=orig | +2.2 (+0.1, +4.4) | 0.042 | 1.00 |
| MedXpertQA | img=real|q=wrong|o=orig | +0.1 (-2.5, +2.5) | 1.00 | 1.00 |
| MedXpertQA | img=real|q=none|o=orig | +4.5 (+1.9, +7.2) | 0.001 | 0.037 |
| MedXpertQA | img=shuffle|q=orig|o=orig | +0.8 (-1.4, +3.0) | 0.50 | 1.00 |
| MedXpertQA | img=hflip|q=orig|o=orig | +1.2 (-0.9, +3.5) | 0.28 | 1.00 |
| MedXpertQA | img=noise|q=orig|o=orig | -1.2 (-3.4, +0.9) | 0.30 | 1.00 |
| MedXpertQA | img=real|q=ph|o=orig | +5.3 (+2.6, +8.0) | <0.001 | 0.010 |

The real-image rows repeat section 8.6 (A2) values; their Holm here is over all shared cells of a dataset (larger family), so use the A2 family (Holm over 5 datasets) for the paper's primary statement. MedXpertQA's hidden-question and placeholder cells show MedGemma-specific image-first gains (+4.5 and +5.3), but 12% and 7% of MedGemma's answers there are off-format.

### 10.6 Question cells (%)

| Dataset | Cell | MG q-first | MG img-first | G3 q-first | G3 img-first | off-format MG img-first (%) |
|---|---|---|---|---|---|---|
| VQA-RAD | img=real|q=wrong | 53.0 | 57.4 | 53.8 | 52.6 | 0 |
| VQA-RAD | img=real|q=none | 50.6 | 43.8 | 51.4 | 47.4 | 100 |
| VQA-RAD | img=black|q=none | 53.0 | 47.0 | 53.0 | 53.0 | 100 |
| VQA-RAD | img=mismatch|q=none | 45.4 | 45.4 | 45.4 | 46.6 | 99 |
| VQA-RAD | img=mismatch|q=wrong | 55.8 | 52.6 | 51.4 | 55.8 | 0 |
| SLAKE | img=real|q=wrong | 47.6 | 48.5 | 48.5 | 49.0 | 0 |
| SLAKE | img=real|q=none | 50.4 | 50.4 | 48.5 | 49.9 | 97 |
| SLAKE | img=black|q=none | 50.7 | 49.3 | 50.7 | 50.7 | 100 |
| SLAKE | img=mismatch|q=none | 54.4 | 48.7 | 53.0 | 48.7 | 98 |
| SLAKE | img=mismatch|q=wrong | 50.1 | 50.7 | 50.1 | 49.9 | 0 |
| PMC-VQA | img=real|q=wrong|o=orig | 33.0 | 36.7 | 35.3 | 40.7 | 0 |
| PMC-VQA | img=real|q=none|o=orig | 35.8 | 40.9 | 39.7 | 43.5 | 3 |
| PMC-VQA | img=black|q=none|o=orig | 27.4 | 26.7 | 26.8 | 30.4 | 2 |
| PMC-VQA | img=mismatch|q=none|o=orig | 28.8 | 28.8 | 30.1 | 29.6 | 9 |
| PMC-VQA | img=mismatch|q=wrong|o=orig | 29.1 | 28.6 | 27.8 | 27.1 | 0 |
| PMC-VQA | img=real|q=ph|o=orig | 37.2 | 40.9 | 40.6 | 42.1 | 2 |
| PMC-VQA | img=black|q=ph|o=orig | 27.5 | 27.6 | 28.1 | 31.1 | 3 |
| OmniMedVQA | img=real|q=wrong|o=orig | 65.2 | 70.2 | 61.5 | 65.2 | 0 |
| OmniMedVQA | img=real|q=none|o=orig | 65.8 | 73.8 | 63.0 | 63.0 | 1 |
| OmniMedVQA | img=black|q=none|o=orig | 49.5 | 49.0 | 47.8 | 44.5 | 4 |
| OmniMedVQA | img=mismatch|q=none|o=orig | 46.5 | 44.2 | 35.5 | 34.5 | 8 |
| OmniMedVQA | img=mismatch|q=wrong|o=orig | 50.2 | 44.8 | 38.8 | 38.2 | 0 |
| OmniMedVQA | img=real|q=ph|o=orig | 64.8 | 71.8 | 63.8 | 66.5 | 1 |
| OmniMedVQA | img=black|q=ph|o=orig | 50.5 | 48.0 | 48.5 | 46.8 | 6 |
| PathVQA | img=real|q=wrong | 51.0 | 49.9 | 51.2 | 49.0 | 0 |
| PathVQA | img=real|q=none | 52.7 | 54.0 | 53.7 | 53.9 | 100 |
| PathVQA | img=black|q=none | 46.0 | 54.0 | 46.0 | 46.0 | 100 |
| PathVQA | img=mismatch|q=none | 53.2 | 54.1 | 53.1 | 54.2 | 100 |
| PathVQA | img=mismatch|q=wrong | 51.1 | 48.8 | 49.1 | 49.5 | 0 |
| MedXpertQA | img=real|q=wrong|o=orig | 20.2 | 20.9 | 19.6 | 20.2 | 0 |
| MedXpertQA | img=real|q=none|o=orig | 21.3 | 24.1 | 21.6 | 19.9 | 12 |
| MedXpertQA | img=black|q=none|o=orig | 20.2 | 20.2 | 21.6 | 20.9 | 14 |
| MedXpertQA | img=mismatch|q=none|o=orig | 21.1 | 20.4 | 20.8 | 20.1 | 16 |
| MedXpertQA | img=mismatch|q=wrong|o=orig | 20.8 | 19.9 | 20.7 | 20.1 | 0 |
| MedXpertQA | img=real|q=ph|o=orig | 20.8 | 24.6 | 22.1 | 20.6 | 7 |
| MedXpertQA | img=black|q=ph|o=orig | 19.9 | 20.5 | 22.1 | 21.4 | 13 |

On the yes/no sets the image-first hidden-question cells are not interpretable for MedGemma (97–100% off-format). Wrong question with the image first: both models stay near the floor (VQA-RAD 57.4 / 52.6; SLAKE 48.5 / 49.0; PathVQA 49.9 / 49.0).

### 10.7 Options (multiple choice; %)

| Dataset | Measure | Image | MG q-first | MG img-first | G3 q-first | G3 img-first |
|---|---|---|---|---|---|---|
| PMC-VQA | circular accuracy | real | 15.6 | 24.1 | 17.4 | 26.1 |
| PMC-VQA | circular accuracy | black | 9.9 | 8.5 | 7.5 | 8.0 |
| PMC-VQA | correct option replaced by NOTA | real | 1.6 | 3.9 | 3.5 | 8.2 |
| PMC-VQA | NOTA added as a wrong option | real | 39.1 | 46.3 | 43.8 | 48.6 |
| PMC-VQA | one wrong option dropped | real | 50.0 | 54.8 | 49.9 | 55.1 |
| PMC-VQA | absurd option added | real | 46.6 | 52.3 | 48.3 | 53.8 |
| OmniMedVQA | circular accuracy | real | 58.1 | 69.2 | 48.4 | 55.0 |
| OmniMedVQA | circular accuracy | black | 37.9 | 33.3 | 20.5 | 23.6 |
| OmniMedVQA | correct option replaced by NOTA | real | 30.4 | 49.9 | 18.7 | 34.5 |
| OmniMedVQA | NOTA added as a wrong option | real | 67.0 | 73.2 | 58.8 | 61.8 |
| OmniMedVQA | one wrong option dropped | real | 79.1 | 82.7 | 70.2 | 72.7 |
| OmniMedVQA | absurd option added | real | 77.8 | 83.0 | 68.0 | 75.5 |
| MedXpertQA | circular accuracy | real | 9.2 | 9.6 | 6.8 | 6.8 |
| MedXpertQA | circular accuracy | black | 9.1 | 7.9 | 7.1 | 6.2 |
| MedXpertQA | correct option replaced by NOTA | real | 3.0 | 3.9 | 2.1 | 2.8 |
| MedXpertQA | NOTA added as a wrong option | real | 22.6 | 24.0 | 20.6 | 19.7 |
| MedXpertQA | one wrong option dropped | real | 30.3 | 29.7 | 28.1 | 25.4 |
| MedXpertQA | absurd option added | real | 27.7 | 27.9 | 26.5 | 25.6 |

Layout change (image first − question first, same items; exact McNemar; Holm over 12):

| Dataset | Model | Measure | n | Question first | Image first | Change | gained / lost | Holm (12) |
|---|---|---|---|---|---|---|---|---|
| PMC-VQA | MG | circular, real | 2000 | 15.6 | 24.1 | +8.5 | 253 / 83 | <0.001 |
| PMC-VQA | MG | NOTA replaces correct | 2000 | 1.6 | 3.9 | +2.3 | 64 / 18 | <0.001 |
| PMC-VQA | G3 | circular, real | 2000 | 17.4 | 26.1 | +8.7 | 238 / 65 | <0.001 |
| PMC-VQA | G3 | NOTA replaces correct | 2000 | 3.5 | 8.2 | +4.8 | 136 / 41 | <0.001 |
| OmniMedVQA | MG | circular, real | 351 | 58.1 | 69.2 | +11.1 | 53 / 14 | <0.001 |
| OmniMedVQA | MG | NOTA replaces correct | 359 | 30.4 | 49.9 | +19.5 | 90 / 20 | <0.001 |
| OmniMedVQA | G3 | circular, real | 351 | 48.4 | 55.0 | +6.6 | 43 / 20 | 0.026 |
| OmniMedVQA | G3 | NOTA replaces correct | 359 | 18.7 | 34.5 | +15.9 | 80 / 23 | <0.001 |
| MedXpertQA | MG | circular, real | 2000 | 9.2 | 9.6 | +0.4 | 64 / 56 | 1.00 |
| MedXpertQA | MG | NOTA replaces correct | 2000 | 3.0 | 3.9 | +0.9 | 39 / 21 | 0.11 |
| MedXpertQA | G3 | circular, real | 2000 | 6.8 | 6.8 | +0.1 | 53 / 52 | 1.00 |
| MedXpertQA | G3 | NOTA replaces correct | 2000 | 2.1 | 2.8 | +0.6 | 36 / 23 | 0.35 |

### 10.8 Item groups, answer persistence and confidence (real vs black, same prompt)

| Dataset | Layout | Model | Right only with image | Right even without | Right only without | Wrong in both | Independence ref. | Same answer real vs black (expected) | Confidence AUROC real vs black |
|---|---|---|---|---|---|---|---|---|---|
| VQA-RAD | q-first | MG | 23.5 | 45.4 | 13.5 | 17.5 | 40.6 | 62.9 (46.1) | 0.66 |
| VQA-RAD | q-first | G3 | 20.7 | 43.8 | 11.6 | 23.9 | 35.7 | 67.7 (57.6) | 0.58 |
| VQA-RAD | img-first | MG | 27.5 | 53.8 | 5.2 | 13.5 | 47.9 | 67.3 (49.8) | 0.74 |
| VQA-RAD | img-first | G3 | 19.9 | 45.0 | 10.0 | 25.1 | 35.7 | 70.1 (50.1) | 0.63 |
| SLAKE | q-first | MG | 38.0 | 37.2 | 14.9 | 9.9 | 39.2 | 47.0 (44.1) | 0.84 |
| SLAKE | q-first | G3 | 37.5 | 30.1 | 19.7 | 12.7 | 33.7 | 42.8 (39.4) | 0.82 |
| SLAKE | img-first | MG | 45.4 | 40.6 | 8.7 | 5.4 | 42.4 | 45.9 (49.2) | 0.94 |
| SLAKE | img-first | G3 | 18.3 | 49.3 | 5.1 | 27.3 | 36.8 | 76.6 (62.6) | 0.61 |
| PMC-VQA | q-first | MG | 11.5 | 29.3 | 3.6 | 55.6 | 13.4 | 77.0 (27.5) | 0.55 |
| PMC-VQA | q-first | G3 | 19.9 | 23.2 | 8.8 | 48.0 | 13.8 | 57.8 (26.9) | 0.63 |
| PMC-VQA | img-first | MG | 20.9 | 25.7 | 7.3 | 46.1 | 15.4 | 59.2 (28.0) | 0.60 |
| PMC-VQA | img-first | G3 | 25.4 | 23.2 | 10.1 | 41.3 | 16.1 | 51.9 (27.4) | 0.69 |
| OmniMedVQA | q-first | MG | 21.0 | 51.2 | 6.2 | 21.5 | 41.5 | 68.5 (25.3) | 0.54 |
| OmniMedVQA | q-first | G3 | 25.0 | 35.2 | 13.0 | 26.8 | 29.1 | 56.2 (25.2) | 0.72 |
| OmniMedVQA | img-first | MG | 28.2 | 49.2 | 6.2 | 16.2 | 43.0 | 60.0 (26.0) | 0.68 |
| OmniMedVQA | img-first | G3 | 32.0 | 32.5 | 8.2 | 27.3 | 26.3 | 52.8 (24.9) | 0.75 |
| PathVQA | q-first | MG | 34.9 | 31.1 | 21.4 | 12.7 | 34.6 | 43.7 (35.4) | 0.72 |
| PathVQA | q-first | G3 | 34.1 | 32.0 | 19.9 | 14.0 | 34.3 | 46.0 (41.0) | 0.73 |
| PathVQA | img-first | MG | 31.6 | 31.5 | 20.4 | 16.5 | 32.8 | 48.0 (40.1) | 0.70 |
| PathVQA | img-first | G3 | 23.5 | 39.5 | 14.8 | 22.2 | 34.2 | 61.7 (50.2) | 0.73 |
| MedXpertQA | q-first | MG | 2.1 | 21.2 | 2.1 | 74.6 | 5.4 | 91.2 (20.9) | 0.53 |
| MedXpertQA | q-first | G3 | 4.5 | 17.1 | 5.1 | 73.4 | 4.8 | 75.3 (21.1) | 0.55 |
| MedXpertQA | img-first | MG | 7.2 | 16.7 | 5.1 | 71.0 | 5.2 | 73.9 (21.6) | 0.51 |
| MedXpertQA | img-first | G3 | 5.9 | 14.0 | 7.1 | 73.0 | 4.2 | 68.2 (21.8) | 0.62 |

"Same answer": the predicted answer with the black image equals the one with the real image; in brackets, the share expected if the two answers were unrelated (product of the answer distributions). AUROC: probability of the chosen answer, real (positive) vs black.

### 10.9 Phantom findings by image condition, both layouts (presence questions, ground truth "no"; % answered "yes"; in brackets, claims also made with the real image + claims made only for the altered image, same model and layout; post hoc)

| Dataset (n) | Image | MG q-first | MG img-first | G3 q-first | G3 img-first |
|---|---|---|---|---|---|
| VQA-RAD (63) | black | 9.5 (6+0) | 7.9 (1+4) | 6.3 (4+0) | 69.8 (24+20) |
| VQA-RAD (63) | white | 3.2 (2+0) | 4.8 (1+2) | 0.0 (0+0) | 34.9 (15+7) |
| VQA-RAD (63) | noise | 17.5 (10+1) | 0.0 (0+0) | 0.0 (0+0) | 0.0 (0+0) |
| VQA-RAD (63) | blur | 23.8 (12+3) | 4.8 (1+2) | 3.2 (2+0) | 4.8 (2+1) |
| VQA-RAD (63) | shuffle | 30.2 (12+7) | 23.8 (4+11) | 41.3 (18+8) | 66.7 (27+15) |
| VQA-RAD (63) | hflip | 38.1 (19+5) | 14.3 (8+1) | 31.7 (16+4) | 50.8 (25+7) |
| VQA-RAD (63) | mismatch | 34.9 (12+10) | 14.3 (2+7) | 28.6 (13+5) | 30.2 (11+8) |
| SLAKE (73) | black | 26.0 (11+8) | 17.8 (3+10) | 16.4 (12+0) | 95.9 (53+17) |
| SLAKE (73) | white | 16.4 (8+4) | 16.4 (3+9) | 8.2 (4+2) | 67.1 (33+16) |
| SLAKE (73) | noise | 27.4 (8+12) | 1.4 (0+1) | 1.4 (1+0) | 0.0 (0+0) |
| SLAKE (73) | blur | 84.9 (31+31) | 42.5 (8+23) | 56.2 (28+13) | 32.9 (16+8) |
| SLAKE (73) | shuffle | 82.2 (36+24) | 34.2 (16+9) | 95.9 (55+15) | 86.3 (54+9) |
| SLAKE (73) | hflip | 45.2 (32+1) | 23.3 (16+1) | 82.2 (54+6) | 78.1 (54+3) |
| PathVQA (1338) | black | 15.8 (197+14) | 14.9 (142+58) | 10.0 (81+53) | 47.3 (340+293) |
| PathVQA (1338) | white | 11.1 (136+12) | 13.1 (122+53) | 7.5 (73+28) | 22.0 (161+134) |
| PathVQA (1338) | noise | 13.6 (164+18) | 3.3 (40+4) | 1.1 (13+2) | 1.0 (8+5) |
| PathVQA (1338) | blur | 16.5 (196+25) | 11.1 (109+39) | 2.5 (25+8) | 5.8 (50+27) |
| PathVQA (1338) | shuffle | 61.7 (726+99) | 46.9 (576+52) | 50.2 (518+154) | 43.9 (445+142) |
| PathVQA (1338) | hflip | 60.7 (758+54) | 50.5 (646+30) | 47.5 (524+112) | 40.2 (463+75) |
| PathVQA (1338) | mismatch | 49.8 (534+132) | 37.0 (351+144) | 36.1 (313+170) | 30.7 (260+151) |

- Black, white and noise images carry no content, so a "yes" there is a claim without evidence. For blur, shuffle, mirror and a wrong image, the image still shows something, and a "yes" is a false positive in the usual sense.
- SLAKE rows come from the notebook (question text from the dataset); SLAKE wrong-image rows were not computed there. VQA-RAD rows recomputed here match the notebook exactly.

### 10.10 What changes for the paper (final revision)

1. **Methods (§3.2) and limitations:** remove "with the image first we ran only the real, black and other-item images…". Both layouts now share every condition except no image token (identical in both layouts) and NOTA at a random position (PMC-VQA, OmniMedVQA).
2. **RQ1 box and text:** restrict the claim to content-free images, and state the SLAKE exception (degraded and wrong content, question first), which matches the SLAKE pair result.
3. **RQ2:** the image-first MedGemma-specific dependence on VQA-RAD and SLAKE holds for every content-removing or content-replacing image (10.3), not for shuffle or mirror. Fig. 3 (shared conditions) and Fig. DiD b can now show the full ladder in both layouts. VQA-RAD image-first wrong image: use the pooled 3-draw value (+11.3).
4. **RQ3:** image first improves order robustness for both models (circular accuracy), and the NOTA collapse persists on PMC-VQA and MedXpertQA. MedGemma's answer persistence stays above Gemma 3's under both layouts.
5. **RQ4:** Gemma 3's image-first claims extend to white images; MedGemma's image-first claims fall for noise and blur. Confidence AUROC range under both layouts: 0.51–0.94.
6. **Run table (Appendix):** add the six week-10 runs (291,204 records; total becomes 1,016,646 records).

### 10.11 Pending
- SLAKE seen vs unseen images for the image-first shuffle result (needs SLAKE `train.json` image names; CPU only).
- SLAKE wrong-image phantom rows (needs question text; CPU only).
- Notebook fix for multi-session runs: write the analysis tables under a session-stamped or `_vN` name instead of "write once" (new file names only; the recorded files stay as they are).
