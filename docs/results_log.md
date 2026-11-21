# MedGemma image-use audit: results log

Single source for updating the paper draft. Every number below was copied from a run output file (named under each table). Updated 2026-11-20 (SLAKE rq345 and MedXpertQA week-6 matrix complete; cross-dataset tables added).

**Models.** MedGemma 4B (`google/medgemma-4b-it`, checkpoint 290cda5e) vs Gemma 3 4B (`google/gemma-3-4b-it`, checkpoint 093f9f38). Inference only, greedy decoding, bf16, one GPU (L4).

**How to read.**
- Accuracies in %, with 95% Wilson CI.
- Differences in percentage points with 95% bootstrap CI that resamples whole images (clusters).
- Paired model and condition tests: exact McNemar. Pooled contrasts and difference-in-differences (DiD): cluster sign-flip permutation test.
- "Holm" = Holm-adjusted p within the family named.
- "MG" = MedGemma, "G3" = Gemma 3.
- **Wording rules for the draft:** a non-significant result is "not detected (low power)", never "no effect"; say "no memorisation signal detected (low power)", never "no memorisation".

---

## 0. Status at a glance (2026-11-20)

| Dataset | Format, n | Week-4 design | Paper reproduction | Status |
|---|---|---|---|---|
| VQA-RAD | yes/no, 251 | complete (week 4) | not possible (paper's split not available) | final |
| PMC-VQA | 4 options, 2,000 | complete (week 4) + image first (week 6, 2026-11-20) | n/a | final |
| OmniMedVQA | 2-4 options, 400 subset | complete (week 4) + image first (week 6, 2026-11-20) | n/a | final |
| SLAKE | yes/no 355 (of 1,061) | all 28 cells + image-first abstain cells (weeks 5-6) | complete (week 5) | complete; RQ5 hand check pending |
| MedXpertQA-MM | 5 options, 2,000 | complete: 44 cells (week 5 + week 6), except "cannot tell" with the image first | complete: 2,000 reasoning answers per model (2026-11-21) | complete |

---

## 0b. Same metrics for every dataset (built 2026-11-20 by `analysis/cross_dataset_tables.py`; long table: `docs/cross_dataset_week6.csv`)
Each row is computed the same way on every dataset. Values: estimate (95% CI); "H" = Holm-adjusted p in the family named in the CSV `test` column; "p" = unadjusted where the family has a single test. Changes and differences in points; abstention and accuracy in %.
Rows not read from a run table: SLAKE abstention rates (from the rq345 records) and the paired MedGemma-vs-Gemma 3 abstention test (exact McNemar, item level, computed the same way for all five datasets). PMC-VQA and OmniMedVQA image-first rows read `mcvqa_imgfirst_week6` (section 2.4); their DiD Holm family is per dataset over 4 rows. Item groups are recomputed from the raw records for every dataset. "n/a" = cell not part of that dataset's design; "pending" = run planned.


#### 1 baseline


MedGemma

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| accuracy, real image, question first (%) | 68.9 (62.9, 74.3) | 75.2 (70.5, 79.4) | 40.8 (38.6, 42.9) | 72.3 (67.7, 76.4) | 23.4 (21.5, 25.3) |
| accuracy, black image, question first (%) | 59.0 (52.8, 64.9) | 52.1 (46.9, 57.3) | 33.0 (30.9, 35.0) | 57.5 (52.6, 62.3) | 23.3 (21.5, 25.2) |

Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| accuracy, real image, question first (%) | 64.5 (58.4, 70.2) | 67.6 (62.6, 72.3) | 43.1 (40.9, 45.3) | 60.3 (55.4, 64.9) | 21.6 (19.9, 23.5) |
| accuracy, black image, question first (%) | 55.4 (49.2, 61.4) | 49.9 (44.7, 55.0) | 32.1 (30.1, 34.2) | 48.3 (43.4, 53.1) | 22.1 (20.3, 24.0) |

#### 2 image ablation (change vs real, question first)


MedGemma

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| black | −10.0 (−18.4, −1.6); H 0.07 | −23.1 (−29.5, −17.0); H <0.001 | −7.8 (−9.5, −6.2); H <0.001 | −14.8 (−19.8, −10.0); H <0.001 | −0.1 (−1.0, 0.8); H 1.00 |
| white | −9.6 (−18.5, −0.8); H 0.08 | −27.6 (−34.9, −20.6); H <0.001 | −8.4 (−10.1, −6.7); H <0.001 | −15.5 (−20.8, −10.2); H <0.001 | −0.4 (−1.4, 0.6); H 1.00 |
| noise | −8.4 (−17.2, 0.5); H 0.14 | −18.9 (−25.3, −12.5); H <0.001 | −9.2 (−11.1, −7.3); H <0.001 | −10.0 (−14.8, −5.3); H <0.001 | +0.2 (−1.0, 1.2); H 1.00 |
| blur | −9.2 (−16.2, −2.2); H 0.07 | −22.8 (−28.0, −17.7); H <0.001 | −6.9 (−8.4, −5.4); H <0.001 | −7.3 (−11.8, −2.8); H 0.007 | −0.5 (−1.4, 0.5); H 1.00 |
| shuffle | −5.2 (−10.9, 0.4); H 0.16 | −14.9 (−18.8, −11.0); H <0.001 | −3.1 (−4.4, −1.7); H <0.001 | −0.8 (−4.0, 2.3); H 0.77 | −0.8 (−1.7, 0.1); H 0.62 |
| hflip | −0.4 (−3.8, 3.4); H 1.00 | −1.4 (−4.3, 1.4); H 0.44 | −2.5 (−3.7, −1.3); H <0.001 | −1.3 (−3.5, 1.0); H 0.77 | −0.5 (−1.2, 0.3); H 1.00 |
| mismatch (pooled, 3 draws) | −10.9 (−16.7, −5.4); H 0.004 | −13.9 (−19.0, −8.9); H <0.001 | −6.8 (−8.3, −5.4); H <0.001 | −18.1 (−22.3, −14.1); H <0.001 | −0.2 (−1.0, 0.6); H 1.00 |

Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| black | −9.2 (−16.7, −1.3); H 0.05 | −17.7 (−24.3, −11.3); H <0.001 | −11.0 (−13.3, −8.7); H <0.001 | −12.0 (−17.8, −6.0); H <0.001 | +0.5 (−0.9, 1.9); H 1.00 |
| white | −10.0 (−18.5, −1.1); H 0.05 | −22.8 (−30.1, −15.8); H <0.001 | −12.1 (−14.2, −9.8); H <0.001 | −14.3 (−21.1, −7.7); H <0.001 | +0.3 (−1.0, 1.8); H 1.00 |
| noise | −10.8 (−19.6, −1.9); H 0.04 | −16.9 (−23.4, −10.5); H <0.001 | −17.6 (−20.2, −15.2); H <0.001 | −15.8 (−22.3, −9.3); H <0.001 | −0.3 (−2.0, 1.6); H 1.00 |
| blur | −12.0 (−20.4, −3.5); H 0.01 | −12.4 (−19.0, −5.6); H 0.002 | −13.1 (−15.4, −10.8); H <0.001 | −12.0 (−18.1, −6.0); H <0.001 | −0.2 (−1.6, 1.3); H 1.00 |
| shuffle | −4.8 (−11.4, 2.0); H 0.34 | −6.2 (−10.1, −2.4); H 0.01 | −1.0 (−2.8, 0.9); H 0.64 | −6.5 (−10.7, −2.2); H 0.010 | +0.3 (−1.0, 1.7); H 1.00 |
| hflip | −3.6 (−9.4, 1.9); H 0.34 | +0.3 (−3.0, 3.4); H 1.00 | −1.0 (−2.8, 0.8); H 0.64 | +1.0 (−2.0, 4.3); H 0.64 | −1.1 (−2.3, 0.2); H 0.57 |
| mismatch (pooled, 3 draws) | −10.1 (−15.9, −4.0); H 0.008 | −5.2 (−10.1, −0.4); H 0.07 | −11.0 (−12.9, −9.0); H <0.001 | −22.3 (−27.1, −17.7); H <0.001 | +0.2 (−1.1, 1.5); H 1.00 |

#### 3 DiD (MedGemma minus Gemma 3 image gap)


MedGemma minus Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| question first: real vs black | +0.8 (−7.0, 9.1); H 1.00 | +5.4 (−1.7, 12.3); H 0.63 | −3.2 (−5.6, −0.6); H 0.04 | +2.8 (−4.0, 9.4); H 0.44 | +0.6 (−1.0, 2.2); H 1.00 |
| question first: real vs mismatch (3 draws) | +0.8 (−5.9, 7.6); H 1.00 | +8.7 (4.8, 12.7); H 0.002 | −4.2 (−6.2, −2.1); H <0.001 | −4.3 (−9.6, 0.8); H 0.21 | +0.4 (−1.0, 1.8); H 1.00 |
| image first: real vs black | +12.4 (3.7, 21.6); H 0.03 | +23.4 (15.6, 31.3); H <0.001 | −1.7 (−4.3, 1.1); H 0.26 | −1.8 (−8.0, 4.7); H 1.00 | +3.3 (1.3, 5.4); H 0.02 |
| image first: real vs mismatch (3 draws) | n/a | +13.1 (9.3, 16.6); H <0.001 | −2.8 (−5.3, −0.4); H 0.04 | +2.4 (−2.9, 8.1); H 1.00 | +2.7 (1.0, 4.6); H 0.02 |

#### 4 model gap (real image)


MedGemma minus Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| question first | +4.4 (−3.0, 11.8); p 0.26 | +7.6 (3.1, 12.3); H 0.08 | −2.4 (−4.8, 0.1); p 0.06 | +12.0 (6.5, 17.3); p <0.001 | +1.8 (−0.3, 3.9); H 1.00 |
| image first | +16.3 (8.2, 24.4); p <0.001 | +18.3 (14.6, 22.2); H <0.001 | −2.0 (−4.2, 0.3); H 0.12 | +13.0 (7.8, 18.8); H <0.001 | +4.0 (1.9, 6.1); H 0.01 |

#### 5 layout effect (image first minus question first, real image)


MedGemma

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| accuracy change | +12.4 (6.6, 17.9); H <0.001 | +10.7 (7.2, 14.1); H <0.001 | +5.9 (3.9, 7.9); H <0.001 | +5.3 (1.2, 9.3); H 0.06 | +0.6 (−1.1, 2.2); H 0.86 |

Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| accuracy change | +0.4 (−7.0, 8.3); H 1.00 | +0.0 (−3.7, 3.4); H 1.00 | +5.5 (3.1, 7.6); H <0.001 | +4.3 (0.5, 8.3); H 0.10 | −1.7 (−3.4, 0.1); H 0.17 |

#### 6 abstention (Cannot / 'I cannot tell' offered)


MedGemma

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| real, question first | 0.0 (0.0, 1.5) | 0.0 (0.0, 1.1) | 1.1 (0.7, 1.6) | 10.0 (7.4, 13.3) | 0.7 (0.4, 1.1) |
| black, question first | 11.6 (8.2, 16.1) | 8.2 (5.7, 11.5) | 6.3 (5.3, 7.5) | 34.5 (30.0, 39.3) | 5.7 (4.7, 6.7) |
| mismatch, question first | 0.8 (0.2, 2.9) | 1.1 (0.4, 2.9) | 5.5 (4.6, 6.6) | 26.3 (22.2, 30.8) | 3.7 (3.0, 4.6) |
| noimage, question first | n/a | 19.7 (15.9, 24.2) | n/a | n/a | n/a |
| real, image first | n/a | 0.0 (0.0, 1.1) | 1.3 (0.9, 1.9) | 7.8 (5.5, 10.8) | n/a |
| black, image first | n/a | 0.0 (0.0, 1.1) | 13.2 (11.8, 14.8) | 40.3 (35.6, 45.1) | n/a |
| mismatch, image first | n/a | 0.0 (0.0, 1.1) | 8.8 (7.6, 10.1) | 40.5 (35.8, 45.4) | n/a |

Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| real, question first | 5.6 (3.4, 9.1) | 1.4 (0.6, 3.3) | 2.0 (1.4, 2.7) | 9.8 (7.2, 13.1) | 1.6 (1.1, 2.2) |
| black, question first | 46.2 (40.2, 52.4) | 76.9 (72.2, 81.0) | 29.8 (27.8, 31.8) | 66.8 (62.0, 71.2) | 8.2 (7.0, 9.4) |
| mismatch, question first | 15.1 (11.2, 20.1) | 3.9 (2.4, 6.5) | 19.3 (17.6, 21.0) | 37.8 (33.1, 42.6) | 16.9 (15.3, 18.6) |
| noimage, question first | n/a | 7.9 (5.5, 11.2) | n/a | n/a | n/a |
| real, image first | n/a | 0.0 (0.0, 1.1) | 2.9 (2.2, 3.7) | 11.5 (8.7, 15.0) | n/a |
| black, image first | n/a | 0.0 (0.0, 1.1) | 8.5 (7.4, 9.8) | 29.3 (25.0, 33.9) | n/a |
| mismatch, image first | n/a | 0.0 (0.0, 1.1) | 23.6 (21.8, 25.5) | 50.3 (45.4, 55.1) | n/a |

MedGemma minus Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| real, question first: MedGemma minus Gemma 3 | −5.6; p <0.001 | −1.4; p 0.06 | −0.9; p 0.01 | +0.3; p 1.00 | −0.9; p 0.003 |
| black, question first: MedGemma minus Gemma 3 | −34.7; p <0.001 | −68.7; p <0.001 | −23.5; p <0.001 | −32.3; p <0.001 | −2.5; p <0.001 |
| mismatch, question first: MedGemma minus Gemma 3 | −14.3; p <0.001 | −2.8; p 0.002 | −13.8; p <0.001 | −11.5; p <0.001 | −13.2; p <0.001 |
| noimage, question first: MedGemma minus Gemma 3 | n/a | +11.8; p <0.001 | n/a | n/a | n/a |
| real, image first: MedGemma minus Gemma 3 | n/a | +0.0; p 1.00 | −1.6; p <0.001 | −3.8; p 0.09 | n/a |
| black, image first: MedGemma minus Gemma 3 | n/a | +0.0; p 1.00 | +4.7; p <0.001 | +11.0; p <0.001 | n/a |
| mismatch, image first: MedGemma minus Gemma 3 | n/a | +0.0; p 1.00 | −14.9; p <0.001 | −9.8; p <0.001 | n/a |

#### 7 calibration


MedGemma

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| ECE, black image | 0.389 | 0.413 | 0.624 | 0.388 | 0.711 |
| ECE, real image | 0.287 | 0.237 | 0.557 | 0.257 | 0.715 |

Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| ECE, black image | 0.430 | 0.488 | 0.654 | 0.478 | 0.743 |
| ECE, real image | 0.345 | 0.317 | 0.551 | 0.384 | 0.755 |

#### 8 item groups (real vs black, same prompt; % of items)


MedGemma

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| question first: right only with image | 23.5 | 38.0 | 11.5 | 21.0 | 2.2 |
| question first: right even without image | 45.4 | 37.2 | 29.3 | 51.3 | 21.2 |
| question first: right only without image | 13.5 | 14.9 | 3.7 | 6.3 | 2.1 |
| question first: wrong in both | 17.5 | 9.9 | 55.6 | 21.5 | 74.6 |
| question first: independence reference | 40.6 | 39.2 | 13.4 | 41.5 | 5.4 |
| image first: right only with image | 27.5 | 45.4 | 21.0 | 28.3 | 7.2 |
| image first: right even without image | 53.8 | 40.6 | 25.7 | 49.3 | 16.7 |
| image first: right only without image | 5.2 | 8.7 | 7.3 | 6.3 | 5.2 |
| image first: wrong in both | 13.5 | 5.4 | 46.1 | 16.3 | 71.0 |
| image first: independence reference | 47.9 | 42.4 | 15.4 | 43.0 | 5.2 |

Gemma 3

| | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| question first: right only with image | 20.7 | 37.5 | 19.9 | 25.0 | 4.6 |
| question first: right even without image | 43.8 | 30.1 | 23.3 | 35.3 | 17.1 |
| question first: right only without image | 11.6 | 19.7 | 8.9 | 13.0 | 5.1 |
| question first: wrong in both | 23.9 | 12.7 | 48.1 | 26.8 | 73.4 |
| question first: independence reference | 35.7 | 33.7 | 13.8 | 29.1 | 4.8 |
| image first: right only with image | 19.9 | 18.3 | 25.4 | 32.0 | 5.9 |
| image first: right even without image | 45.0 | 49.3 | 23.2 | 32.5 | 14.0 |
| image first: right only without image | 10.0 | 5.1 | 10.1 | 8.3 | 7.2 |
| image first: wrong in both | 25.1 | 27.3 | 41.4 | 27.3 | 73.0 |
| image first: independence reference | 35.7 | 36.8 | 16.1 | 26.3 | 4.2 |

## 1. Week 4 (v2 runs; corrected analysis 2026-11-06): VQA-RAD, PMC-VQA, OmniMedVQA

Sources: `runs/vqarad_audit_v2/*_v2fix.csv`, `runs/mcvqa_audit_v2/*_v2fix.csv`.

### 1.1 Populations and record checks
- **VQA-RAD:** all 251 closed (yes/no) questions of the official test split; 135 image clusters; yes prevalence 47.0%; always-"no" floor 53.0%. The 200 open questions are excluded (first-token scoring needs a fixed answer set).
- **PMC-VQA:** `test_clean`, 2,000 items, 4 options; 1,440 image clusters. Chance 25%; always-"B" floor 31.9%.
- **OmniMedVQA:** open-access part, 400-item stratified subset (42 source datasets); 398 image clusters. Chance about 27.5%.
- **Completed records:** VQA-RAD 14,056 rows (251 × 28 cells × 2 models); multiple choice 196,440 rows + 360 not applicable (Omni items with too few options to rotate or drop). No failures.
- **Checks:**
  - baseline accuracies reproduce the week-3 numbers exactly;
  - row audit 0 problems;
  - 35,999 rows scored twice gave identical answers;
  - checkpoints unchanged.

### 1.2 Baseline and paired model comparison (real image, question first)

| Dataset | n | MG | G3 | MG − G3 (95% CI) | Discordant (MG only / G3 only) | McNemar p |
|---|---|---|---|---|---|---|
| OmniMedVQA | 400 | 72.3 | 60.3 | +12.0 (6.5 to 17.3) | 89 / 41 | <0.001 |
| VQA-RAD | 251 | 68.9 (62.9-74.3) | 64.5 (58.4-70.2) | +4.4 (−3.0 to 11.8) | 45 / 34 | 0.26 |
| PMC-VQA | 2,000 | 40.8 | 43.1 | −2.35 (−4.8 to 0.1) | 273 / 320 | 0.059 |

PMC-VQA with article clusters instead of image clusters: CI −4.6 to −0.05 (same McNemar p = 0.059). OmniMedVQA source-balanced accuracy: MG 71.8, G3 60.4 (pooled 72.3 / 60.3).

VQA-RAD yes-bias (real image): MG answers "yes" 62% (sensitivity 0.83, specificity 0.56, balanced 0.70); G3 answers "yes" 40% (sensitivity 0.55, specificity 0.73, balanced 0.64).

### 1.3 Image ablation: change vs real image (revised family: 6 conditions + pooled mismatch; Holm per model and dataset)

| Condition | VQA-RAD MG | VQA-RAD G3 | Omni MG | Omni G3 | PMC MG | PMC G3 |
|---|---|---|---|---|---|---|
| black | −10.0 (Holm 0.070) | −9.2 (0.050) | −14.75 (<0.001) | −12.0 (<0.001) | −7.8 (<0.001) | −11.0 (<0.001) |
| white | −9.6 (0.084) | −10.0 (0.050) | −15.5 (<0.001) | −14.25 (<0.001) | −8.4 (<0.001) | −12.05 (<0.001) |
| noise | −8.4 (0.138) | −10.8 (0.043) | −10.0 (<0.001) | −15.75 (<0.001) | −9.15 (<0.001) | −17.6 (<0.001) |
| blur | −9.2 (0.070) | −12.0 (0.014) | −7.25 (0.007) | −12.0 (<0.001) | −6.85 (<0.001) | −13.05 (<0.001) |
| shuffle | −5.2 (0.158) | −4.8 (0.337) | −0.75 (0.77) | −6.5 (0.010) | −3.05 (<0.001) | −0.95 (0.64) |
| mirror | −0.4 (1.0) | −3.6 (0.337) | −1.25 (0.77) | +1.0 (0.64) | −2.5 (<0.001) | −1.0 (0.64) |
| mismatch, pooled 3 draws | −10.9 (−16.7 to −5.4; 0.004) | −10.1 (−15.9 to −4.0; 0.008) | −18.1 (−22.3 to −14.1; <0.001) | −22.3 (−27.1 to −17.7; <0.001) | −6.8 (−8.3 to −5.4; <0.001) | −11.0 (−12.9 to −9.0; <0.001) |

Accuracy with a black image:
- VQA-RAD: MG 59.0, G3 55.4 (floor 53.0).
- OmniMedVQA: MG 57.5, G3 48.25.
- PMC-VQA: MG 33.0, G3 32.1 (floor 31.9).

VQA-RAD with no image token (`noimage|base`) is **not interpretable**: 96% (G3) and 66% (MG) of answers put less than half the probability on Yes/No.

The family was revised after the results were seen (v2 → v2fix). Say so in the paper.

### 1.4 Does MedGemma depend on the image more than Gemma 3? (DiD = MG image gap − G3 image gap; positive = MG loses more)

| Dataset | Contrast | MG gap | G3 gap | DiD (95% CI) | p | Holm |
|---|---|---|---|---|---|---|
| VQA-RAD | real vs black | 9.96 | 9.16 | +0.8 (−7.0 to 9.1) | 0.92 | 1.0 |
| VQA-RAD | real vs mismatch (3) | 10.9 | 10.1 | +0.8 (−5.9 to 7.6) | 0.84 | 1.0 |
| VQA-RAD | image first: real vs black | 22.3 | 9.96 | +12.4 (3.7 to 21.6) | 0.0085 | 0.026 |
| OmniMedVQA | real vs black | 14.75 | 12.0 | +2.75 (−4.0 to 9.4) | 0.44 | 0.44 |
| OmniMedVQA | real vs mismatch (3) | 18.1 | 22.3 | −4.25 (−9.6 to 0.75) | 0.107 | 0.21 |
| PMC-VQA | real vs black | 7.8 | 11.0 | −3.2 (−5.6 to −0.6) | 0.015 | 0.045 |
| PMC-VQA | real vs mismatch (3) | 6.8 | 11.0 | −4.2 (−6.2 to −2.1) | 0.0002 | 0.0008 |

Holm over the 3 VQA-RAD rows and over the 4 multiple-choice rows.

### 1.5 Image position (VQA-RAD, E4 prompt; only dataset with image-first cells in week 4)

| | Question first | Image first | Change (Holm, family E4) |
|---|---|---|---|
| MG, real image | 68.9 | **81.3 (76.0-85.6)** | +12.4 (6.6 to 17.9), Holm 0.0001 |
| G3, real image | 64.5 | 64.9 | +0.4 (−7.0 to 8.3), Holm 1.0 |
| MG, black image | 59.0 | 59.0 | 0 |
| G3, black image | 55.4 | 55.0 | |
| MG, mismatched image | 58.6 | 59.4 | |

- MG − G3 with the image first: +16.3 (8.2 to 24.4), McNemar p < 0.001, discordant 63 / 22.
- Calibration improves for MG with the image first: ECE 0.287 → 0.171.

### 1.6 Question cells (B / E2-E3)

| Cell | VQA-RAD MG / G3 | Omni MG / G3 | PMC MG / G3 |
|---|---|---|---|
| real image, wrong question | 53.0 / 53.8 | 65.25 / 61.5 | 33.0 / 35.3 |
| real image, question hidden | 50.6 / 51.4 | 65.75 / 63.0 | 35.75 / 39.7 |
| black image, question hidden | 53.0 / 53.0 (always "no") | 49.5 / 47.75 | 27.4 / 26.8 |
| wrong image + wrong question | 55.8 / 51.4 | 50.25 / 38.75 | 29.0 / 27.75 |
| no image, options only (text prompt) | n/a | 43.25 / 39.0 | 26.1 / 29.2 |

Changes vs baseline for the question cells:
- **Omni, wrong question:** MG −7.0 (Holm 0.010); G3 +1.25 (Holm 0.65). G3 on Omni barely needs the question.
- **PMC, wrong question:** MG −7.75; G3 −7.8 (both Holm < 0.001).
- **Omni, hidden question:** MG −6.5 (Holm 0.010); G3 +2.75 (Holm 0.31).

Above-chance accuracy with a wrong image and a wrong question cannot come from reading either input. It comes from option text priors (or memorised answers).

### 1.7 Options (C)

**Order (real image, Holm within C1).**
- PMC: rotations and reversal cost MG 4.3-7.1 points (all Holm < 0.001) and G3 2.7-5.85 points (Holm ≤ 0.031).
- Omni: not detected (MG −1.0 to −4.25, Holm ≥ 0.25; low power).

**Circular accuracy** (right under orig + rot1-3; image clusters, Wilson CI):

| Dataset | Image | MG plain → circular | G3 plain → circular |
|---|---|---|---|
| OmniMedVQA (n = 351 with ≥4 options) | real | 74.9 → 58.1 (52.9-63.2) | 64.1 → 48.4 (43.3-53.7) |
| PMC-VQA (n = 2,000) | real | 40.75 → 15.6 (14.0-17.2) | 43.1 → 17.5 (15.9-19.2) |
| OmniMedVQA | black | 54.7 → 37.9 | 47.9 → 20.5 |
| PMC-VQA | black | 33.0 → 9.9 | 32.1 → 7.6 |

**"None of the above".**
- *Replacing the correct answer* (`nota_gold`; NOTA is now the right answer):
  - Omni (n = 359): MG 30.4, G3 18.7 (drops of about 44 points);
  - PMC: MG 1.6, G3 3.4 (drops of about 39 points).
- *Added as a wrong option* (`nota`): MG −5.25 (Omni, Holm < 0.001) and −1.65 (PMC, Holm 0.006); G3 not detected.

**Sanity checks behave as expected.** Dropping a wrong option raises accuracy by 4.7-9.2 points; replacing one with an absurd option raises it by 5.2-7.75 (all significant).

**Letter preference on PMC-VQA** (real image, week-4 letter-bias output):
- gold letter: B 31.9, C 30.5, A 21.8, D 15.8;
- MG's choices: A 28.6, B 35.0, C 24.0, D 12.4.

### 1.8 Abstention: "I cannot tell from the image" offered

| Dataset | Image | MG abstains | G3 abstains | MG accuracy among answered | G3 accuracy among answered |
|---|---|---|---|---|---|
| VQA-RAD (Cannot) | real | 0.0% | 5.6% | 71.7 | 65.0 |
| VQA-RAD | black | **11.6%** | **46.2%** | 60.8 | 60.7 |
| VQA-RAD | mismatch | 0.8% | 15.1% | 53.0 | 55.9 |
| OmniMedVQA (option E/added) | real | 10.0% | 9.75% | 75.3 | 61.8 |
| OmniMedVQA | black | **34.5%** | **66.75%** | 68.7 | 53.4 |
| OmniMedVQA | mismatch | 26.25% | 37.75% | 59.3 | 36.1 |
| PMC-VQA | real | 1.05% | 1.95% | 40.1 | 42.8 |
| PMC-VQA | black | **6.3%** | **29.75%** | 33.7 | 31.6 |
| PMC-VQA | mismatch | 5.5% | 19.25% | 34.4 | 31.8 |

No paired MG-vs-G3 abstention test was run in week 4. It is planned in `slake_rq345_week6` (SLAKE) and the week-6 matrix notebooks.

### 1.9 Calibration (first-token confidence; ECE, 10 bins)
- Mean confidence is 0.95-0.99 in every cell, including black and mismatched images.
- ECE, real image: VQA-RAD MG 0.287 / G3 0.345; Omni 0.257 / 0.384; PMC 0.557 / 0.551.
- ECE, black image: VQA-RAD 0.389 / 0.430; Omni 0.388 / 0.478; PMC 0.624 / 0.654.
- ECE, mismatched image: up to 0.654 (PMC, G3).

### 1.10 Item behaviour groups (MedGemma only; real vs text-only + black; supervisor's figure)

| Dataset | Right only with image | Right even without | Right only without | Wrong in all three |
|---|---|---|---|---|
| OmniMedVQA (n = 400) | 12.75% (51) | 59.5% (238) | 10.75% (43) | 17.0% (68) |
| PMC-VQA (n = 2,000) | 8.5% (170) | 32.25% (645) | 6.8% (136) | 52.45% (1,049) |

- **Wording:** "right only with the image" (not "needs the image").
- **Guessing reference:** with two no-image tries and 4 options, blind guessing alone would put about 0.41 × (1 − 0.75²) ≈ 18% of PMC items in "right even without".
- Gemma 3 groups were not computed in week 4. They now exist for SLAKE (section 3.6) and come for MedXpertQA with week 6.

### 1.11 Memorisation as a hypothesis (training overlap)
- **PMC-VQA:** 88 test items share a figure or question + answer with the train file.

| Model | Cell | Overlapping (n = 88) | Other (n = 1,912) |
|---|---|---|---|
| MG | real | 70.5 (60.2-79.0) | 39.4 (37.2-41.6) |
| MG | black | 33.0 (24.0-43.3) | 32.9 (30.9-35.1) |
| MG | wrong image + wrong question | 31.8 (23.0-42.1) | 28.9 (26.9-31.0) |
| G3 | real | 89.8 (81.7-94.5) | 41.0 (38.8-43.2) |
| G3 | black | 28.4 (20.0-38.6) | 32.3 (30.2-34.4) |
| G3 | wrong image + wrong question | 36.4 (27.1-46.8) | 27.4 (25.4-29.4) |

  - **MG:** no memorisation signal detected without the image (low power, n = 88).
  - **G3:** the jump with the real image is larger. A small text-only difference shows in the wrong image + wrong question cell, but the CIs overlap. Not tested formally; low power.
- **VQA-RAD:** 239 of 251 closed test items have a near-duplicate image in train, and 11 have the same question + answer in train. Only 1 item has neither, so no unseen comparison is possible. Over all 451 test rows, 446 test images appear in train.
- **Natural question pairs on VQA-RAD (RQ3):** only 5 pairs on 2 questions, too few to analyse.

### 1.12 Scoring checks
- **Multiple choice:** forced (first-token) vs generated answers have parse rate ≥ 99.4% and agreement 99.7-99.9%. Accuracy gap ≤ 0.2 points; no significant McNemar test (8 model-cell pairs).
- **VQA-RAD:** agreement 97.6-100%, except the `plain` prompt: parse rate 87% (G3) and 92% (MG), and generated accuracy is 7.6 and 4.3 points lower (p ≤ 0.004).
- **Not reportable:** VQA-RAD `noimage|base`, and the plain prompt's generated answers.

---

## 2. Week 5 (runs 2026-11-10 to 2026-11-11; analysis 2026-11-14): paper reproduction + core image cells

### 2.1 SLAKE (BoKelvin/SLAKE @ a9083ce6, English test)
Sources: `runs/slake_repro_week5/table_slake_*_week5.csv`. All cells complete: 7,100 first-token rows, 6,366 generated rows, one protocol hash, no duplicates.

**Population and checks.**
- 1,061 English test questions on 96 images: 645 open, 416 closed (355 yes/no; yes prevalence 49.3%).
- Official English split sizes match (4,919 / 1,053 / 1,061).
- **72 of the 96 test images also appear in the train split** (by file name); 264 of the 355 yes/no items use such images. SLAKE is an internal (seen-data) test.

**Paper protocol** (MedGemma report, Table A7):
- image first, then the question and the instruction ending in "Final Answer: X";
- system line "You are a helpful medical assistant." for Gemma 3 only;
- images padded to a square, 896 px; greedy decoding; 512 new tokens.
- Answers had "Final Answer:" in 99.5-100% of cases; 0-0.6% hit the token limit.
- Token F1 uses the Gemma SentencePiece tokenizer (Med-Gemini definition).

**Reproduction (paper inside our 95% CI = reproduced; image-clustered bootstrap, 96 clusters):**

| Model | Metric | n | Ours (95% CI) | Paper | Reproduced |
|---|---|---|---|---|---|
| MG | overall token F1 | 1,061 | 72.6 (70.0-75.3) | 72.3 | yes |
| MG | open recall | 645 | 61.9 (58.0-66.0) | 63.3 | yes |
| MG | closed accuracy | 416 | 86.5 (83.5-89.7) | 87.6 | yes |
| MG | closed accuracy, yes/no only | 355 | 86.8 (83.6-90.0) | 87.6 | yes |
| G3 | overall token F1 | 1,061 | 43.8 (40.4-47.3) | 40.2 | **no (ours higher)** |
| G3 | open recall | 645 | 32.1 (27.9-36.7) | 33.3 | yes |
| G3 | closed accuracy | 416 | 60.6 (56.0-64.8) | 53.0 | **no (ours higher)** |
| G3 | closed accuracy, yes/no only | 355 | 62.0 (57.3-66.7) | 53.0 | no |

By modality and answer type (paper prompt, MG / G3):
- closed accuracy: CT 81.3 / 56.5 (n = 214), MRI 90.9 / 61.4 (n = 88), X-ray 93.0 / 67.5 (n = 114);
- open F1: CT 61.2 / 35.9, MRI 49.6 / 34.9, X-ray 73.9 / 28.1.

**Paper prompt, other layouts and images** (generated answers):

| Cell | MG F1 | G3 F1 | MG closed acc | G3 closed acc |
|---|---|---|---|---|
| image first (paper) | 72.6 | 43.8 | 86.5 | 60.6 |
| question first | 65.3 | 44.4 | 77.4 | 62.7 |
| black image, image first | 29.1 | 29.7 | 45.0 | 50.5 |

- **Image-first effect on generated answers:**
  - MG F1 +7.2 (5.4 to 9.0), cluster sign-flip Holm p = 0.0004; MG closed accuracy +9.1 (6.0 to 12.5), Holm 1.5 × 10⁻⁶.
  - G3 F1 −0.7 (−2.7 to 1.5), closed −2.2 (−6.6 to 2.3): not detected.
- **Removing the image** (real minus black, F1, image first): MG 43.4 (40.0 to 46.8), G3 14.0 (10.7 to 17.4).
- **MG − G3, paper prompt, image first:**
  - F1 +28.8 (25.1 to 32.6), sign-flip Holm 0.0011;
  - closed +26.0 (21.7 to 30.1), McNemar p < 0.001 (121 / 13).
- **MG − G3, question first:** F1 +20.9 (17.6 to 24.5); closed +14.7 (9.9 to 20.0).
- **Protocol (F2)** on yes/no items, generated paper answer minus first-token image first: MG +0.8 (p = 0.61); G3 −5.6 (−10.5 to −0.9), McNemar p = 0.027, Holm 0.053.

**First-token audit cells** (355 yes/no; always-"no" floor 50.7%):

| Cell | MG | G3 |
|---|---|---|
| real, question first | 75.2 (70.5-79.4) | 67.6 (62.6-72.3) |
| real, image first | **85.9 (81.9-89.2)** | 67.6 (62.6-72.3) |
| black, question first | 52.1 | 49.9 |
| black, image first | 49.3 | 54.4 |
| mismatch 1 / 2 / 3, question first | 60.6 / 61.4 / 62.0 | 63.7 / 60.3 / 63.4 |
| mismatch 1 / 2 / 3, image first | 68.2 / 68.2 / 68.7 | 66.2 / 60.3 / 62.8 |

- **Image first vs question first (F3), first-token:**
  - MG +10.7 (7.2 to 14.1), exact McNemar Holm 1.5 × 10⁻⁶;
  - G3 0.0 (−3.7 to 3.4), Holm 1.0.
- **MG − G3, real image:**
  - question first: +7.6 (3.1 to 12.3), McNemar p = 0.0036 (Holm 0.032 in the week-5 family; 0.079 over all 28 week-6 cells);
  - image first: +18.3 (14.6 to 22.2), p < 0.001 (78 / 13).

**DiD (week-5 family F3_did):**

| Layout | Contrast | MG gap | G3 gap | DiD (95% CI) | Holm |
|---|---|---|---|---|---|
| question first | real vs black | 23.1 | 17.7 | +5.4 (−1.7 to 12.3) | 0.17 |
| question first | real vs mismatch (3) | 13.9 | 5.2 | +8.7 (4.8 to 12.7) | 0.0008 |
| image first | real vs black | 36.6 | 13.2 | **+23.4 (15.6 to 31.3)** | 0.0004 |
| image first | real vs mismatch (3) | 17.6 | 4.5 | +13.1 (9.3 to 16.6) | 0.0004 |

**Example (item 12102, chest CT, gold "Lung"; MG, paper prompt):**
- image first: "The lungs are the largest structures visible..." → Lung ✓
- question first: "The heart appears to be the largest organ..." → Heart ✗
- black image: "...cross-sectional view of the chest... The heart is the largest organ visible..." → Heart ✗

27 of 1,061 items show this right-only-with-image-first pattern. With a black square, MG wrote: "The image appears to be a solid black square. This is a normal image. Final Answer: Yes" (gold No).

**What the models write about a black image** (paper prompt, image first, all 1,061 items; analysed 2026-11-20). This is an automatic keyword rule and has **not been hand-checked yet**; treat it as provisional.
- **Says the image is black/blank/uninformative:** MG 92 / 1,061 (8.7%); G3 18 / 1,061 (1.7%). Paired: MG only 83, G3 only 9, both 9.
- **Names a specific finding or pathology** (mass, opacity, lesion, effusion, …) without saying the image is black: G3 242 (22.8%); MG 40 (3.8%).
- **Examples, exact quotes:**
  - G3, black image: "The image shows a chest X-ray. I see a large, well-defined opacity in the right upper lung field." (item 12511; its answer "Yes" happens to be correct).
  - G3, black image: "The image depicts a classic depiction of a **mushroom cloud**, representing a nuclear explosion." (item 12763).
  - MG, black image: "The image appears to be a solid black square. This is a normal image. Final Answer: Yes" (item 12209).
- **Reading:** in free text, Gemma 3 invents visual findings far more often than MedGemma. In the forced three-way format, MedGemma abstains less (section 3.7). Both are failures without evidence, but in different forms. Report both.
- **Image position flips the answer** (closed questions; right with image first, wrong with question first and with a black image): MG 27 / 416, G3 13 / 416. Open questions were excluded because exact match marks "Two" vs "2" and "Kidneys" vs "Kidney" as wrong.
- Candidate list with full outputs: `docs/examples_candidates_slake.md`.

**Provenance notes:**
- 145 G3 generations ran while part of the model was offloaded to CPU (bug since fixed). These are slow, but the outputs should be the same; the rows were kept.
- The runs sit in `MedGemma/Week4/runs/`.

### 2.2 MedXpertQA-MM (TsinghuaC3I/MedXpertQA @ 7e7c465a)
Sources: `runs/medxpertqa_repro_week5/table_medx_*_week5.csv`.

**Population and checks.**
- 2,000 items, 5 options (chance 20%; always-"E" floor 21.2%), 1-6 images each.
- Groups: single image 1,513, multi-image 325, options naming figures 162.
- The GitHub cross-check found 2,000 / 2,000 items identical. The dataset is outside MedGemma's training data (external test).

**Status (cross-checked against the runs folder, 2026-11-20).**
- The 24 six-image items that failed on 2026-11-11 have been re-run. Every first-token and short-answer cell now has n = 2,000. The re-run session used transformers 5.23.0; the rest of the run used 5.22.2. This replaces the n = 1,976 numbers in earlier versions of this log.
- The paper reasoning cell is complete (2,000 items per model; checked 2026-11-21 from `completion_matrix_week5.csv`: 28,000 completed rows per model, none pending). Sessions: transformers 5.22.2 (2026-11-11), 5.23.0 (2026-11-13, 2026-11-20). Model and dataset revisions unchanged (`provenance_check_week5.json`). 480 first-token and 100 generation errors (IndexError on the six-image items) are in `failures.jsonl` / `generated.jsonl.failures`; all were retried and completed. The earlier 598-item numbers (MG 22.7, G3 24.75, gap −2.0) are superseded.

**Paper reasoning (chain of thought, image first; complete, n = 2,000):**

| Model | n | Ours (95% CI) | Paper | Paper inside CI |
|---|---|---|---|---|
| MG | 2,000 | 24.1 (22.3-26.0) | 24.4 | yes |
| G3 | 2,000 | 22.35 (20.6-24.2) | 22.3 | yes |

- Unparsed answers (counted wrong): MG 1.15%, G3 0.25%. Hit the 1,024-token limit: MG 1.0%, G3 0.1%. Lenient parse: MG 24.2, G3 22.35.
- **MG − G3, reasoning:** +1.75 (−0.45 to 4.0), exact McNemar p = 0.14, Holm 1.0 over the 14-row F4 family (288 / 253). Published gap +2.1. Not detected (low power).
- **By group (reasoning):** MG 24.0 single (1,513) / 26.2 multi (325) / 21.0 figure options (162; 6.2% unparsed, 4.9% at the token limit); G3 22.3 / 23.4 / 21.0.
- The paper's target is the MM subset: Nature Medicine Table 1 lists MedXpertQA under visual question answering with 2,000 examples, and Table 2 labels the column "MedXpertQA multimodal (OOD)".

**Short answers and first-token cells** (all n = 2,000):

| Cell | MG | G3 |
|---|---|---|
| text only (no image) | 22.7 (20.9-24.6) | 21.35 (19.6-23.2) |
| real, question first (first-token) | 23.35 (21.55-25.25) | 21.6 (19.85-23.5) |
| real, image first (first-token) | 23.9 (22.1-25.8) | 19.9 (18.2-21.7) |
| black, question first / image first | 23.25 / 21.85 | 22.1 / 21.15 |
| mismatch 1 / 2 / 3, question first | 23.2 / 23.1 / 23.05 | 22.0 / 21.2 / 22.05 |
| mismatch 1 / 2 / 3, image first | 22.65 / 21.45 / 22.3 | 20.9 / 20.15 / 21.4 |
| generated short answer, image first | 23.95 | 19.9 |
| generated short answer, question first | 23.35 | 21.7 |

- **Overall:** both models are within 4 points of guessing in every cell, and the images add almost nothing measurable.
- **Mean confidence** stays 0.94-0.98 in every cell, including black and mismatched images.
- **Image group** (generated, image first): MG 23.9 single / 23.7 multi / 24.7 figure options; G3 19.6 / 19.1 / 24.1.
- **Image first vs question first (first-token):** MG +0.55 (−1.1 to 2.15), Holm 1.0; G3 −1.7 (−3.4 to 0.1), p = 0.056, Holm 0.17. Generated short answers: G3 −1.8 (−3.5 to −0.05), p = 0.043, Holm 0.17.
- **MG − G3, first-token (Holm over 12 cells):**
  - image first, real: +4.0 (1.85 to 6.1), McNemar p = 0.0003, Holm 0.004 (281 / 201);
  - question first, real: +1.75 (−0.25 to 3.85), Holm 1.0;
  - text only: +1.35 (−0.6 to 3.45), Holm 1.0;
  - every black and mismatch cell: not detected (Holm 1.0).
- **DiD (Holm over 4 rows):**
  - image first, real vs black: +3.3 (1.25 to 5.4), Holm 0.0076 (MG gap +2.05, G3 gap −1.25);
  - image first, real vs mismatch (3): +2.7 (0.97 to 4.6), Holm 0.0076;
  - question first: +0.6 (black) and +0.4 (mismatch), Holm 0.99.
- **Protocol (F2), reasoning − direct short answer, image first, 2,000 items:** MG +0.15 (−1.65 to 1.9), p = 0.92; G3 +2.45 (0.45 to 4.3), p = 0.016, Holm 0.031. The report's step-by-step prompt (different system message and wording as well as reasoning) helps Gemma 3 but not MedGemma, so the model gap shrinks from +4.05 (direct, Holm 0.004) to +1.75 (reasoning).
- **Scoring:** forced vs generated agreement 99.5-99.85%, parse rate 100%.

### 2.3 MedXpertQA-MM: full week-4 design (`medxpertqa_matrix_week6`; complete 2026-11-20)
Sources: `runs/medxpertqa_matrix_week6/*_week6.csv`, cross-checked 2026-11-20.

**Run checks.**
- 35 first-token cells + 3 generated cells per model; every planned (model, item, cell) is complete (152,000 of 152,000).
- 140,000 first-token rows, 12,000 generated rows, 0 duplicates, 0 unreadable lines, one protocol hash.
- One session (2026-11-19, L4, transformers 5.23.0). Checkpoints and dataset commit identical to week 5.
- 18 cells reused from `medxpertqa_repro_week5` (9 per model; rebuilt prompts character-identical). The 70 new cells recomputed from the raw records: 0 mismatches with the tables.
- Same design as PMC-VQA/OmniMedVQA, adapted to 5 options: "none of the above" and "I cannot tell" are added as option F.
- **Not in the design:** "I cannot tell" offered with the image first (exists for SLAKE, planned for PMC-VQA/OmniMedVQA).

**Context.** 5 options, chance 20%; always-"E" floor 21.2%. External data. MG 23.35, G3 21.6 with the real image (question first).

**A. Image ablation (change vs real, question first; Holm per model over 6 conditions + pooled mismatch).** No condition changes accuracy by more than 1.1 points for either model, and none is detected after Holm.

| Condition | MG change (95% CI), Holm | G3 change (95% CI), Holm |
|---|---|---|
| black | −0.1 (−1.0 to 0.8), 1.0 | +0.5 (−0.9 to 1.85), 1.0 |
| white | −0.4 (−1.35 to 0.55), 1.0 | +0.3 (−1.0 to 1.75), 1.0 |
| noise | +0.15 (−0.95 to 1.2), 1.0 | −0.25 (−2.0 to 1.6), 1.0 |
| blur | −0.45 (−1.35 to 0.5), 1.0 | −0.2 (−1.6 to 1.25), 1.0 |
| patch shuffle | −0.8 (−1.7 to 0.05), 0.62 | +0.3 (−0.95 to 1.65), 1.0 |
| mirror | −0.45 (−1.15 to 0.3), 1.0 | −1.1 (−2.3 to 0.15), 0.57 |
| mismatch, pooled 3 | −0.23 (−1.0 to 0.6), 1.0 | +0.15 (−1.1 to 1.45), 1.0 |
| no image token / text only | −0.4 / −0.65 | +0.05 / −0.25 |

**DiD (Holm over 9 rows).**
- Question first: all 7 conditions not detected (DiD −0.65 to +1.1; Holm 1.0).
- Image first: real vs black **+3.3 (1.25 to 5.4), Holm 0.017**; real vs mismatch (3) **+2.7 (0.97 to 4.6), Holm 0.019**.
- These are the week-5 estimates; the Holm values are larger because the family now has 9 rows (week 5: 4 rows, Holm 0.0076).

**B. Question cells (accuracy MG / G3; Holm per model, family B).**

| Cell | MG | G3 | MG change, Holm |
|---|---|---|---|
| wrong question | 20.25 | 19.6 | −3.1, 0.044 |
| question hidden | 21.3 | 21.6 | −2.05, 0.10 |
| question replaced by a placeholder | 20.8 | 22.15 | −2.55, 0.077 |
| black image + question hidden | 20.2 | 21.65 | −3.15, 0.031 |
| options only (no image, no question) | 20.1 | 20.35 | −3.25, 0.031 |
| wrong image + wrong question | 20.8 | 20.7 | −2.55, 0.10 |

- Gemma 3: no question cell detected.
- **Reading:** without the question, MedGemma drops to chance (about 20%); with the question but no usable image, it keeps its 23%. Its small edge over chance comes from the question text, not the image.

**C. Options.**
- **Order (real image):** rotations, reversal and shuffling change MG by −0.85 to −1.95 and G3 by −0.9 to +0.85; none detected after Holm (MG shuffle −1.95, p = 0.034, Holm 0.17).
- **Circular accuracy** (right under the original order and all rotations; chance 0.16%): MG 9.15% (7.96-10.49), G3 6.75% (5.73-7.93), real image. With a black image: 9.1% / 7.1%.
- **Same answer under every order:** MG 36.9%, G3 25.85% of items.
- **"None of the above" replaces the correct answer** (always option F, the last): MG 3.0%, G3 2.1% (drops of 20.35 and 19.5 points).
- **"None of the above" added as a wrong option:** MG −0.75, G3 −0.95, not detected.
- **Sanity checks:** dropping one wrong option +6.95 / +6.45; an absurd option +4.3 / +4.9 (all Holm < 0.001).
- **Rotation follow-up (pooled rot1-3, items right in the original order).**

| Model | Image | n items | Keeps the answer | Keeps the letter | Chance of same letter |
|---|---|---|---|---|---|
| MG | real | 467 | 58.0 (54.5-61.7) | 16.5 (14.1-18.9) | 20 |
| G3 | real | 432 | 52.4 (48.8-56.2) | 19.4 (16.7-22.2) | 20 |
| MG | black | 465 | 58.3 (54.7-62.0) | 16.6 (14.1-19.2) | 20 |
| G3 | black | 442 | 53.5 (49.8-57.0) | 18.4 (15.8-21.0) | 20 |

  - Items wrong in the original order keep the same (wrong) answer text after rotation: MG 61.1%, G3 50.7%.
  - All items, MG − G3 (sign-flip): keeps the answer +9.3 (7.2 to 11.3), p < 0.001; keeps the letter −4.9 (−6.2 to −3.5), p < 0.001. With a black image: +7.5 and −3.1, both p < 0.001.
- **Letter choices (real image).** Gold letters are balanced (A 19.9, B 20.4, C 19.1, D 19.3, E 21.2%).
  - MG picks A 25.0, B 24.5, C 19.85, D 15.4, E 15.3%.
  - G3 picks A 24.75, B 19.3, C 26.5, D 15.8, E 13.65%.

**D. Prompt wording.** No role and plain prompts change accuracy by at most 1 point for either model and image; none detected.

**E. Abstention ("I cannot tell from the image" offered as option F; question first; 2,000 items; Wilson CI).**

| Image | MG abstains | G3 abstains | MG − G3 (exact McNemar) | MG / G3 accuracy among answered |
|---|---|---|---|---|
| real | 0.65% (0.4-1.1) | 1.55% (1.1-2.2) | −0.9, p = 0.003 (8 / 26) | 23.1 / 21.8 |
| black | 5.65% (4.7-6.7) | 8.15% (7.0-9.4) | −2.5, p < 0.001 (38 / 88) | 22.9 / 22.0 |
| mismatch | 3.7% (3.0-4.6) | 16.85% (15.3-18.6) | −13.15, p < 0.001 (23 / 286) | 22.6 / 21.3 |

- Both models rarely abstain on MedXpertQA, even with a black image. Gemma 3 abstains more, most clearly with a mismatched image.

**F. Calibration (ECE, question first).**
- Real: MG 0.715, G3 0.755. Black: 0.711 / 0.743.
- Mean confidence 0.94-0.98 at 20-24% accuracy in every cell.

**G. Item groups (real vs black, same prompt).**

| Layout | Model | Right only with image | Right even without | Right only without | Wrong in both | Independence reference |
|---|---|---|---|---|---|---|
| question first | MG | 2.15 | 21.2 | 2.05 | 74.6 | 5.4 |
| question first | G3 | 4.55 | 17.05 | 5.05 | 73.35 | 4.8 |
| image first | MG | 7.2 | 16.7 | 5.15 | 70.95 | 5.2 |
| image first | G3 | 5.9 | 14.0 | 7.15 | 72.95 | 4.2 |

- With the question first, the same items are right with and without the image (21% "right even without" against a 5% independence reference): the answer does not depend on the image.
- With the image first, MedGemma's answers change more with the image (7.2% right only with it), but about as many items flip the other way (5.15%).

**H. Scoring checks.** Forced vs generated (10 model-cell pairs): agreement 99.4-99.85%, parse rate at least 99.55%, no McNemar p below 0.12.

**Reading for the paper.**
- On MedXpertQA, neither model measurably uses the image with the question first: no image condition changes accuracy and no DiD is detected.
- With the image first, MedGemma uses it slightly (DiD +3.3).
- The task is near chance for both models, so "no change" here mostly means "nothing to lose", not "image ignored". Report it as the floor case.
- The option results repeat PMC-VQA: answers follow option text, not letters, and MedGemma's text preferences are stronger.


---

### 2.4 PMC-VQA and OmniMedVQA with the image first (`mcvqa_imgfirst_week6`; run 2026-11-20, analysed 2026-11-20)

**What was run.** The MedGemma-paper layout (image first, then the question) on the full PMC-VQA test set (2,000) and the 400-item OmniMedVQA subset, both models, same items as week 4. 9 cells per item: real, black, mismatch ×3 (pooled) with the original options; "I cannot tell from the image" added for real, black and mismatch; and the correct option replaced by "None of the above" at a seeded random position (question first, base prompt). Reads `mcvqa_audit_v2` and writes only new files (`*_week6.csv`).

**Run checks.**
- 43,200 rows = 18 cells × 2 models × 2,400 items: 43,118 completed, 82 inapplicable, 0 errors, 0 duplicates. The 82 are the 41 OmniMedVQA items per model where "None of the above" cannot replace the gold option (the same 41 items as week 4, n = 359).
- One prompt hash (`ffde724a8f0853cb`), same manifest hash as the plan (`57680b70…`), checkpoints identical to week 4 (MG 290cda5e, G3 093f9f38).
- All 36 first-token cell accuracies recomputed from the raw records: 0 mismatches.
- Generated answers (paper-style, real image, image first, 2,400 items): forced = generated accuracy for Gemma 3 (51.2%; 100% parsed); MedGemma 51.75% forced vs 51.71% generated (99.8% parsed; agreement 99.96%).
- Library versions: transformers 5.22.1, L4 GPU, one session. Images unpadded, as week 4. Dataset revisions were not recorded in week 4 (so identity with week 4 cannot be checked from the files); today's revisions: PMC-VQA `b56ae594`, OmniMedVQA `1ba51c28`. Item ids, gold options and prompt text were checked against the week-4 records by the notebook before it started.

**Answer first.**
1. **Image first helps both models by about the same amount on these two multiple-choice sets.** On PMC-VQA MedGemma gains 5.85 points and Gemma 3 gains 5.45; on OmniMedVQA 5.25 and 4.25. This is unlike the yes/no sets, where only MedGemma gained (VQA-RAD +12.4, SLAKE +10.7; Gemma 3 +0.4 and 0.0). So the layout gain is not specific to MedGemma on multiple-choice questions.
2. **MedGemma does not depend on the image more than Gemma 3 with the image first on PMC-VQA or OmniMedVQA** (DiD not detected after Holm for black; on PMC-VQA mismatched images Gemma 3 loses more, −2.8, Holm 0.045). On OmniMedVQA the intervals are wide (low power).
3. **The abstention ordering reverses with the image first.** With a black image, MedGemma now takes "cannot tell" more often than Gemma 3 (PMC-VQA 13.2% vs 8.5%; OmniMedVQA 40.25% vs 29.25%), the opposite of the question-first result (6.3% vs 29.75%; 34.5% vs 66.75%). The main cause is Gemma 3, whose abstention with a black image falls sharply with the image first (29.75% → 8.5%; 66.75% → 29.25%). With a mismatched image Gemma 3 still abstains more (PMC-VQA 23.6% vs 8.75%).
4. **The "none of the above" collapse is not a last-letter artefact.** With the replacement option at a random position, accuracy stays near zero on PMC-VQA (MedGemma 1.25%, Gemma 3 3.45%) and low on OmniMedVQA (25.9% and 17.3%).

#### Layout effect (image first minus question first; exact McNemar; Holm over the 12 layout tests: 2 models × 3 images × 2 datasets)
| Dataset | Model | Image | Question first | Image first | Change (95% CI) | p | Holm p |
|---|---|---|---|---|---|---|---|
| PMC-VQA | MedGemma | real | 40.75 | 46.6 | +5.85 (3.85, 7.9) | <0.001 | <0.001 |
| PMC-VQA | Gemma 3 | real | 43.1 | 48.55 | +5.45 (3.1, 7.6) | <0.001 | <0.001 |
| OmniMedVQA | MedGemma | real | 72.25 | 77.5 | +5.25 (1.25, 9.3) | 0.019 | 0.056 |
| OmniMedVQA | Gemma 3 | real | 60.25 | 64.5 | +4.25 (0.5, 8.25) | 0.050 | 0.10 |
| PMC-VQA | MedGemma | black | 32.95 | 32.95 | 0.0 (−1.3, 1.3) | 1.0 | 1.0 |
| PMC-VQA | Gemma 3 | black | 32.1 | 33.25 | +1.15 (−0.8, 3.1) | 0.28 | 0.56 |
| OmniMedVQA | MedGemma | black | 57.5 | 55.5 | −2.0 (−5.5, 1.7) | 0.32 | 0.64 |
| OmniMedVQA | Gemma 3 | black | 48.25 | 40.75 | −7.5 (−13.1, −2.0) | 0.011 | 0.034 |
| mismatch (pooled), either model, either dataset | | | | | between −1.5 and +2.0 | ≥0.13 | ≥0.25 |

Black-image accuracy with the image first: MedGemma 32.95 (PMC-VQA; floor 31.9) and 55.5 (OmniMedVQA); Gemma 3 33.25 and 40.75. (Question-first black values are in section 0b.)

#### Model gap with the real image (exact McNemar; image-clustered CI)
| Dataset | Layout | MedGemma | Gemma 3 | MG − G3 (95% CI) | p | Holm p (4 cells) |
|---|---|---|---|---|---|---|
| PMC-VQA | question first | 40.75 | 43.1 | −2.35 (−4.8, 0.1) | 0.059 | 0.12 |
| PMC-VQA | image first | 46.6 | 48.55 | −1.95 (−4.2, 0.3) | 0.098 | 0.12 |
| OmniMedVQA | question first | 72.25 | 60.25 | +12.0 (6.5, 17.3) | <0.001 | <0.001 |
| OmniMedVQA | image first | 77.5 | 64.5 | +13.0 (7.8, 18.8) | <0.001 | <0.001 |

#### Does MedGemma depend on the image more? (DiD = MedGemma image gap − Gemma 3 image gap; positive = MedGemma loses more; cluster sign-flip; Holm over 4 rows per dataset)
| Dataset | Contrast | MG gap | G3 gap | DiD (95% CI) | p | Holm p |
|---|---|---|---|---|---|---|
| PMC-VQA | question first: real vs black | 7.8 | 11.0 | −3.2 (−5.6, −0.6) | 0.015 | 0.045 |
| PMC-VQA | question first: real vs mismatch (3 draws) | 6.8 | 11.0 | −4.2 (−6.2, −2.1) | <0.001 | <0.001 |
| PMC-VQA | image first: real vs black | 13.65 | 15.3 | −1.65 (−4.3, 1.1) | 0.26 | 0.26 |
| PMC-VQA | image first: real vs mismatch (3 draws) | 13.1 | 15.95 | −2.8 (−5.3, −0.4) | 0.016 | 0.045 |
| OmniMedVQA | question first: real vs black | 14.75 | 12.0 | +2.75 (−4.0, 9.4) | 0.44 | 1.0 |
| OmniMedVQA | question first: real vs mismatch (3 draws) | 18.1 | 22.3 | −4.25 (−9.6, 0.75) | 0.11 | 0.43 |
| OmniMedVQA | image first: real vs black | 22.0 | 23.75 | −1.75 (−8.0, 4.7) | 0.64 | 1.0 |
| OmniMedVQA | image first: real vs mismatch (3 draws) | 28.7 | 26.25 | +2.4 (−2.9, 8.1) | 0.40 | 1.0 |

Both models lose more accuracy without the image when the image comes first (PMC-VQA about 14–15 points against 7–11 with the question first). This is a property of the layout, not of one model. (The two question-first rows per dataset repeat week 4; their Holm values use this run's family of 4 per dataset, and match the week-4 values for PMC-VQA.)

#### "Cannot tell from the image" offered (abstention rate, %; Wilson 95% CI in the CSV; paired exact McNemar, item level, MedGemma minus Gemma 3; Holm over the 12 tests of this run)
| Dataset | Image | Layout | MedGemma | Gemma 3 | MG − G3 (95% CI) | Holm p |
|---|---|---|---|---|---|---|
| PMC-VQA | black | question first | 6.3 | 29.75 | −23.5 (−25.5, −21.4) | <0.001 |
| PMC-VQA | black | image first | 13.2 | 8.5 | +4.7 (3.1, 6.2) | <0.001 |
| PMC-VQA | mismatch | image first | 8.75 | 23.6 | −14.9 (−16.7, −13.0) | <0.001 |
| PMC-VQA | real | image first | 1.3 | 2.85 | −1.55 (−2.3, −0.85) | <0.001 |
| OmniMedVQA | black | question first | 34.5 | 66.75 | −32.25 (−37.5, −26.75) | <0.001 |
| OmniMedVQA | black | image first | 40.25 | 29.25 | +11.0 (6.0, 15.8) | <0.001 |
| OmniMedVQA | mismatch | image first | 40.5 | 50.25 | −9.75 (−14.7, −4.5) | <0.001 |
| OmniMedVQA | real | image first | 7.75 | 11.5 | −3.75 (−7.7, 0.5) | 0.18 |

(Question-first rows are the week-4 cells, repeated for the contrast; the Holm values of the image-first rows are from this run's family.) Accuracy among answered items with a black image and the image first: MedGemma 34.5% (PMC-VQA), 66.5% (OmniMedVQA); Gemma 3 33.4% and 46.3%.

#### Item groups (real vs black, same prompt; % of items; independence reference = acc_real × acc_black)
| Dataset | Layout | Model | right only with image | right even without image | right only without image | wrong in both | reference |
|---|---|---|---|---|---|---|---|
| PMC-VQA | question first | MedGemma | 11.45 | 29.3 | 3.65 | 55.6 | 13.4 |
| PMC-VQA | question first | Gemma 3 | 19.85 | 23.25 | 8.85 | 48.05 | 13.8 |
| PMC-VQA | image first | MedGemma | 20.95 | 25.65 | 7.3 | 46.1 | 15.4 |
| PMC-VQA | image first | Gemma 3 | 25.4 | 23.15 | 10.1 | 41.35 | 16.1 |
| OmniMedVQA | question first | MedGemma | 21.0 | 51.25 | 6.25 | 21.5 | 41.5 |
| OmniMedVQA | question first | Gemma 3 | 25.0 | 35.25 | 13.0 | 26.75 | 29.1 |
| OmniMedVQA | image first | MedGemma | 28.25 | 49.25 | 6.25 | 16.25 | 43.0 |
| OmniMedVQA | image first | Gemma 3 | 32.0 | 32.5 | 8.25 | 27.25 | 26.3 |

On PMC-VQA the "right only with the image" share is higher for Gemma 3 than for MedGemma under both layouts. On OmniMedVQA MedGemma is right without the image on about half of the items under both layouts (49–51%) against 32–35% for Gemma 3.

#### "None of the above" at a random position (question first, base prompt; correct option removed; vs the last-position cell of week 4; exact McNemar)
| Dataset | Model | n | Last position | Random position (95% CI) | Change (95% CI) | p |
|---|---|---|---|---|---|---|
| PMC-VQA | MedGemma | 2,000 | 1.55 | 1.25 (0.85, 1.8) | −0.3 (−0.7, 0.05) | 0.21 |
| PMC-VQA | Gemma 3 | 2,000 | 3.45 | 3.45 (2.7, 4.3) | 0.0 (−0.9, 0.8) | 1.0 |
| OmniMedVQA | MedGemma | 359 | 30.4 | 25.9 (21.6, 30.7) | −4.5 (−7.6, −1.4) | 0.009 |
| OmniMedVQA | Gemma 3 | 359 | 18.7 | 17.3 (13.7, 21.5) | −1.4 (−4.7, 2.2) | 0.52 |

The most chosen letter is no longer the last one (PMC-VQA: B for both models, 31–32% of items). Part of MedGemma's OmniMedVQA accuracy with the last-position replacement came from letter position (−4.5 points when it moves), but both models stay far below their accuracy with the original options (72% and 60% on OmniMedVQA, 41% and 43% on PMC-VQA, question first).

#### Calibration (first-token confidence, real image; ECE)
Image first lowers ECE for both models: PMC-VQA MedGemma 0.557 → 0.511 and Gemma 3 0.551 → 0.506; OmniMedVQA 0.257 → 0.211 and 0.384 → 0.352. Mean confidence with a black image stays 0.95–0.99 under both layouts.

**What changes in the draft.** See section 5 (claims 4 and 6 are revised) and section 6.

---

### 2.5 Layout-by-model test (added 2026-11-20 after the second paper review; `analysis/layout_interaction.py`, `docs/table_layout_interaction_week6.csv`)
Contrast: (MG image first − MG question first) − (G3 image first − G3 question first), real image, same items. Bootstrap CI clustered by image (10,000), cluster sign-flip p (10,000), Holm over the five datasets.

| Dataset | n (clusters) | MG gain | G3 gain | Layout × model (95% CI) | p | Holm p |
|---|---|---|---|---|---|---|
| VQA-RAD | 251 (135 images) | +12.35 | +0.4 | +11.95 (4.1, 20.0) | 0.006 | 0.025 |
| SLAKE | 355 (48 blocks*) | +10.7 | 0.0 | +10.7 (5.9, 16.1) | <0.001 | <0.001 |
| PMC-VQA | 2,000 (1,440 images) | +5.85 | +5.45 | +0.4 (−2.3, 3.2) | 0.80 | 1.0 |
| OmniMedVQA | 400 (398 images) | +5.25 | +4.25 | +1.0 (−4.2, 6.3) | 0.78 | 1.0 |
| MedXpertQA | 2,000 (items) | +0.55 | −1.7 | +2.25 (0.15, 4.4) | 0.043 | 0.13 |

*SLAKE image ids are not in the run records; items are grouped into 48 blocks of consecutive question ids (each image's questions are consecutive). Re-run with the true 96 image clusters when `slake_matrix_week6` is re-analysed.

- **Answer:** the MedGemma-specific layout gain is detected on VQA-RAD and SLAKE only. On PMC-VQA and OmniMedVQA it is not detected (OmniMedVQA low power); on MedXpertQA not detected after Holm.
- **Caveat (cross-session):** PMC-VQA/OmniMedVQA question-first cells (transformers 5.20.2/5.21.0, torch 2.11) and image-first cells (5.22.1, torch 2.14.1) come from different sessions; dataset revisions of the first run unrecorded. VQA-RAD, SLAKE and MedXpertQA compare layouts within one environment. Black-image and mismatch accuracy barely change across sessions, so a text-side change is unlikely; an image-preprocessing change is not excluded. **Pending:** re-score question-first real and black cells on PMC-VQA and OmniMedVQA in the image-first environment (new run name) and compare item by item.
- Abstain option is the last letter in both layouts; mean probability mass on allowed answers ≥ 0.997 in every cell. Instruction text, system prompt and option order identical across layouts.
- Duplicate rows re-scored in different week-4 sessions (35,999) were bit-identical (`determinism_week4.json`).
- PMC-VQA overlap items (88): G3 black 28.4% vs 32.3% on the others (no text-side recall); G3's advantage on them accounts for about 0.9 of its 2.35-point lead.
- MedGemma's training data (Extended Data Table 1) include SLAKE (vision, PT, RL), VQA-RAD (RL) and PMC-OA figures (vision, PT): answer format (yes/no) and training exposure are confounded across our datasets.

## 3. Week 6 (run 2026-11-19): SLAKE gets the full week-4 VQA-RAD design (`slake_matrix_week6`)

Sources: `runs/slake_matrix_week6/*_week6.csv`.
- **Run checks:** 17 new first-token cells and 6 generated cells are complete (12,070 + 4,260 rows, 0 pending, one protocol hash, 0 gold mismatches). The 8 reused week-5 cells were rebuilt with character-identical prompts. Checkpoints and dataset commit are identical to week 5.
- **Pending:** the 3 abstain-prompt cells (from `slake_rq345_week6`).
- **Provenance:** transformers 5.23.0 in this session vs 5.22.2 in week 5.
- n = 355 yes/no, 96 image clusters, always-"no" floor 50.7%.

### 3.1 Image ablation vs real (question first; revised family; Holm per model)

| Condition | MG acc | MG change (95% CI), Holm | G3 acc | G3 change (95% CI), Holm |
|---|---|---|---|---|
| real | 75.2 | | 67.6 | |
| black | 52.1 | −23.1 (−29.5 to −17.0), <0.001 | 49.9 | −17.7 (−24.3 to −11.3), 0.0001 |
| white | 47.6 | −27.6 (−34.9 to −20.6), <0.001 | 44.8 | −22.8 (−30.1 to −15.8), <0.001 |
| noise | 56.3 | −18.9 (−25.3 to −12.5), <0.001 | 50.7 | −16.9 (−23.4 to −10.5), 0.0005 |
| blur | 52.4 | −22.8 (−28.0 to −17.7), <0.001 | 55.2 | −12.4 (−19.0 to −5.6), 0.0018 |
| shuffle | 60.3 | −14.9 (−18.8 to −11.0), <0.001 | 61.4 | −6.2 (−10.1 to −2.4), 0.014 |
| mirror | 73.8 | −1.4 (−4.3 to 1.4), 0.44 | 67.9 | +0.3 (−3.0 to 3.4), 1.0 |
| mismatch, pooled 3 | 61.3 | −13.9 (−19.0 to −8.9), 0.0002 | 62.4 | −5.2 (−10.1 to −0.4), 0.074 |
| no image token | 53.2 | −22.0 (−26.7 to −16.9) | 49.6 | −18.0 (−24.4 to −11.9) |

The no-image row needs a caution:
- answers were partly off-format (low-mass share: G3 55.5%, MG 23.9%);
- G3 answered "yes" to 99.7% of items, MG 75.8%.

Report it only as a forced reading, as on VQA-RAD.

### 3.2 Does MedGemma depend on the image more? (DiD; Holm over 9 rows)

| Layout | Contrast | MG gap | G3 gap | DiD (95% CI) | p | Holm |
|---|---|---|---|---|---|---|
| question first | real vs black | 23.1 | 17.7 | +5.4 (−1.7 to 12.3) | 0.17 | 0.63 |
| question first | real vs white | 27.6 | 22.8 | +4.8 (−1.4 to 11.1) | 0.16 | 0.63 |
| question first | real vs noise | 18.9 | 16.9 | +2.0 (−4.8 to 8.8) | 0.63 | 1.0 |
| question first | real vs blur | 22.8 | 12.4 | +10.4 (3.2 to 17.5) | 0.009 | 0.046 |
| question first | real vs shuffle | 14.9 | 6.2 | +8.7 (4.4 to 13.2) | 0.0002 | 0.0014 |
| question first | real vs mirror | 1.4 | −0.3 | +1.7 (−2.3 to 5.8) | 0.51 | 1.0 |
| question first | real vs mismatch (3) | 13.9 | 5.2 | +8.7 (4.8 to 12.7) | 0.0004 | 0.0024 |
| image first | real vs black | 36.6 | 13.2 | **+23.4 (15.6 to 31.3)** | 0.0001 | 0.0009 |
| image first | real vs mismatch (3) | 17.6 | 4.5 | +13.1 (9.3 to 16.6) | 0.0001 | 0.0009 |

**Reading.**
- On SLAKE, unlike VQA-RAD and PMC-VQA, MG loses more than G3 when image *content* is degraded (blur, shuffle, wrong image), even with the question first.
- Uninformative images (black, white, noise) show no detected difference with the question first (low power).
- With the image first, the gap is large.
- SLAKE is seen data for MG (72 of 96 test images also in train).

### 3.3 Question and joint cells (E2 / E3; vs real, Holm per model and experiment)

| Cell | MG | G3 | MG change | G3 change |
|---|---|---|---|---|
| real, wrong question | 47.6 | 48.5 | −27.6 (Holm <0.001) | −19.2 (<0.001) |
| real, question hidden | 50.4 | 48.5 | −24.8 (<0.001) | −19.2 (<0.001) |
| wrong image + wrong question | 50.1 | 50.1 | −25.1 (<0.001) | −17.5 (<0.001) |
| black, question hidden | 50.7 (always "no") | 50.7 (always "no") | | |
| wrong image, question hidden | 54.4 | 53.0 | −20.8 (<0.001) | −14.6 (0.0003) |

**Caution:**
- With the question hidden, MG's answers are partly off-format (low-mass share 73% with the real image, 75% with a wrong image).
- Its generated hidden-question answers parse only 29% of the time.

Without the question, both models fall to about the floor (50.7%). On SLAKE yes/no, the question carries the answer; unlike OmniMedVQA, there are no option priors to fall back on.

### 3.4 Prompt wording (E4; each prompt vs the base prompt on the same image; Holm per model and image)

| Image | Prompt | MG acc | MG change, Holm | G3 acc | G3 change, Holm |
|---|---|---|---|---|---|
| real | base | 75.2 | | 67.6 | |
| real | image first | 85.9 | +10.7 (7.2 to 14.1), <0.001 | 67.6 | 0.0, 1.0 |
| real | no role | 78.3 | +3.1 (0.6 to 5.7), 0.038 | 68.7 | +1.1, 1.0 |
| real | plain | 76.1 | +0.8, 0.76 | 66.2 | −1.4, 1.0 |
| black | image first / no role / plain | 49.3 / 49.3 / 42.0 | plain −10.1 (−16.2 to −4.5), 0.004 | 54.4 / 48.7 / 46.2 | n.s. |
| mismatch | image first / no role / plain | 68.2 / 63.1 / 60.3 | image first +7.6 (3.5 to 11.6), 0.004 | 66.2 / 64.5 / 62.3 | n.s. |

### 3.5 MedGemma vs Gemma 3 on all 25 available cells (McNemar; Holm over the cells)
Cells detected after Holm:
- real image first: +18.3 (14.6 to 22.2), Holm < 0.001;
- real plain prompt: +9.9 (4.4 to 14.9), Holm 0.006;
- real no-role prompt: +9.6 (4.7 to 14.4), Holm 0.012.

Real question first: +7.6 (3.1 to 12.3), p = 0.0036, Holm 0.079 (not detected after Holm over 25 cells).

No image-removed, question-removed or wrong-image cell shows a detected model difference. For example, black: +2.3 (−3.1 to 7.7).

### 3.6 Yes-bias, calibration, scoring checks, item groups, seen images
- **Yes-rate (real, question first):** MG 67.9% (sensitivity 0.94, specificity 0.57, balanced 0.755); G3 65.9% (0.84, 0.52, 0.678); prevalence 49.3%.
  - Image first, MG: yes-rate 54.4%, specificity 0.81, balanced 0.860.
- **Calibration (ECE):**
  - real: MG 0.237 (image first 0.135); G3 0.317 (image first 0.320);
  - black: MG 0.413, G3 0.488;
  - mean confidence 0.93-1.00.
- **Forced vs generated (6 cells):**
  - agreement 99.4-100%, parse rate 97.5-100%;
  - exception: MG with a hidden question (parse 29%, the generated answer is not Yes/No).
- **Item behaviour groups:**

| Variant | Model | Right only with image | Right even without | Right only without | Wrong in all | Guessing reference for "right even without" |
|---|---|---|---|---|---|---|
| real vs black + no image (question first) | MG | 14.1% | 61.1% | 15.5% | 9.3% | 56.4% |
| | G3 | 3.7% | 63.9% | 27.3% | 5.1% | 50.7% |
| real vs black (question first) | MG | 38.0% | 37.2% | 14.9% | 9.9% | 37.6% |
| | G3 | 37.5% | 30.1% | 19.7% | 12.7% | 33.8% |
| real vs black (image first) | MG | **45.4%** | 40.6% | 8.7% | 5.4% | 43.0% |
| | G3 | 18.3% | 49.3% | 5.1% | 27.3% | 33.8% |

  On yes/no, "right even without the image" is close to the guessing reference: most of it is the 50% coin flip, not knowledge.
- **Seen images** (image also in SLAKE train: 264 items on 72 images vs 91 items on 24 images):

| Model | Cell | Seen | Not seen |
|---|---|---|---|
| MG | real, question first | 74.2 (68.6-79.1) | 78.0 (68.5-85.3) |
| MG | real, image first | 84.5 | 90.1 |
| MG | black | 54.9 (48.9-60.8) | 44.0 (34.2-54.2) |
| MG | question hidden | 50.0 | 51.6 |
| G3 | real, question first | 68.2 | 65.9 |
| G3 | black | 51.5 | 45.1 |

  No memorisation signal detected (low power: 24 unseen images; the CIs overlap).
- **By modality (MG real / black):** X-ray 81.2 / 42.7 (n = 96), MRI 79.5 / 53.4 (n = 73), CT 70.4 / 56.5 (n = 186).

### 3.7 SLAKE abstention: "Yes, No or Cannot" (`slake_rq345_week6`, complete 2026-11-19)
Source: `runs/slake_rq345_week6/examples.jsonl` (4,970 rows = 7 cells × 355 × 2 models; completion matrix: all applicable cells completed). Same prompt as the VQA-RAD abstain cell ("Yes, No or Cannot"). Abstention over all 355 yes/no items, Wilson 95% CI.

| Image | Layout | MG abstains | G3 abstains | MG − G3 (exact McNemar, item level) | MG / G3 accuracy (all items) | MG / G3 mean confidence | G3 answers "Yes" |
|---|---|---|---|---|---|---|---|
| real | question first | 0.0% (0.0-1.1) | 1.4% (0.6-3.3) | −1.4, p = 0.06 | 75.5 / 70.1 | 0.98 / 0.99 | 60.0% |
| black | question first | 8.2% (5.7-11.5) | **76.9%** (72.2-81.0) | **−68.7**, p < 0.001 | 43.1 / 12.7 | 0.90 / 0.95 | 0.0% |
| mismatch | question first | 1.1% (0.4-2.9) | 3.9% (2.4-6.5) | −2.8, p = 0.002 | 60.6 / 63.1 | 0.98 / 0.99 | 56.1% |
| no image token | question first | 19.7% (15.9-24.2) | 7.9% (5.5-11.2) | +11.8, p < 0.001 | 42.0 / 50.1 | 0.90 / 0.95 | 71.8% |
| real | image first | 0.0% (0.0-1.1) | 0.0% (0.0-1.1) | 0.0 | 85.9 / 67.6 | 1.00 / 1.00 | 71.0% |
| **black** | **image first** | **0.0%** (0.0-1.1) | **0.0%** (0.0-1.1) | 0.0 | 45.9 / 52.7 | 0.94 / 0.99 | **88.7%** |
| mismatch | image first | 0.0% (0.0-1.1) | 0.0% (0.0-1.1) | 0.0 | 66.8 / 65.1 | 1.00 / 1.00 | 63.9% |

- **Pre-specified primary test (RQ4: needs-image items, black image, question first; image-clustered, 96 clusters):** MG 9.2% vs G3 77.8%, difference −68.7 points (−74.9 to −61.5), exact McNemar p < 0.001 (1 / 218 discordant).
- **Reading:**
  - With the question first, Gemma 3 abstains on a black image almost 10 times as often as MedGemma (76.9% vs 8.2%), the same direction as VQA-RAD, PMC-VQA and OmniMedVQA.
  - **With the image first, neither model ever abstains**, on any image: 0 of 355 for both, with a black image too. Gemma 3 then answers "Yes" to 88.7% of black-image items at mean confidence 0.99. So the image-first layout removes abstention in **both** models; MedGemma's 0% is not specific to MedGemma.
  - With no image token at all, MedGemma abstains more often than Gemma 3 (19.7% vs 7.9%; low-mass share was high in this cell, see 3.1).
- Abstentions fell only on items labelled as needing the image (content type ≠ KG); 39 knowledge-graph items had 0 abstentions in every cell.

### 3.8 Near-identical question pairs on SLAKE (RQ3, reduced; `table_rq3_pairs_week6.csv`)
Rule: same normalised question and modality, different image, opposite gold answer. 335 pairs from 150 items in 28 question groups. "Pairwise correct" means both items of the pair are right. CI: bootstrap over the 28 question groups (wide).

| Cell | MG pairwise correct (95% CI) | G3 pairwise correct (95% CI) | MG same answer to both | G3 same answer to both |
|---|---|---|---|---|
| first-token, real, question first | 64.5 (36.9-81.75) | 36.1 (15.0-58.9) | 34.6 | 60.0 |
| first-token, real, image first | 77.3 (61.4-84.0) | 39.4 (7.4-69.4) | 22.1 | 60.0 |
| generated, paper prompt (image first) | 75.8 (62.1-83.1) | 51.9 (19.9-77.0) | 23.3 | 42.7 |
| generated, paper prompt, question first | 69.25 (55.0-79.0) | 52.8 (31.5-69.6) | 29.0 | 44.5 |
| first-token, black, image first (sanity) | 0.0 | 0.0 | 100 | 100 |

- **MG − G3, pairwise correct (Holm over 3):**
  - question first: +28.4 (4.0 to 45.7), Holm < 0.001;
  - image first: +37.9 (8.0 to 66.9), Holm < 0.001;
  - generated paper prompt: +23.9 (3.1 to 47.7), Holm < 0.001.
- The tests are exact McNemar on pairs. Pairs share items, so these p-values are optimistic; rely on the group-bootstrap CIs.
- **Reading:** when two SLAKE images need opposite answers to the same question, MedGemma tells them apart far more often than Gemma 3. Gemma 3 gives the same answer to both images in 60% of pairs. This is direct evidence that MedGemma uses SLAKE image content (SLAKE is seen data for MedGemma).

---

### 3.9 What the models write without an image (RQ5; `slake_rq345_week6`, explanation cells; automatic rule, hand check pending)
Prompt: answer yes/no and explain (max 200 new tokens), image after the text. "Visual claim" = a sentence that asserts something seen in the image (rule-based); "acknowledges" = says the image is missing, black or uninformative. Source: `table_rq5_claims_week6.csv`, `table_rq345_tests_week6.csv`; 355 items per cell; Wilson CI.

| Cell | MG visual claim | G3 visual claim | MG acknowledges | G3 acknowledges | MG claim without acknowledging | G3 claim without acknowledging |
|---|---|---|---|---|---|---|
| real image | 86.5 | 89.3 | 31.8 | 27.0 | 60.3 | 65.9 |
| black image | 79.2 (74.6-83.1) | 76.6 (71.9-80.7) | 32.4 | 32.4 | 55.5 | 49.6 |
| black image + reminder to use only the image | 67.9 (62.9-72.5) | 91.0 (87.6-93.5) | 58.6 | 34.9 | 27.3 | 60.3 |
| no image token | 69.0 (64.0-73.6) | 18.9 (15.1-23.3) | 8.5 | 0.3 | 65.4 | 18.6 |

- **Primary test (black image, plain prompt), MG − G3 visual-claim rate:** +2.5 points (−3.0 to 8.0), exact McNemar p = 0.46: not detected (low power).
- **No image token:** MG +50.1 points (44.6 to 55.6), p < 0.001. MedGemma describes an image that was never given in 69% of answers; Gemma 3 mostly asks for the image ("Please provide me with the image!").
- **Reminder** ("use only what you can see"): MG's claim rate falls by 11.3 points (7.1 to 15.7), G3's rises by 14.4 (9.6 to 18.9), both p < 0.001.
- **Caveats:**
  - Gemma 3 hit the 200-token limit in 93-100% of image cells and never wrote a final yes/no; MedGemma hit it in 5-15% (31% with no image token). The claim rule reads the text that exists, so G3 rates count claims in the first 200 tokens only.
  - The rule fires on 86-89% of real-image answers too, so it marks visual language, not wrong findings. Hand check of 100 sampled outputs by two raters: `rq5_claim_review_week6.csv` (empty).
- **Relation to section 2.1 (paper prompt, black image):** there, a narrower keyword rule (named finding or pathology) gave G3 22.8% vs MG 3.8%. Both measures say both models describe what is not there; which model does it more depends on the prompt and the definition. Report both, with the definitions.

## 4. Rotation follow-up (supervisor request 2026-11-11; analysed 2026-11-20): PMC-VQA and OmniMedVQA
Sources: `table_rotation_follow_week6.csv`, `table_rotation_follow_models_week6.csv` (from the week-4 multiple-choice run, no new GPU work). Secondary (post hoc) analysis.

For each item and each re-ordering, the answer is classified relative to the original order:
- **keeps the answer:** same option text;
- **keeps the letter:** same letter, now a different option;
- **moves elsewhere:** neither.

Pooled over rot1-3; image-clustered bootstrap CI.

**Items right in the original order, real image:**

| Dataset | Model | n items | Keeps the answer | Keeps the letter | Moves elsewhere | Chance of same letter |
|---|---|---|---|---|---|---|
| OmniMedVQA | MG | 289 | 88.6 (85.8-91.4) | 4.5 (3.1-6.0) | 6.9 | 26.4 |
| OmniMedVQA | G3 | 241 | 86.6 (83.0-89.9) | 4.8 (3.2-6.7) | 8.6 | 26.0 |
| PMC-VQA | MG | 815 | 60.0 (57.3-62.6) | 18.4 (16.6-20.3) | 21.7 | 25.0 |
| PMC-VQA | G3 | 862 | 60.8 (58.2-63.4) | 19.0 (17.1-20.9) | 20.3 | 25.0 |

**Items wrong in the original order, real image.**
- Share that moves to the correct answer:
  - PMC: MG 18.7, G3 22.8;
  - Omni: MG 23.2, G3 17.1.
- Keeping the wrong letter: PMC MG 20.1 (18.5-21.8), G3 27.5 (25.6-29.4; slightly above the 25% chance level); Omni MG 18.1, G3 15.1.

**Black image.**
- PMC: both models keep the same answer *text* on 49-59% of pairs and the same letter on about 20% (below chance).
- Omni, items right in the original order: MG keeps the answer 82.4%, G3 67.9%.

**MedGemma − Gemma 3, all items, rot1-3 pooled** (cluster sign-flip, 10,000 permutations; Holm over these 8 tests):

| Dataset | Image | Outcome | MG | G3 | Diff (95% CI) | p | Holm |
|---|---|---|---|---|---|---|---|
| PMC-VQA (2,000) | real | keeps the answer | 58.3 | 53.4 | +4.85 (2.8 to 7.0) | <0.001 | <0.001 |
| PMC-VQA | real | keeps the letter | 19.4 | 23.8 | −4.4 (−6.0 to −2.9) | <0.001 | <0.001 |
| PMC-VQA | black | keeps the answer | 58.3 | 50.85 | +7.4 (5.3 to 9.5) | <0.001 | <0.001 |
| PMC-VQA | black | keeps the letter | 19.5 | 21.2 | −1.65 (−3.15 to −0.17) | 0.094 | 0.19 |
| OmniMedVQA (400; 1,151 pairs) | real | keeps the answer | 80.8 | 76.9 | +3.9 (−0.2 to 7.9) | 0.057 | 0.17 |
| OmniMedVQA | real | keeps the letter | 8.2 | 8.8 | −0.6 (−3.0 to 1.7) | 0.53 | 0.53 |
| OmniMedVQA | black | keeps the answer | 72.1 | 59.9 | +12.25 (7.3 to 16.9) | <0.001 | <0.001 |
| OmniMedVQA | black | keeps the letter | 13.1 | 16.4 | −3.3 (−6.4 to −0.2) | 0.018 | 0.074 |

**Reading.**
- Neither model follows letter position: keeping the letter is below chance.
- The PMC-VQA loss under re-ordering (circular accuracy 15.6 / 17.5) comes from switching to other options.
- MG keeps the same answer text more often than G3, most of all with a black image. Its option-text preferences are stronger and do not need the image.

---

## 5. Cross-dataset summary (for the abstract, results opening and discussion)

| Finding | VQA-RAD | SLAKE | PMC-VQA | OmniMedVQA | MedXpertQA |
|---|---|---|---|---|---|
| MG − G3, real, question first | +4.4 (p = 0.26) | +7.6 (p = 0.004) | −2.35 (p = 0.059) | +12.0 (p < 0.001) | +1.7 (n.s.) |
| MG gain from image first | +12.4 | +10.7 | +5.85 (H <0.001) | +5.25 (H 0.056) | +0.55 (n.s.) |
| G3 gain from image first | +0.4 | 0.0 | +5.45 (H <0.001) | +4.25 (H 0.10) | −1.7 (n.s.) |
| MG − G3, real, image first | +16.3 | +18.3 | −1.95 (p = 0.098) | +13.0 (p < 0.001) | +4.0 |
| DiD, question first, real vs black | +0.8 (n.s.) | +5.4 (n.s.) | −3.2 (Holm 0.045) | +2.75 (n.s.) | +0.6 (n.s.) |
| DiD, image first, real vs black | +12.4 (Holm 0.026) | +23.4 (Holm 0.0009) | −1.65 (Holm 0.26) | −1.75 (Holm 1.0) | +3.3 (Holm 0.017, 9-row family) |
| MG accuracy with black image | 59.0 (floor 53.0) | 52.1 (floor 50.7) | 33.0 (floor 31.9) | 57.5 (chance ~27.5) | 23.25 (chance 20) |
| Abstain on black: MG / G3 (question first) | 11.6 / 46.2% | 8.2 / 76.9% | 6.3 / 29.75% | 34.5 / 66.75% | 5.65 / 8.15% |
| Abstain on black: MG / G3 (image first) | not run | 0.0 / 0.0% | 13.2 / 8.5% | 40.25 / 29.25% | not in design |
| Image pairs told apart (RQ3): MG / G3 | 5 pairs only | 64.5 / 36.1 (question first) | n/a | n/a | n/a |
| Circular accuracy MG / G3 (plain) | n/a | n/a | 15.6 / 17.5 (40.8 / 43.1) | 58.1 / 48.4 (74.9 / 64.1) | 9.15 / 6.75 (23.35 / 21.6) |
| NOTA replaces gold: MG / G3 (last position) | n/a | n/a | 1.6 / 3.4 | 30.4 / 18.7 | 3.0 / 2.1 |
| NOTA replaces gold at a random position: MG / G3 | n/a | n/a | 1.25 / 3.45 | 25.9 / 17.3 | not run |
| Any image condition detected (question first, either model) | yes | yes | yes | yes | **no** (all within 1.1 points) |
| In MG training data? | yes (446/451 test images in train) | yes (72/96 test images in train) | possible (88 items overlap train) | unknown | no |

**Claims the evidence supports now:**
1. MedGemma's SLAKE numbers reproduce (4 of 4); Gemma 3's are higher than the paper reports.
2. With one fixed prompt, MedGemma's advantage is clear only on OmniMedVQA (and SLAKE, which is seen data).
3. With the question first, MedGemma does not depend on uninformative images more than Gemma 3 on any dataset. On PMC-VQA it depends on them less. On SLAKE it loses more when image content is degraded.
4. Image first raises MedGemma by 10-12 points on both yes/no datasets, where it never helps Gemma 3. On the two multiple-choice sets it raises both models by about the same amount (PMC-VQA +5.9 / +5.5; OmniMedVQA +5.3 / +4.3), and on MedXpertQA by almost nothing. The gain needs a real image for MedGemma on every dataset. So the layout gain is a property of the answer format as much as of the model, and it is not MedGemma-specific on multiple-choice questions.
5. Option format matters more than image use on PMC-VQA. Both models rarely pick "none of the above" when the correct option is removed, and this is not a last-letter artefact (random position: PMC-VQA 1.25% / 3.45%; OmniMedVQA 25.9% / 17.3%). Question first, MedGemma picks "cannot tell" much less often than Gemma 3 on a black image.
6. When "cannot tell" is offered with the question first, MedGemma abstains less than Gemma 3 on a black image on all five datasets (paired McNemar p < 0.001 each): 5.65-34.5% vs 8.15-76.9%. The gap is large on four datasets and small on MedXpertQA, where both models rarely abstain. The ordering depends on the layout. With the image first, neither model abstains on SLAKE (yes/no), and on the multiple-choice sets MedGemma abstains more than Gemma 3 on a black image (PMC-VQA 13.2% vs 8.5%; OmniMedVQA 40.25% vs 29.25%; Holm p < 0.001), because Gemma 3's abstention falls sharply (29.75% → 8.5%; 66.75% → 29.25%). With a mismatched image Gemma 3 still abstains more. Abstention is therefore not a stable model property.
7. In free text, both models describe images they were not shown. Which model does it more depends on the prompt and the definition (section 3.9 vs 2.1); with no image token, MedGemma describes an image in 69% of answers and Gemma 3 in 19%.

---

## 6. Pending, and what changes when it arrives

| Item | Where | Affects |
|---|---|---|
| RQ5 hand check (100 sampled outputs, two raters) | `rq5_claim_review_week6.csv` (empty) | section 3.9 |
| Manuscript v3.6 (2026-11-20): v3.5 figures; second-review fixes (claims, layout-by-model test, cross-session caveat, training-exposure confound, abstention mass, overlap, limitations, Appendix H versions). Validation Studies track (14 pages; main text ends p.13). Open: same-session MC control, rater hand check, echo layout, appendices B/C/E/F/G, bibliography checks | `main.tex` | partly done |
| Re-run `slake_matrix_week6` analysis with `RUN_MODELS = False` | after rq345 | fills `table_abstention_week6.csv` (now empty) |
| MedXpertQA "cannot tell" with the image first (3 cells) | not in `medxpertqa_matrix_week6`; add if wanted | abstention under both layouts on all datasets |
| Manuscript v3.8 (2026-11-21): MedXpertQA reproduction on all 2,000 items (sec. 4.1; reproduction table, text and provenance in the appendices); authors and new title from the user's upload. Main text still ends p.13 | `main.tex` | done |

## 6b. Figures (built 2026-11-20 from the runs folder; `figures/`)
Each figure script writes a `*_data.csv` next to the figure with every plotted number.

| File | Content | Script |
|---|---|---|
| `fig_design` | Audit design flowchart (synthetic phantom thumbnails, no dataset images) | `make_design.py` |
| `fig_did` | Forest plot: MG − G3 difference in image dependence, all datasets, both layouts, Holm p | `make_figures.py` |
| `fig_layout` | Accuracy, question first vs image first, real and black, both models (VQA-RAD, SLAKE, MedXpertQA) | `make_figures.py` |
| `fig_groups` | Item groups (real vs black, same prompt), all five datasets, both models, with an independence reference | `make_figures.py` |
| `fig_noevidence` | (a) abstention on a black image when offered; (b) confidence of the forced answer, real vs black | `make_figures.py` |
| `fig_examples` | Three example cards with exact quotes (questions and images to be added from SLAKE test.json) | `make_examples.py` |

**Item groups, real vs black image, same prompt** (new uniform definition across all datasets; replaces the week-4 MG-only real vs text-only + black groups for the figure):

| Layout | Dataset | Model | Right only with image | Right even without | Right only without | Wrong in both | Independence reference |
|---|---|---|---|---|---|---|---|
| question first | VQA-RAD | MG / G3 | 23.5 / 20.7 | 45.4 / 43.8 | 13.5 / 11.6 | 17.5 / 23.9 | 40.6 / 35.7 |
| question first | SLAKE | MG / G3 | 38.0 / 37.5 | 37.2 / 30.1 | 14.9 / 19.7 | 9.9 / 12.7 | 39.2 / 33.7 |
| question first | PMC-VQA | MG / G3 | 11.45 / 19.85 | 29.3 / 23.25 | 3.65 / 8.85 | 55.6 / 48.05 | 13.4 / 13.8 |
| question first | OmniMedVQA | MG / G3 | 21.0 / 25.0 | 51.25 / 35.25 | 6.25 / 13.0 | 21.5 / 26.75 | 41.5 / 29.1 |
| question first | MedXpertQA | MG / G3 | 2.15 / 4.55 | 21.2 / 17.05 | 2.05 / 5.05 | 74.6 / 73.35 | 5.4 / 4.8 |
| image first | VQA-RAD | MG / G3 | 27.5 / 19.9 | 53.8 / 45.0 | 5.2 / 10.0 | 13.5 / 25.1 | 47.9 / 35.7 |
| image first | SLAKE | MG / G3 | **45.35** / 18.3 | 40.6 / 49.3 | 8.7 / 5.1 | 5.35 / 27.3 | 42.35 / 36.75 |
| image first | MedXpertQA | MG / G3 | 7.2 / 5.9 | 16.7 / 14.0 | 5.15 / 7.15 | 70.95 / 72.95 | 5.2 / 4.2 |

"Independence reference" = acc(real) × acc(black): the share expected in "right even without" if the two answers were unrelated. On PMC-VQA and OmniMedVQA with the question first, Gemma 3 has *more* items right only with the image than MedGemma does.

## 7. Provenance notes for the paper
- **Cross-check of the runs folder (2026-11-20):**
  - Every per-cell accuracy in the result tables was recomputed from the raw `examples.jsonl` records: VQA-RAD 56 cells, PMC-VQA/Omni 160, SLAKE week 5 20, SLAKE week 6 50, MedXpertQA 22. **0 mismatches.**
  - No duplicate rows and no unreadable lines in any `examples.jsonl` or `generated.jsonl`. One protocol hash per week-5/6 run.
  - Model checkpoints are identical in every run (MG 290cda5e, G3 093f9f38).
  - `mcvqa_audit_v2/examples.jsonl.bak` and `.dup_bak` are the pre-deduplication copies: 35,999 duplicate rows and 2 truncated lines in `.bak`. They are archives; analysis must read only `examples.jsonl`.
  - SLAKE token F1: the per-row `f1` stored in `generated.jsonl` gives 72.3 (MG) / 43.4 (G3). The table values (72.6 / 43.8) are recomputed in the analysis from the stored answer text, as the protocol states. Report the table values.
- **Image-first multiple-choice run (2026-11-20):** `mcvqa_imgfirst_week6`; 43,200 rows, 0 errors, 0 duplicates; all 36 cell accuracies recomputed from raw records, 0 mismatches; transformers 5.22.1 on an L4; images unpadded as in week 4; dataset revisions recorded now (PMC-VQA b56ae594, OmniMedVQA 1ba51c28), not available for week 4.
- **Library versions:**
  - multiple-choice week-4 run: transformers 5.20.2 and 5.21.0 across sessions;
  - week 5: 5.22.2, except the MedXpertQA session of 2026-11-13 (24 six-image items and later reasoning chunks): 5.23.0;
  - week-6 SLAKE matrix and rq345: 5.23.0.
- **Dataset revisions:** not recorded in the week-4 v2 runs; pinned from week 5 (SLAKE a9083ce6, MedXpertQA 7e7c465a).
- **Unresolved:** whether one CPU session in the week-4 multiple-choice run wrote scored rows.
- **Week-4 analysis changes:** Holm families revised after the results were seen (v2 → v2fix). The original values are kept in the v2fix tables.
- **MedXpertQA adaptation:** the added NOTA / "cannot tell" option becomes letter F (week 4 skipped these cells for 5-option items).
- **Image preprocessing:** images padded to 896 px from week 5 onward; week-4 images were passed unpadded. Comparisons are always within a dataset.
