# Code reference: `src/`

Every public function and class in the helper modules, with the first line of its docstring.
Generated from the source by `ast`; functions without a docstring are marked *(no docstring)*. The notebooks import these
modules by name (`from exp_utils import ...`), so the file names are kept as they were when the runs were recorded.

## `exp_utils.py`

Core yes/no audit: image perturbations, prompts, cell grid, first-token scoring, per-row logger. Used by: every notebook. 33 public functions/classes, 33 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `perturb_image` | 22 | Image to show for a condition. 'noimage' returns None (no image given to the model at all). |
| `cell_id` | 69 | Build the yes/no cell name 'img=<image>/q=<question>/p=<prompt>'. |
| `parse_cell` | 73 | Split a yes/no cell name into (image, question, prompt). |
| `build_cells` | 80 | One-factor-at-a-time design. q = question shown: orig / wrong (another item's) / none (hidden). |
| `experiment_of` | 92 | Name the experiment family (E1 image, E2 question, E3 joint, E4 prompt) that a yes/no cell belongs to. |
| `now` | 101 | Current local time as 'YYYY-MM-DD HH:MM:SS' (used in logs and provenance). |
| `RunLog` (class) | 124 | One run = one folder  <base_dir>/runs/<run_name>/  with |
| `load_examples` | 161 | Read a run's examples.jsonl into a DataFrame with a boolean 'correct' column. |
| `diary_add` | 167 | Append one entry to <base_dir>/DIARY.md (the lab notebook across all experiments). |
| `wilson` | 181 | Wilson score interval (lo, hi) for k successes out of n at the given z (default 95%). |
| `mcnemar` | 189 | Exact McNemar on two paired boolean arrays. Returns (only_a_right, only_b_right, p). |
| `floor_of` | 195 | Accuracy of always giving the most common correct answer (works for yes/no and for letters). |
| `cell_table` | 201 | Accuracy, Wilson CI and answer shares for every (model, cell) of one split. |
| `compare_to_baseline` | 212 | Every cell against the baseline cell, paired by item: accuracy change, McNemar p, and flip rate |
| `exposure_table` | 231 | Accuracy on test items whose near-duplicate is in the training split ('exposed') vs not. |
| `format_example` | 241 | Format one recorded row (question shown, gold, prediction, confidence) for printing. |
| `print_examples` | 249 | Print up to n seeded example rows of one cell, optionally only one model or only wrong answers. |
| `print_flips` | 257 | Items where the answer differs between two cells, side by side. |
| `gallery` | 270 | Rows = items, columns = cells. image_fn(item_id, cell) -> PIL image or None (no image). |
| `build_scorer` | 291 | score(image_or_None, system_or_None, text, options) -> dict(probs, mass, top5, margin) |
| `generate_text` | 317 | Greedy-generate text for one input (system message, text, optional image before or after the text). |
| `run_cells` | 329 | Run every (item x cell) not yet logged. `items` = list of dicts with item_id, split, question, gold, exposed. |
| `default_body` | 371 | Short text body (gold, prediction, confidence, correct) used under example images in galleries. |
| `show_item` | 384 | One big figure for one item: the question at the top, then one column per cell with the exact image the model saw |
| `show_cards` | 401 | Grid of cards for one cell: each card = image, question above it, expected/predicted/correct below it. |
| `show_flips_cards` | 419 | Items whose answer differs between two cells, each shown as one figure with both cells side by side. |
| `show_reasons` | 430 | rs: DataFrame with item_id, img (condition), question, gold, output (+ optional correct, parsed, options). |
| `is_done` | 142 | True if this (model, item, cell) row is already in the log (used to skip finished work on restart). |
| `write` | 145 | Append one row to examples.jsonl, flush it, and mark it done. |
| `write_failure` | 150 | A (model, item, cell) that raised an error. Kept in failures.jsonl so the completion matrix can show it as 'failed'. |
| `close` | 154 | Close the log file. |
| `load` | 157 | Read this run's examples.jsonl (see load_examples). |
| `score` | 301 | First-token scoring: next-token probabilities after the prompt, renormalized over the valid answers. |

## `mc_utils.py`

Multiple-choice audit: option transforms (rotate, reverse, shuffle, drop, NOTA, 'cannot tell'), prompts, runner, tables. Used by: PMC-VQA, OmniMedVQA, MedXpertQA notebooks. 22 public functions/classes, 22 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `get_prompt` | 35 | Return the multiple-choice prompt template with id p (base prompts first, then extra prompts). |
| `transform_options` | 45 | options: list of texts in original order. Returns dict(shown=[(text, orig_idx)], gold_pos) or None if not applicable. |
| `cell_id` | 84 | Build the multiple-choice cell name 'img=../q=../o=../p=..'. |
| `parse_cell` | 87 | Split a multiple-choice cell name into (image, question, options, prompt). |
| `stage_cells` | 111 | List the cell names of the given design stages in order, without duplicates. |
| `experiment_of` | 120 | Name the experiment family (A image, B question, C options, D prompt, E image first) of a multiple-choice cell. |
| `holm_family_of` | 129 | week-4: Holm families that match the proposal's experiments. Use ONLY for multiple-comparison correction |
| `target_of` | 143 | What 'correct' means in a cell: the original gold, a NEW gold (nota_gold: 'None of the above' is now right), or an abstention option was offered. |
| `run_mc_cells` | 149 | items: dicts with item_id, dataset, question, options (list), gold_idx, meta (dict), exposed. |
| `load_mc` | 200 | Read a multiple-choice run's examples.jsonl, with boolean 'correct', dropping rows marked not applicable. |
| `mc_cell_table` | 210 | Accuracy, Wilson CI and letter shares (predicted and gold) per dataset and cell. |
| `mc_compare` | 224 | Paired comparison of every cell with the baseline cell on the same items (accuracy change, discordant counts, McNemar). |
| `stability_table` | 241 | Same options in different orders. consistent = chose the same option text every time. |
| `letter_bias` | 256 | Share of each predicted letter next to the share of each gold letter, per dataset, for one cell. |
| `item_groups` | 263 | One row per item; boolean columns per condition, then behaviour group. |
| `breakdown` | 283 | Accuracy by a metadata column (modality, question type...) for several cells side by side. |
| `format_mc` | 290 | Format one multiple-choice row (question, options with gold and model marks, confidence) for printing. |
| `print_mc` | 297 | Print up to n seeded example rows of one multiple-choice cell. |
| `print_mc_flips` | 304 | Print items whose chosen option (by original option index) differs between two cells. |
| `parse_reason_answer` | 317 | Extract the last 'Answer: X' letter from a free-text reasoning answer, or None if absent or out of range. |
| `mc_body` | 324 | Short text body (options with gold and model marks, confidence) used under example images in galleries. |
| `grp` | 272 | Assign an item to its group by correctness with the real image, with no image and with a black image. |

## `audit_utils.py`

Reproducibility and completeness: completion matrix, provenance, protocol hashes, record checks. Used by: every notebook that writes a run. 20 public functions/classes, 20 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `build_manifest` | 21 | One row per source item (eligible AND excluded). exclusions: {item_id: reason}. Lists/dicts become JSON strings. |
| `save_manifest` | 36 | Writes <base_dir>/manifests/<name>.csv and returns (path, sha256). Put the sha256 in config.json so a run is tied to its manifest. |
| `exclusion_summary` | 42 | Counts of eligible items and of every exclusion reason (optionally by a column such as split or dataset). |
| `completion_matrix` | 48 | Expected = models x eligible items x cells. Status per cell of the grid: |
| `completion_summary` | 67 | Count completed, inapplicable, failed and pending rows of a completion matrix per (model, cell), with a complete? flag. |
| `parse_yesno` | 77 | First word decides: yes / no / cannot. Anything else -> None (counted as unparsed, never silently dropped). |
| `parse_letter` | 84 | Option letter from a short generated answer: '(B)', 'B.', 'B', 'Answer: B', 'The answer is B'. None if no valid letter. |
| `run_generated` | 92 | Greedy generation (do_sample=False) for each (item, cell), resumable. Writes one row per pass to `path` (jsonl) and errors to path+'.failures'. |
| `forced_vs_generated` | 121 | forced = examples dataframe (model, item_id, cell, pred, gold, correct); gen = generated.jsonl dataframe. |
| `holm_adjust` | 138 | Holm step-down adjusted p-values (same order as input). |
| `cluster_boot_diff` | 145 | Paired difference in accuracy (b - a) with a cluster bootstrap: whole clusters (images / patients) are resampled together. |
| `compare_clustered` | 155 | Every cell vs the baseline cell, paired by item, per group in `by` (e.g. ('model',) or ('model','dataset')). |
| `balanced_metrics` | 187 | Yes/no: prevalence, sensitivity, specificity, balanced accuracy, yes-rate. Every item is counted: an answer that is neither |
| `coverage_table` | 201 | How much of each cell is a usable, in-format answer. mass = share of next-token probability on the option tokens; |
| `sha256_pixels` | 211 | Hash of the decoded pixels (stable across re-encoding of the same file). |
| `dhash` | 215 | 64-bit difference hash: robust to resizing / light compression, so near-duplicates get a small Hamming distance. Returns int. |
| `overlap_audit` | 226 | For each test image: nearest training image by dhash Hamming distance. exact = distance 0 (same hash), near = distance <= `near`. |
| `rendered_prompts_hash` | 235 | rendered: {prompt_id: fully rendered text for a fixed dummy question (+ system prompt)}. Returns a short stable hash. |
| `provenance` | 239 | Checkpoint commit hashes (from the Hub), library versions, GPU, time. Save it next to the run: it is what 'checkpoint revision' means. |
| `save_json` | 251 | Write obj as indented JSON to path (creating the folder) and return the path. |

## `week4_utils.py`

Analyses on recorded runs: paired tests, image-clustered bootstrap, DiD, Holm, calibration, exposure. Used by: analysis notebooks and later runs. 18 public functions/classes, 18 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `read_jsonl_robust` | 37 | Reads a jsonl file line by line; corrupt lines (e.g. from a Colab disconnect) are counted, not fatal. Returns (DataFrame, n_bad_lines). |
| `session_versions` | 49 | Every session recorded in config.json, and whether library versions / GPU changed during the run. |
| `dup_determinism` | 66 | Same (model, item, cell) scored twice (in two Colab sessions): are the results identical? |
| `audit_rows` | 94 | Row-level audit. expected_fn(row_dict) -> (expected_prompt_text, expected_image_from). |
| `manifest_check` | 116 | Is the item list rebuilt today the same as the one the run used? |
| `provenance_check` | 137 | Compares today's Hub commit hash of each checkpoint (and dataset repo) with the hash recorded in provenance.json. |
| `cluster_signflip_p` | 159 | Two-sided paired permutation test that respects clustering: the per-cluster sums of the item differences d |
| `pooled_contrast` | 173 | Baseline vs the MEAN over several cells (e.g. mismatch, mismatch2, mismatch3), paired by item. |
| `revised_family` | 193 | Revised Holm family: the single-cell contrasts in keep_cells (from compare_clustered, McNemar p) plus the pooled |
| `model_gap` | 210 | Paired model comparison on the same items, per cell: models[0] minus models[1] (points), cluster CI, exact McNemar. |
| `image_dependence_did` | 228 | Does models[0] depend on the image MORE than models[1]? Per item: image gap = correct(real) - mean correct(other_cells), |
| `circular_eval` | 253 | Circular evaluation: an item counts as correct only if it is correct under EVERY option order in `cells` |
| `abstention_table` | 269 | Cells that offer an abstention option ('Cannot' / 'I cannot tell from the image'). |
| `risk_coverage` | 284 | Selective answering by confidence: keep the most confident X% of items and report accuracy (risk = 1 - accuracy). |
| `calibration_table` | 296 | Top-label calibration of the normalised first-token score: Brier = mean (conf - correct)^2; ECE with equal-width bins. |
| `source_balanced` | 314 | Pooled accuracy vs source-balanced accuracy (plain mean over source datasets, so big sources do not dominate). |
| `subgroup_gap` | 325 | Image gap (real minus other cell, e.g. black) within each value of a metadata column (modality, question type, source), |
| `natural_pairs` | 342 | VQA-RAD yes/no: CANDIDATE natural pairs = same normalised question text, opposite gold answers, different images. |

## `repro_utils.py`

Reproduction helpers for SLAKE and MedXpertQA: dataset loaders, report-protocol prompts, answer parsing, SLAKE metrics. Used by: reproduction and later SLAKE/MedXpertQA notebooks. 59 public functions/classes, 59 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `protocol_hash` | 27 | Short hash of everything that defines the protocol (prompts, cells, settings). Stored in config.json and in every row. |
| `assert_same_protocol` | 32 | A run folder belongs to ONE protocol. If config.json holds another protocol hash, stop: use a new RUN_NAME instead. |
| `is_medgemma` | 42 | True if the model name is a MedGemma checkpoint (used to choose model-specific prompt details). |
| `system_for` | 46 | MedGemma paper, Table A7: the system message is prepended for all models EXCEPT the medical ones (MedGemma). |
| `pad_square` | 51 | Pad to a square (centred, black border) and resize to size x size. The paper pads and resizes to 896 x 896; |
| `ZipImages` (class) | 60 | Reads images straight from a downloaded zip. get('xmlab1/source.jpg') or get('MM-0-a.jpeg') finds the member by its tail. |
| `shown_images` | 87 | The images the model sees in a condition. real / black / white / noise / blur / shuffle / hflip act on every image; |
| `figure_labels` | 97 | Labels 'Figure A', 'Figure B', ... for the images of a multi-image MedXpertQA item (None if unlabelled). |
| `build_content` | 102 | Image part of the user turn: [label_i, image_i, ...]. Kept under the old notebook's name. |
| `build_messages` | 111 | Chat messages. layout='imgfirst': images (with optional 'Figure A' labels) then the text; 'qfirst': text then images. |
| `render_messages` | 119 | Readable version of the messages (images as <IMAGE>) for logs and for the prompt hash. |
| `build_scorer_msgs` | 128 | score(messages, options) -> dict(probs, mass, top5). Same maths as exp_utils.build_scorer, but takes ready-made messages. |
| `build_generator` | 149 | generate(messages, max_new_tokens) -> dict(text, n_new_tokens, ended, hit_limit, n_input_tokens). Greedy. |
| `parse_final_answer` | 175 | Text after the LAST 'Final Answer:' up to the end of that line, without wrapping markdown/quotes. None if absent. |
| `last_line` | 183 | Last non-empty line of a generated text. |
| `extract_answer` | 188 | Primary rule (fixed before any result was seen): the 'Final Answer:' text if present, otherwise the last non-empty line. |
| `parse_final_letter` | 196 | Letter after 'Final Answer:' e.g. '(C)', 'C', 'C.', '**(C)**'. Returns (letter or None, source). |
| `lenient_letter` | 204 | Fallback used only as a sensitivity check: the last '(X)' or 'answer is X' in the whole text. |
| `normalize_answer` | 212 | lowercase, punctuation -> space, drop articles, collapse spaces (SQuAD-style). |
| `tokens` | 219 | Normalized answer split into word tokens (lower case, punctuation and articles removed). |
| `sp_tokens` | 223 | Token function for the paper's 'tokenized F1': the model's own SentencePiece tokenizer applied to the normalised answer |
| `token_f1` | 233 | Token-level F1 between a predicted and a gold answer (Med-Gemini SLAKE metric). |
| `token_recall` | 243 | Share of gold tokens that appear in the prediction (SLAKE open-question recall). |
| `yesno_word` | 250 | Return 'yes' or 'no' if the normalized answer starts with it, else None. |
| `closed_correct` | 255 | Closed question rule: normalised exact match; for a yes/no gold, the first word yes/no must match. |
| `pick_partners` | 262 | Deterministic partner items for mismatch draws: a DIFFERENT image (image_id), distinct across draws, |
| `r_get` | 283 | Get key k from a dict, or attribute k from any other object. |
| `read_keys` | 288 | Set of (model, item, cell) keys already written to a JSONL file, so finished rows are skipped on restart. |
| `run_ft_cells` | 300 | First-token cells. build_fn(item, cell) -> dict(messages, options, gold, meta) or None if inapplicable. |
| `run_gen_cells` | 323 | Greedy-generation cells, resumable, one JSON line per pass in `path`; errors in path + '.failures'. |
| `load_jsonl` | 358 | Read a JSONL file into a list of dicts, skipping empty or broken lines (empty list if the file is missing). |
| `completion_records` | 372 | One row per (model, item, cell): completed / failed / pending / inapplicable (with reason). |
| `acc_row` | 393 | n, accuracy and Wilson 95% CI of a 0/1 vector, as a dict. |
| `boot_mean_ci` | 399 | Mean with a cluster bootstrap 95% CI (whole clusters resampled). |
| `paired_gap` | 408 | cell_b minus cell_a on the same items (points), cluster bootstrap CI; exact McNemar when the value is 0/1. |
| `model_gap_values` | 430 | models[0] minus models[1] on the same items, per cell (points). McNemar for 0/1 values, cluster sign-flip otherwise. |
| `holm_by_family` | 455 | Holm correction within each pre-declared family. Rows without a family keep p_holm = NaN (not confirmatory). |
| `paper_check` | 462 | The 'reproduced' rule: the paper's number lies inside our 95% CI (same items, paper-style protocol). |
| `hf_dataset_sha` | 470 | Commit hash of a Hugging Face dataset (at an optional revision), recorded in provenance. |
| `load_slake` | 475 | Downloads test.json and imgs.zip at a pinned commit. Returns (english_test_items, ZipImages, sha, raw_counts). |
| `load_medxpertqa` | 516 | Finds MM/test.jsonl and images.zip in the Hub repo (pinned commit). Returns (items, ZipImages, sha, files). |
| `medx_crosscheck_github` | 533 | Compares ids, gold letters, option texts and image names with the authors' GitHub copy. Returns a small report dict. |
| `opts_block` | 546 | Options as 'A. text' lines for a multiple-choice prompt. |
| `summarise_acc` | 551 | acc_row() for every group of df (default: per model and cell), plus optional extra columns. |
| `coverage_ft` | 561 | Per group: item count, mean probability mass on valid answers, share below the off-format threshold, mean confidence and time. |
| `letter_distribution` | 567 | Share of each letter (predicted by default) per model for one cell. |
| `slake_pairs` | 574 | RQ3 natural pairs from the dataset's own (physician-written) labels: two yes/no questions with the SAME normalised question text |
| `pairwise_table` | 592 | Per model x cell: pairwise correctness (both items of a pair right), same-answer rate (the model gives the same answer |
| `pair_level` | 610 | One row per pair and model: both_correct (0/1), for paired model comparisons. |
| `needs_image_rule` | 623 | RQ4 proxy answerability label: True = the question asks about THIS image (organ, position, abnormality, modality, size, ...); |
| `visual_claim_flags` | 639 | RQ5 proxy, sentence level. asserts_visual = some sentence makes a visual claim (a seeing verb + an anatomy/finding word) and does |
| `cohen_kappa` | 648 | Cohen's kappa between two label sequences (agreement of two raters). |
| `member` | 72 | Path inside the zip archive of a file given by its last one or two path parts. |
| `get` | 80 | Load an image from the archive (a copy, so callers can modify it). |
| `sha256` | 83 | SHA-256 of a file inside the archive (recorded in manifests). |
| `score` | 136 | First-token scoring: next-token probabilities after the prompt, renormalized over the valid answers (bfloat16). |
| `generate` | 161 | Greedy generation for one input; returns the new text, its token count and whether it ended before the limit. |
| `tok` | 227 | Tokens of a normalized answer from the Gemma SentencePiece tokenizer (Med-Gemini SLAKE metrics). |
| `ranked` | 271 | Sort key for partner images: partners that share the required attribute (need_same) come first, then partners from the same group. |

## `matrix_utils.py`

Runs the full design on a new dataset without re-scoring any cell already recorded (planning, merging, partners). Used by: SLAKE and MedXpertQA audit notebooks. 16 public functions/classes, 16 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `yn_design_cells` | 21 | The full week-4 VQA-RAD design (E1 image 11, E2 question 2, E3 joint 3, E4 prompts 12) = 28 cells. |
| `mc_design_cells` | 25 | The full week-4 multiple-choice design (stages A-D, 41 cells) + optional E_imgfirst (3 cells). |
| `plan_cells` | 31 | design: list of cells. already: {source_name: set_of_cells}. Returns (to_run, table of where every design cell comes from). |
| `transform_options_w6` | 42 | mc_utils.transform_options, except that `nota` and `idk` are also applied to 5-option items (added option = F). |
| `opts_block_w6` | 52 | Options as 'A. text' lines with letters up to F (MedXpertQA with an added option). |
| `pick_wrong_questions` | 57 | Week-4 rule: another item's question with DIFFERENT text, seeded per item (adding items never changes a draw). |
| `add_mc_fields` | 73 | Week-5 and week-6 first-token rows -> the columns the week-4 MC analysis expects: |
| `add_yn_fields` | 94 | Week-5 / week-6 / rq345 yes/no rows: lower-case answers, abstain flag, q_mode. |
| `cell_table` | 104 | n, accuracy with Wilson CI, chance (multiple choice), coverage (option mass), mean confidence, answer shares. |
| `holm_within` | 119 | Add a Holm-adjusted p-value column, adjusting within each group of group_cols (or over all rows). |
| `rotation_pairs` | 138 | One row per (model, item, order): did the answer follow the option TEXT, stay on the LETTER, both, or neither? |
| `rotation_table` | 155 | For rotated option orders: how often the answer stays on the same letter or follows the same option text, per model, dataset and image. |
| `rotation_model_gap` | 171 | MedGemma minus Gemma 3 difference in one rotation outcome, with an image-clustered bootstrap CI. |
| `item_groups_generic` | 190 | One row per (model, item). Right/wrong with the real image vs right in ANY of the `without_cells`. |
| `item_group_shares` | 202 | Percentage of items in each right/wrong group (real vs control image) per model. |
| `plot_item_groups` | 208 | Horizontal stacked bars of the item-group shares, optionally saved to path. |

## `week7_utils.py`

PathVQA loaders and overlap, layout/echo prompts, cluster sign-flip test, image pairs. Used by: PathVQA, layout and abstention notebooks. 10 public functions/classes, 10 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `interaction_test` | 55 | Per item d = (b1 - a1) - (b2 - a2), e.g. (MedGemma image-first - MedGemma question-first) - (Gemma 3 image-first - Gemma 3 question-first). |
| `signflip_gap` | 68 | b - a on the same items (0/1), with a cluster-bootstrap CI, a cluster sign-flip p and the item-level exact McNemar p next to it. |
| `group_difference_test` | 78 | mean(x / group 1) - mean(x / group 0), where group is constant within a cluster (e.g. seen vs unseen image). |
| `holm` | 103 | Holm-adjusted p-values that ignore NaN entries (NaN stays NaN). |
| `acc_ci` | 110 | n, accuracy and Wilson 95% CI of a 0/1 vector, in percent, as a dict. |
| `bounds_row` | 118 | Upper 95% bound (what the data exclude) and the effect detectable with 80% power at alpha 0.05 (2.8 x SE, SE = CI width / 3.92). |
| `read_cells` | 126 | Stream a (possibly large) examples.jsonl and keep only rows of the given cells. Applicable rows only. |
| `list_sessions` | 146 | Every session recorded in a run's config.json: start time and library versions (one row per session). |
| `report_prompt_labels` | 172 | Keyword rule for one generated answer to a BLACK image (SLAKE, the MedGemma report's prompt, image first). |
| `yn_messages` | 188 | layout 'qfirst': text, image / 'imgfirst': image, text / 'echo': text, image, echo_text (the question repeated after the image). |

## `figures_style.py`

Shared figure style (one colour per model, sizes for the MIDL column). Used by: figure scripts and analysis notebooks. 3 public functions/classes, 3 with a docstring.

| Name | Line | What it does |
|---|---|---|
| `use` | 27 | Latin Modern Roman = the paper's body font (Computer Modern, MIDL/jmlr class), so figure text matches the text. |
| `save` | 53 | Save a figure at the paper's text width as PDF and PNG in out_dir. |
| `fmt_p` | 62 | Format a p-value for figure labels (p<0.001, three decimals below 0.01, else two). |
