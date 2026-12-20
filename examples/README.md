# Examples of recorded rows

A few rows from each run, so the record format and the scoring can be seen without the full run files
(the full runs hold about one million rows). Each file is a JSON list of rows exactly as recorded in that run's
`examples.jsonl` (secret-looking fields removed; none were present). Three items per run, real and black image,
both layouts where recorded.

| File | Dataset |
|---|---|
| `vqarad_audit_v2__sample.json` | VQA-RAD (yes/no) |
| `slake_repro_week5__sample.json` | SLAKE (yes/no) |
| `pathvqa_layout_week7__sample.json` | PathVQA (yes/no) |
| `mcvqa_audit_v2__sample.json` | PMC-VQA / OmniMedVQA (multiple choice) |
| `medxpertqa_repro_week5__sample.json` | MedXpertQA (multiple choice, 5 options) |
| `qualitative_examples_v1__sample.json` | Figure 5 run: first-token answers and written explanations |

## Reading a row

| Field | Meaning |
|---|---|
| `model`, `item_id`, `split` | which model answered which test item |
| `cell` | the condition, e.g. `img=black|q=orig|p=imgfirst` (image, question, [options,] prompt; see paper Appendix B) |
| `pred`, `gold`, `correct` | the answer chosen by first-token scoring, the ground truth, and whether they match |
| `probs` | next-token probabilities renormalized over the valid answers (Yes/No/Cannot, or option letters) |
| `conf` | probability of the chosen answer |
| `mass` | probability mass on valid answers before renormalization; below 0.5 the item is flagged off-format |
| `top5` | the five most likely next tokens (raw), to see what the model would have said |
| `layout`, `image_from` | question first or image first; which item the image came from (another item for wrong-image cells) |
| `protocol_hash` | hash of the run's protocol; identical rows come from identical settings |
