# Datasets

All six test sets are public and are loaded from Hugging Face by the notebooks. Nothing from them is stored in this
repository except item ids, question text and answers inside the small samples in [`../examples/`](../examples/).
Please follow each dataset's own license and terms.

| Dataset | Hugging Face id | Revision | Population used (n) | Format | Relation to MedGemma's training data |
|---|---|---|---|---|---|
| VQA-RAD | `flaviagiammarino/vqa-rad` | not recorded (official split) | all closed questions of the official test split (251) | yes/no | in training (re-split); 446 of 451 test questions have an image also in the official train split |
| SLAKE-En | `BoKelvin/SLAKE` | `a9083ce6` | yes/no questions of the English test split (355); all 1,061 English test questions for the reproduction | yes/no | in training; 72 of 96 test images (by path) also in train |
| PMC-VQA | `xmcmic/PMC-VQA` | `b56ae594` (image-first runs) | full `test_clean` (2,000) | 4 options | images from PMC figures (MedGemma trained on PMC-OA); 88 items share a Q-A pair with train |
| OmniMedVQA | `foreverbeliever/OmniMedVQA` | `1ba51c28` (image-first runs) | stratified subset of the open-access part, 42 sources (400) | 2 to 4 options | unknown |
| PathVQA | `flaviagiammarino/path-vqa` | `16858328` | all yes/no questions of the test split (3,362; 839 images) | yes/no | removed from MedGemma's training data; 152 test items have an exact or near-duplicate image in train/validation |
| MedXpertQA-MM | `TsinghuaC3I/MedXpertQA` | `7e7c465a` | full multimodal test set (2,000) | 5 options | out of distribution in the MedGemma report |

Exclusions and overlap rules are in the paper, Appendix F. In short:

- **VQA-RAD:** the 200 open-ended test questions are excluded (first-token scoring needs a fixed answer set).
- **SLAKE:** the audit uses the 355 yes/no questions; the other 706 English test questions enter only the reproduction.
- **PathVQA:** the 3,357 open-ended test questions are excluded; the report-protocol run uses a seeded sample of 500 yes/no items.
- **OmniMedVQA:** 41 two-option items cannot have an option dropped or the gold option replaced (those cells use 359 items);
  circular accuracy uses the 351 four-option items.
- **Overlap** with training data is flagged and reported separately; overlapping items are not removed.

Manifests (item lists with image hashes) are written by the notebooks to `<DRIVE_FOLDER>/manifests/`; their SHA-256 is recorded in
each run's provenance (`manifest_sha256` in [`../logs/runs/`](../logs/runs/)).
