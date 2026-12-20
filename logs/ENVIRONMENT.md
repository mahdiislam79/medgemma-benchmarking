# Environment

| | |
|---|---|
| Platform | Google Colab, one GPU per session |
| GPU | NVIDIA L4 for every run except `vqarad_abstain_imgfirst_week7` (Tesla T4); see paper Table S4 and its notes for two sessions that started without a GPU |
| Python | 3.13 |
| Precision, decoding | bfloat16 weights; greedy decoding (`do_sample=False`) |
| Models | `google/medgemma-4b-it` @ `290cda5eeccbee130f987c4ad74a59ae6f196408`; `google/gemma-3-4b-it` @ `093f9f388b31de276ce2de164bdc2081324b9767` |

Library versions by run (from each run's provenance; see `run_index.csv`):

| Runs | `transformers` | `torch` | others |
|---|---|---|---|
| `vqarad_audit_v2`, `mcvqa_audit_v2` | 5.20.2 / 5.21.0 | 2.11.0 | |
| reproduction (week 5) | 5.22.2 (MedXpertQA also 5.23.0) | 2.14.1+cu130 | datasets 4.8.5, numpy 2.4.6, pandas 2.2.3 |
| `slake_matrix_week6`, `medxpertqa_matrix_week6`, `slake_rq345_week6` | 5.23.0 | 2.14.1+cu130 | as above |
| all later runs | 5.22.1 | 2.14.1+cu130 | as above |

Session-level details (start time, GPU, versions of every session) are in `runs/<run_name>.json` under `config.sessions`
or `provenance.versions`. Where a run spans library versions, the paper reports the check that this did not change answers
(Appendix H).
