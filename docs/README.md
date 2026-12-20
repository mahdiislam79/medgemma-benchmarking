# Documentation

| File | Read it to |
|---|---|
| [`REPRODUCE.md`](REPRODUCE.md) | re-run the models: setup, order of notebooks, checks that a re-run matches |
| [`RESULTS_MAP.md`](RESULTS_MAP.md) | find the file behind any table, figure or number in the paper |
| [`FIGURES.md`](FIGURES.md) | redraw the figures |
| [`DATA.md`](DATA.md) | see the datasets, revisions, populations, exclusions and training-data overlap |
| [`CODE_REFERENCE.md`](CODE_REFERENCE.md) | look up any function in `src/` |
| [`CODE_MAP.csv`](CODE_MAP.csv) | map a file name in the paper's provenance or in older commits to its current path |
| `development_history/` | internal notes written during the study (week-by-week handoffs, the old run registry). Not needed to use or check the code. |

Published reference numbers used for the reproduction (MedGemma report, Nature Medicine, doi 10.1038/s41591-026-04626-w):

| Benchmark | MedGemma 4B | Gemma 3 4B | Source in the report |
|---|---|---|---|
| SLAKE English closed-ended accuracy | 87.6 | 53.0 | Extended Data Table 2 |
| SLAKE token F1 | 72.3 | 40.2 | MedGemma report |
| MedXpertQA multimodal | 24.4 | 22.3 | Table 2 |
