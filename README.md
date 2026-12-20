# Does MedGemma See What It Says?

Code, logs and derived results for the MIDL 2027 paper
**"Does MedGemma See What It Says? Auditing Visual Grounding and Reliability in Medical Question Answering"**
(Mahdi Islam, Tania Banerjee, Md Mostafijur Rahman). Paper: *OpenReview link to be added*.

We ask where the visual question answering (VQA) gain of **MedGemma 4B** (`google/medgemma-4b-it`) over its general-domain
base **Gemma 3 4B** (`google/gemma-3-4b-it`) comes from. Both models answer the same items of six medical VQA test sets under the
same image, question, option and prompt-layout interventions, after we reproduce the published MedGemma scores.
The study is **inference only**: no model is trained or fine-tuned.

[![Study design](figures/main/fig1_study_design.png)](figures/main/fig1_study_design.pdf)

## Main findings

| | Finding | Where |
|---|---|---|
| RQ1 | With the question first, replacing the image by a black, white or noise image does not cost MedGemma significantly more accuracy than Gemma 3 on any of the six datasets (DiD −3.2 to +5.4 points). | Fig. 2, Sec. 4.1 |
| RQ2 | A MedGemma-specific gain appears only with the image first and only on VQA-RAD and SLAKE, the two radiology sets in its training data (layout-by-model +11.95 and +10.7 points). On PathVQA, outside its VQA training data, a gain above 2.2 points is excluded (pre-registered test). | Fig. 3, Sec. 4.2 |
| RQ3 | On multiple choice, the prompt layout shifts the answers between following the option order and following the image. | Fig. 4, Sec. 4.3 |
| RQ4 | Both models claim findings that a black image cannot show, with high confidence. With the image first, Gemma 3 does so on 69.8% of VQA-RAD and 95.9% of SLAKE presence questions. | Figs. 5, 6, Sec. 4.4 |

## What is in this repository

| Folder | What it holds |
|---|---|
| [`notebooks/`](notebooks/) | Every notebook that produced a run or an analysis in the paper, in the order the study runs (reproduction → audit → prompt layout → analysis). Each notebook starts with a header cell: purpose, paper section, runs written and read, compute. |
| [`src/`](src/) | Helper modules imported by the notebooks (scoring, image and option interventions, statistics, provenance). Every public function has a docstring; see [`docs/CODE_REFERENCE.md`](docs/CODE_REFERENCE.md). |
| [`scripts/`](scripts/) | Post hoc analyses and the scripts that draw every paper figure. |
| [`results/`](results/) | Derived tables (CSV) behind every number in the paper, grouped by analysis. [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md) links each table and figure of the paper to its CSV, code and run. |
| [`figures/`](figures/) | Every figure in the paper (PDF, with a PNG preview). |
| [`logs/`](logs/) | One row per run (cells, records, library versions, GPU) and one JSON log per run (configuration, provenance, completion). |
| [`examples/`](examples/) | A few recorded rows from each run, so the record format and the scoring can be seen without the full run files. |
| [`docs/`](docs/) | How to reproduce, datasets, figure scripts, code reference, and a map from the old file names to the new ones. |
| [`archive/`](archive/) | Frozen code that produced the first two runs (`vqarad_audit_v2`, `mcvqa_audit_v2`). Never edited. |

## Reproducing the results

There are three levels. Each needs less than the one below it.

| Level | What you check | Needs | Start here |
|---|---|---|---|
| 1. Numbers | Every number in the paper against the derived tables | nothing (CSV files) | [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md) |
| 2. Figures | Redraw the paper figures | Python with pandas and matplotlib, CPU | [`docs/FIGURES.md`](docs/FIGURES.md) |
| 3. Model outputs | Re-score the models on the test sets | Colab GPU (L4 or A100), Hugging Face access to both models | [`docs/REPRODUCE.md`](docs/REPRODUCE.md) |

Level 3 in short: open a notebook in Colab, add `HF_TOKEN` to Colab Secrets, run the setup cell below, set `DRIVE_FOLDER`
in the notebook's settings cell, and run it. Each notebook writes a run folder `runs/<run_name>/` with one record per
model, item and cell (`examples.jsonl`), the configuration, a completion matrix and a provenance file. A finished cell is
never scored twice, so a run can be resumed after a disconnect.

```python
# Setup cell (Colab). Put HF_TOKEN in Colab Secrets first; never paste a token into a notebook.
from google.colab import drive, userdata
import os, sys, subprocess, shutil, glob
drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
REPO = "/content/medgemma-benchmarking"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/mahdiislam79/medgemma-benchmarking.git", REPO], check=True)
DRIVE_FOLDER = "MedGemma/Audit"                       # any Drive folder; run folders go to <DRIVE_FOLDER>/runs/
BASE_DIR = "/content/drive/MyDrive/" + DRIVE_FOLDER
os.makedirs(BASE_DIR, exist_ok=True)
for f in glob.glob(f"{REPO}/src/*.py"):               # the notebooks import the helpers from BASE_DIR
    shutil.copy2(f, BASE_DIR)
sys.path.insert(0, BASE_DIR)
print("code commit:", subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip())
```

## Models and data

| | Hugging Face id | Revision used |
|---|---|---|
| MedGemma 4B | `google/medgemma-4b-it` | `290cda5e` |
| Gemma 3 4B | `google/gemma-3-4b-it` | `093f9f38` |

Both models run in bfloat16 with greedy decoding on one GPU. The six test sets (VQA-RAD, SLAKE, PathVQA, PMC-VQA,
OmniMedVQA, MedXpertQA-MM) are loaded from Hugging Face; ids, revisions, splits and exclusions are in
[`docs/DATA.md`](docs/DATA.md). No dataset files are redistributed here.

## Scoring and statistics in one paragraph

The primary score reads the next-token probabilities after the prompt and renormalizes them over the valid answers
(Yes/No/Cannot or option letters); items with less than 0.5 probability on valid answers are flagged as off-format.
All comparisons are paired on the same items. Accuracies carry Wilson 95% CIs; model differences use exact McNemar tests with
image-clustered bootstrap CIs; differences in image dependence use a difference-in-differences (DiD) with cluster sign-flip
p-values; tests are corrected with Holm's method within pre-defined families. Analyses added after the results of their run
were seen are marked post hoc. Details: paper Section 3.3 and Appendix E.

## Why the run files are not in this repository

The full run folders (about one million scored rows, see [`logs/run_index.csv`](logs/run_index.csv)) are kept unchanged on
Google Drive as the record of the study. This repository holds everything derived from them (`results/`), their configuration
and provenance (`logs/`), and samples of the rows (`examples/`). *If you need the full run files, please open an issue.*

## Note on names

Run folders keep the names they were recorded under (for example `slake_repro_week5`), because the derived tables and
provenance files refer to them. Notebook files were renamed by purpose; [`docs/CODE_MAP.csv`](docs/CODE_MAP.csv) lists the old
and new name of every file.

## Citation

```bibtex
@inproceedings{islam2027medgemma,
  title     = {Does MedGemma See What It Says? Auditing Visual Grounding and Reliability in Medical Question Answering},
  author    = {Islam, Mahdi and Banerjee, Tania and Rahman, Md Mostafijur},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027},
  note      = {Under review}
}
```

## License

*To be chosen by the authors (see `LICENSE`).* The models and datasets keep their own licenses and terms of use.

## Acknowledgments

Supported in part by high-performance computing resources from the Texas Advanced Computing Center (TACC) at The University
of Texas at Austin under allocation CCR26062, and by Texas University Fund (TUF) start-up funding awarded to Md Mostafijur Rahman
at Texas Tech University.
