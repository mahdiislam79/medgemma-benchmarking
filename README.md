# medgemma-benchmarking

Inference-only audit of whether **MedGemma 4B** (`google/medgemma-4b-it`) answers medical VQA questions from the image or from question/option priors, compared with **Gemma 3 4B** (`google/gemma-3-4b-it`). No training. Runs on Colab (L4 / A100).

Datasets: VQA-RAD, PMC-VQA, OmniMedVQA (audit); SLAKE and MedXpertQA-MM (reproduction of published numbers).

## Where things live

| What | Where | Why |
|---|---|---|
| Code (notebooks, helpers), docs, run registry | **this repo** | one versioned copy of the code |
| Run records (`runs/<run_name>/`: examples.jsonl, config.json, provenance.json, completion_matrix.csv, tables) | **Google Drive** `MyDrive/<DRIVE_FOLDER>/runs/` | large, and they are evidence: never edited, never in git |
| Manifests, image caches (`manifests/`, `mc_cache/`) | Google Drive | same |
| HF token, GitHub token | Colab Secrets | never in a notebook or in git |

## Repository layout

```
README.md            this file: how to run and maintain
CHANGELOG.md         one dated line per code change
experiments.csv      registry: one row per run (what, which code, status)
requirements.txt     libraries (exact versions are recorded per session in each run's config.json)
helpers/             CURRENT helper modules imported by the notebooks (week-4 versions)
notebooks/           CURRENT notebooks (the two week-4 analysis notebooks, rebuilt; see notebooks/README.md)
docs/                handoffs, proposal notes, plain-language guide link
archive/2026-11-05_snapshot/
    v1/              exploratory v1 notebooks (never mixed with v2)
    v2/              notebooks + helper versions that PRODUCED vqarad_audit_v2 and mcvqa_audit_v2
    week4/           empty: the original week-4 files were never found (rebuilt copies are in notebooks/ and helpers/)
```

`archive/` is frozen: files there are never edited. They are the code behind recorded runs.

## Run a notebook on Colab

### One-time setup
1. GitHub: Settings → Developer settings → Fine-grained tokens → new token, **only this repo**, permission **Contents: Read-only**.
2. Colab: open the key icon (Secrets) and add `GH_TOKEN` (the token above) and `HF_TOKEN` (your Hugging Face token). Turn on notebook access for both.

### Every session: first cell

Paste this as the first cell (before the notebook's own imports cell). Set `REF` to the branch or tag you want to run.

```python
from google.colab import drive, userdata
import os, subprocess, shutil, glob
drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")          # the notebooks skip getpass when this is set

REF = "main"                                               # or a tag, e.g. "week5"
DRIVE_FOLDER = "MedGemma/Week2"                            # the Drive folder that contains runs/
REPO = "/content/medgemma-benchmarking"
url = f"https://{userdata.get('GH_TOKEN')}@github.com/mahdiislam79/medgemma-benchmarking.git"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", url, REPO], check=True)
subprocess.run(["git", "-C", REPO, "fetch", "-q", "--all", "--tags"], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", REF], check=True)
subprocess.run(["git", "-C", REPO, "pull", "-q"], check=False)  # no-op on a tag
COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()

# current notebooks import helpers from the Drive folder: copy the repo's versions there.
# A Drive helper that differs from the repo's is NOT overwritten unless OVERWRITE_HELPERS = True (it is backed up first).
import filecmp, datetime
OVERWRITE_HELPERS = False
BASE_DIR = "/content/drive/MyDrive/" + DRIVE_FOLDER
for f in glob.glob(f"{REPO}/helpers/*.py"):
    dst = os.path.join(BASE_DIR, os.path.basename(f))
    if not os.path.exists(dst) or filecmp.cmp(f, dst, shallow=False):
        shutil.copy2(f, dst)
    elif OVERWRITE_HELPERS:
        shutil.copy2(dst, dst + ".bak_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")); shutil.copy2(f, dst)
        print("replaced (backup kept):", dst)
    else:
        print("DIFFERS, not replaced:", dst, "-> commit the Drive version to the repo, or set OVERWRITE_HELPERS = True")
print("code commit:", COMMIT, "| helpers in", BASE_DIR)
```

Then run the notebook as usual. Write `COMMIT` into the run's row in `experiments.csv`. After the refactor (below) the notebooks will import from the repo directly and save `COMMIT` in `config.json` themselves.

Open a notebook from the repo in Colab with File → Open notebook → GitHub (tick "Include private repos"), or work from the VS Code Colab extension.

## How to maintain it

**Where to edit:** locally in VS Code (with Claude Code), then push. Colab only pulls and runs. If you must change something in Colab, use File → Save a copy in GitHub, then pull locally before editing again.

**End of every session (3 steps):**
1. Commit and push code changes with a clear message (`fix: flip rate uses pred_orig_idx`).
2. Add one dated line to `CHANGELOG.md`.
3. Add or update the run's row in `experiments.csv` (status, commit, notes).

**End of every week:** tag the state: `git tag week5 && git push --tags`. "What did the code look like in week 5" is then `git checkout week5`.

**Rules (from the project instructions):**
- Never overwrite recorded run files (`examples.jsonl`, `config.json`, `provenance.json`, manifests). New outputs get new names (`*_v2fix.csv`, `*_week4.*`, `*_week5.*`).
- A changed protocol (prompt, scoring, population) gets a **new run name**. v1 runs are exploratory and never mixed with v2.
- Never edit files in `archive/`.
- Never commit run data, images, or tokens (`.gitignore` covers the usual paths).
- Commit notebooks without outputs (`pip install nbstripout && nbstripout --install` once, locally). The copies with outputs stay on Drive.

## Next step: refactor (planned, not done)

Move `helpers/*.py` into a package `src/medvlm/` (scoring, conditions, runlog, stats, analyses), split run notebooks from analysis notebooks, and make each notebook import from the repo and record the commit in `config.json`.
**Regression test:** run the old and the new analysis notebooks on the real v2 runs (CPU) and check that every output table is identical. Any change in a number means the refactor changed behaviour.
