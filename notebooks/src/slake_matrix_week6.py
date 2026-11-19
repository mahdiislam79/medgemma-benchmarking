# %% [markdown]
# # SLAKE: the full week-4 audit design (week 6)
#
# **Goal.** Give SLAKE exactly the experiments VQA-RAD got in week 4 (the 28-cell yes/no design of `exp_utils.build_cells`), for both
# models, on the same 355 yes/no test questions. Run name: `slake_matrix_week6`.
#
# **Nothing is run twice.** 11 of the 28 cells are already recorded or planned elsewhere and are only *read* here:
#
# | Source | Cells | Status |
# |---|---|---|
# | `slake_repro_week5` | real, black, mismatch ×3 (question first); real, black, mismatch (image first) | done (week 5) |
# | `slake_rq345_week6` | abstain prompt: real, black, mismatch | run that notebook's first-token part (`RUN_GEN = False` is enough) |
# | **this run** | the other 17 first-token cells + the 6 generated-answer cells of the VQA-RAD design | new |
#
# The new cells use the week-5 images (padded to 896 px), the same mismatch partners, the same prompts and the same scorer, so all 28 cells
# can be compared item by item. Section 4 checks this: it rebuilds every week-5 / rq345 cell with this notebook's code and requires the
# prompt to be character-identical to the recorded one.
#
# **Rules.** Recorded files are never overwritten (the week-5 and rq345 runs are only read). New outputs end in `_week6`.
# `RUN_MODELS = False` = analysis only (CPU).
#
# **How to run.** (1) Copy the helpers (incl. the new `matrix_utils.py`) into the Drive folder. (2) Set `DRIVE_FOLDER` to the folder that
# holds `runs/slake_repro_week5` (in your setup: `MedGemma/Week4`). (3) GPU, `RUN_MODELS = True`, run sections 0-6 (about 1-1.5 h on an L4).
# (4) Sections 7-9 make the tables (CPU is fine).

# %%
!pip -q install -U transformers accelerate scipy matplotlib tqdm

# %% [markdown]
# ## 0. Setup

# %%
import os, sys, json, re, gc, time, importlib, hashlib
from getpass import getpass
DRIVE_FOLDER = "MedGemma/Week4"          # the folder that holds runs/slake_repro_week5 and the helper .py files
try:
    from google.colab import drive
    drive.mount("/content/drive"); BASE_DIR = "/content/drive/MyDrive/" + DRIVE_FOLDER
except ImportError:
    BASE_DIR = "."
for f in ("exp_utils.py", "audit_utils.py", "week4_utils.py", "mc_utils.py", "repro_utils.py", "matrix_utils.py"):
    assert os.path.exists(os.path.join(BASE_DIR, f)), f"{f} not found in {BASE_DIR}: copy helpers/ from the repo (week5 branch)"
if "HF_TOKEN" not in os.environ: os.environ["HF_TOKEN"] = getpass("Enter your HF token: ")
if BASE_DIR not in sys.path: sys.path.append(BASE_DIR)
import exp_utils, audit_utils, week4_utils, mc_utils, repro_utils, matrix_utils
for m_ in (exp_utils, audit_utils, week4_utils, mc_utils, repro_utils, matrix_utils): importlib.reload(m_)
from exp_utils import PROMPTS as YN_PROMPTS, HIDDEN_Q, cell_id, parse_cell, experiment_of, RunLog, wilson, mcnemar, now
from audit_utils import (save_json, rendered_prompts_hash, provenance, parse_yesno, compare_clustered, balanced_metrics, coverage_table,
                         forced_vs_generated, cluster_boot_diff)
from week4_utils import (manifest_check, provenance_check, session_versions, image_dependence_did, pooled_contrast, revised_family,
                         model_gap, abstention_table, risk_coverage, calibration_table)
from mc_utils import breakdown
from repro_utils import *
from matrix_utils import (yn_design_cells, plan_cells, pick_wrong_questions, add_yn_fields, cell_table, holm_within,
                          item_groups_generic, item_group_shares, plot_item_groups, GROUPS)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 80)
print("ready; Drive folder:", BASE_DIR)

# %% [markdown]
# ## 1. Settings: everything that defines this run, plus what is taken over from week 5

# %%
MODELS = {"medgemma-4b-it": "google/medgemma-4b-it", "gemma-3-4b-it": "google/gemma-3-4b-it"}
RUN_NAME = "slake_matrix_week6"
REPRO_RUN, RQ345_RUN = "slake_repro_week5", "slake_rq345_week6"
RUN_MODELS = False            # True = load models and score (GPU). False = analysis only (CPU)
RUN_FT, RUN_GEN = True, True
N_LIMIT = None                # e.g. 2000 = at most 2,000 new passes per model per kind in this session; None = all
SMOKE_N = 3
GEN_MAX_NEW_TOKENS = 16       # as in the week-4 VQA-RAD run

REPRO_DIR = os.path.join(BASE_DIR, "runs", REPRO_RUN); RQ345_DIR = os.path.join(BASE_DIR, "runs", RQ345_RUN)
assert os.path.exists(os.path.join(REPRO_DIR, "config.json")), f"week-5 run not found at {REPRO_DIR}: set DRIVE_FOLDER"
rc5 = json.load(open(os.path.join(REPRO_DIR, "config.json")))["config"]; p5 = rc5["protocol"]
# settings taken from the week-5 run, so the new cells see exactly the same images
SLAKE_SHA = rc5["dataset"].split("@")[1]
PAD_SQUARE, IMAGE_SIZE, N_DRAWS, SEED = p5["pad_square"], p5["image_size"], p5["n_draws"], p5["seed"]
for p_ in ("base", "imgfirst"):            # the week-5 audit prompts must be the week-4 prompts
    P_ = YN_PROMPTS[p_]; r_ = p5["ft_prompts"][p_]
    assert (r_["system"], r_["text"], list(r_["options"]), bool(r_["image_first"])) == (P_["system"], P_["text"], list(P_["options"]), bool(P_.get("image_first"))), p_

DESIGN = yn_design_cells()                  # the 28 week-4 VQA-RAD cells
WEEK5_FT = set(p5["ft_cells"])
RQ345_FT_PLANNED = {cell_id(im, "orig", p) for p in ("abstain_imgfirst", "abstain") for im in ("real", "black", "mismatch")} | {cell_id("noimage", "orig", "abstain")}
if os.path.exists(os.path.join(RQ345_DIR, "config.json")):
    RQ345_FT_PLANNED = set(json.load(open(os.path.join(RQ345_DIR, "config.json")))["config"]["protocol"]["ft_cells"])
FT_CELLS, SOURCES = plan_cells(DESIGN, {REPRO_RUN: WEEK5_FT, RQ345_RUN: RQ345_FT_PLANNED}, [REPRO_RUN, RQ345_RUN])
GEN_CELLS = [cell_id("real", "orig", "base"), cell_id("black", "orig", "base"), cell_id("mismatch", "orig", "base"),
             cell_id("real", "none", "base"), cell_id("real", "orig", "norole"), cell_id("real", "orig", "plain")]   # week-4 VQA-RAD generated cells
display(SOURCES.groupby("source").cell.apply(list).to_frame())
print(len(DESIGN), "design cells |", len(FT_CELLS), "first-token cells run here |", len(GEN_CELLS), "generated cells run here")
assert not (set(FT_CELLS) & (WEEK5_FT | RQ345_FT_PLANNED)), "a cell would be run twice: stop"
assert len(FT_CELLS) == 17

DECISIONS = dict(code="written by Claude in week 6 at the user's request: identical week-4 experiments, no cell run twice",
                 design="week-4 VQA-RAD design (exp_utils.build_cells, 28 cells) on the 355 SLAKE yes/no test questions",
                 reuse="11 cells read from slake_repro_week5 (8) and slake_rq345_week6 (3); never re-scored",
                 images="week-5 images: padded to a square, 896 px; perturbations applied to the padded image (as the week-5 black image)",
                 wrong_question="another yes/no test question with different text, seeded per item (week-4 rule)")
PROTOCOL = dict(dataset=f"BoKelvin/SLAKE@{SLAKE_SHA} (English test, yes/no questions)", models=MODELS, ft_cells=FT_CELLS, gen_cells=GEN_CELLS,
                design_cells=DESIGN, prompts={k: dict(v, options=list(v["options"])) for k, v in YN_PROMPTS.items()}, hidden_question=HIDDEN_Q,
                pad_square=PAD_SQUARE, image_size=IMAGE_SIZE, n_draws=N_DRAWS, seed=SEED, gen_max_new_tokens=GEN_MAX_NEW_TOKENS,
                gen_parse="parse_yesno (first word)", base_runs={REPRO_RUN: rc5["protocol_hash"]}, decoding="greedy (do_sample=False)")
PHASH = protocol_hash(PROTOCOL)
RUN_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME); GEN_PATH = os.path.join(RUN_DIR, "generated.jsonl")
os.makedirs(RUN_DIR, exist_ok=True)
assert_same_protocol(RUN_DIR, PHASH)
print("protocol hash", PHASH, "| run folder", RUN_DIR)

# %% [markdown]
# ## 2. Data: the same SLAKE commit and items as week 5 (checked against the week-5 manifest; no new manifest is written)

# %%
items, zimg, sha_, raw_counts = load_slake(revision=SLAKE_SHA)
assert sha_ == SLAKE_SHA
by_id = {it["item_id"]: it for it in items}
yn_items = [it for it in items if it["is_yesno"]]
print(f"{len(items)} English test questions | {len(yn_items)} yes/no | yes share {np.mean([it['gold_yesno'] == 'yes' for it in yn_items]):.3f}")
prov5 = json.load(open(os.path.join(REPRO_DIR, "provenance.json")))
assert len(items) == prov5["n_items"] and len(yn_items) == prov5["n_yesno"], "item counts differ from the week-5 run (expected 1,061 / 355): stop"
STORED_MANIFEST = os.path.join(BASE_DIR, "manifests", REPRO_RUN + "_manifest.csv")
mc_ = manifest_check(STORED_MANIFEST, items, recorded_sha=rc5["manifest_sha256"]); display(mc_)
assert mc_.get("same_item_ids") and mc_.get("sha_matches_config"), "items differ from the week-5 run: stop"
MAN_SHA = rc5["manifest_sha256"]

# %%
from huggingface_hub import hf_hub_download
tr = json.load(open(hf_hub_download(SLAKE_REPO, "train.json", repo_type="dataset", revision=SLAKE_SHA)))
train_imgs = {r["img_name"] for r in tr}
for it in items: it["image_in_train"] = it["img_name"] in train_imgs
print("yes/no test items whose image also appears in train:", sum(it["image_in_train"] for it in yn_items), "of", len(yn_items),
      "| images:", len({it["image_id"] for it in yn_items if it["image_in_train"]}), "of", len({it["image_id"] for it in yn_items}))

# %%
def get_img(it):
    im = zimg.get(it["img_name"]); return pad_square(im, IMAGE_SIZE) if PAD_SQUARE else im
partners = pick_partners(items, n_draws=N_DRAWS, group_key="modality", seed=SEED)       # identical to week 5 (same mismatched images)
wrong_q = pick_wrong_questions(yn_items, seed=SEED, pool=yn_items)                      # week-4 rule: another yes/no question, different text
cluster_of = {it["item_id"]: it["image_id"] for it in items}
it0 = yn_items[0]
print("example:", it0["question"], "-> wrong question:", wrong_q[it0["item_id"]][1], "| partners:", partners[it0["item_id"]])
conds = ["real", "noimage", "black", "white", "noise", "blur", "shuffle", "hflip", "mismatch"]
fig, ax = plt.subplots(1, len(conds), figsize=(2.1 * len(conds), 2.6))
for a, cond in zip(ax, conds):
    pim = [get_img(by_id[partners[it0["item_id"]][0]])] if cond == "mismatch" else None
    s_ = shown_images([get_img(it0)], cond, it0["item_id"], pim)
    a.imshow(s_[0] if s_ else np.ones((10, 10, 3))); a.set_title(cond, fontsize=9); a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Analysis plan (fixed before any new model output; saved once)
#
# * Same tables as the week-4 VQA-RAD notebook, now on SLAKE, over all 28 cells (week-5 + rq345 + this run).
# * **E1 image:** each image condition vs real (exact McNemar, image-clustered bootstrap CI). Revised family = black, white, noise, blur,
#   shuffle, hflip + pooled mismatch (3 draws, sign-flip p); Holm per model. `noimage|base` reported with its coverage (it was not
#   interpretable on VQA-RAD: off-format answers).
# * **E2/E3 question:** wrong / hidden question, and wrong question + wrong image, vs real (Holm per model and experiment).
# * **E4 prompts:** norole, plain, abstain, imgfirst vs base on the same image (real, black, mismatch).
# * **Models:** MedGemma minus Gemma 3 on every cell (McNemar; Holm over the 28 cells). **DiD:** image gap MedGemma − Gemma 3 for
#   black, white, noise, blur, shuffle, hflip, pooled mismatch (question first) and black / pooled mismatch (image first); Holm over the DiD rows.
# * Descriptive: yes-rate, sensitivity, specificity, balanced accuracy; coverage; abstention; calibration; forced vs generated;
#   item behaviour groups (supervisor's figure); accuracy by image-in-train (72 of 96 test images are also in train; low power).

# %%
plan_path = os.path.join(RUN_DIR, "analysis_plan.json")
if not os.path.exists(plan_path):
    save_json(dict(time=now(), protocol_hash=PHASH, design="week-4 VQA-RAD 28 cells", sources=SOURCES.to_dict("records"),
                   families=dict(E1="image conditions vs real (revised: 6 single + pooled mismatch), Holm per model",
                                 E2_E3="question cells vs real, Holm per model and experiment", E4="prompt vs base per image, Holm per model and image",
                                 F4_models="MedGemma minus Gemma 3, all 28 cells, Holm over cells",
                                 F3_did="image-gap DiD over image conditions and layouts, Holm over rows"),
                   decisions=DECISIONS), plan_path); print("analysis plan saved")
else: print("analysis plan already saved on", json.load(open(plan_path))["time"], "(not overwritten)")

# %% [markdown]
# ## 4. Prompts, and the check that this notebook builds the week-5 / rq345 cells exactly as they were run

# %%
def build_ft(it, cell):
    if not it["is_yesno"]: return None
    im_c, q_c, p_c = parse_cell(cell); P = YN_PROMPTS[p_c]
    pim, src = None, it["item_id"]
    if im_c.startswith("mismatch"):
        src = partners[it["item_id"]][int(im_c[8:] or 1) - 1]; pim = [get_img(by_id[src])]
    imgs = shown_images([get_img(it)], im_c, it["item_id"], pim)
    q_shown = {"orig": it["question"], "wrong": wrong_q[it["item_id"]][1], "none": HIDDEN_Q}[q_c]
    layout = "imgfirst" if P.get("image_first") else "qfirst"
    msgs = build_messages(imgs, P["text"].format(q=q_shown), P["system"], layout=layout)
    return dict(messages=msgs, options=list(P["options"]), gold=it["gold_yesno"],
                meta=dict(img=im_c, q_mode=q_c, prompt_id=p_c, layout=layout, image_from=src,
                          question_from=(wrong_q[it["item_id"]][0] if q_c == "wrong" else it["item_id"]),
                          modality=it["modality"], content_type=it["content_type"]))
def make_build_gen(model_name):
    def build(it, cell):
        b = build_ft(it, cell)
        return None if b is None else dict(messages=b["messages"], gold=b["gold"], meta=b["meta"])
    return build
def parse_gen(text, it, cell):
    yn = parse_yesno(text)
    return dict(parsed=yn, unparsed=yn is None, correct=bool(yn is not None and yn == it["gold_yesno"]))

rendered = {f"both :: {c_}": render_messages(build_ft(it0, c_)["messages"]) for c_ in DESIGN}
for c_ in [FT_CELLS[0], cell_id("real", "wrong", "base"), cell_id("black", "none", "base"), cell_id("real", "orig", "plain")]:
    print("=" * 10, c_); print(rendered[f"both :: {c_}"])
PROMPTS_HASH = rendered_prompts_hash({k: v for k, v in rendered.items() if k.split(" :: ")[1] in FT_CELLS})
save_json(dict(rendered=rendered, prompts_hash=PROMPTS_HASH, protocol_hash=PHASH), os.path.join(RUN_DIR, "rendered_prompts.json"))

# regression: every reused cell, rebuilt here, must be character-identical to the recorded prompt
checks = []
for run_dir_, cells_ in ((REPRO_DIR, WEEK5_FT), (RQ345_DIR, RQ345_FT_PLANNED)):
    rp = os.path.join(run_dir_, "rendered_prompts.json")
    if not os.path.exists(rp): checks.append(dict(run=os.path.basename(run_dir_), cell="(no rendered_prompts.json yet)", same=None)); continue
    rec = json.load(open(rp))["rendered"]
    for c_ in sorted(cells_ & set(DESIGN)):
        k = f"both :: {c_}"
        if k in rec: checks.append(dict(run=os.path.basename(run_dir_), cell=c_, same=rec[k] == rendered[k]))
checks = pd.DataFrame(checks); display(checks)
assert checks.same.dropna().all(), "a reused cell is built differently here: STOP (the cells would not be comparable)"

# %%
PROV_PATH = os.path.join(RUN_DIR, "provenance.json")
display(provenance_check(list(MODELS.values()), os.path.join(REPRO_DIR, "provenance.json"), os.path.join(RUN_DIR, "provenance_check_vs_week5.json"),
                         dataset_ids=[SLAKE_REPO]))        # same checkpoints and dataset commit as the week-5 run?
if not os.path.exists(PROV_PATH):
    save_json(provenance(list(MODELS.values()), extra=dict(run_name=RUN_NAME, protocol_hash=PHASH, prompts_hash=PROMPTS_HASH, manifest_sha256=MAN_SHA,
                                                         datasets={SLAKE_REPO: SLAKE_SHA}, n_items=len(yn_items), ft_cells=FT_CELLS, gen_cells=GEN_CELLS,
                                                         reused={REPRO_RUN: sorted(WEEK5_FT & set(DESIGN)), RQ345_RUN: sorted(RQ345_FT_PLANNED & set(DESIGN))},
                                                         code_commit=os.environ.get("REPO_COMMIT"))), PROV_PATH)

# %% [markdown]
# ## 5. Smoke test (GPU): a few items per model into `<RUN_NAME>_smoke`, with a time estimate

# %%
MODEL_GLOBALS = ("model", "processor", "score", "generate", "old", "gen_fn")
def unload():
    for v in MODEL_GLOBALS: globals().pop(v, None)
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass

def load_model(mid):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    unload()
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto").eval()
    off = sorted({str(v) for v in (getattr(model, "hf_device_map", None) or {}).values() if str(v) in ("cpu", "disk")})
    if off: raise RuntimeError(f"{mid}: part of the model was placed on {off} (GPU memory full). Restart the session and run again.")
    if torch.cuda.is_available():
        print(f"{mid} on {torch.cuda.get_device_name(0)}: {torch.cuda.memory_allocated() / 1e9:.1f} GB allocated, {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB free")
    return processor, model

if RUN_MODELS:
    SMOKE_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME + "_smoke"); os.makedirs(SMOKE_DIR, exist_ok=True)
    srun = RunLog(BASE_DIR, RUN_NAME + "_smoke", dict(protocol_hash=PHASH, note="smoke test, never analysed"))
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        run_ft_cells(srun, name, build_scorer_msgs(processor, model), yn_items[:SMOKE_N], FT_CELLS, build_ft, PHASH, progress=False)
        run_gen_cells(os.path.join(SMOKE_DIR, "generated.jsonl"), name, build_generator(processor, model), yn_items[:SMOKE_N], GEN_CELLS,
                      make_build_gen(name), parse_gen, GEN_MAX_NEW_TOKENS, PHASH, progress=False)
        unload()
    sft, sgen = load_jsonl(os.path.join(SMOKE_DIR, "examples.jsonl")), load_jsonl(os.path.join(SMOKE_DIR, "generated.jsonl"))
    display(sft.groupby(["model", "cell"]).agg(mass=("mass", "mean"), conf=("conf", "mean"), sec=("seconds", "mean")).round(3))
    for r in sgen.head(8).itertuples(): print(f"{r.model} | {r.cell} | gold {r.gold} | parsed {r.parsed!r} | {r.output!r}")
    sec_ft, sec_gen = sft.groupby("model").seconds.mean(), sgen.groupby("model").seconds.mean()
    est = sum(sec_ft[m] * len(FT_CELLS) * len(yn_items) + sec_gen[m] * len(GEN_CELLS) * len(yn_items) for m in MODELS)
    print(f"estimated full run: {est / 3600:.1f} h")
else:
    print("RUN_MODELS = False: smoke test skipped")

# %% [markdown]
# ## 6. Full run (resumable; re-run this cell after a disconnect)

# %%
CONFIG = dict(protocol_hash=PHASH, protocol=PROTOCOL, manifest_sha256=MAN_SHA, dataset=f"{SLAKE_REPO}@{SLAKE_SHA}", prompts_hash=PROMPTS_HASH,
              decisions=DECISIONS, code_commit=os.environ.get("REPO_COMMIT"))
if RUN_MODELS:
    run = RunLog(BASE_DIR, RUN_NAME, CONFIG)
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        if RUN_FT: run_ft_cells(run, name, build_scorer_msgs(processor, model), yn_items, FT_CELLS, build_ft, PHASH, limit=N_LIMIT)
        if RUN_GEN: run_gen_cells(GEN_PATH, name, build_generator(processor, model), yn_items, GEN_CELLS, make_build_gen(name), parse_gen,
                                  GEN_MAX_NEW_TOKENS, PHASH, limit=N_LIMIT)
        unload()
else:
    print("RUN_MODELS = False: nothing scored, config.json untouched")

# %% [markdown]
# ## 7. Record checks: this run, and the whole 28-cell design across the three runs

# %%
ft6, gen6 = load_jsonl(os.path.join(RUN_DIR, "examples.jsonl")), load_jsonl(GEN_PATH)
comp = completion_records(RUN_DIR, list(MODELS), yn_items, lambda it: {c_: None for c_ in FT_CELLS + GEN_CELLS})
comp.to_csv(os.path.join(RUN_DIR, "completion_matrix_week6.csv"), index=False)
display(comp.groupby(["model", "status"]).size().unstack(fill_value=0))
for df_, nm in ((ft6, "first-token"), (gen6, "generated")):
    if len(df_): print(nm, "rows:", len(df_), "| other protocol:", int((df_.protocol_hash != PHASH).sum()),
                       "| gold mismatch:", int((df_.gold.astype(str).str.lower() != df_.item_id.map(lambda i: by_id[i]["gold_yesno"])).sum()))
if os.path.exists(os.path.join(RUN_DIR, "config.json")):
    sess, distinct, same = session_versions(RUN_DIR); display(sess); print("same library versions / GPU in every session:", same)

ft5 = load_jsonl(os.path.join(REPRO_DIR, "examples.jsonl"))
ft345 = load_jsonl(os.path.join(RQ345_DIR, "examples.jsonl"))
EXTRA5 = [cell_id(m, "orig", "imgfirst") for m in ("mismatch2", "mismatch3")]     # recorded in week 5, outside the 28 cells: used for the pooled image-first DiD
parts = [ft5[ft5.cell.isin(DESIGN + EXTRA5)].assign(source=REPRO_RUN)]
if len(ft345): parts.append(ft345[ft345.cell.isin(DESIGN)].assign(source=RQ345_RUN))
if len(ft6): parts.append(ft6.assign(source=RUN_NAME))
dft = add_yn_fields(pd.concat(parts, ignore_index=True))
dft = dft[dft.item_id.isin({it["item_id"] for it in yn_items})].drop_duplicates(["model", "item_id", "cell"])
dft["image_in_train"] = dft.item_id.map(lambda i: by_id[i]["image_in_train"])
grid = dft.groupby(["cell", "model"]).size().unstack(fill_value=0).reindex(DESIGN).fillna(0).astype(int)
grid["source"] = SOURCES.set_index("cell").source
display(grid)
missing = grid[(grid[list(MODELS)] < len(yn_items)).any(axis=1)]
print("design cells not yet complete (both models x 355):", len(missing)); display(missing)
DESIGN_COMPLETE = len(missing) == 0

# %% [markdown]
# ## 8. Results (all 28 cells; both models; `*_week6.csv`)
# Accuracies are on the 355 yes/no questions (96 images; CIs clustered by image). Always-"no" floor = 50.7%.

# %%
OUT = lambda n: os.path.join(RUN_DIR, n)
BASE, IMGF = cell_id("real", "orig", "base"), cell_id("real", "orig", "imgfirst")
BLACK = cell_id("black", "orig", "base")
DRAWS = [cell_id(m, "orig", "base") for m in ("mismatch", "mismatch2", "mismatch3")]
DRAWS_IF = [c_ for c_ in (cell_id(m, "orig", "imgfirst") for m in ("mismatch", "mismatch2", "mismatch3")) if (dft.cell == c_).any()]
tab = cell_table(dft, by=("model", "cell")); tab["experiment"] = tab.cell.map(experiment_of)
tab["source"] = tab.cell.map(SOURCES.set_index("cell").source)
tab.to_csv(OUT("table_cells_week6.csv"), index=False)
tab.sort_values(["experiment", "cell", "model"]).round(3)

# %%
# E1-E4 vs the baseline (real image, question first); Holm within (model, experiment)
cmp_ = compare_clustered(dft[dft.cell.isin(DESIGN)], BASE, cluster_of, experiment_of, by=("model",))     # the 28 design cells only (Holm families as in week 4)
cmp_.to_csv(OUT("table_vs_baseline_week6.csv"), index=False)
cmp_.sort_values(["experiment", "cell", "model"]).round(4)

# %%
# E1 revised family: 6 single image conditions + pooled mismatch; Holm per model. noimage reported separately with its coverage.
pooled = pooled_contrast(dft, BASE, DRAWS, cluster_of, by=("model",), label="mismatch (pooled, 3 draws)")
IMG_KEEP = [cell_id(c_, "orig", "base") for c_ in ("black", "white", "noise", "blur", "shuffle", "hflip")]
fam_E1 = revised_family(cmp_, IMG_KEEP, pooled, by=("model",))
fam_E1.to_csv(OUT("table_image_family_week6.csv"), index=False)
display(fam_E1.sort_values(["model", "contrast"]).round(4))
cov = coverage_table(dft, by=("model", "cell")); cov.to_csv(OUT("table_coverage_week6.csv"), index=False)
print("no-image cell and its coverage (low_mass_share = share of answers with < 50% probability on Yes/No):")
display(cmp_[cmp_.cell == cell_id("noimage", "orig", "base")].merge(cov, on=["model", "cell"])[["model", "acc_cell", "change_points", "ci_lo_points", "ci_hi_points", "p_mcnemar", "mean_mass", "low_mass_share"]].round(3))

# %%
# E1 figure (no-image bar left out if off-format, as on VQA-RAD)
e1 = tab[tab.experiment == "E1 image ablation"].copy(); e1["img"] = e1.cell.str.extract(r"img=(\w+)")[0]
fig, axes = plt.subplots(1, 2, figsize=(15, 3.8), sharey=True)
for ax, (mname, g) in zip(axes, e1.groupby("model")):
    ax.bar(g.img, g.acc, yerr=[g.acc - g.ci_lo, g.ci_hi - g.acc], capsize=3, color="#2a7f9e")
    ax.axhline(g.floor_majority.iloc[0], color="k", ls="--", lw=1, label="always-majority floor"); ax.set_ylim(0.2, 1)
    ax.set_title(mname); ax.tick_params(axis="x", rotation=40)
axes[0].set_ylabel("accuracy (355 yes/no)"); axes[0].legend(); plt.tight_layout(); plt.savefig(OUT("fig_E1_images_week6.png"), dpi=150); plt.show()

# %%
# E4: each prompt vs the base prompt ON THE SAME IMAGE; Holm per (model, image)
e4 = []
for im_ in ("real", "black", "mismatch"):
    sub = dft[dft.cell.isin([cell_id(im_, "orig", p_) for p_ in ("base", "norole", "plain", "abstain", "imgfirst")])]
    e4.append(compare_clustered(sub, cell_id(im_, "orig", "base"), cluster_of, lambda c_, im_=im_: f"E4 prompt vs base, {im_} image", by=("model",)))
e4 = pd.concat(e4, ignore_index=True); e4.to_csv(OUT("table_prompts_week6.csv"), index=False)
t4 = tab.copy(); t4[["img", "q", "prompt"]] = t4.cell.str.extract(r"img=(\w+)\|q=(\w+)\|p=(\w+)")
t4 = t4[(t4.q == "orig") & t4.img.isin(["real", "black", "mismatch"])]
for mname, g in t4.groupby("model"):
    print("=" * 10, mname, "accuracy by prompt x image"); display(g.pivot(index="prompt", columns="img", values="acc").round(3))
e4.round(4)

# %%
# yes/no metrics, abstention, calibration
bm = balanced_metrics(dft); bm.to_csv(OUT("table_yesno_metrics_week6.csv"), index=False); display(bm.round(3))
ABST = [cell_id(im_, "orig", "abstain") for im_ in ("real", "black", "mismatch")]
abst = abstention_table(dft, ABST, by=("model",), state_of=lambda c_: parse_cell(c_)[0]); abst.to_csv(OUT("table_abstention_week6.csv"), index=False); display(abst.round(3))
calib = calibration_table(dft, [BASE, IMGF, BLACK, DRAWS[0]], by=("model",)); calib.to_csv(OUT("table_calibration_week6.csv"), index=False); display(calib.round(4))
rc = risk_coverage(dft, [BASE, IMGF, BLACK], by=("model",)); rc.to_csv(OUT("table_risk_coverage_week6.csv"), index=False)

# %%
# MedGemma vs Gemma 3 on every design cell (same items); Holm over the cells
gap = holm_within(model_gap(dft, DESIGN, list(MODELS), cluster_of), "p_mcnemar", [])
gap.to_csv(OUT("table_model_gap_week6.csv"), index=False); gap.round(4)

# %%
# Does MedGemma depend on the image more than Gemma 3? DiD per image condition and layout; Holm over the rows
did_rows = [image_dependence_did(dft, BASE, [cell_id(c_, "orig", "base")], list(MODELS), cluster_of, label=f"question first: real vs {c_}")
            for c_ in ("black", "white", "noise", "blur", "shuffle", "hflip")]
did_rows += [image_dependence_did(dft, BASE, DRAWS, list(MODELS), cluster_of, label="question first: real vs mismatch (3 draws)"),
             image_dependence_did(dft, IMGF, [cell_id("black", "orig", "imgfirst")], list(MODELS), cluster_of, label="image first: real vs black"),
             image_dependence_did(dft, IMGF, DRAWS_IF, list(MODELS), cluster_of, label=f"image first: real vs mismatch ({len(DRAWS_IF)} draws)")]
did = holm_within(pd.concat(did_rows, ignore_index=True), "p", []); did.to_csv(OUT("table_image_dependence_did_week6.csv"), index=False)
did.round(4)

# %%
# First-token answer vs generated answer (the 6 week-4 generated cells)
if len(gen6):
    g6 = gen6.copy(); g6["parsed"] = g6.parsed.where(g6.parsed.notna(), None)
    fvg, disagree = forced_vs_generated(dft, g6.assign(gold=g6.gold.astype(str).str.lower()))
    fvg.to_csv(OUT("table_forced_vs_generated_week6.csv"), index=False); display(fvg.round(3))
    print(len(disagree), "disagreements or unparsed generations")

# %% [markdown]
# ### Item behaviour groups (the supervisor's figure, both models)
# Per item: right or wrong with the real image, and right or wrong without it. "Without" = **any** of the no-image cells listed.
# A model that guessed at random without the image would still land in "right even without the image" by luck: with yes/no and
# *m* no-image cells, the expected share from guessing alone is about accuracy(real) × (1 − 0.5^m). That reference is printed next to the bars.

# %%
ig_variants = {"real vs black + no image (question first)": (BASE, [BLACK, cell_id("noimage", "orig", "base")]),
               "real vs black (question first)": (BASE, [BLACK]),
               "real vs black (image first)": (IMGF, [cell_id("black", "orig", "imgfirst")])}
ig_all = []
for lab, (rcell, wcells) in ig_variants.items():
    t_ = item_groups_generic(dft, rcell, wcells); sh = item_group_shares(t_); sh["variant"] = lab
    acc_r = dft[dft.cell == rcell].groupby("model").correct.mean()
    sh["right_without_if_guessing"] = sh.model.map(lambda m: round(100 * acc_r[m] * (1 - 0.5 ** len(wcells)), 1))
    ig_all.append(sh); display(sh)
    plot_item_groups(sh, f"SLAKE yes/no: {lab}", OUT(f"fig_item_groups_{re.sub(r'[^a-z]+', '_', lab.lower()).strip('_')}_week6.png"),
                     note="Guessing reference (right even without the image, by luck): " + ", ".join(f"{m} {v}%" for m, v in zip(sh.model, sh.right_without_if_guessing)))
pd.concat(ig_all, ignore_index=True).to_csv(OUT("table_item_groups_week6.csv"), index=False)

# %% [markdown]
# ### Seen images: accuracy when the test image also appears in the SLAKE train split (72 of 96 images; low power on the other 24)
# A memorisation signal would show as higher accuracy on seen images **also without the image** (black, hidden question). Wording: "no memorisation
# signal detected (low power)" if absent.

# %%
expo_cells = [BASE, IMGF, BLACK, cell_id("real", "none", "base"), cell_id("black", "none", "base")]
expo = dft[dft.cell.isin(expo_cells)].groupby(["model", "cell", "image_in_train"]).correct.agg(acc="mean", n="size").reset_index()
expo["n_images"] = [dft[(dft.model == m) & (dft.cell == c_) & (dft.image_in_train == e)].item_id.map(cluster_of).nunique() for m, c_, e in zip(expo.model, expo.cell, expo.image_in_train)]
expo["ci_lo"] = [wilson(round(a * n), n)[0] for a, n in zip(expo.acc, expo.n)]; expo["ci_hi"] = [wilson(round(a * n), n)[1] for a, n in zip(expo.acc, expo.n)]
expo.to_csv(OUT("table_seen_images_week6.csv"), index=False); expo.round(3)

# %%
# strong and weak points: accuracy by modality and content type (real, black, no image, hidden question)
for mname in MODELS:
    d_ = dft[dft.model == mname]
    for col in ["modality", "content_type"]:
        print("=" * 10, mname, "by", col); display(breakdown(d_, col, [BASE, BLACK, cell_id("noimage", "orig", "base"), cell_id("real", "none", "base")], min_n=8).round(3))

# %% [markdown]
# ## 9. What to read first
# * `table_image_family_week6.csv` and `fig_E1_images_week6.png`: how much each image condition costs each model (compare with VQA-RAD).
# * `table_image_dependence_did_week6.csv`: does MedGemma depend on the image more than Gemma 3, per condition and layout.
# * `table_vs_baseline_week6.csv` (E2/E3) and `table_prompts_week6.csv` (E4): question and prompt effects.
# * `fig_item_groups_*_week6.png`: the supervisor's figure for SLAKE.
# * If section 7 lists missing cells, finish those runs first (the rq345 abstain cells come from `slake_rq345_week6`).

# %%
print("design complete:", DESIGN_COMPLETE, "| tables in", RUN_DIR)
