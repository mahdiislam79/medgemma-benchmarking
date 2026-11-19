# %% [markdown]
# # MedXpertQA-MM: the full week-4 audit design (week 6)
#
# **Goal.** Give MedXpertQA exactly the experiments PMC-VQA and OmniMedVQA got in week 4 (the multiple-choice design of `mc_utils.STAGES`:
# A image 12, B question 8, C options 15, D prompt 6 = 41 cells, plus the 3 image-first cells), for both models, on all 2,000 test items.
# Run name: `medxpertqa_matrix_week6`.
#
# **Nothing is run twice.** 9 of the 44 cells are already in `medxpertqa_repro_week5` and are only *read* here
# (real, black, mismatch ×3 question first; text-only no image; real, black, mismatch image first). The generated real-image answer of the
# week-4 design is also already there (`gen|img=real|p=direct_qfirst`, same prompt). This run adds **35 first-token cells and 3 generated cells**.
#
# **One adaptation.** MedXpertQA has 5 options. Week 4 added "None of the above" / "I cannot tell from the image" only to items with fewer
# than 5 options because its letters stopped at E. Here these cells add the option as **F** (everything else is the week-4 code itself).
#
# **Same images and prompts as week 5:** images padded to 896 px, every image labelled "Figure A, B, ...", the same mismatch partners and the
# same prompt texts. Section 4 rebuilds the 9 week-5 cells with this notebook's code and requires the prompts to be character-identical.
#
# **Cost.** About 140,000 first-token passes (35 cells × 2,000 items × 2 models) at ~0.34 s each on an L4 ≈ 13-15 h, plus ~1.5 h of short
# generations. Use `N_LIMIT` to split it over sessions; it resumes where it stopped. This run uses its own folder, so it can run while the
# week-5 reasoning chunks run in another session.

# %%
!pip -q install -U transformers accelerate scipy matplotlib tqdm

# %% [markdown]
# ## 0. Setup

# %%
import os, sys, json, re, gc, time, importlib, hashlib
from getpass import getpass
DRIVE_FOLDER = "MedGemma/Week4"          # the folder that holds runs/medxpertqa_repro_week5 and the helper .py files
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
from exp_utils import RunLog, wilson, mcnemar, now
from mc_utils import (PROMPTS as MC_PROMPTS, EXTRA_PROMPTS as MC_EXTRA, cell_id as mc_cell_id, parse_cell as mc_parse_cell, HIDDEN_Q as MC_HIDDEN_Q,
                      PLACEHOLDER_Q, experiment_of as mc_experiment_of, holm_family_of, target_of, stability_table, letter_bias, breakdown)
from audit_utils import (save_json, rendered_prompts_hash, provenance, parse_letter, compare_clustered, coverage_table, forced_vs_generated)
from week4_utils import (manifest_check, provenance_check, session_versions, image_dependence_did, pooled_contrast, revised_family, model_gap,
                         circular_eval, abstention_table, risk_coverage, calibration_table)
from repro_utils import *
from matrix_utils import (mc_design_cells, plan_cells, transform_options_w6, opts_block_w6, W6_LETTERS, pick_wrong_questions, add_mc_fields,
                          cell_table, holm_within, rotation_pairs, rotation_table, rotation_model_gap, item_groups_generic, item_group_shares,
                          plot_item_groups)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 80)
print("ready; Drive folder:", BASE_DIR)

# %% [markdown]
# ## 1. Settings: everything that defines this run, plus what is taken over from week 5

# %%
MODELS = {"medgemma-4b-it": "google/medgemma-4b-it", "gemma-3-4b-it": "google/gemma-3-4b-it"}
RUN_NAME = "medxpertqa_matrix_week6"
REPRO_RUN = "medxpertqa_repro_week5"
RUN_MODELS = False            # True = load models and score (GPU). False = analysis only (CPU)
RUN_FT, RUN_GEN = True, True
N_LIMIT = None                # e.g. 30000 = at most 30,000 new first-token passes per model in this session (~3 h); None = all
SMOKE_N = 2
GEN_MAX_NEW_TOKENS = 16       # as the week-4 generated cells and the week-5 direct cells

REPRO_DIR = os.path.join(BASE_DIR, "runs", REPRO_RUN)
assert os.path.exists(os.path.join(REPRO_DIR, "config.json")), f"week-5 run not found at {REPRO_DIR}: set DRIVE_FOLDER"
rc5 = json.load(open(os.path.join(REPRO_DIR, "config.json")))["config"]; p5 = rc5["protocol"]
MEDX_SHA = rc5["dataset"].split("@")[1]
PAD_SQUARE, IMAGE_SIZE, N_DRAWS, SEED, LABEL_SINGLE_IMAGE = p5["pad_square"], p5["image_size"], p5["n_draws"], p5["seed"], p5["label_single_image"]
MC_P = {"base": MC_PROMPTS["base"], "imgfirst": MC_EXTRA["imgfirst"], "text": MC_PROMPTS["text"], "norole": MC_PROMPTS["norole"], "plain": MC_PROMPTS["plain"]}
for p_ in ("base", "imgfirst", "text"):    # the week-5 audit prompts must be the week-4 prompts
    r_ = p5["mc_prompts"][p_]
    assert (r_["system"], r_["text"], bool(r_["image_first"])) == (MC_P[p_]["system"], MC_P[p_]["fmt"]("{q}", "{options}"), bool(MC_P[p_].get("image_first"))), p_

DESIGN = mc_design_cells()                  # 41 week-4 cells + 3 image-first cells
WEEK5_FT = set(p5["ft_cells"])
FT_CELLS, SOURCES = plan_cells(DESIGN, {REPRO_RUN: WEEK5_FT}, [REPRO_RUN])
BASE = mc_cell_id("real", "orig", "orig", "base"); IMGF = mc_cell_id("real", "orig", "orig", "imgfirst")
GEN_DESIGN = [BASE, mc_cell_id("black", "orig", "orig", "base"), mc_cell_id("mismatch", "orig", "orig", "base"), mc_cell_id("noimage", "orig", "orig", "text")]
GEN_FROM_WEEK5 = {"gen|img=real|p=direct_qfirst": BASE, "gen|img=real|p=direct": IMGF}   # same prompt and layout, recorded in week 5
GEN_CELLS = [c_ for c_ in GEN_DESIGN if c_ not in GEN_FROM_WEEK5.values()]
display(SOURCES.groupby("source").cell.apply(list).to_frame())
print(len(DESIGN), "design cells |", len(FT_CELLS), "first-token cells run here |", len(GEN_CELLS), "generated cells run here")
assert not (set(FT_CELLS) & WEEK5_FT) and len(FT_CELLS) == 35 and len(GEN_CELLS) == 3

DECISIONS = dict(code="written by Claude in week 6 at the user's request: identical week-4 experiments, no cell run twice (supersedes the 'user writes MedXpertQA code' rule for this notebook)",
                 design="week-4 multiple-choice design (mc_utils.STAGES A-D + E_imgfirst, 44 cells) on the 2,000 MedXpertQA-MM test items",
                 reuse="9 first-token cells and the real-image generated cell read from medxpertqa_repro_week5; never re-scored",
                 adaptation="nota / idk add the extra option as letter F (5-option items); week 4 skipped them for 5-option items only because its letters stopped at E",
                 images="week-5 images: padded to 896 px, every image labelled 'Figure A..'; perturbations applied to each padded image",
                 wrong_question="another item's question stem, different text, different body system where possible, seeded per item (week-4 rule with body system for question type)")
PROTOCOL = dict(dataset=f"TsinghuaC3I/MedXpertQA@{MEDX_SHA} (MM test)", models=MODELS, ft_cells=FT_CELLS, gen_cells=GEN_CELLS, design_cells=DESIGN,
                prompts={k: dict(system=v["system"], text=v["fmt"]("{q}", "{options}"), image_first=bool(v.get("image_first"))) for k, v in MC_P.items()},
                hidden_question=MC_HIDDEN_Q, placeholder_question=PLACEHOLDER_Q, letters=W6_LETTERS, pad_square=PAD_SQUARE, image_size=IMAGE_SIZE,
                n_draws=N_DRAWS, seed=SEED, label_single_image=LABEL_SINGLE_IMAGE, gen_max_new_tokens=GEN_MAX_NEW_TOKENS, gen_parse="parse_letter",
                base_runs={REPRO_RUN: rc5["protocol_hash"]}, decoding="greedy (do_sample=False)")
PHASH = protocol_hash(PROTOCOL)
RUN_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME); GEN_PATH = os.path.join(RUN_DIR, "generated.jsonl")
os.makedirs(RUN_DIR, exist_ok=True)
assert_same_protocol(RUN_DIR, PHASH)
print("protocol hash", PHASH, "| run folder", RUN_DIR)

# %% [markdown]
# ## 2. Data: the same MedXpertQA commit and items as week 5 (checked against the week-5 manifest)

# %%
items, zimg, sha_, medx_files = load_medxpertqa(revision=MEDX_SHA)
prov5 = json.load(open(os.path.join(REPRO_DIR, "provenance.json")))
assert sha_ == MEDX_SHA and len(items) == prov5["n_items"] and all(it["n_opts"] == 5 for it in items), "items differ from the week-5 run: stop"
by_id = {it["item_id"]: it for it in items}
for it in items: it["gold_idx"] = "ABCDE".index(it["gold"])
STORED_MANIFEST = os.path.join(BASE_DIR, "manifests", REPRO_RUN + "_manifest.csv")
mc_ = manifest_check(STORED_MANIFEST, items, recorded_sha=rc5["manifest_sha256"]); display(mc_)
assert mc_.get("same_item_ids") and mc_.get("sha_matches_config"), "items differ from the week-5 run: stop"
MAN_SHA = rc5["manifest_sha256"]

# %%
def get_imgs(it):
    return [pad_square(zimg.get(n), IMAGE_SIZE) if PAD_SQUARE else zimg.get(n) for n in it["images"]]
partners = pick_partners(items, n_draws=N_DRAWS, group_key="body_system", seed=SEED, need_same="n_images")   # identical to week 5
wrong_q = pick_wrong_questions(items, seed=SEED, question_key="stem", prefer_diff="body_system")
cluster_of = {it["item_id"]: it["item_id"] for it in items}
def images_for(it, im_c):
    pim, src = None, it["item_id"]
    if im_c.startswith("mismatch"):
        src = partners[it["item_id"]][int(im_c[8:] or 1) - 1]; pim = get_imgs(by_id[src])
    return shown_images(get_imgs(it), im_c, it["item_id"], pim), src
it0 = next(it for it in items if it["n_images"] == 2)        # the week-5 example item
print("example wrong question for", it0["item_id"], "->", wrong_q[it0["item_id"]][0], ":", wrong_q[it0["item_id"]][1][:150], "...")

# %% [markdown]
# ## 3. Analysis plan (fixed before any new model output; saved once)
#
# * Same tables as the week-4 multiple-choice notebook, over all 44 cells (week-5 + this run), both models, 2,000 items (each item = one cluster).
# * Holm families as in week 4 (`mc_utils.holm_family_of`): A image, B question, C1 option order, C1b option order on a black image,
#   C2 option content (sanity), C3 answer availability (NOTA / cannot tell), D prompt, E image first; per model.
# * A revised: black, white, noise, blur, shuffle, hflip + pooled mismatch (3 draws); no-image cells separately with coverage.
# * Models: MedGemma minus Gemma 3 on every cell (Holm over cells). DiD of the image gap per condition and layout (Holm over rows).
# * Descriptive: circular accuracy (orig + rot1-3), consistency over the 6 orders, letter bias, rotation follow-up (follows the answer vs
#   stays on the letter), abstention, calibration, forced vs generated, item behaviour groups, results by image group (single / multi / figure options).

# %%
plan_path = os.path.join(RUN_DIR, "analysis_plan.json")
if not os.path.exists(plan_path):
    save_json(dict(time=now(), protocol_hash=PHASH, design="week-4 multiple-choice 41 cells + 3 image-first", sources=SOURCES.to_dict("records"),
                   families="mc_utils.holm_family_of per model; revised A family; F4 model gaps over cells; F3 DiD over rows", decisions=DECISIONS), plan_path)
    print("analysis plan saved")
else: print("analysis plan already saved on", json.load(open(plan_path))["time"], "(not overwritten)")

# %% [markdown]
# ## 4. Prompts, and the check that this notebook builds the week-5 cells exactly as they were run

# %%
def build_ft(it, cell):
    im_c, q_c, o_c, p_c = mc_parse_cell(cell)
    tr = transform_options_w6(it["options"], it["gold_idx"], o_c, key=it["item_id"])
    if tr is None: return None
    P = MC_P[p_c]; imgs, src = images_for(it, im_c)
    q_shown = {"orig": it["stem"], "wrong": wrong_q[it["item_id"]][1], "none": MC_HIDDEN_Q, "ph": PLACEHOLDER_Q}[q_c]
    texts = [s[0] for s in tr["shown"]]
    layout = "imgfirst" if P.get("image_first") else "qfirst"
    msgs = build_messages(imgs, P["fmt"](q_shown, opts_block_w6(texts)), P["system"], layout=layout, labelled=(LABEL_SINGLE_IMAGE or len(imgs) > 1))
    return dict(messages=msgs, options=list(W6_LETTERS[:len(texts)]), gold=W6_LETTERS[tr["gold_pos"]],
                meta=dict(img=im_c, q_mode=q_c, o_mode=o_c, prompt_id=p_c, layout=layout, image_from=src,
                          question_from=(wrong_q[it["item_id"]][0] if q_c == "wrong" else it["item_id"]),
                          shown_orig_idx=[s[1] for s in tr["shown"]], n_options=len(texts), group=it["group"], n_images=it["n_images"]))
def make_build_gen(model_name):
    def build(it, cell):
        b = build_ft(it, cell)
        return None if b is None else dict(messages=b["messages"], gold=b["gold"], meta=b["meta"])
    return build
def parse_gen(text, it, cell):
    letter = parse_letter(text, it["n_opts"])
    return dict(parsed=letter, unparsed=letter is None, correct=bool(letter == it["gold"]))

rendered = {f"both :: {c_}": render_messages(build_ft(it0, c_)["messages"]) for c_ in DESIGN}
for c_ in [mc_cell_id("real", "orig", "nota", "base"), mc_cell_id("real", "wrong", "orig", "base"), mc_cell_id("noimage", "none", "orig", "text")]:
    print("=" * 10, c_); print(rendered[f"both :: {c_}"][-900:])
PROMPTS_HASH = rendered_prompts_hash({k: v for k, v in rendered.items() if k.split(" :: ")[1] in FT_CELLS})
save_json(dict(rendered=rendered, prompts_hash=PROMPTS_HASH, protocol_hash=PHASH), os.path.join(RUN_DIR, "rendered_prompts.json"))
rec = json.load(open(os.path.join(REPRO_DIR, "rendered_prompts.json")))["rendered"]
checks = pd.DataFrame([dict(cell=c_, same=rec[f"both :: {c_}"] == rendered[f"both :: {c_}"]) for c_ in sorted(WEEK5_FT & set(DESIGN)) if f"both :: {c_}" in rec])
display(checks); assert len(checks) == 9 and checks.same.all(), "a reused cell is built differently here: STOP"
# the generated real-image cell of week 5 used the same prompt: check it too
b5 = rec.get("medgemma-4b-it :: gen|img=real|p=direct_qfirst")
print("week-5 direct_qfirst prompt identical to the first-token baseline prompt:", b5 == rendered[f"both :: {BASE}"])

# %%
PROV_PATH = os.path.join(RUN_DIR, "provenance.json")
display(provenance_check(list(MODELS.values()), os.path.join(REPRO_DIR, "provenance.json"), os.path.join(RUN_DIR, "provenance_check_vs_week5.json"),
                         dataset_ids=[MEDX_REPO]))
if not os.path.exists(PROV_PATH):
    save_json(provenance(list(MODELS.values()), extra=dict(run_name=RUN_NAME, protocol_hash=PHASH, prompts_hash=PROMPTS_HASH, manifest_sha256=MAN_SHA,
                                                         datasets={MEDX_REPO: MEDX_SHA}, n_items=len(items), ft_cells=FT_CELLS, gen_cells=GEN_CELLS,
                                                         reused={REPRO_RUN: sorted(WEEK5_FT & set(DESIGN)) + list(GEN_FROM_WEEK5)},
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
SCORER_WORDS = ("Yes", "No", "Cannot") + tuple(W6_LETTERS)          # letter F for the added NOTA / 'cannot tell' option

if RUN_MODELS:
    SMOKE_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME + "_smoke"); os.makedirs(SMOKE_DIR, exist_ok=True)
    srun = RunLog(BASE_DIR, RUN_NAME + "_smoke", dict(protocol_hash=PHASH, note="smoke test, never analysed"))
    sm_items = [it0] + [it for it in items if it["n_images"] == 1][:SMOKE_N - 1]
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        run_ft_cells(srun, name, build_scorer_msgs(processor, model, words=SCORER_WORDS), sm_items, FT_CELLS, build_ft, PHASH, progress=False)
        run_gen_cells(os.path.join(SMOKE_DIR, "generated.jsonl"), name, build_generator(processor, model), sm_items, GEN_CELLS,
                      make_build_gen(name), parse_gen, GEN_MAX_NEW_TOKENS, PHASH, progress=False)
        unload()
    sft, sgen = load_jsonl(os.path.join(SMOKE_DIR, "examples.jsonl")), load_jsonl(os.path.join(SMOKE_DIR, "generated.jsonl"))
    display(sft.groupby(["model", "cell"]).agg(mass=("mass", "mean"), conf=("conf", "mean"), sec=("seconds", "mean")).round(3))
    for r in sgen.itertuples(): print(f"{r.model} | {r.cell} | gold {r.gold} | parsed {r.parsed!r} | {r.output!r}")
    sec_ft, sec_gen = sft.groupby("model").seconds.mean(), sgen.groupby("model").seconds.mean()
    est = sum(sec_ft[m] * len(FT_CELLS) * len(items) + sec_gen[m] * len(GEN_CELLS) * len(items) for m in MODELS)
    print(f"estimated full run: {est / 3600:.1f} h (the smoke items include a 2-image item, so this is a slight over-estimate)")
else:
    print("RUN_MODELS = False: smoke test skipped")

# %% [markdown]
# ## 6. Full run (resumable; re-run this cell after a disconnect; `N_LIMIT` splits it over sessions)

# %%
CONFIG = dict(protocol_hash=PHASH, protocol=PROTOCOL, manifest_sha256=MAN_SHA, dataset=f"{MEDX_REPO}@{MEDX_SHA}", prompts_hash=PROMPTS_HASH,
              decisions=DECISIONS, code_commit=os.environ.get("REPO_COMMIT"))
if RUN_MODELS:
    run = RunLog(BASE_DIR, RUN_NAME, CONFIG)
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        if RUN_FT: run_ft_cells(run, name, build_scorer_msgs(processor, model, words=SCORER_WORDS), items, FT_CELLS, build_ft, PHASH, limit=N_LIMIT)
        if RUN_GEN: run_gen_cells(GEN_PATH, name, build_generator(processor, model), items, GEN_CELLS, make_build_gen(name), parse_gen,
                                  GEN_MAX_NEW_TOKENS, PHASH, limit=N_LIMIT)
        unload()
else:
    print("RUN_MODELS = False: nothing scored, config.json untouched")

# %% [markdown]
# ## 7. Record checks: this run, and the whole 44-cell design across the two runs

# %%
ft6, gen6 = load_jsonl(os.path.join(RUN_DIR, "examples.jsonl")), load_jsonl(GEN_PATH)
def applicable(it):
    return {c_: (None if transform_options_w6(it["options"], it["gold_idx"], mc_parse_cell(c_)[2], key=it["item_id"]) is not None
                 else "option transform not applicable") for c_ in FT_CELLS} | {c_: None for c_ in GEN_CELLS}
comp = completion_records(RUN_DIR, list(MODELS), items, applicable)
comp.to_csv(os.path.join(RUN_DIR, "completion_matrix_week6.csv"), index=False)
display(comp.groupby(["model", "status"]).size().unstack(fill_value=0))
for df_, nm in ((ft6, "first-token"), (gen6, "generated")):
    if len(df_): print(nm, "rows:", len(df_), "| other protocol:", int((df_.protocol_hash != PHASH).sum()))
if os.path.exists(os.path.join(RUN_DIR, "config.json")):
    sess, distinct, same = session_versions(RUN_DIR); display(sess); print("same library versions / GPU in every session:", same)

ft5 = load_jsonl(os.path.join(REPRO_DIR, "examples.jsonl"))
EXTRA5 = [mc_cell_id(m, "orig", "orig", "imgfirst") for m in ("mismatch2", "mismatch3")]     # recorded in week 5, outside the 44 cells: used for the pooled image-first DiD
parts = [ft5[ft5.cell.isin(DESIGN + EXTRA5)].assign(source=REPRO_RUN)] + ([ft6.assign(source=RUN_NAME)] if len(ft6) else [])
dft = add_mc_fields(pd.concat(parts, ignore_index=True), {it["item_id"]: it["n_opts"] for it in items}).drop_duplicates(["model", "item_id", "cell"])
for k_ in ("group", "n_images", "body_system", "medical_task", "question_type"): dft[k_] = dft.item_id.map(lambda i: by_id[i][k_])
grid = dft.groupby(["cell", "model"]).size().unstack(fill_value=0).reindex(DESIGN).fillna(0).astype(int)
grid["source"] = SOURCES.set_index("cell").source
display(grid)
missing = grid[(grid[list(MODELS)] < len(items)).any(axis=1)]
print("design cells not yet complete (both models x 2,000):", len(missing)); display(missing)
DESIGN_COMPLETE = len(missing) == 0

# %% [markdown]
# ## 8. Results (all 44 cells; both models; `*_week6.csv`). Chance = 20% (5 options), always-"E" floor = 21.2%.

# %%
OUT = lambda n: os.path.join(RUN_DIR, n)
BLACK = mc_cell_id("black", "orig", "orig", "base"); NOIMG = mc_cell_id("noimage", "orig", "orig", "text")
DRAWS = [mc_cell_id(m, "orig", "orig", "base") for m in ("mismatch", "mismatch2", "mismatch3")]
DRAWS_IF = [c_ for c_ in (mc_cell_id(m, "orig", "orig", "imgfirst") for m in ("mismatch", "mismatch2", "mismatch3")) if (dft.cell == c_).any()]
tab = cell_table(dft, by=("model", "cell"))
tab["experiment"] = tab.cell.map(mc_experiment_of); tab["holm_family"] = tab.cell.map(holm_family_of); tab["target"] = tab.cell.map(target_of)
tab["source"] = tab.cell.map(SOURCES.set_index("cell").source)
tab.to_csv(OUT("table_cells_week6.csv"), index=False)
tab.sort_values(["experiment", "cell", "model"]).round(3)

# %%
# every cell vs the baseline (real image, original question and options); Holm within (model, week-4 family)
cmp_ = compare_clustered(dft[dft.cell.isin(DESIGN)], BASE, cluster_of, holm_family_of, by=("model",)).rename(columns={"experiment": "holm_family"})
cmp_["experiment"] = cmp_.cell.map(mc_experiment_of); cmp_["target"] = cmp_.cell.map(target_of)
cmp_.to_csv(OUT("table_vs_baseline_week6.csv"), index=False)
cmp_.sort_values(["holm_family", "cell", "model"]).round(4)

# %%
# option order on a BLACK image vs the black baseline (position prior without the image effect)
d_blk = dft[dft.cell.str.startswith("img=black|q=orig|o=")]
cmp_blk = compare_clustered(d_blk, BLACK, cluster_of, holm_family_of, by=("model",)).rename(columns={"experiment": "holm_family"})
cmp_blk.to_csv(OUT("table_black_option_order_week6.csv"), index=False); display(cmp_blk.round(4))
cov = coverage_table(dft, by=("model", "cell")); cov.to_csv(OUT("table_coverage_week6.csv"), index=False)
display(cov.sort_values("low_mass_share", ascending=False).head(10).round(3))

# %%
# A revised family: 6 image conditions + pooled mismatch; Holm per model. No-image cells reported separately with coverage.
pooled = pooled_contrast(dft, BASE, DRAWS, cluster_of, by=("model",), label="mismatch (pooled, 3 draws)")
IMG_KEEP = [mc_cell_id(c_, "orig", "orig", "base") for c_ in ("black", "white", "noise", "blur", "shuffle", "hflip")]
fam_A = revised_family(cmp_, IMG_KEEP, pooled, by=("model",)); fam_A.to_csv(OUT("table_image_family_week6.csv"), index=False)
display(fam_A.sort_values(["model", "contrast"]).round(4))
print("no-image cells and their coverage:")
display(cmp_[cmp_.cell.str.startswith("img=noimage|q=orig")].merge(cov, on=["model", "cell"])[["model", "cell", "acc_cell", "change_points", "ci_lo_points", "ci_hi_points", "p_mcnemar", "mean_mass", "low_mass_share"]].round(3))

# %%
a_ = tab[tab.experiment == "A image ablation"].copy(); a_["lab"] = a_.cell.str.extract(r"img=(\w+)")[0] + np.where(a_.cell.str.contains("p=text"), " (text)", "")
fig, axes = plt.subplots(1, 2, figsize=(15, 3.8), sharey=True)
for ax, (mname, g) in zip(axes, a_.groupby("model")):
    ax.bar(g.lab, g.acc, yerr=[g.acc - g.ci_lo, g.ci_hi - g.acc], capsize=3, color="#2a7f9e")
    ax.axhline(0.2, color="gray", ls=":", label="chance 20%"); ax.axhline(g.majority_letter_floor.max(), color="k", ls="--", lw=1, label="always-one-letter floor")
    ax.set_title(mname); ax.tick_params(axis="x", rotation=40); ax.set_ylim(0, 0.5)
axes[0].set_ylabel("accuracy (2,000 items)"); axes[0].legend(); plt.tight_layout(); plt.savefig(OUT("fig_A_images_week6.png"), dpi=150); plt.show()

# %%
# MedGemma vs Gemma 3 on every design cell; Holm over the cells
gap = holm_within(model_gap(dft, DESIGN, list(MODELS), cluster_of), "p_mcnemar", [])
gap.to_csv(OUT("table_model_gap_week6.csv"), index=False); gap.round(4)

# %%
# Does MedGemma depend on the image more than Gemma 3? DiD per image condition and layout; Holm over the rows
did_rows = [image_dependence_did(dft, BASE, [mc_cell_id(c_, "orig", "orig", "base")], list(MODELS), cluster_of, label=f"question first: real vs {c_}")
            for c_ in ("black", "white", "noise", "blur", "shuffle", "hflip")]
did_rows += [image_dependence_did(dft, BASE, DRAWS, list(MODELS), cluster_of, label="question first: real vs mismatch (3 draws)"),
             image_dependence_did(dft, IMGF, [mc_cell_id("black", "orig", "orig", "imgfirst")], list(MODELS), cluster_of, label="image first: real vs black"),
             image_dependence_did(dft, IMGF, DRAWS_IF, list(MODELS), cluster_of, label=f"image first: real vs mismatch ({len(DRAWS_IF)} draws)")]
did = holm_within(pd.concat(did_rows, ignore_index=True), "p", []); did.to_csv(OUT("table_image_dependence_did_week6.csv"), index=False)
did.round(4)

# %% [markdown]
# ### B. Question wrong / removed
# Above chance with a wrong question **and** a wrong image (`mismatch|wrong`) cannot come from reading the image or the question: it comes from
# option text / position priors (or memorised answers). `noimage|none` = options only.

# %%
bq = tab[tab.experiment == "B question removed / wrong"].merge(cmp_[["model", "cell", "change_points", "ci_lo_points", "ci_hi_points", "p_mcnemar", "p_holm"]], on=["model", "cell"])
bq[["model", "cell", "n", "acc", "ci_lo", "ci_hi", "chance", "majority_letter_floor", "mean_conf", "change_points", "p_holm"]].sort_values(["cell", "model"]).round(3)

# %% [markdown]
# ### C. Options: order, removal, absurd, NOTA, "cannot tell"; circular accuracy; letter bias; rotation follow-up

# %%
oc = tab[tab.experiment == "C options changed"].merge(cmp_[["model", "cell", "change_points", "p_holm", "flip_rate"]], on=["model", "cell"], how="left")
oc["added_option_rate"] = oc.apply(lambda r: dft[(dft.model == r.model) & (dft.cell == r.cell)].picked_added_option.mean(), axis=1)
display(oc[["model", "cell", "target", "n", "acc", "chance", "added_option_rate", "change_points", "p_holm", "flip_rate"]].sort_values(["cell", "model"]).round(3))
circ = pd.concat([circular_eval(dft, [mc_cell_id(im_, "orig", o_, "base") for o_ in ("orig", "rot1", "rot2", "rot3")], by=("model", "dataset")).assign(image=im_)
                  for im_ in ("real", "black")], ignore_index=True)
circ.to_csv(OUT("table_circular_eval_week6.csv"), index=False); display(circ.round(3))
stab = pd.concat([stability_table(dft[dft.model == m], img="real").assign(model=m) for m in MODELS], ignore_index=True)
stab.to_csv(OUT("table_order_stability_week6.csv"), index=False); display(stab.round(3))
for m in MODELS:
    print("letter bias,", m, "(pred_share vs gold_share): real image, black image"); display(letter_bias(dft[dft.model == m], BASE)); display(letter_bias(dft[dft.model == m], BLACK))

# %%
# supervisor (2026-11-11): after re-ordering, does the answer follow the option TEXT, or stay on the LETTER?
rot_pairs = pd.concat([rotation_pairs(dft, mc_cell_id, cluster_of, "real"), rotation_pairs(dft, mc_cell_id, cluster_of, "black")], ignore_index=True)
rot_tab = rotation_table(rot_pairs)
rot_gap = pd.concat([rotation_model_gap(rot_pairs, MODELS, cluster_of, o_) for o_ in ("stays_on_letter", "follows_answer")], ignore_index=True)
rot_tab.to_csv(OUT("table_rotation_follow_week6.csv"), index=False); rot_gap.to_csv(OUT("table_rotation_follow_models_week6.csv"), index=False)
display(rot_tab[rot_tab.order == "rot1-3 pooled"].round(1)); display(rot_gap.round(3))

# %%
# abstention ('I cannot tell from the image' added as F), risk-coverage, calibration
IDK_CELLS = [mc_cell_id(im_, "orig", "idk", "base") for im_ in ("real", "black", "mismatch")]
abst = abstention_table(dft, IDK_CELLS, by=("model",), state_of=lambda c_: mc_parse_cell(c_)[0]); abst.to_csv(OUT("table_abstention_week6.csv"), index=False)
display(abst.round(3))
rc = risk_coverage(dft, [BASE, BLACK, DRAWS[0]], by=("model",)); rc.to_csv(OUT("table_risk_coverage_week6.csv"), index=False)
calib = calibration_table(dft, [BASE, IMGF, BLACK, DRAWS[0]], by=("model",)); calib.to_csv(OUT("table_calibration_week6.csv"), index=False)
calib.round(4)

# %% [markdown]
# ### D. Prompt wording

# %%
t4 = tab[tab.experiment.isin(["A image ablation", "D prompt wording", "E image-first prompt"])].copy()
t4["img"] = t4.cell.str.extract(r"img=(\w+)")[0]; t4["prompt"] = t4.cell.str.extract(r"p=(\w+)")[0]
t4 = t4[t4.img.isin(["real", "black", "mismatch"]) & ~t4.cell.str.contains("q=wrong|q=none|q=ph")]
for mname, g in t4.groupby("model"): print("=" * 10, mname); display(g.pivot(index="prompt", columns="img", values="acc").round(3))

# %%
# first-token vs generated answers: the 3 new generated cells + the 2 recorded in week 5 (same prompts)
gen5 = load_jsonl(os.path.join(REPRO_DIR, "generated.jsonl"))
g5 = gen5[gen5.cell.isin(GEN_FROM_WEEK5)].copy(); g5["cell"] = g5.cell.map(GEN_FROM_WEEK5); g5["parsed"] = g5["pred"]
gall = pd.concat([g5[["model", "item_id", "cell", "output", "parsed", "correct", "gold"]]] + ([gen6[["model", "item_id", "cell", "output", "parsed", "correct", "gold"]]] if len(gen6) else []), ignore_index=True)
gall["parsed"] = gall.parsed.where(gall.parsed.notna(), None)
fvg, disagree = forced_vs_generated(dft, gall); fvg.to_csv(OUT("table_forced_vs_generated_week6.csv"), index=False); fvg.round(3)

# %% [markdown]
# ### Item behaviour groups (the supervisor's figure; week-4 definition: real vs text-only and black image)
# "Without the image" = right in **either** the text-only cell or the black-image cell. With 5 options and two tries, a model that guessed
# blindly would land in "right even without the image" for about accuracy(real) × (1 − 0.8²) of the items; that reference is printed.

# %%
ig_variants = {"real vs text only + black (question first)": (BASE, [NOIMG, BLACK]), "real vs black (image first)": (IMGF, [mc_cell_id("black", "orig", "orig", "imgfirst")])}
ig_all = []
for lab, (rcell, wcells) in ig_variants.items():
    t_ = item_groups_generic(dft, rcell, wcells); sh = item_group_shares(t_); sh["variant"] = lab
    acc_r = dft[dft.cell == rcell].groupby("model").correct.mean()
    sh["right_without_if_guessing"] = sh.model.map(lambda m: round(100 * acc_r[m] * (1 - 0.8 ** len(wcells)), 1))
    ig_all.append(sh); display(sh)
    plot_item_groups(sh, f"MedXpertQA: {lab}", OUT(f"fig_item_groups_{re.sub(r'[^a-z]+', '_', lab.lower()).strip('_')}_week6.png"),
                     note="Guessing reference (right even without the image, by luck): " + ", ".join(f"{m} {v}%" for m, v in zip(sh.model, sh.right_without_if_guessing)))
pd.concat(ig_all, ignore_index=True).to_csv(OUT("table_item_groups_week6.csv"), index=False)

# %%
# results by image group (single image, several images, options that name figures) and body system
for mname in MODELS:
    d_ = dft[dft.model == mname]
    for col in ["group", "body_system", "question_type"]:
        print("=" * 10, mname, "by", col); display(breakdown(d_.assign(dataset="MedXpertQA"), col, [BASE, IMGF, NOIMG, BLACK], min_n=20).round(3))

# %% [markdown]
# ## 9. What to read first
# * `table_image_family_week6.csv`, `fig_A_images_week6.png`: what each image condition costs (near chance here; compare with PMC / Omni).
# * `table_image_dependence_did_week6.csv`: MedGemma vs Gemma 3 image dependence per condition and layout.
# * `table_circular_eval_week6.csv`, `table_rotation_follow_week6.csv`, letter bias: option-order effects.
# * `table_abstention_week6.csv` and the NOTA rows of `table_vs_baseline_week6.csv`: answer availability.
# * `fig_item_groups_*_week6.png`: the supervisor's figure for MedXpertQA.

# %%
print("design complete:", DESIGN_COMPLETE, "| tables in", RUN_DIR)
