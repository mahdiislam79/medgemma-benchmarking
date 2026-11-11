# %% [markdown]
# # MedXpertQA multimodal reproduction (week 5): MedGemma 4B vs Gemma 3 4B
#
# **Goal.** Reproduce the MedGemma paper's MedXpertQA-MM accuracy (**24.4** MedGemma 4B / **22.3** Gemma 3 4B; Nature Table 2 = arXiv 2507.05201v3)
# on the same 2,000 test items, and run the audit cells (real / black / mismatched images, question-first vs image-first) on the same items.
# MedXpertQA is out of distribution for MedGemma, so it is the cleanest reproduction anchor. Run name: `medxpertqa_repro_week5`.
#
# **Paper protocol (Table A7):** `"Figure A" + <IMAGE_A> + "Figure B" + <IMAGE_B> + ... + "<QUESTION> Think step by step through each of the multiple choice
# options. You MUST end your response with 'Final Answer:' followed by only the letter corresponding to the correct answer enclosed in parentheses)."`
# The images come first, each labelled. System message "You are a helpful medical assistant." for all models **except MedGemma**. Temperature 0.
# Not stated: max output tokens, answer extraction, what happens when no letter is given. `<QUESTION>` already contains "Answer Choices: (A)...(E)".
# (The MedXpertQA authors' own code is different: question first, then images, two rounds. The MedGemma paper did not use it.)
#
# **Cells (same items, both models):**
# * `gen|img=real|p=paper` — PRIMARY: paper prompt, chain of thought, letter after "Final Answer:". Long (about 1,024 tokens): run in chunks.
# * `gen|img=real|p=direct`, `gen|img=real|p=direct_qfirst` — short generated answer with the audit prompt (checks first-token scoring).
# * `img=...|q=orig|o=orig|p=base/imgfirst` — audit first-token cells (letter A-E): real, black, 3 mismatched image sets, both layouts; plus
#   `img=noimage|...|p=text` (no image at all).
# * optional `gen|img=real|p=paper_qfirst` (`RUN_QFIRST_COT`): the paper prompt with the question first (doubles the long run).
#
# **Rules.** Recorded files are never overwritten; a changed protocol gets a new `RUN_NAME` (the notebook refuses to mix them).
# `RUN_MODELS = False` = analysis only (CPU).

# %%
!pip -q install -U transformers accelerate scipy matplotlib tqdm      # huggingface_hub is left to transformers (an explicit upgrade clashes with Colab's datasets)

# %% [markdown]
# ## 0. Setup

# %%
import os, sys, json, re, gc, time, importlib, hashlib
from getpass import getpass
DRIVE_FOLDER = "MedGemma/Week5"          # must contain the helper .py files; runs/ and manifests/ are created here
try:
    from google.colab import drive
    drive.mount("/content/drive"); BASE_DIR = "/content/drive/MyDrive/" + DRIVE_FOLDER
except ImportError:
    BASE_DIR = "."
os.makedirs(BASE_DIR, exist_ok=True)
for f in ("exp_utils.py", "audit_utils.py", "week4_utils.py", "mc_utils.py", "repro_utils.py"):
    assert os.path.exists(os.path.join(BASE_DIR, f)), f"{f} not found in {BASE_DIR}: run the README first cell (it copies helpers/ from the repo)"
if "HF_TOKEN" not in os.environ: os.environ["HF_TOKEN"] = getpass("Enter your HF token: ")
if BASE_DIR not in sys.path: sys.path.append(BASE_DIR)
import exp_utils, audit_utils, week4_utils, mc_utils, repro_utils
for m_ in (exp_utils, audit_utils, week4_utils, mc_utils, repro_utils): importlib.reload(m_)
from exp_utils import RunLog, wilson, mcnemar, now
from mc_utils import PROMPTS as MC_PROMPTS, EXTRA_PROMPTS as MC_EXTRA, cell_id as mc_cell_id, parse_cell as mc_parse_cell
from audit_utils import build_manifest, save_manifest, provenance, save_json, rendered_prompts_hash, parse_letter
from week4_utils import manifest_check, provenance_check, session_versions, image_dependence_did
from repro_utils import *
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 80)
print("ready; Drive folder:", BASE_DIR)

# %% [markdown]
# ## 1. Settings (everything that defines the protocol is here and goes into `config.json`)

# %%
MODELS = {"medgemma-4b-it": "google/medgemma-4b-it", "gemma-3-4b-it": "google/gemma-3-4b-it"}
RUN_NAME = "medxpertqa_repro_week5"
RUN_MODELS = False                 # True = load models and score (GPU). False = analysis only (CPU)
RUN_FT, RUN_DIRECT, RUN_COT = True, True, True
RUN_QFIRST_COT = False             # optional second long run (paper prompt, question first)
COT_CHUNK = 200                    # long chain-of-thought items per model per session (about 35 s each on an L4); None = all
N_LIMIT = None                     # cap for the short cells per session; None = all
SMOKE_N = 6
MEDX_REVISION = None               # None = latest Hub commit (recorded). After the first session paste the recorded sha here.
PAD_SQUARE, IMAGE_SIZE = True, 896
N_DRAWS, SEED = 3, 0
LABEL_SINGLE_IMAGE = True          # paper template labels every image ("Figure A" + <IMAGE_A> ...). 68 single-image items are composites whose
                                   # panels carry their own letters; set False to label only when there are 2+ images (that is a NEW protocol -> new RUN_NAME)

# Paper prompt (MedGemma technical report, arXiv 2507.05201v3, Table A7). VERIFY character for character against the appendix before the first full run.
PAPER_SYSTEM = "You are a helpful medical assistant."
PAPER_INSTRUCTION = (" Think step by step through each of the multiple choice options. You MUST end your response with 'Final Answer:' "
                     "followed by only the letter corresponding to the correct answer enclosed in parentheses).")
COT_MAX_NEW_TOKENS = 1024          # not stated in the paper; answers that hit the limit are reported
DIRECT_MAX_NEW_TOKENS = 16

GEN_COT = ["gen|img=real|p=paper"] + (["gen|img=real|p=paper_qfirst"] if RUN_QFIRST_COT else [])
GEN_DIRECT = ["gen|img=real|p=direct", "gen|img=real|p=direct_qfirst"]
FT_IMAGES = ["real", "black", "mismatch", "mismatch2", "mismatch3"]
FT_CELLS = [mc_cell_id(im, "orig", "orig", p) for p in ("base", "imgfirst") for im in FT_IMAGES] + [mc_cell_id("noimage", "orig", "orig", "text")]
MC_P = {"base": MC_PROMPTS["base"], "imgfirst": MC_EXTRA["imgfirst"], "text": MC_PROMPTS["text"]}

DECISIONS = dict(code="written by Claude in the week-5 session at the user's request (supersedes the 'user writes MedXpertQA code' rule for this notebook)",
                 scope="paper-style reproduction + audit first-token cells (real / black / 3 mismatched, both layouts, no image)",
                 primary_layout="image first (the paper's layout); question first reported as the comparison",
                 images="every image labelled 'Figure A', 'Figure B', ... in all image cells (stems refer to figures by letter)")
PAPER_TARGETS = {"medgemma-4b-it": 24.4, "gemma-3-4b-it": 22.3}

PROTOCOL = dict(dataset="TsinghuaC3I/MedXpertQA MM test", models=MODELS, gen_cot=GEN_COT, gen_direct=GEN_DIRECT, ft_cells=FT_CELLS,
                paper_system=PAPER_SYSTEM, paper_instruction=PAPER_INSTRUCTION, cot_max_new_tokens=COT_MAX_NEW_TOKENS,
                direct_max_new_tokens=DIRECT_MAX_NEW_TOKENS,
                mc_prompts={p: dict(system=v["system"], text=v["fmt"]("{q}", "{options}"), image_first=bool(v.get("image_first"))) for p, v in MC_P.items()},
                labels="Figure A.. before each image", label_single_image=LABEL_SINGLE_IMAGE, pad_square=PAD_SQUARE, image_size=IMAGE_SIZE, n_draws=N_DRAWS, seed=SEED,
                decoding="greedy (do_sample=False)", letter_rule="letter after the last 'Final Answer:'; none = wrong (lenient fallback reported separately)",
                partner_rule="mismatch = all images of another item, same number of images and body system where possible")
PHASH = protocol_hash(PROTOCOL)
RUN_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME); GEN_PATH = os.path.join(RUN_DIR, "generated.jsonl")
os.makedirs(RUN_DIR, exist_ok=True)
assert_same_protocol(RUN_DIR, PHASH)
print("protocol hash", PHASH, "| run folder", RUN_DIR)

# %% [markdown]
# ## 2. Data: MedXpertQA-MM test, counts, cross-check with the authors' GitHub copy, manifest

# %%
items, zimg, MEDX_SHA, medx_files = load_medxpertqa(revision=MEDX_REVISION)
print("Hub commit:", MEDX_SHA, "| test file:", medx_files["test_file"], "| zip:", medx_files["zip_file"], "| files in zip:", zimg.n_files)
by_id = {it["item_id"]: it for it in items}
c = pd.DataFrame(items)
print(f"items: {len(c)} (paper: 2,000) | images: {c.n_images.sum()} | options per item: {c.n_opts.value_counts().to_dict()}")
print("images per item:", c.n_images.value_counts().sort_index().to_dict())
print("groups:", c.group.value_counts().to_dict(), "| question contains 'Answer Choices':", int(c.has_choices_in_q.sum()))
print("gold letters:", c.gold.value_counts().sort_index().to_dict(), "| chance 20.0% | always-most-common floor:", round(100 * c.gold.value_counts(normalize=True).max(), 1))
display(pd.crosstab(c.medical_task, c.question_type, margins=True))
assert len(c) == 2000 and (c.n_opts == 5).all(), "population differs from 2,000 five-option items: stop and check"

# %%
try:
    xc = medx_crosscheck_github(items); print(json.dumps(xc, indent=1))
except Exception as e:
    xc = dict(error=repr(e)[:200]); print("GitHub cross-check not possible:", xc)
missing = []
for it in items:
    for n in it["images"]:
        try: zimg.member(n)
        except KeyError: missing.append(n)
print("images listed in the test file but missing from the zip:", len(missing), missing[:5])
assert not missing, "some images are missing: stop"

# %%
img_sha = {}
for it in items:
    it["image_sha256"] = [img_sha.setdefault(n, zimg.sha256(n)) for n in it["images"]]
man = build_manifest([dict(it) for it in items], dataset_version=f"{MEDX_REPO}@{MEDX_SHA}")
STORED_MANIFEST = os.path.join(BASE_DIR, "manifests", RUN_NAME + "_manifest.csv")
if os.path.exists(STORED_MANIFEST):
    cfg_p = os.path.join(RUN_DIR, "config.json")
    rec_sha = json.load(open(cfg_p))["config"].get("manifest_sha256") if os.path.exists(cfg_p) else None
    display(manifest_check(STORED_MANIFEST, items, recorded_sha=rec_sha))
    MAN_SHA = hashlib.sha256(open(STORED_MANIFEST, "rb").read()).hexdigest()
else:
    _, MAN_SHA = save_manifest(man, BASE_DIR, RUN_NAME + "_manifest"); print("manifest written:", STORED_MANIFEST, MAN_SHA)

# %%
def get_imgs(it):
    return [pad_square(zimg.get(n), IMAGE_SIZE) if PAD_SQUARE else zimg.get(n) for n in it["images"]]
partners = pick_partners(items, n_draws=N_DRAWS, group_key="body_system", seed=SEED, need_same="n_images")
cluster_of = {it["item_id"]: it["item_id"] for it in items}      # every item has its own images: the item is the cluster
it0 = next(it for it in items if it["n_images"] == 2)
fig, ax = plt.subplots(1, 4, figsize=(11, 3))
for a, (title, im) in zip(ax, [("real A", get_imgs(it0)[0]), ("real B", get_imgs(it0)[1]),
                               ("black A", shown_images(get_imgs(it0), "black", it0["item_id"])[0]),
                               ("mismatch A", get_imgs(by_id[partners[it0["item_id"]][0]])[0])]):
    a.imshow(im); a.set_title(title, fontsize=9); a.axis("off")
plt.suptitle(it0["stem"][:160] + "...", fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Analysis plan (fixed BEFORE any model output is seen; saved once to `analysis_plan.json`)
#
# * **Reproduction (no test):** PRIMARY cell `gen|img=real|p=paper`, accuracy over all 2,000 items (Wilson 95% CI; items are independent).
#   Unparsed answers (no letter after "Final Answer:") count as wrong and are reported. "Reproduced" only if the paper's number is inside our CI.
#   Reported also by group: single image (1,581), several images, options that name figures.
# * **Holm families:**
#   * `F2_protocol`: chain of thought (paper) vs direct short answer, same layout (image first), per model.
#   * `F3_layout`: image first vs question first per model: first-token real cell; direct generated cell.
#   * `F3_did`: image-dependence difference between models per layout (real vs black; real vs pooled mismatch).
#   * `F4_models`: MedGemma minus Gemma 3 on each first-token cell and on the generated real cells.
# * Descriptive: forced (first-token) vs generated agreement, letter distribution, no-image text cell vs chance, token limits, seconds per item.

# %%
ANALYSIS_PLAN = dict(time=now(), protocol_hash=PHASH, primary_cell="gen|img=real|p=paper",
                     families=dict(F2_protocol="gen paper (CoT) vs gen direct, image first, per model (McNemar)",
                                   F3_layout="imgfirst vs qfirst per model: ft real; gen direct",
                                   F3_did="model DiD of image gap per layout: real vs black, real vs mismatch(3 pooled)",
                                   F4_models="MedGemma minus Gemma 3 on each ft cell and on gen real cells"),
                     ci="Wilson for accuracies; item bootstrap for differences", reproduced_rule="paper value inside our 95% CI", decisions=DECISIONS)
plan_path = os.path.join(RUN_DIR, "analysis_plan.json")
if not os.path.exists(plan_path): save_json(ANALYSIS_PLAN, plan_path); print("analysis plan saved")
else: print("analysis plan already saved on", json.load(open(plan_path))["time"], "(not overwritten)")

# %% [markdown]
# ## 4. Prompts as the models receive them, and provenance

# %%
def images_for(it, im_c):
    pim, src = None, it["item_id"]
    if im_c.startswith("mismatch"):
        src = partners[it["item_id"]][int(im_c[8:] or 1) - 1]; pim = get_imgs(by_id[src])
    return shown_images(get_imgs(it), im_c, it["item_id"], pim), src
def make_build_gen(model_name):
    def build(it, cell):
        p = cell.split("p=")[1]; im_c = cell.split("|")[1].split("=")[1]
        imgs, src = images_for(it, im_c)
        layout = "qfirst" if p.endswith("qfirst") else "imgfirst"
        if p.startswith("paper"):
            msgs = build_messages(imgs, it["question"] + PAPER_INSTRUCTION, system_for(model_name, PAPER_SYSTEM), layout=layout, labelled=(LABEL_SINGLE_IMAGE or len(imgs) > 1))
        else:   # direct: the audit prompt (same text as the first-token cells), short generated answer
            P = MC_P["base"]; msgs = build_messages(imgs, P["fmt"](it["stem"], opts_block(it["options"])), P["system"], layout=layout, labelled=(LABEL_SINGLE_IMAGE or len(imgs) > 1))
        return dict(messages=msgs, gold=it["gold"], meta=dict(img=im_c, prompt_id=p, layout=layout, image_from=src, group=it["group"], n_images=it["n_images"]))
    return build
def build_ft(it, cell):
    im_c, q_c, o_c, p_c = mc_parse_cell(cell)
    P = MC_P[p_c]
    imgs, src = images_for(it, im_c)
    layout = "imgfirst" if P.get("image_first") else "qfirst"
    msgs = build_messages(imgs, P["fmt"](it["stem"], opts_block(it["options"])), P["system"], layout=layout, labelled=(LABEL_SINGLE_IMAGE or len(imgs) > 1))
    return dict(messages=msgs, options=list(LETTERS[:it["n_opts"]]), gold=it["gold"],
                meta=dict(img=im_c, prompt_id=p_c, layout=layout, image_from=src, group=it["group"], n_images=it["n_images"]))
def parse_gen(text, it, cell):
    p = cell.split("p=")[1]
    if p.startswith("paper"):
        letter, src = parse_final_letter(text, it["n_opts"]); len_ = lenient_letter(text, it["n_opts"])
    else:
        letter = parse_letter(text, it["n_opts"]); src = "short_answer" if letter else "none"; len_ = letter
    return dict(pred=letter, pred_source=src, pred_lenient=(letter or len_), unparsed=letter is None,
                correct=bool(letter == it["gold"]), correct_lenient=bool((letter or len_) == it["gold"]))

rendered = {}
for m in MODELS:
    for cell in GEN_COT + GEN_DIRECT: rendered[f"{m} :: {cell}"] = render_messages(make_build_gen(m)(it0, cell)["messages"])
for cell in FT_CELLS: rendered[f"both :: {cell}"] = render_messages(build_ft(it0, cell)["messages"])
for k in [f"medgemma-4b-it :: {GEN_COT[0]}", f"gemma-3-4b-it :: {GEN_COT[0]}", f"both :: {FT_CELLS[0]}", f"both :: {FT_CELLS[5]}", f"both :: {FT_CELLS[-1]}"]:
    print("=" * 10, k); print(rendered[k][:1500])
PROMPTS_HASH = rendered_prompts_hash(rendered)
save_json(dict(rendered=rendered, prompts_hash=PROMPTS_HASH, protocol_hash=PHASH), os.path.join(RUN_DIR, "rendered_prompts.json"))

# %%
from transformers import AutoProcessor
for name, mid in MODELS.items():
    proc = AutoProcessor.from_pretrained(mid)
    print("=" * 20, name); print(proc.apply_chat_template(make_build_gen(name)(it0, GEN_COT[0])["messages"], add_generation_prompt=True, tokenize=False)[:1500])

# %%
PROV_PATH = os.path.join(RUN_DIR, "provenance.json")
if os.path.exists(PROV_PATH):
    display(provenance_check(list(MODELS.values()), PROV_PATH, os.path.join(RUN_DIR, "provenance_check_week5.json"), dataset_ids=[MEDX_REPO]))
else:
    prov = provenance(list(MODELS.values()), extra=dict(run_name=RUN_NAME, protocol_hash=PHASH, prompts_hash=PROMPTS_HASH, manifest_sha256=MAN_SHA,
                                                        datasets={MEDX_REPO: MEDX_SHA}, github_crosscheck=xc, n_items=len(items),
                                                        cells=dict(gen_cot=GEN_COT, gen_direct=GEN_DIRECT, ft=FT_CELLS), code_commit=os.environ.get("REPO_COMMIT")))
    save_json(prov, PROV_PATH); print(json.dumps(prov["models"], indent=1))

# %% [markdown]
# ## 5. Smoke test (GPU) into `<RUN_NAME>_smoke`: outputs printed in full, seconds per item, and a cost estimate

# %%
MODEL_GLOBALS = ("model", "processor", "score", "generate", "old", "gen_fn")   # every notebook name that can hold a model
def unload():
    """Free the GPU: drop every notebook variable that holds a model, then clear the cache.
    (week-6 fix: the old unload(model, processor) only deleted its own local names, so the previous model stayed on the GPU.)"""
    for v in MODEL_GLOBALS: globals().pop(v, None)
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass

def load_model(mid):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    unload()                                   # also clears a model left over from an interrupted cell
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto").eval()
    off = sorted({str(v) for v in (getattr(model, "hf_device_map", None) or {}).values() if str(v) in ("cpu", "disk")})
    if off:
        raise RuntimeError(f"{mid}: part of the model was placed on {off} because GPU memory is full; this makes generation "
                           "~10x slower. Restart the session (Runtime > Restart session) and run again.")
    if torch.cuda.is_available():
        print(f"{mid} on {torch.cuda.get_device_name(0)}: {torch.cuda.memory_allocated() / 1e9:.1f} GB allocated, "
              f"{torch.cuda.mem_get_info()[0] / 1e9:.1f} GB free")
    return processor, model

if RUN_MODELS:
    SMOKE_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME + "_smoke"); os.makedirs(SMOKE_DIR, exist_ok=True)
    smoke = [next(it for it in items if it["group"] == g) for g in ("single", "multi", "figure_option")] + items[:SMOKE_N - 3]
    for name, mid in MODELS.items():
        processor, model = load_model(mid); gen_fn = build_generator(processor, model)
        run_gen_cells(os.path.join(SMOKE_DIR, "generated.jsonl"), name, gen_fn, smoke, GEN_COT[:1] + GEN_DIRECT[:1], make_build_gen(name), parse_gen,
                      COT_MAX_NEW_TOKENS, PHASH, progress=False)
        unload()
    sm = load_jsonl(os.path.join(SMOKE_DIR, "generated.jsonl"))
    for r in sm[sm.cell == GEN_COT[0]].itertuples():
        print(f"--- {r.model} | {r.item_id} ({r.group}, {r.n_images} img) | gold {r.gold} | parsed {r.pred} ({r.pred_source}) | {r.n_new_tokens} tokens, hit limit {r.hit_limit}, {r.seconds}s\n{r.output[-500:]}")
    sec = sm[sm.cell == GEN_COT[0]].groupby("model").seconds.mean()
    print("seconds per chain-of-thought item:", sec.round(1).to_dict(), "| estimated hours for 2,000 items per model:", (sec * 2000 / 3600).round(1).to_dict())
else:
    print("RUN_MODELS = False: smoke test skipped")

# %% [markdown]
# ## 6. Full run (resumable). Short cells first, then the long chain-of-thought cell in chunks of `COT_CHUNK` items per model per session.

# %%
CONFIG = dict(protocol_hash=PHASH, protocol=PROTOCOL, manifest_sha256=MAN_SHA, dataset=f"{MEDX_REPO}@{MEDX_SHA}", prompts_hash=PROMPTS_HASH,
              decisions=DECISIONS, code_commit=os.environ.get("REPO_COMMIT"))
if RUN_MODELS:
    run = RunLog(BASE_DIR, RUN_NAME, CONFIG)
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        if RUN_FT: run_ft_cells(run, name, build_scorer_msgs(processor, model), items, FT_CELLS, build_ft, PHASH, limit=N_LIMIT)
        gen_fn = build_generator(processor, model)
        if RUN_DIRECT: run_gen_cells(GEN_PATH, name, gen_fn, items, GEN_DIRECT, make_build_gen(name), parse_gen, DIRECT_MAX_NEW_TOKENS, PHASH, limit=N_LIMIT)
        if RUN_COT: run_gen_cells(GEN_PATH, name, gen_fn, items, GEN_COT, make_build_gen(name), parse_gen, COT_MAX_NEW_TOKENS, PHASH, limit=COT_CHUNK)
        unload()
else:
    print("RUN_MODELS = False: nothing scored, config.json untouched")

# %% [markdown]
# ## 7. Record checks

# %%
ft = load_jsonl(os.path.join(RUN_DIR, "examples.jsonl")); gen = load_jsonl(GEN_PATH)
print("first-token rows:", len(ft), "| generated rows:", len(gen))
ALL_GEN = GEN_COT + GEN_DIRECT
comp = completion_records(RUN_DIR, list(MODELS), items, lambda it: {c_: None for c_ in FT_CELLS + ALL_GEN})
comp.to_csv(os.path.join(RUN_DIR, "completion_matrix_week5.csv"), index=False)
display(comp.groupby(["model", "cell", "status"]).size().unstack(fill_value=0))
chk = []
for df_, name_ in ((ft, "first-token"), (gen, "generated")):
    if not len(df_): continue
    chk.append(dict(rows=name_, n=len(df_), other_protocol=int((df_.protocol_hash != PHASH).sum()),
                    gold_mismatch=int((df_.gold != df_.item_id.map(lambda i: by_id[i]["gold"])).sum())))
display(pd.DataFrame(chk))
if os.path.exists(os.path.join(RUN_DIR, "config.json")):
    sess, distinct, same = session_versions(RUN_DIR); display(sess); print("same library versions / GPU in every session:", same)

# %% [markdown]
# ## 8. Results tables (`*_week5.csv`)

# %%
OUT = lambda n: os.path.join(RUN_DIR, n)
models = list(MODELS)
if len(gen):
    rows = []
    for (m, cell), g in gen.groupby(["model", "cell"]):
        for grp, h in [("all", g)] + list(g.groupby("group")):
            r = dict(model=m, cell=cell, group=grp, **acc_row(h.correct.astype(bool)))
            r.update(acc_lenient=h.correct_lenient.mean(), unparsed_share=h.unparsed.mean(), hit_limit_share=h.hit_limit.mean(),
                     mean_new_tokens=h.n_new_tokens.mean(), seconds_per_item=h.seconds.mean())
            if cell == GEN_COT[0] and grp == "all":   # 'reproduced' is only judged on the complete population
                r.update(paper=PAPER_TARGETS[m], complete=r["n"] == len(items),
                         reproduced=paper_check(100 * r["acc"], 100 * r["ci_lo"], 100 * r["ci_hi"], PAPER_TARGETS[m]) if r["n"] == len(items) else None)
            rows.append(r)
    gen_tab = pd.DataFrame(rows); gen_tab.to_csv(OUT("table_medx_generated_week5.csv"), index=False)
    display(gen_tab[gen_tab.group == "all"].round(3))
    display(gen_tab[gen_tab.cell == GEN_COT[0]].pivot_table(index="group", columns="model", values=["n", "acc"]).round(3))

# %%
tests = []
if len(ft):
    ft_tab = summarise_acc(ft, by=("model", "cell")).merge(coverage_ft(ft).drop(columns="n"), on=["model", "cell"], how="left")
    ft_tab.to_csv(OUT("table_medx_ft_cells_week5.csv"), index=False); display(ft_tab.round(3))
    display(letter_distribution(ft, mc_cell_id("real", "orig", "orig", "imgfirst")))
    for m in models:
        t = paired_gap(ft[ft.model == m], mc_cell_id("real", "orig", "orig", "base"), mc_cell_id("real", "orig", "orig", "imgfirst"),
                       label="first-token real: image-first minus question-first"); t["family"] = "F3_layout"; tests.append(t)
    t = model_gap_values(ft, FT_CELLS, models); t["family"] = "F4_models"; t["contrast"] = "MedGemma minus Gemma 3 (first-token)"; tests.append(t)
    for p in ("base", "imgfirst"):
        for others, lab in (([mc_cell_id("black", "orig", "orig", p)], "real vs black"),
                            ([mc_cell_id(f"mismatch{s}", "orig", "orig", p) for s in ("", "2", "3")], "real vs mismatch (3 pooled)")):
            d = image_dependence_did(ft, mc_cell_id("real", "orig", "orig", p), others, models, cluster_of, label=f"{p}: {lab}")
            d = d.rename(columns={"did_points": "diff_points"}); d["family"] = "F3_did"; tests.append(d)
if len(gen):
    g_ = gen.assign(correct=gen.correct.astype(float))
    for m in models:
        h = g_[g_.model == m]
        t = paired_gap(h, "gen|img=real|p=direct_qfirst", "gen|img=real|p=direct", label="direct generated: image-first minus question-first")
        t["family"] = "F3_layout"; tests.append(t)
        t = paired_gap(h, "gen|img=real|p=direct", GEN_COT[0], label="chain of thought (paper) minus direct, image first")
        t["family"] = "F2_protocol"; tests.append(t)
    t = model_gap_values(g_, GEN_COT + GEN_DIRECT, models); t["family"] = "F4_models"; t["contrast"] = "MedGemma minus Gemma 3 (generated)"; tests.append(t)
if tests:
    TESTS = holm_by_family(pd.concat(tests, ignore_index=True)); TESTS.to_csv(OUT("table_medx_tests_week5.csv"), index=False)
    show = [c_ for c_ in ["family", "model", "cell", "contrast", "n", "diff_points", "ci_lo_points", "ci_hi_points", "p", "p_holm", "test"] if c_ in TESTS]
    display(TESTS[show].round(4))

# %%
if len(ft) and len(gen):   # forced (first-token) vs generated short answers, same prompt and layout
    rows = []
    for m in models:
        for fcell, gcell in ((mc_cell_id("real", "orig", "orig", "imgfirst"), "gen|img=real|p=direct"), (mc_cell_id("real", "orig", "orig", "base"), "gen|img=real|p=direct_qfirst")):
            a = ft[(ft.model == m) & (ft.cell == fcell)].set_index("item_id"); b = gen[(gen.model == m) & (gen.cell == gcell)].set_index("item_id")
            j = a.join(b[["pred", "correct", "unparsed"]], rsuffix="_gen", how="inner")
            if not len(j): continue
            parsed = j[~j.unparsed]
            rows.append(dict(model=m, forced=fcell, generated=gcell, n=len(j), parse_rate=1 - j.unparsed.mean(), agreement_parsed=(parsed.pred == parsed.pred_gen).mean(),
                             acc_forced=j.correct.mean(), acc_generated=j.correct_gen.astype(float).mean(),
                             p_mcnemar=mcnemar(j.correct.astype(bool).values, j.correct_gen.astype(bool).values)[2]))
    fvg = pd.DataFrame(rows); fvg.to_csv(OUT("table_medx_forced_vs_generated_week5.csv"), index=False); display(fvg.round(4))

# %% [markdown]
# ## 9. Comparison with the paper and protocol differences
#
# Read `table_medx_generated_week5.csv`, cell `gen|img=real|p=paper`, group `all`. Use *reproduced* only where `reproduced == True`.
#
# | Item | Paper | Ours |
# |---|---|---|
# | Test items | MedXpertQA MM test, 2,000 | same (Hub commit in `provenance.json`; GitHub copy cross-checked) |
# | Prompt | Table A7: labelled images first, question, step-by-step instruction | same text (verify verbatim) |
# | System message | none for MedGemma, "medical assistant" for Gemma 3 | same |
# | Image | padded and resized to 896 | same (`pad_square`) |
# | Decoding | temperature 0 | greedy, max 1,024 new tokens (paper: not stated); share hitting the limit reported |
# | Answer extraction | not stated | letter after the last "Final Answer:"; none = wrong; lenient version reported |

# %%
if len(gen):
    r = gen_tab[(gen_tab.cell == GEN_COT[0]) & (gen_tab.group == "all")]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for j, m in enumerate(models):
        rr = r[r.model == m]
        if not len(rr): continue
        rr = rr.iloc[0]
        ax.errorbar([j], [100 * rr.acc], yerr=[[100 * (rr.acc - rr.ci_lo)], [100 * (rr.ci_hi - rr.acc)]], fmt="o", capsize=4, color=["#1f77b4", "#ff7f0e"][j])
        ax.plot([j - 0.25, j + 0.25], [PAPER_TARGETS[m]] * 2, "k--", lw=1)
    ax.axhline(20, color="grey", lw=0.8, ls=":"); ax.set_xticks(range(len(models))); ax.set_xticklabels(models, fontsize=8)
    ax.set_ylabel("accuracy (%)"); ax.set_title("MedXpertQA-MM, paper prompt (dashed = paper, dotted = chance)", fontsize=9); ax.set_ylim(0, 50)
    plt.tight_layout(); plt.savefig(OUT("fig_medx_paper_compare_week5.png"), dpi=150); plt.show()
