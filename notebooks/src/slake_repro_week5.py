# %% [markdown]
# # SLAKE reproduction (week 5): MedGemma 4B vs Gemma 3 4B
#
# **Goal.** Reproduce the MedGemma paper's SLAKE (English) numbers for both models on the same 1,061 test questions, and measure how much
# the scoring protocol and the image position move them. Run name: `slake_repro_week5`.
#
# | Paper metric (Table 9 of arXiv 2507.05201v3 = Nature Ext. Data Table 2) | MedGemma 4B | Gemma 3 4B |
# |---|---|---|
# | Overall token F1 (all 1,061) | 72.3 | 40.2 |
# | Open-ended token recall (645 open) | 63.3 | 33.3 |
# | Closed-ended accuracy | 87.6 | 53.0 |
#
# **Paper protocol (Table A7):** image first, then the question, then *"You may write out your argument before stating your final very short,
# definitive, and concise answer (if possible, a single word or the letter corresponding to your answer choice) X in the format "Final Answer: X""*.
# System message "You are a helpful medical assistant." for all models **except MedGemma**. Temperature 0. Not stated: token-F1 definition,
# max output tokens, whether "closed" means all closed questions or only yes/no.
#
# **Two kinds of cells (same items, both models):**
# * *Paper-style generation* (`gen|...`): greedy generation with the paper prompt, answer = text after "Final Answer:". All 1,061 questions.
# * *Audit first-token cells* (`img=...|q=orig|p=base/imgfirst`): exactly the VQA-RAD audit prompt and scoring, on the yes/no questions,
#   with real, black and three mismatched images, question-first (`base`) and image-first (`imgfirst`).
#
# **Rules.** Recorded files are never overwritten. A changed prompt/cell/setting gets a new `RUN_NAME` (the notebook refuses to mix protocols).
# `RUN_MODELS = False` = analysis only (CPU), nothing is scored and `config.json` is not touched.
#
# **How to run.** (1) Run the repo's first cell (README) so the helpers are in the Drive folder. (2) Set `DRIVE_FOLDER` below.
# (3) GPU runtime, `RUN_MODELS = True`, run sections 0-5 and check the smoke test. (4) Run section 6 (resumable; re-run after a disconnect).
# (5) Sections 7-9 make the tables; they also run on a CPU with `RUN_MODELS = False`.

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
for f in ("exp_utils.py", "audit_utils.py", "week4_utils.py", "repro_utils.py"):
    assert os.path.exists(os.path.join(BASE_DIR, f)), f"{f} not found in {BASE_DIR}: run the README first cell (it copies helpers/ from the repo)"
if "HF_TOKEN" not in os.environ: os.environ["HF_TOKEN"] = getpass("Enter your HF token: ")
if BASE_DIR not in sys.path: sys.path.append(BASE_DIR)
import exp_utils, audit_utils, week4_utils, repro_utils
for m_ in (exp_utils, audit_utils, week4_utils, repro_utils): importlib.reload(m_)
from exp_utils import PROMPTS as YN_PROMPTS, cell_id, parse_cell, RunLog, wilson, mcnemar, now
from audit_utils import build_manifest, save_manifest, completion_summary, provenance, save_json, rendered_prompts_hash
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
RUN_NAME = "slake_repro_week5"
RUN_MODELS = False            # True = load models and score (GPU). False = analysis only from the saved records (CPU)
RUN_FT, RUN_GEN = True, True  # which kinds of cells to run when RUN_MODELS = True
N_LIMIT = None                # e.g. 200 = at most 200 new passes per model per kind in this session (chunks); None = all
SMOKE_N = 12                  # items per model in the smoke test (written to RUN_NAME + "_smoke", never to the main run)
SLAKE_REVISION = None         # None = latest Hub commit (recorded). After the first session, paste the recorded sha here.
PAD_SQUARE, IMAGE_SIZE = True, 896     # paper: images padded to square and resized to 896 x 896
N_DRAWS, SEED = 3, 0                   # three mismatched-image draws, as in the audit

# Paper prompt (MedGemma technical report, arXiv 2507.05201v3, Table A7). VERIFY character for character against the appendix before the first full run.
PAPER_SYSTEM = "You are a helpful medical assistant."      # "MI"; not used for MedGemma (Table A7 caption)
PAPER_INSTRUCTION = ('You may write out your argument before stating your final very short, definitive, and concise answer '
                     '(if possible, a single word or the letter corresponding to your answer choice) X in the format "Final Answer: X": ')
PAPER_JOIN = "\n"             # how <QUESTION> and the instruction are joined (not stated in the paper)
GEN_MAX_NEW_TOKENS = 512      # not stated in the paper; the share of answers that hit this limit is reported

GEN_CELLS = ["gen|img=real|p=paper",          # paper layout: image first (PRIMARY reproduction cell)
             "gen|img=real|p=paper_qfirst",   # same prompt, question first
             "gen|img=black|p=paper"]         # paper layout with a black image: how much of the paper-style score needs the image
FT_IMAGES = ["real", "black", "mismatch", "mismatch2", "mismatch3"]
FT_CELLS = [cell_id(im, "orig", p) for p in ("base", "imgfirst") for im in FT_IMAGES]   # audit prompts, yes/no questions only

# Decisions taken on 2026-11-10 (Mahdi: "then do it"); recorded so the report can cite them
DECISIONS = dict(code="written by Claude in the week-5 session at the user's request",
                 scope="paper-style reproduction + audit first-token cells (real / black / 3 mismatched, both layouts)",
                 primary_layout="image first (the paper's layout); question first reported as the comparison",
                 closed_definition="closed accuracy reported on ALL closed questions and on the yes/no subset; the paper's choice is unknown")
PAPER_TARGETS = {("medgemma-4b-it", "overall_f1"): 72.3, ("medgemma-4b-it", "open_recall"): 63.3, ("medgemma-4b-it", "closed_acc"): 87.6,
                 ("gemma-3-4b-it", "overall_f1"): 40.2, ("gemma-3-4b-it", "open_recall"): 33.3, ("gemma-3-4b-it", "closed_acc"): 53.0}

PROTOCOL = dict(dataset="BoKelvin/SLAKE (English test)", models=MODELS, gen_cells=GEN_CELLS, ft_cells=FT_CELLS,
                paper_system=PAPER_SYSTEM, paper_instruction=PAPER_INSTRUCTION, paper_join=PAPER_JOIN, gen_max_new_tokens=GEN_MAX_NEW_TOKENS,
                ft_prompts={p: dict(system=YN_PROMPTS[p]["system"], text=YN_PROMPTS[p]["text"], options=YN_PROMPTS[p]["options"],
                                    image_first=bool(YN_PROMPTS[p].get("image_first"))) for p in ("base", "imgfirst")},
                pad_square=PAD_SQUARE, image_size=IMAGE_SIZE, n_draws=N_DRAWS, seed=SEED, decoding="greedy (do_sample=False)",
                answer_rule="Final Answer text, else last non-empty line; normalised (lowercase, no punctuation/articles)",
                closed_rule="normalised exact match; yes/no gold -> first word must match", f1_rule="token F1 on Gemma SentencePiece tokens of the normalised answers (Med-Gemini definition); whitespace-token F1 also reported",
                recall_rule="share of gold tokens present in the answer, same two tokenisations",
                metrics_computed="in the analysis section from the stored answer text (not at run time)")
PHASH = protocol_hash(PROTOCOL)
RUN_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME); GEN_PATH = os.path.join(RUN_DIR, "generated.jsonl")
os.makedirs(RUN_DIR, exist_ok=True)
assert_same_protocol(RUN_DIR, PHASH)
print("protocol hash", PHASH, "| run folder", RUN_DIR)

# %% [markdown]
# ## 2. Data: SLAKE English test, counts, manifest

# %%
items, zimg, SLAKE_SHA, raw_counts = load_slake(revision=SLAKE_REVISION)
print("Hub commit:", SLAKE_SHA, "| raw test rows:", raw_counts)
by_id = {it["item_id"]: it for it in items}
c = pd.DataFrame(items)
print(f"English test questions: {len(c)} (paper: 1,061) | images: {c.image_id.nunique()}")
display(c.groupby("answer_type").size().rename("n").to_frame().T)
print("closed questions with a yes/no answer:", int(c.is_yesno.sum()), "| other closed:", int(((c.answer_type == 'CLOSED') & ~c.is_yesno).sum()))
print("yes/no prevalence (yes share):", round((c[c.is_yesno].gold_yesno == "yes").mean(), 3))
display(c[(c.answer_type == "CLOSED") & ~c.is_yesno][["question", "answer"]].head(8))
display(pd.crosstab(c.modality, c.answer_type, margins=True))
assert len(c) == 1061, "count differs from the paper's 1,061: stop and check the split / language filter"

# %%
# train/test image overlap (SLAKE splits by image; expected 0)
from huggingface_hub import hf_hub_download
tr = json.load(open(hf_hub_download(SLAKE_REPO, "train.json", repo_type="dataset", revision=SLAKE_SHA)))
va = json.load(open(hf_hub_download(SLAKE_REPO, "validation.json", repo_type="dataset", revision=SLAKE_SHA)))
n_en = {"train": sum(r.get("q_lang") == "en" for r in tr), "validation": sum(r.get("q_lang") == "en" for r in va), "test": len(items)}
print("English questions per split:", n_en, "| official split used by Med-Gemini/MedGemma: train 4,919, validation 1,053, test 1,061")
if n_en != {"train": 4919, "validation": 1053, "test": 1061}: print("WARNING: split sizes differ from the official English split: stop and check the source")
test_imgs = set(c.image_id); print("test images also in train:", len(test_imgs & {r["img_name"] for r in tr}),
                                  "| in validation:", len(test_imgs & {r["img_name"] for r in va}))

# %%
# image hashes + manifest. The manifest is written once; later sessions only compare against it.
img_sha = {n: zimg.sha256(n) for n in sorted(test_imgs)}
for it in items: it["image_sha256"] = img_sha[it["image_id"]]
man = build_manifest([{k: v for k, v in it.items()} for it in items], dataset_version=f"{SLAKE_REPO}@{SLAKE_SHA}")
STORED_MANIFEST = os.path.join(BASE_DIR, "manifests", RUN_NAME + "_manifest.csv")
if os.path.exists(STORED_MANIFEST):
    cfg_p = os.path.join(RUN_DIR, "config.json")
    rec_sha = json.load(open(cfg_p))["config"].get("manifest_sha256") if os.path.exists(cfg_p) else None
    display(manifest_check(STORED_MANIFEST, items, recorded_sha=rec_sha))      # same ids and gold answers as when the run started?
    MAN_SHA = hashlib.sha256(open(STORED_MANIFEST, "rb").read()).hexdigest()   # the stored file stays the reference
else:
    _, MAN_SHA = save_manifest(man, BASE_DIR, RUN_NAME + "_manifest"); print("manifest written:", STORED_MANIFEST, MAN_SHA)

# %%
# images, partners, clusters
def get_img(it):
    im = zimg.get(it["img_name"]); return pad_square(im, IMAGE_SIZE) if PAD_SQUARE else im
yn_items = [it for it in items if it["is_yesno"]]
partners = pick_partners(items, n_draws=N_DRAWS, group_key="modality", seed=SEED)   # a different image, same modality where possible
cluster_of = {it["item_id"]: it["image_id"] for it in items}
it0 = yn_items[0]
fig, ax = plt.subplots(1, 2 + N_DRAWS, figsize=(2.6 * (2 + N_DRAWS), 2.9))
for a, cond in zip(ax, ["real", "black"] + [f"mismatch{'' if d == 0 else d + 1}" for d in range(N_DRAWS)]):
    pim = [get_img(by_id[partners[it0["item_id"]][int(cond[8:] or 1) - 1]])] if cond.startswith("mismatch") else None
    a.imshow(shown_images([get_img(it0)], cond, it0["item_id"], pim)[0]); a.set_title(cond, fontsize=9); a.axis("off")
plt.suptitle(f"{it0['question']}  (gold: {it0['answer']})", fontsize=9); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Analysis plan (fixed BEFORE any model output is seen; saved once to `analysis_plan.json`)
#
# * **Reproduction (no test):** for each model, the PRIMARY cell `gen|img=real|p=paper`: overall token F1 (1,061), open recall (645), closed accuracy
#   (all closed, and yes/no only). 95% CIs by image-cluster bootstrap. "Reproduced" only if the paper's number is inside our CI.
# * **Holm families** (p-values adjusted within each family):
#   * `F2_protocol`: paper-style generation vs first-token, same layout (image first), yes/no questions; one test per model.
#   * `F3_layout`: image-first vs question-first, per model: first-token real cell; paper-style closed correctness; paper-style F1.
#   * `F3_did`: image-dependence difference between models (MedGemma gap minus Gemma 3 gap), first-token, real vs black and real vs pooled mismatch, per layout.
#   * `F4_models`: MedGemma minus Gemma 3 on every first-token cell and on the paper-style real cells (closed correctness, F1).
# * Everything else (by modality / content type, letter of the answer, black-image paper cell) is descriptive.

# %%
ANALYSIS_PLAN = dict(time=now(), protocol_hash=PHASH, primary_cell="gen|img=real|p=paper",
                     families=dict(F2_protocol="gen paper vs ft imgfirst real, yes/no items, per model (McNemar)",
                                   F3_layout="imgfirst vs qfirst per model: ft real; gen closed correct; gen F1",
                                   F3_did="model DiD of image gap per layout: real vs black, real vs mismatch(3 pooled)",
                                   F4_models="MedGemma minus Gemma 3 on each ft cell and gen real cells (closed correct, F1)"),
                     ci="image-cluster bootstrap 2000 draws; Wilson for plain accuracies", reproduced_rule="paper value inside our 95% CI",
                     decisions=DECISIONS)
plan_path = os.path.join(RUN_DIR, "analysis_plan.json")
if not os.path.exists(plan_path): save_json(ANALYSIS_PLAN, plan_path); print("analysis plan saved")
else: print("analysis plan already saved on", json.load(open(plan_path))["time"], "(not overwritten)")

# %% [markdown]
# ## 4. Prompts as the models receive them, and provenance

# %%
def paper_text(it): return it["question"] + PAPER_JOIN + PAPER_INSTRUCTION
def make_build_gen(model_name):
    def build(it, cell):
        p = cell.split("p=")[1]; im_c = cell.split("|")[1].split("=")[1]
        imgs = shown_images([get_img(it)], im_c, it["item_id"])
        msgs = build_messages(imgs, paper_text(it), system_for(model_name, PAPER_SYSTEM), layout="qfirst" if p.endswith("qfirst") else "imgfirst")
        return dict(messages=msgs, gold=it["answer"], meta=dict(img=im_c, prompt_id=p, layout="qfirst" if p.endswith("qfirst") else "imgfirst",
                                                                answer_type=it["answer_type"], is_yesno=it["is_yesno"], modality=it["modality"],
                                                                content_type=it["content_type"]))
    return build
def build_ft(it, cell):
    if not it["is_yesno"]: return None
    im_c, q_c, p_c = parse_cell(cell); P = YN_PROMPTS[p_c]
    pim, src = None, it["item_id"]
    if im_c.startswith("mismatch"):
        src = partners[it["item_id"]][int(im_c[8:] or 1) - 1]; pim = [get_img(by_id[src])]
    imgs = shown_images([get_img(it)], im_c, it["item_id"], pim)
    msgs = build_messages(imgs, P["text"].format(q=it["question"]), P["system"], layout="imgfirst" if P.get("image_first") else "qfirst")
    return dict(messages=msgs, options=P["options"], gold=it["gold_yesno"],
                meta=dict(img=im_c, prompt_id=p_c, layout="imgfirst" if P.get("image_first") else "qfirst", image_from=src,
                          modality=it["modality"], content_type=it["content_type"]))
def parse_gen(text, it, cell):
    ans, src = extract_answer(text); strict = parse_final_answer(text) or ""
    closed = it["answer_type"] == "CLOSED"
    return dict(answer=ans, answer_source=src, has_final_answer=src == "final_answer",
                correct=(closed_correct(ans, it["answer"]) if closed else None),
                correct_strict=(closed_correct(strict, it["answer"]) if closed else None),
                f1=token_f1(ans, it["answer"]), f1_strict=token_f1(strict, it["answer"]),
                recall=token_recall(ans, it["answer"]), recall_strict=token_recall(strict, it["answer"]),
                exact=normalize_answer(ans) == normalize_answer(it["answer"]))

rendered = {}
for m in MODELS:
    for cell in GEN_CELLS: rendered[f"{m} :: {cell}"] = render_messages(make_build_gen(m)(it0, cell)["messages"])
for cell in FT_CELLS: rendered[f"both :: {cell}"] = render_messages(build_ft(it0, cell)["messages"])
for k in [f"medgemma-4b-it :: {GEN_CELLS[0]}", f"gemma-3-4b-it :: {GEN_CELLS[0]}", f"both :: {FT_CELLS[0]}", f"both :: {FT_CELLS[5]}"]:
    print("=" * 10, k); print(rendered[k])
PROMPTS_HASH = rendered_prompts_hash(rendered)
save_json(dict(rendered=rendered, prompts_hash=PROMPTS_HASH, protocol_hash=PHASH), os.path.join(RUN_DIR, "rendered_prompts.json"))

# %%
# the chat template as text, for one item (needs the processors; CPU is fine)
from transformers import AutoProcessor
_toks = {name: AutoProcessor.from_pretrained(mid).tokenizer for name, mid in MODELS.items()}
SP_TOK = sp_tokens(_toks["medgemma-4b-it"])          # the paper's tokenized F1 uses the model's SentencePiece tokenizer
for s_ in ["Left lung", "pleural effusion", "Yes", "the liver and spleen."]:
    a_, b_ = SP_TOK(s_), sp_tokens(_toks["gemma-3-4b-it"])(s_); print(f"{s_!r} -> {a_}"); assert a_ == b_, "the two models tokenise differently: stop"
for name, mid in MODELS.items():
    proc = AutoProcessor.from_pretrained(mid)
    print("=" * 20, name); print(proc.apply_chat_template(make_build_gen(name)(it0, GEN_CELLS[0])["messages"], add_generation_prompt=True, tokenize=False)[:900])

# %%
PROV_PATH = os.path.join(RUN_DIR, "provenance.json")
if os.path.exists(PROV_PATH):
    display(provenance_check(list(MODELS.values()), PROV_PATH, os.path.join(RUN_DIR, "provenance_check_week5.json"), dataset_ids=[SLAKE_REPO]))
else:
    prov = provenance(list(MODELS.values()), extra=dict(run_name=RUN_NAME, protocol_hash=PHASH, prompts_hash=PROMPTS_HASH, manifest_sha256=MAN_SHA,
                                                        datasets={SLAKE_REPO: SLAKE_SHA}, n_items=len(items), n_yesno=len(yn_items),
                                                        gen_cells=GEN_CELLS, ft_cells=FT_CELLS, code_commit=os.environ.get("REPO_COMMIT")))
    save_json(prov, PROV_PATH); print(json.dumps(prov["models"], indent=1))

# %% [markdown]
# ## 5. Smoke test (GPU): a few items per model into `<RUN_NAME>_smoke`, plus the regression check
#
# The regression check scores the same yes/no items with the audit scorer (`exp_utils.build_scorer`) and with the new message-based scorer:
# the probabilities must be identical, which shows these notebooks score exactly like the VQA-RAD audit.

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
    smoke_items = items[:SMOKE_N]; reg = []
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        score, generate = build_scorer_msgs(processor, model), build_generator(processor, model)
        old = exp_utils.build_scorer(processor, model)
        for it in yn_items[:10]:                               # regression: old vs new scorer, both layouts
            for p in ("base", "imgfirst"):
                P = YN_PROMPTS[p]; img = get_img(it)
                a = old(img, P["system"], P["text"].format(q=it["question"]), P["options"], image_first=bool(P.get("image_first")))
                b = score(build_ft(it, cell_id("real", "orig", p))["messages"], P["options"])
                reg.append(dict(model=name, item_id=it["item_id"], prompt=p, max_abs_diff=max(abs(a["probs"][o] - b["probs"][o]) for o in P["options"])))
        run_gen_cells(os.path.join(SMOKE_DIR, "generated.jsonl"), name, generate, smoke_items, GEN_CELLS[:1], make_build_gen(name), parse_gen,
                      GEN_MAX_NEW_TOKENS, PHASH, progress=False)
        unload()
    reg = pd.DataFrame(reg); display(reg.groupby(["model", "prompt"]).max_abs_diff.max())
    assert reg.max_abs_diff.max() < 1e-5, "new scorer differs from the audit scorer: STOP"
    sm = load_jsonl(os.path.join(SMOKE_DIR, "generated.jsonl"))
    for r in sm.itertuples():
        print(f"--- {r.model} | {r.item_id} | gold: {r.gold} | parsed: {r.answer!r} ({r.answer_source}) | tokens {r.n_new_tokens} | {r.seconds}s\n{r.output[:400]}")
    print("seconds per generation:", sm.groupby("model").seconds.mean().round(2).to_dict())
else:
    print("RUN_MODELS = False: smoke test skipped")

# %% [markdown]
# ## 6. Full run (resumable; re-run this cell after a disconnect; `N_LIMIT` runs it in chunks)

# %%
CONFIG = dict(protocol_hash=PHASH, protocol=PROTOCOL, manifest_sha256=MAN_SHA, dataset=f"{SLAKE_REPO}@{SLAKE_SHA}",
              prompts_hash=PROMPTS_HASH, decisions=DECISIONS, code_commit=os.environ.get("REPO_COMMIT"))
if RUN_MODELS:
    run = RunLog(BASE_DIR, RUN_NAME, CONFIG)          # records this session (versions, GPU) in config.json
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        if RUN_FT: run_ft_cells(run, name, build_scorer_msgs(processor, model), yn_items, FT_CELLS, build_ft, PHASH, limit=N_LIMIT)
        if RUN_GEN: run_gen_cells(GEN_PATH, name, build_generator(processor, model), items, GEN_CELLS, make_build_gen(name), parse_gen,
                                  GEN_MAX_NEW_TOKENS, PHASH, limit=N_LIMIT)
        unload()
else:
    print("RUN_MODELS = False: nothing scored, config.json untouched")

# %% [markdown]
# ## 7. Record checks

# %%
ft = load_jsonl(os.path.join(RUN_DIR, "examples.jsonl")); gen = load_jsonl(GEN_PATH)
print("first-token rows:", len(ft), "| generated rows:", len(gen))
def applicable(it):
    d = {c_: None for c_ in GEN_CELLS}
    d.update({c_: (None if it["is_yesno"] else "first-token cells use yes/no questions only") for c_ in FT_CELLS})
    return d
comp = completion_records(RUN_DIR, list(MODELS), items, applicable)
comp.to_csv(os.path.join(RUN_DIR, "completion_matrix_week5.csv"), index=False)
display(comp.groupby(["model", "status"]).size().unstack(fill_value=0))
bad = []
for df_, name_ in ((ft, "first-token"), (gen, "generated")):
    if not len(df_): continue
    wrong_hash = (df_.protocol_hash != PHASH).sum()
    gold_ok = df_.apply(lambda r: str(r.gold).lower() == str(by_id[r.item_id]["gold_yesno" if name_ == "first-token" else "answer"]).lower(), axis=1)
    bad.append(dict(rows=name_, n=len(df_), other_protocol=int(wrong_hash), gold_mismatch=int((~gold_ok).sum())))
display(pd.DataFrame(bad))
if os.path.exists(os.path.join(RUN_DIR, "config.json")):
    sess, distinct, same = session_versions(RUN_DIR); display(sess); print("same library versions / GPU in every session:", same)

# %% [markdown]
# ## 8. Results tables (`*_week5.csv`)

# %%
OUT = lambda n: os.path.join(RUN_DIR, n)
models = list(MODELS)
if len(gen):
    gen["open"] = gen.answer_type == "OPEN"; gen["closed"] = gen.answer_type == "CLOSED"
    gen["correct_f"] = gen.correct.astype(float)
    # token metrics recomputed here from the stored answers: primary = SentencePiece tokens (paper), _ws = whitespace tokens (check)
    if "SP_TOK" not in globals():
        from transformers import AutoProcessor; SP_TOK = sp_tokens(AutoProcessor.from_pretrained(MODELS["medgemma-4b-it"]).tokenizer)
    strict_ans = gen.output.map(lambda t: parse_final_answer(t) or "")
    gen["f1_ws"], gen["recall_ws"] = gen.f1, gen.recall
    gen["f1"] = [token_f1(a, g, SP_TOK) for a, g in zip(gen.answer, gen.gold)]
    gen["recall"] = [token_recall(a, g, SP_TOK) for a, g in zip(gen.answer, gen.gold)]
    gen["f1_strict"] = [token_f1(a, g, SP_TOK) for a, g in zip(strict_ans, gen.gold)]
    gen["recall_strict"] = [token_recall(a, g, SP_TOK) for a, g in zip(strict_ans, gen.gold)]
    rows = []
    for (m, cell), g in gen.groupby(["model", "cell"]):
        cl = lambda h: [cluster_of[i] for i in h.item_id]
        def add(metric, h, col):
            if not len(h): return
            v, lo, hi, K = boot_mean_ci(h[col].astype(float).values, cl(h))
            rows.append(dict(model=m, cell=cell, metric=metric, n=len(h), n_clusters=K, value=100 * v, ci_lo=100 * lo, ci_hi=100 * hi))
        add("overall_f1", g, "f1"); add("open_recall", g[g.open], "recall"); add("closed_acc", g[g.closed], "correct")
        add("closed_acc_yesno", g[g.closed & g.is_yesno], "correct"); add("closed_acc_other", g[g.closed & ~g.is_yesno], "correct")
        add("overall_f1_whitespace", g, "f1_ws"); add("open_recall_whitespace", g[g.open], "recall_ws")
        add("overall_f1_strict", g, "f1_strict"); add("open_recall_strict", g[g.open], "recall_strict"); add("closed_acc_strict", g[g.closed], "correct_strict")
        rows.append(dict(model=m, cell=cell, metric="share_with_final_answer", n=len(g), value=100 * g.has_final_answer.mean()))
        rows.append(dict(model=m, cell=cell, metric="share_hit_token_limit", n=len(g), value=100 * g.hit_limit.mean()))
        rows.append(dict(model=m, cell=cell, metric="mean_new_tokens", n=len(g), value=g.n_new_tokens.mean()))
    paper_metrics = pd.DataFrame(rows); paper_metrics.to_csv(OUT("table_slake_paper_metrics_week5.csv"), index=False)
    display(paper_metrics.pivot_table(index=["cell", "metric"], columns="model", values="value").round(1))

# %%
if len(gen):
    cmp_rows = []
    for (m, metric), target in PAPER_TARGETS.items():
        for metric_ours in ([metric] if metric != "closed_acc" else ["closed_acc", "closed_acc_yesno"]):
            r = paper_metrics[(paper_metrics.model == m) & (paper_metrics.cell == "gen|img=real|p=paper") & (paper_metrics.metric == metric_ours)]
            if not len(r): continue
            r = r.iloc[0]
            full = {"overall_f1": len(items), "open_recall": int((c.answer_type == "OPEN").sum()), "closed_acc": int((c.answer_type == "CLOSED").sum()),
                    "closed_acc_yesno": len(yn_items)}[metric_ours]
            cmp_rows.append(dict(model=m, metric=metric_ours, n=int(r.n), complete=int(r.n) == full, ours=round(r.value, 1), ci=f"{r.ci_lo:.1f}-{r.ci_hi:.1f}",
                                 paper=target, gap=round(r.value - target, 1),
                                 reproduced=paper_check(r.value, r.ci_lo, r.ci_hi, target) if int(r.n) == full else None))
    paper_cmp = pd.DataFrame(cmp_rows); paper_cmp.to_csv(OUT("table_slake_paper_compare_week5.csv"), index=False); display(paper_cmp)

# %%
tests = []
if len(ft):
    ft_tab = summarise_acc(ft, by=("model", "cell")).merge(coverage_ft(ft).drop(columns="n"), on=["model", "cell"], how="left")
    ft_tab.to_csv(OUT("table_slake_ft_cells_week5.csv"), index=False); display(ft_tab.round(3))
    yn = pd.DataFrame(yn_items); print("yes/no items:", len(yn), "| always-'no' floor:", round((yn.gold_yesno == "no").mean(), 3))
    # F3_layout (first-token real) and F4_models (every ft cell)
    for m in models:
        t = paired_gap(ft[ft.model == m], cell_id("real", "orig", "base"), cell_id("real", "orig", "imgfirst"), cluster_of=cluster_of, by=("model",),
                       label="first-token real: image-first minus question-first"); t["family"] = "F3_layout"; tests.append(t)
    t = model_gap_values(ft, FT_CELLS, models, cluster_of=cluster_of); t["family"] = "F4_models"; t["contrast"] = "MedGemma minus Gemma 3 (first-token)"; tests.append(t)
    # F3_did: does MedGemma depend on the image more than Gemma 3? per layout
    for p in ("base", "imgfirst"):
        for others, lab in (([cell_id("black", "orig", p)], "real vs black"), ([cell_id(f"mismatch{s}", "orig", p) for s in ("", "2", "3")], "real vs mismatch (3 pooled)")):
            d = image_dependence_did(ft, cell_id("real", "orig", p), others, models, cluster_of, label=f"{p}: {lab}")
            d = d.rename(columns={"did_points": "diff_points"}); d["family"] = "F3_did"; tests.append(d)
if len(gen):
    g_ = gen.copy(); g_["correct"] = g_.correct.astype(float)
    for m in models:   # F3_layout on the paper-style cells
        h = g_[(g_.model == m)]
        t = paired_gap(h[h.closed], "gen|img=real|p=paper_qfirst", "gen|img=real|p=paper", value="correct", cluster_of=cluster_of,
                       label="paper-style closed: image-first minus question-first"); t["family"] = "F3_layout"; tests.append(t)
        t = paired_gap(h, "gen|img=real|p=paper_qfirst", "gen|img=real|p=paper", value="f1", cluster_of=cluster_of,
                       label="paper-style F1: image-first minus question-first"); t["family"] = "F3_layout"; tests.append(t)
    for val, sub in (("correct", g_[g_.closed]), ("f1", g_)):
        t = model_gap_values(sub, ["gen|img=real|p=paper", "gen|img=real|p=paper_qfirst"], models, value=val, cluster_of=cluster_of)
        t["family"] = "F4_models"; t["contrast"] = f"MedGemma minus Gemma 3 (paper-style {val})"; tests.append(t)
    # descriptive: paper-style real vs black (not in a family)
    for m in models:
        h = g_[g_.model == m]
        t = paired_gap(h, "gen|img=black|p=paper", "gen|img=real|p=paper", value="f1", cluster_of=cluster_of, label="paper-style F1: real minus black")
        t["family"] = None; tests.append(t)
if len(gen) and len(ft):   # F2_protocol: paper-style generation vs first-token, image first, yes/no items
    for m in models:
        a = ft[(ft.model == m) & (ft.cell == cell_id("real", "orig", "imgfirst"))][["item_id", "correct"]].assign(cell="ft_imgfirst_real")
        b = gen[(gen.model == m) & (gen.cell == "gen|img=real|p=paper") & gen.is_yesno][["item_id", "correct"]].assign(cell="gen_paper_real")
        both = pd.concat([a, b]).assign(model=m, correct=lambda d: d.correct.astype(float))
        t = paired_gap(both, "ft_imgfirst_real", "gen_paper_real", cluster_of=cluster_of, label="yes/no: paper-style generation minus first-token")
        t["family"] = "F2_protocol"; tests.append(t)
if tests:
    TESTS = holm_by_family(pd.concat(tests, ignore_index=True))
    TESTS.to_csv(OUT("table_slake_tests_week5.csv"), index=False)
    show = [c_ for c_ in ["family", "model", "cell", "contrast", "value", "n", "n_clusters", "diff_points", "ci_lo_points", "ci_hi_points", "p", "p_holm", "test"] if c_ in TESTS]
    display(TESTS[show].round(4))

# %%
if len(gen):   # descriptive breakdowns (no tests)
    br = gen[gen.cell == "gen|img=real|p=paper"].groupby(["model", "answer_type", "modality"]).agg(n=("item_id", "size"), f1=("f1", "mean"),
                                                                                                     closed_acc=("correct_f", "mean")).reset_index()
    br.to_csv(OUT("table_slake_breakdown_week5.csv"), index=False); display(br.round(3))
    ex = gen[(gen.cell == "gen|img=real|p=paper") & gen.closed & (gen.correct == False)].groupby("model").head(3)
    for r in ex.itertuples(): print(f"--- {r.model} | Q: {by_id[r.item_id]['question']} | gold: {r.gold} | answer: {r.answer!r}\n{r.output[:300]}")

# %% [markdown]
# ## 9. Comparison with the paper and protocol differences
#
# Read `table_slake_paper_compare_week5.csv`. Use the word *reproduced* only where `reproduced == True` (paper value inside our 95% CI, same items,
# paper-style protocol). List these differences next to every number:
#
# | Item | Paper | Ours |
# |---|---|---|
# | Test items | SLAKE English test, 1,061 | same (`BoKelvin/SLAKE`, commit in `provenance.json`) |
# | Prompt | Table A7 | Table A7 text as copied in section 1 (verify verbatim); join between question and instruction not stated (we use a new line) |
# | System message | none for MedGemma, "medical assistant" for Gemma 3 | same |
# | Image | padded and resized to 896 | same (`pad_square`) |
# | Decoding | temperature 0 | greedy, max 512 new tokens (paper: not stated) |
# | Answer extraction | not stated | text after "Final Answer:", else last line; strict version also reported |
# | Token F1 / recall | "tokenized F1" (Med-Gemini: native SentencePiece tokenizer; normalisation not specified) | Gemma SentencePiece tokens of the normalised answer (lowercase, no punctuation or articles); whitespace version also reported |
# | Closed accuracy | "closed-ended" (all closed, or yes/no only: unclear) | both reported |
#
# SLAKE's training split is in MedGemma's training data, so this checks the setup, not generalisation.

# %%
if len(gen):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for a, metric in zip(ax, ["overall_f1", "open_recall", "closed_acc"]):
        for j, m in enumerate(models):
            r = paper_metrics[(paper_metrics.model == m) & (paper_metrics.metric == metric) & (paper_metrics.cell == "gen|img=real|p=paper")]
            if not len(r): continue
            r = r.iloc[0]
            a.errorbar([j], [r.value], yerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], fmt="o", color=["#1f77b4", "#ff7f0e"][j], capsize=4)
            a.plot([j - 0.25, j + 0.25], [PAPER_TARGETS[(m, metric)]] * 2, "k--", lw=1)
        a.set_xticks(range(len(models))); a.set_xticklabels(models, fontsize=8); a.set_title(metric + " (dashed = paper)", fontsize=9); a.set_ylim(0, 100)
    plt.tight_layout(); plt.savefig(OUT("fig_slake_paper_compare_week5.png"), dpi=150); plt.show()
