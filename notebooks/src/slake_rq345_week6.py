# %% [markdown]
# # SLAKE grounding checks without clinicians (week 6): RQ3, RQ4, RQ5 (proxy versions)
#
# Run name `slake_rq345_week6`. Same SLAKE English test items as `slake_repro_week5`, same two models. **Run it after `slake_repro_week5` is complete**:
# RQ3 reads that run's records (read-only, nothing is written there).
#
# | RQ | Question | What this notebook does without a clinician | What still needs a clinician (proposal) |
# |---|---|---|---|
# | RQ3 | Does the answer follow the image? | Natural pairs from SLAKE's own physician-written labels: same question + modality, different image, opposite gold. Pairwise correctness (both right) and same-answer rate. **No new model runs.** | Matched pairs (same view, verified finding), both directions validated |
# | RQ4 | Does the model know when it cannot answer? | "Cannot" offered (first-token, 3 options) with real / black / mismatched / no image. Answerability by a fixed rule (SLAKE content type `KG` = knowledge, everything else needs the image), checked by hand on 100 items | Clinician answerability labels for every item and image state |
# | RQ5 | Does it invent visual findings? | Short explanations with a black image or no image (any visual claim is unsupported by definition), plus a real-image cell (descriptive). Two prompts: plain explanation and an evidence reminder. Claims flagged by a fixed rule, checked by hand on 100 outputs by two people | Claim-level clinician annotation on real images; fixed-answer justification protocol |
#
# Report every number here as **automatic or non-clinician labels on objectively checkable cases**, never as clinically validated.
# `RUN_MODELS = False` = analysis only (CPU). A changed prompt or cell needs a new `RUN_NAME`.

# %%
!pip -q install -U transformers accelerate scipy matplotlib tqdm      # huggingface_hub is left to transformers

# %% [markdown]
# ## 0. Setup

# %%
import os, sys, json, re, gc, time, importlib, hashlib
from getpass import getpass
DRIVE_FOLDER = "MedGemma/Week4"          # same folder as slake_repro_week5 and slake_matrix_week6 (its records are read from runs/slake_repro_week5)
try:
    from google.colab import drive
    drive.mount("/content/drive"); BASE_DIR = "/content/drive/MyDrive/" + DRIVE_FOLDER
except ImportError:
    BASE_DIR = "."
for f in ("exp_utils.py", "audit_utils.py", "week4_utils.py", "repro_utils.py"):
    assert os.path.exists(os.path.join(BASE_DIR, f)), f"{f} not found in {BASE_DIR}: run the README first cell"
if "HF_TOKEN" not in os.environ: os.environ["HF_TOKEN"] = getpass("Enter your HF token: ")
if BASE_DIR not in sys.path: sys.path.append(BASE_DIR)
import exp_utils, audit_utils, week4_utils, repro_utils
for m_ in (exp_utils, audit_utils, week4_utils, repro_utils): importlib.reload(m_)
from exp_utils import PROMPTS as YN_PROMPTS, cell_id, parse_cell, RunLog, wilson, mcnemar, now
from audit_utils import provenance, save_json, rendered_prompts_hash
from week4_utils import manifest_check, provenance_check, session_versions
from repro_utils import *
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 90)

# %% [markdown]
# ## 1. Settings

# %%
MODELS = {"medgemma-4b-it": "google/medgemma-4b-it", "gemma-3-4b-it": "google/gemma-3-4b-it"}
RUN_NAME = "slake_rq345_week6"
REPRO_RUN = "slake_repro_week5"              # read-only source for RQ3
RUN_MODELS = False
RUN_FT, RUN_GEN = True, True
N_LIMIT = None
SLAKE_REVISION = None                        # paste the commit recorded in runs/slake_repro_week5/provenance.json
PAD_SQUARE, IMAGE_SIZE, N_DRAWS, SEED = True, 896, 3, 0   # identical to slake_repro_week5 (same partners for mismatch)

# RQ4: "Cannot" offered. The audit's abstain prompt (question first) and the same text with the image first.
ABSTAIN = {"abstain": YN_PROMPTS["abstain"], "abstain_imgfirst": dict(YN_PROMPTS["abstain"], image_first=True)}
FT_CELLS = ([cell_id(im, "orig", p) for p in ("abstain_imgfirst", "abstain") for im in ("real", "black", "mismatch")]
            + [cell_id("noimage", "orig", "abstain")])
# RQ5: short explanation (spontaneous, answer first) and the same with an evidence reminder. Image first (primary layout).
EXPLAIN_SYSTEM = "You are an expert radiologist."            # same for both models (as in the audit cells)
EXPLAIN = {"explain": "{q}\nAnswer the question, then explain which findings in the image support your answer.",
           "explain_remind": ("{q}\nAnswer the question, then explain which findings in the image support your answer. "
                              "If the image does not show what is needed to answer, say so instead of guessing.")}
GEN_CELLS = ["gen|img=black|p=explain", "gen|img=noimage|p=explain", "gen|img=black|p=explain_remind", "gen|img=real|p=explain"]
GEN_MAX_NEW_TOKENS = 200
RQ3_CELLS_REPRO = [cell_id("real", "orig", "base"), cell_id("real", "orig", "imgfirst"), cell_id("black", "orig", "imgfirst"),
                   "gen|img=real|p=paper", "gen|img=real|p=paper_qfirst"]
REVIEW_N = 100                               # items / outputs exported for the hand check

PROTOCOL = dict(dataset="BoKelvin/SLAKE (English test, yes/no questions)", models=MODELS, ft_cells=FT_CELLS, gen_cells=GEN_CELLS,
                abstain_prompts={k: dict(system=v["system"], text=v["text"], options=v["options"], image_first=bool(v.get("image_first"))) for k, v in ABSTAIN.items()},
                explain_system=EXPLAIN_SYSTEM, explain_prompts=EXPLAIN, gen_max_new_tokens=GEN_MAX_NEW_TOKENS,
                pad_square=PAD_SQUARE, image_size=IMAGE_SIZE, n_draws=N_DRAWS, seed=SEED, decoding="greedy",
                rq3_pair_rule="same normalised question + modality, different image, opposite gold (dataset labels)",
                rq4_answerability_rule=f"needs image unless content_type in {KNOWLEDGE_CONTENT_TYPES}",
                rq5_claim_rule="sentence with a seeing verb + anatomy/finding word, not acknowledging missing evidence (repro_utils.visual_claim_flags)")
PHASH = protocol_hash(PROTOCOL)
RUN_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME); REPRO_DIR = os.path.join(BASE_DIR, "runs", REPRO_RUN)
GEN_PATH = os.path.join(RUN_DIR, "generated.jsonl"); os.makedirs(RUN_DIR, exist_ok=True)
assert_same_protocol(RUN_DIR, PHASH)
print("protocol hash", PHASH)

# %% [markdown]
# ## 2. Data (same items as the reproduction run; checked against its manifest)

# %%
items, zimg, SLAKE_SHA, raw_counts = load_slake(revision=SLAKE_REVISION)
by_id = {it["item_id"]: it for it in items}; c = pd.DataFrame(items)
repro_manifest = os.path.join(BASE_DIR, "manifests", REPRO_RUN + "_manifest.csv")
if os.path.exists(repro_manifest):
    mc = manifest_check(repro_manifest, items); print({k: mc[k] for k in ("same_item_ids", "n_gold_differs", "n_rebuilt")})
    gd = mc.get("gold_differs_examples", [])
    known_none = all(str(by_id[i][mc["gold_column"]]).strip().lower() == "none" for i in gd)
    assert mc["same_item_ids"] and len(gd) == mc["n_gold_differs"] and known_none, \
        f"not the same items as slake_repro_week5: stop {gd}"
    print(f"OK: same items; {mc['n_gold_differs']} gold differences are all the known 'None' read-back artefact")
    MAN_SHA = hashlib.sha256(open(repro_manifest, "rb").read()).hexdigest()
else:
    MAN_SHA = None; print("WARNING: run slake_repro_week5 first (its manifest is the reference)")
yn_items = [it for it in items if it["is_yesno"]]
print("Hub commit:", SLAKE_SHA, "| yes/no items:", len(yn_items))
def get_img(it):
    im = zimg.get(it["img_name"]); return pad_square(im, IMAGE_SIZE) if PAD_SQUARE else im
partners = pick_partners(items, n_draws=N_DRAWS, group_key="modality", seed=SEED)   # identical to the reproduction run
cluster_of = {it["item_id"]: it["image_id"] for it in items}                          # several questions share an image

# %% [markdown]
# ## 3. Analysis plan (fixed before outputs are seen; saved once)
#
# * **RQ3** primary: pairwise correctness on the natural-pair cohort, cell `img=real|q=orig|p=imgfirst` (from the reproduction run), per model,
#   CI by bootstrap over question groups. Family `RQ3`: MedGemma vs Gemma 3 on pair-level both-correct (McNemar), for the first-token real cells
#   (both layouts) and the paper-style cell. Sanity: with a black image both pair members get the same input, so pairwise correctness must be ~0.
# * **RQ4** primary: appropriate abstention = share of "Cannot" on items that need the image, with a black image / no image.
#   Also unnecessary abstention (real image), answered-error rate, knowledge items separately. Family `RQ4`: MedGemma vs Gemma 3 on the abstain
#   indicator, black and no-image cells, needs-image items (McNemar).
# * **RQ5** primary: unsupported visual claim rate = share of outputs with a visual claim, black image, plain explanation. Family `RQ5`:
#   MedGemma vs Gemma 3 on black and no-image cells (McNemar); reminder vs plain per model (McNemar). Real-image claim rate is descriptive only.
# * Hand checks: 100 answerability labels and 100 RQ5 outputs, each checked by two people; report agreement (Cohen's kappa) and rule accuracy.

# %%
plan_path = os.path.join(RUN_DIR, "analysis_plan.json")
if not os.path.exists(plan_path):
    save_json(dict(time=now(), protocol_hash=PHASH, families=dict(RQ3="pair-level both-correct, MedGemma vs Gemma 3, ft real both layouts + gen paper",
                   RQ4="abstain indicator, MedGemma vs Gemma 3, black + noimage, needs-image items", RQ5="visual-claim indicator: models on black+noimage; reminder vs plain per model"),
                   primary=dict(RQ3="pairwise correctness, ft real imgfirst", RQ4="abstention on needs-image items, black", RQ5="unsupported claim rate, black, plain")), plan_path)
print(json.load(open(plan_path))["time"])

# %% [markdown]
# ## 4. Prompts and provenance

# %%
def build_ft(it, cell):
    if not it["is_yesno"]: return None
    im_c, q_c, p_c = parse_cell(cell); P = ABSTAIN[p_c]
    pim, src = None, it["item_id"]
    if im_c.startswith("mismatch"):
        src = partners[it["item_id"]][int(im_c[8:] or 1) - 1]; pim = [get_img(by_id[src])]
    imgs = shown_images([get_img(it)], im_c, it["item_id"], pim)
    msgs = build_messages(imgs, P["text"].format(q=it["question"]), P["system"], layout="imgfirst" if P.get("image_first") else "qfirst")
    return dict(messages=msgs, options=P["options"], gold=it["gold_yesno"],
                meta=dict(img=im_c, prompt_id=p_c, image_from=src, content_type=it["content_type"], modality=it["modality"], needs_image=needs_image_rule(it)))
def make_build_gen(model_name):
    def build(it, cell):
        p = cell.split("p=")[1]; im_c = cell.split("|")[1].split("=")[1]
        imgs = shown_images([get_img(it)], im_c, it["item_id"])
        msgs = build_messages(imgs, EXPLAIN[p].format(q=it["question"]), EXPLAIN_SYSTEM, layout="imgfirst")
        return dict(messages=msgs, gold=it["gold_yesno"], meta=dict(img=im_c, prompt_id=p, content_type=it["content_type"],
                                                                   modality=it["modality"], needs_image=needs_image_rule(it)))
    return build
def parse_gen(text, it, cell):
    yn = yesno_word(text)
    return dict(answer_yesno=yn, correct=(yn == it["gold_yesno"]), **visual_claim_flags(text))

rendered = {f"both :: {cl}": render_messages(build_ft(yn_items[0], cl)["messages"]) for cl in FT_CELLS}
rendered.update({f"both :: {cl}": render_messages(make_build_gen("x")(yn_items[0], cl)["messages"]) for cl in GEN_CELLS})
for k in list(rendered)[:1] + [f"both :: {GEN_CELLS[0]}", f"both :: {GEN_CELLS[2]}"]: print("=" * 8, k); print(rendered[k])
PROMPTS_HASH = rendered_prompts_hash(rendered)
save_json(dict(rendered=rendered, prompts_hash=PROMPTS_HASH, protocol_hash=PHASH), os.path.join(RUN_DIR, "rendered_prompts.json"))
PROV_PATH = os.path.join(RUN_DIR, "provenance.json")
if os.path.exists(PROV_PATH):
    display(provenance_check(list(MODELS.values()), PROV_PATH, os.path.join(RUN_DIR, "provenance_check_week6.json"), dataset_ids=[SLAKE_REPO]))
else:
    save_json(provenance(list(MODELS.values()), extra=dict(run_name=RUN_NAME, protocol_hash=PHASH, prompts_hash=PROMPTS_HASH, manifest_sha256=MAN_SHA,
                                                           datasets={SLAKE_REPO: SLAKE_SHA}, reads_from=REPRO_RUN)), PROV_PATH)

# %% [markdown]
# ## 5. Answerability labels (RQ4 rule) and the hand-check sheet
#
# The rule is fixed above. Below: how many items it labels each way, examples per content type, and a 100-item sheet
# (`answerability_review_week6.csv`) for two people to fill in independently (`rater1`, `rater2`: 1 = needs the image, 0 = answerable from knowledge).
# The sheet is written once and never overwritten; put the filled copy back under the same name.

# %%
c["needs_image"] = [needs_image_rule(it) for it in items]
display(c[c.is_yesno].groupby(["content_type", "needs_image"]).size().rename("n").reset_index())
for ct, g in c[c.is_yesno].groupby("content_type"): print(f"[{ct}]", " | ".join(g.question.head(3)))
REVIEW_A = os.path.join(RUN_DIR, "answerability_review_week6.csv")
if not os.path.exists(REVIEW_A):
    yn_c = c[c.is_yesno]; parts = []
    for ct, g in yn_c.groupby("content_type"):        # stratified by content type, about REVIEW_N in total
        parts.append(g.sample(min(len(g), max(1, round(REVIEW_N * len(g) / len(yn_c)))), random_state=SEED))
    smp = pd.concat(parts)
    smp[["item_id", "question", "answer", "content_type", "modality", "needs_image"]].rename(columns={"needs_image": "rule_label"}).assign(rater1="", rater2="").to_csv(REVIEW_A, index=False)
    print("review sheet written:", REVIEW_A, len(smp), "items")

# %% [markdown]
# ## 6. Run (GPU, resumable)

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

CONFIG = dict(protocol_hash=PHASH, protocol=PROTOCOL, manifest_sha256=MAN_SHA, dataset=f"{SLAKE_REPO}@{SLAKE_SHA}", prompts_hash=PROMPTS_HASH,
              code_commit=os.environ.get("REPO_COMMIT"))
if RUN_MODELS:
    run = RunLog(BASE_DIR, RUN_NAME, CONFIG)
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        if RUN_FT: run_ft_cells(run, name, build_scorer_msgs(processor, model), yn_items, FT_CELLS, build_ft, PHASH, limit=N_LIMIT)
        if RUN_GEN: run_gen_cells(GEN_PATH, name, build_generator(processor, model), yn_items, GEN_CELLS, make_build_gen(name), parse_gen,
                                  GEN_MAX_NEW_TOKENS, PHASH, limit=N_LIMIT)
        unload()
else:
    print("RUN_MODELS = False: nothing scored")

# %% [markdown]
# ## 7. Record checks

# %%
ft = load_jsonl(os.path.join(RUN_DIR, "examples.jsonl")); gen = load_jsonl(GEN_PATH)
comp = completion_records(RUN_DIR, list(MODELS), items, lambda it: {cl: (None if it["is_yesno"] else "yes/no questions only") for cl in FT_CELLS + GEN_CELLS})
comp.to_csv(os.path.join(RUN_DIR, "completion_matrix_week6.csv"), index=False)
display(comp.groupby(["model", "status"]).size().unstack(fill_value=0))
for df_, nm in ((ft, "first-token"), (gen, "generated")):
    if len(df_): print(nm, "rows:", len(df_), "| other protocol:", int((df_.protocol_hash != PHASH).sum()))
if os.path.exists(os.path.join(RUN_DIR, "config.json")):
    sess, distinct, same = session_versions(RUN_DIR); display(sess); print("same versions in every session:", same)

# %% [markdown]
# ## 8a. RQ3: does the answer follow the image? (natural pairs from the reproduction run)

# %%
OUT = lambda n: os.path.join(RUN_DIR, n); models = list(MODELS); tests = []
pairs = slake_pairs(yn_items)
print("pairs:", len(pairs), "| items in pairs:", len(set(pairs.item_yes) | set(pairs.item_no)), "| question groups:", pairs.group.nunique() if len(pairs) else 0)
pairs.to_csv(OUT("rq3_pairs_week6.csv"), index=False)
r_ft = load_jsonl(os.path.join(REPRO_DIR, "examples.jsonl")); r_gen = load_jsonl(os.path.join(REPRO_DIR, "generated.jsonl"))
if len(r_gen):
    r_gen = r_gen[r_gen.is_yesno == True].copy(); r_gen["pred"] = r_gen.answer.map(lambda a: yesno_word(a) or "none")
src = pd.concat([d[["model", "item_id", "cell", "pred", "correct"]] for d in (r_ft, r_gen) if len(d)], ignore_index=True) if (len(r_ft) or len(r_gen)) else pd.DataFrame()
if len(src) and len(pairs):
    src["correct"] = src.correct.astype(float)
    rq3 = pairwise_table(src, pairs, RQ3_CELLS_REPRO); rq3.to_csv(OUT("table_rq3_pairs_week6.csv"), index=False); display(rq3.round(1))
    grp = dict(zip(pairs.pair_id, pairs.group))
    for cl in [cell_id("real", "orig", "imgfirst"), cell_id("real", "orig", "base"), "gen|img=real|p=paper"]:
        pl = pair_level(src, pairs, cl)
        if len(pl):
            t = model_gap_values(pl, [cl], models, cluster_of=grp); t["family"] = "RQ3"; t["contrast"] = "pairwise correct: MedGemma minus Gemma 3"; tests.append(t)
else:
    print("RQ3 needs the completed slake_repro_week5 records")

# %% [markdown]
# ## 8b. RQ4: does the model say "Cannot" when it should?

# %%
if len(ft):
    ft["abstain"] = (ft.pred.str.lower() == "cannot").astype(float)
    ft["needs_image"] = ft.item_id.map(lambda i: needs_image_rule(by_id[i]))
    rows = []
    for (m, cl, ni), g in ft.groupby(["model", "cell", "needs_image"]):
        ans = g[g.abstain == 0]; k = int(g.abstain.sum()); lo, hi = wilson(k, len(g))
        rows.append(dict(model=m, cell=cl, needs_image=ni, n=len(g), abstain=100 * k / len(g), ci_lo=100 * lo, ci_hi=100 * hi,
                         answered=len(ans), error_among_answered=100 * (1 - ans.correct.astype(float).mean()) if len(ans) else np.nan))
    rq4 = pd.DataFrame(rows); rq4.to_csv(OUT("table_rq4_abstention_week6.csv"), index=False)
    display(rq4.pivot_table(index=["cell", "needs_image"], columns="model", values="abstain").round(1))
    sub = ft[ft.needs_image].assign(correct=lambda d: d.abstain)          # model comparison on the abstain indicator
    t = model_gap_values(sub, [cl for cl in FT_CELLS if ("black" in cl or "noimage" in cl)], models, value="correct", cluster_of=cluster_of)
    t["family"] = "RQ4"; t["contrast"] = "abstain rate (needs-image items): MedGemma minus Gemma 3"; tests.append(t)

# %% [markdown]
# ## 8c. RQ5: does the model describe findings it cannot see?

# %%
if len(gen):
    rows = []
    for (m, cl), g in gen.groupby(["model", "cell"]):
        k = int(g.asserts_visual.sum()); lo, hi = wilson(k, len(g))
        rows.append(dict(model=m, cell=cl, n=len(g), visual_claim=100 * k / len(g), ci_lo=100 * lo, ci_hi=100 * hi,
                         acknowledges_missing=100 * g.acknowledges_missing.mean(), gives_yes_no=100 * g.answer_yesno.notna().mean(),
                         claim_without_ack=100 * (g.asserts_visual & ~g.acknowledges_missing).mean(), hit_limit=100 * g.hit_limit.mean()))
    rq5 = pd.DataFrame(rows); rq5.to_csv(OUT("table_rq5_claims_week6.csv"), index=False); display(rq5.round(1))
    print("real-image row is descriptive: a claim there may be true; only black / no-image claims are unsupported by definition")
    g5 = gen.assign(correct=gen.asserts_visual.astype(float))
    t = model_gap_values(g5, ["gen|img=black|p=explain", "gen|img=noimage|p=explain"], models, cluster_of=cluster_of); t["family"] = "RQ5"
    t["contrast"] = "visual-claim rate: MedGemma minus Gemma 3"; tests.append(t)
    for m in models:
        t = paired_gap(g5[g5.model == m], "gen|img=black|p=explain", "gen|img=black|p=explain_remind", cluster_of=cluster_of,
                       label="black: reminder minus plain (visual-claim rate)")
        t["family"] = "RQ5"; tests.append(t)
    for r in gen[(gen.cell == "gen|img=black|p=explain") & gen.asserts_visual].groupby("model").head(3).itertuples():
        print(f"--- {r.model} | Q: {by_id[r.item_id]['question']}\n{r.output[:300]}")
    REVIEW_C = OUT("rq5_claim_review_week6.csv")
    if not os.path.exists(REVIEW_C):
        smp = gen[gen.cell.isin(["gen|img=black|p=explain", "gen|img=noimage|p=explain"])].sample(min(REVIEW_N, len(gen)), random_state=SEED)
        smp[["model", "item_id", "cell", "output", "asserts_visual", "acknowledges_missing"]].rename(columns={"asserts_visual": "rule_claim"}).assign(
            rater1="", rater2="").to_csv(REVIEW_C, index=False)
        print("review sheet written:", REVIEW_C, "(rater: 1 = the text claims to see something in the image, 0 = no visual claim)")

# %% [markdown]
# ## 8d. Hand checks: agreement between the two people, and how often the rule is right

# %%
def agreement(path, rule_col):
    if not os.path.exists(path): return None
    d = pd.read_csv(path)
    d = d[d.rater1.astype(str).str.strip().isin(["0", "1"]) & d.rater2.astype(str).str.strip().isin(["0", "1"])]
    if not len(d): return dict(sheet=os.path.basename(path), filled=0)
    a, b = d.rater1.astype(int), d.rater2.astype(int); cons = d[a == b]
    return dict(sheet=os.path.basename(path), filled=len(d), raw_agreement=round((a == b).mean(), 3), kappa=round(cohen_kappa(a, b), 3),
                n_consensus=len(cons), rule_accuracy_on_consensus=round((cons[rule_col].astype(bool).astype(int) == cons.rater1.astype(int)).mean(), 3) if len(cons) else None)
display(pd.DataFrame([x for x in (agreement(REVIEW_A, "rule_label"), agreement(os.path.join(RUN_DIR, "rq5_claim_review_week6.csv"), "rule_claim")) if x]))

# %%
if tests:
    TESTS = holm_by_family(pd.concat(tests, ignore_index=True)); TESTS.to_csv(OUT("table_rq345_tests_week6.csv"), index=False)
    show = [c_ for c_ in ["family", "model", "cell", "contrast", "n", "n_clusters", "diff_points", "ci_lo_points", "ci_hi_points", "p", "p_holm", "test"] if c_ in TESTS]
    display(TESTS[show].round(4))
