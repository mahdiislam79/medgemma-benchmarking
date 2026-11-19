# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # PMC-VQA + OmniMedVQA: image-first block (`mcvqa_imgfirst_week6.ipynb`)
#
# **What this notebook does.** It adds the cells that the week-4 multiple-choice run (`mcvqa_audit_v2`) did not have, and nothing else:
#
# | Block | Cells (both models, all 2,400 items) | Why |
# |---|---|---|
# | E1 image first | real, black, mismatch, mismatch2, mismatch3 with the image before the text | layout effect, model gap and DiD under image first (as VQA-RAD, SLAKE, MedXpertQA) |
# | E2 abstention, image first | "I cannot tell from the image" offered; real, black, mismatch | does MedGemma stop abstaining with its own layout (SLAKE: 0 of 355)? |
# | C4 NOTA position | correct option replaced by "None of the above" at a **random** position (question first) | in week 4 it was always the last letter (D on PMC-VQA) |
# | generated check | real image, image first, greedy short answer | forced vs generated agreement |
#
# **What it does not do.** It never writes into `runs/mcvqa_audit_v2/` (that run's examples, config, provenance and manifest are only read).
# Everything new goes to `runs/mcvqa_imgfirst_week6/`. No cell of the week-4 run is scored again: the notebook stops if a planned cell already exists there.
#
# **Same items, same prompts, same images as week 4.** The item list, the mismatched-image partners and the prompt text are rebuilt with the week-4 code
# and checked against the recorded week-4 rows before any GPU work (section 5). Images are passed unpadded, as in week 4.
#
# **Time.** About 9 cells x 2,400 items x 2 models = ~43k first-token passes (~0.3 s each on an L4, ~3.5-4 h) plus 4,800 short generations (~20 min).
# It is resumable: re-run the notebook and finished (model, item, cell) rows are skipped.
#
# **Before you start:** upload the new `mc_utils.py` (it has the `nota_gold_pos` option mode) to the Drive folder, next to the other helper files.

# %%
import os, sys, json, re, gc, random, hashlib, io, functools, zipfile, shutil, time
from getpass import getpass
DRIVE_FOLDER = "MedGemma/Week4"          # the folder that holds runs/mcvqa_audit_v2/, manifests/ and the helper .py files
try:
    from google.colab import drive
    drive.mount("/content/drive"); BASE_DIR = "/content/drive/MyDrive/" + DRIVE_FOLDER; CACHE_DIR = "/content/mc_cache"
except ImportError:
    BASE_DIR = "."; CACHE_DIR = "./mc_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
if "HF_TOKEN" not in os.environ: os.environ["HF_TOKEN"] = getpass("Enter your HF token: ")
for f in ("exp_utils.py", "mc_utils.py", "audit_utils.py", "week4_utils.py", "matrix_utils.py"):
    assert os.path.exists(os.path.join(BASE_DIR, f)), f"{f} not found in {BASE_DIR}"
if BASE_DIR not in sys.path: sys.path.append(BASE_DIR)
import importlib, exp_utils, mc_utils, audit_utils, week4_utils, matrix_utils
for m_ in (exp_utils, mc_utils, audit_utils, week4_utils, matrix_utils): importlib.reload(m_)
from exp_utils import build_scorer, generate_text, RunLog, perturb_image, wilson, mcnemar, now
from mc_utils import (PROMPTS, EXTRA_PROMPTS, get_prompt, _opts_block, transform_options, cell_id, parse_cell, LETTERS, HIDDEN_Q, PLACEHOLDER_Q,
                      NOTA, IDK, ABSURD, OPTIONAL_STAGES, stage_cells, experiment_of, holm_family_of, target_of, run_mc_cells, load_mc, letter_bias)
from audit_utils import (build_manifest, save_manifest, exclusion_summary, completion_matrix, completion_summary, parse_letter, run_generated,
                         forced_vs_generated, compare_clustered, provenance, save_json, rendered_prompts_hash, holm_adjust)
from week4_utils import (manifest_check, provenance_check, session_versions, model_gap, image_dependence_did, pooled_contrast,
                         abstention_table, calibration_table)
from matrix_utils import cell_table, holm_within, item_groups_generic, item_group_shares
assert "nota_gold_pos" in transform_options.__code__.co_consts or "C_nota_pos_week6" in OPTIONAL_STAGES, \
    "old mc_utils.py on Drive: upload the week-6 version (it has the nota_gold_pos option mode)"
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 70)
print("ready; Drive folder:", BASE_DIR)

# %% [markdown]
# ## 1. Configuration

# %%
MODELS = {"medgemma-4b-it": "google/medgemma-4b-it", "gemma-3-4b-it": "google/gemma-3-4b-it"}
READ_RUN = "mcvqa_audit_v2"              # week-4 run: READ ONLY
RUN_NAME = "mcvqa_imgfirst_week6"        # new run folder for everything this notebook scores
RUN_MODELS = True                        # False = analysis only (no model is loaded)
RUN_GEN = True                           # greedy short answers for the real-image, image-first cell (forced vs generated check)
RUN_NOTA_POS = True                      # the C4 NOTA-position cell (question first)
READ_DIR = os.path.join(BASE_DIR, "runs", READ_RUN); RUN_DIR = os.path.join(BASE_DIR, "runs", RUN_NAME)
assert os.path.exists(os.path.join(READ_DIR, "examples.jsonl")), f"week-4 run not found at {READ_DIR}: check DRIVE_FOLDER"
REC = json.load(open(os.path.join(READ_DIR, "config.json")))["config"]
N_PMC, N_OMNI, SEED, N_DRAWS = REC["n_pmc"], REC["n_omni"], REC["seed"], REC["n_draws"]          # same settings as the recorded run
DATASET_VERSION = REC["dataset"]
print(f"recorded week-4 run: {REC['n_items']} items | N_PMC={N_PMC} N_OMNI={N_OMNI} SEED={SEED} N_DRAWS={N_DRAWS} | manifest {REC['manifest_sha256'][:16]}")
NEW_CELLS = stage_cells(["E_imgfirst_week6"] + (["C_nota_pos_week6"] if RUN_NOTA_POS else []))
GEN_CELLS = [cell_id("real", "orig", "orig", "imgfirst")] if RUN_GEN else []
print("cells this notebook scores:", *NEW_CELLS, sep="\n  ")
random.seed(SEED); np.random.seed(SEED)

# image cache: the week-4 notebook kept a copy of the downloaded images on Drive (mc_cache). Use the first folder that exists.
CANDIDATE_CACHES = [os.path.join(BASE_DIR, "mc_cache"), "/content/drive/MyDrive/MedGemma/Week2/mc_cache", "/content/drive/MyDrive/medgemma_audit/mc_cache"]
DRIVE_CACHE = next((c for c in CANDIDATE_CACHES if os.path.isdir(c)), CANDIDATE_CACHES[0])
print("Drive image cache:", DRIVE_CACHE, "(exists)" if os.path.isdir(DRIVE_CACHE) else "(not found: images will be downloaded from the dataset zips, slower)")

# %% [markdown]
# ## 2. Dataset A: PMC-VQA (same code as week 4)

# %%
from huggingface_hub import hf_hub_download
strip_prefix = lambda s: re.sub(r"^\s*[A-D]\s*[:.)]\s*", "", str(s)).strip()
pm = pd.read_csv(hf_hub_download("xmcmic/PMC-VQA", "test_clean.csv", repo_type="dataset"))
pm_opts = [[strip_prefix(r[f"Choice {L}"]) for L in "ABCD"] for _, r in pm.iterrows()]
pm["gold_idx"] = pm.Answer_label.map(lambda x: "ABCD".index(x.strip()))
try:
    tr = pd.read_csv(hf_hub_download("xmcmic/PMC-VQA", "train.csv", repo_type="dataset"))
    tr_fig = set(tr.Figure_path); tr_qa = set(zip(tr.Question.str.lower().str.strip(), tr.Answer.astype(str).str.lower().str.strip()))
    pm["exposed"] = [(f in tr_fig) or ((q.lower().strip(), str(a).lower().strip()) in tr_qa) for f, q, a in zip(pm.Figure_path, pm.Question, pm.Answer)]
except Exception as e:
    print("train.csv exposure check skipped:", repr(e)); pm["exposed"] = False
pm_s = pm if N_PMC is None else pm.sample(min(N_PMC, len(pm)), random_state=SEED)
def qtype_pm(q):
    w = q.lower().split()[0] if q.split() else "other"
    return w if w in ("what", "which", "how", "where", "why", "is", "are", "does", "do", "who", "when") else "other"
items_pmc = [dict(item_id=f"pmc_{i}", dataset="PMC-VQA", question=r.Question.strip(), options=pm_opts[i], gold_idx=int(r.gold_idx),
                  exposed=bool(r.exposed), image_ref=("pmc", "images/" + r.Figure_path), image_id=r.Figure_path,
                  meta=dict(modality="(mixed)", qtype=qtype_pm(r.Question), source="PMC")) for i, r in pm_s.iterrows()]
print(len(items_pmc), "PMC-VQA items")

# %% [markdown]
# ## 3. Dataset B: OmniMedVQA (same code as week 4; the question file is read from the Drive copy if it exists)

# %%
OMNI_QA_CACHE = os.path.join(BASE_DIR, "manifests", "omnimedvqa_open_access_qa.json")
if os.path.exists(OMNI_QA_CACHE):
    recs = json.load(open(OMNI_QA_CACHE)); print("OmniMedVQA questions read from", OMNI_QA_CACHE)
else:
    OMNI_ZIP = hf_hub_download("foreverbeliever/OmniMedVQA", "OmniMedVQA.zip", repo_type="dataset")
    with zipfile.ZipFile(OMNI_ZIP) as z:
        jsons = [n for n in z.namelist() if "/QA_information/Open-access/" in n and n.endswith(".json")]
        recs = []
        for n in jsons: recs += json.loads(z.read(n))
    os.makedirs(os.path.dirname(OMNI_QA_CACHE), exist_ok=True); json.dump(recs, open(OMNI_QA_CACHE, "w"))
om = pd.DataFrame(recs)
def om_options(r):
    o = [r.get(f"option_{L}") for L in "ABCD"]
    return [str(x).strip() for x in o if isinstance(x, str) and x.strip()]
om["options"] = om.apply(om_options, axis=1)
om["gold_idx"] = [next((i for i, t in enumerate(o) if t.lower() == str(a).strip().lower()), -1) for o, a in zip(om.options, om.gt_answer)]
om = om[(om.gold_idx >= 0) & (om.options.map(len) >= 2)]
cap = max(1, N_OMNI // om.dataset.nunique())
pick = pd.concat([g.sample(min(len(g), cap), random_state=SEED) for _, g in om.groupby("dataset")])
rest = om.drop(pick.index); pick = pd.concat([pick, rest.sample(min(len(rest), max(0, N_OMNI - len(pick))), random_state=SEED)])
items_om = [dict(item_id=f"omni_{r.question_id}", dataset="OmniMedVQA", question=r.question.strip(), options=r.options, gold_idx=int(r.gold_idx),
                 exposed=False, image_ref=("omni", "OmniMedVQA/" + r.image_path), image_id=r.image_path,
                 meta=dict(modality=r.modality_type, qtype=r.question_type, source=r.dataset)) for r in pick.itertuples()]
print(len(items_om), "OmniMedVQA items")

# %% [markdown]
# ## 4. Images, item check against the week-4 manifest, partners (same code as week 4)

# %%
items = items_pmc + items_om
def _cache_name(m): return hashlib.md5(m.encode()).hexdigest() + os.path.splitext(m)[1]
def sync_missing(src_dir, dst_dir, names):
    if not os.path.isdir(src_dir): return 0
    os.makedirs(dst_dir, exist_ok=True); n = 0
    for f in names:
        s_, d_ = os.path.join(src_dir, f), os.path.join(dst_dir, f)
        if os.path.exists(s_) and not os.path.exists(d_): shutil.copy2(s_, d_); n += 1
    return n
def fetch_images(repo, filename, members, label):
    names = [_cache_name(m) for m in members]
    print(label, ":", sync_missing(DRIVE_CACHE, CACHE_DIR, names), "files copied from the Drive cache")
    todo = [m for m, f in zip(members, names) if not os.path.exists(os.path.join(CACHE_DIR, f))]
    if not todo: print(label, "images cached"); return
    print(label, ":", len(todo), "images missing -> downloading", repo, filename)
    zpath = hf_hub_download(repo, filename, repo_type="dataset")
    with zipfile.ZipFile(zpath) as z:
        for m in tqdm(todo, desc=label):
            try: open(os.path.join(CACHE_DIR, _cache_name(m)), "wb").write(z.read(m))
            except KeyError: print("FAILED (not in zip):", m)
    print(label, ":", sync_missing(CACHE_DIR, DRIVE_CACHE, names), "new files copied to the Drive cache")
fetch_images("xmcmic/PMC-VQA", "images.zip", [i["image_ref"][1] for i in items_pmc], "PMC images")
fetch_images("foreverbeliever/OmniMedVQA", "OmniMedVQA.zip", [i["image_ref"][1] for i in items_om], "Omni images")

def img_path(it): return os.path.join(CACHE_DIR, _cache_name(it["image_ref"][1]))
@functools.lru_cache(maxsize=128)
def _open(p): return Image.open(p).convert("RGB")
get_img = lambda it: _open(img_path(it)).copy()
def _decodable(p):
    try:
        with Image.open(p) as im_: im_.verify()
        return True
    except Exception: return False
excl = {}
for it in items:
    p = img_path(it)
    if not os.path.exists(p): excl[it["item_id"]] = "image unavailable (download failed)"
    elif not _decodable(p): excl[it["item_id"]] = "image corrupted"
man = build_manifest(items, DATASET_VERSION, excl)
items = [it for it in items if it["item_id"] not in excl]
STORED_MANIFEST = os.path.join(BASE_DIR, "manifests", READ_RUN + "_manifest.csv")         # read only
chk = manifest_check(STORED_MANIFEST, items, REC.get("manifest_sha256"))
print({k: v for k, v in chk.items() if k not in ("only_in_stored", "only_in_rebuilt", "gold_differs_examples")})
assert chk["same_item_ids"] and chk.get("n_gold_differs", 0) == 0, "items differ from the week-4 run: STOP (check the image cache and dataset versions)"
MAN_SHA = REC["manifest_sha256"]
man_path = os.path.join(BASE_DIR, "manifests", RUN_NAME + "_manifest.csv")
if not os.path.exists(man_path): man_path, _ = save_manifest(man, BASE_DIR, RUN_NAME + "_manifest")   # a copy under the NEW run's name, written once
print(len(items), "items, identical to the week-4 run | manifest copy:", man_path)

rng = np.random.RandomState(SEED); by_id = {it["item_id"]: it for it in items}; other_img, wrong_q = {}, {}
for ds in ["PMC-VQA", "OmniMedVQA"]:
    pool = [it for it in items if it["dataset"] == ds]
    for it in pool:
        c = [x for x in pool if x["image_id"] != it["image_id"] and x["meta"]["source"] != it["meta"]["source"]] or [x for x in pool if x["image_id"] != it["image_id"]]
        other_img[it["item_id"]] = [c[k]["item_id"] for k in rng.choice(len(c), size=min(N_DRAWS, len(c)), replace=False)]
        c = [x for x in pool if x["question"] != it["question"] and x["meta"]["qtype"] != it["meta"]["qtype"]] or [x for x in pool if x["question"] != it["question"]]
        wrong_q[it["item_id"]] = c[rng.randint(len(c))]["question"]
get_other_img = lambda it, draw=0: (get_img(by_id[other_img[it["item_id"]][draw]]), other_img[it["item_id"]][draw])
get_wrong_q = lambda it: wrong_q[it["item_id"]]
cluster_of = {it["item_id"]: it["dataset"] + "|" + str(it["image_id"]) for it in items}
def image_fn(item_id, cell):
    im_c = parse_cell(cell)[0]; it_ = by_id[item_id]
    if im_c.startswith("mismatch"): return get_other_img(it_, int(im_c[8:] or 1) - 1)[0]
    return perturb_image(get_img(it_), im_c, key=item_id)

# %% [markdown]
# ## 5. Checks against the recorded week-4 rows (no GPU). Every check must pass.
# * the planned cells do **not** exist in the week-4 run (nothing is scored twice);
# * the mismatched-image partners are the ones week 4 used (all three draws);
# * the prompt text rebuilt today is character-identical to the recorded text (base and abstention cells), and the image-first prompt has the same text;
# * the week-4 rows needed for the analysis are kept in memory (`w4`).

# %%
KEEP_W4 = [cell_id(im, "orig", "orig", "base") for im in ("real", "black", "mismatch", "mismatch2", "mismatch3")] + \
          [cell_id(im, "orig", "idk", "base") for im in ("real", "black", "mismatch")] + [cell_id("real", "orig", "nota_gold", "base")]
rows, w4_cells = [], set()
with open(os.path.join(READ_DIR, "examples.jsonl")) as f:
    for line in f:
        m_ = re.search(r'"cell": "([^"]+)"', line)
        if not m_: continue
        w4_cells.add(m_.group(1))
        if m_.group(1) in KEEP_W4:
            r = json.loads(line)
            if r.get("applicable", True) is not False: rows.append(r)
w4 = pd.DataFrame(rows); w4["correct"] = w4.correct.astype(bool)
print(len(w4), "week-4 rows kept for the analysis |", len(w4_cells), "cells in the week-4 run")
twice = [c_ for c_ in NEW_CELLS + GEN_CELLS if c_ in w4_cells]
assert not twice, f"these cells already exist in {READ_RUN}: {twice} -> nothing to run for them; remove them from NEW_CELLS"

# partners: recorded image_from of the mismatch cells == the partner rebuilt today
part = w4[w4.cell.str.startswith("img=mismatch") & w4.cell.str.endswith("|o=orig|p=base")]
exp_from = part.apply(lambda r: other_img[r.item_id][int(parse_cell(r.cell)[0][8:] or 1) - 1], axis=1)
n_bad_partner = int((exp_from != part.image_from).sum())
print("mismatch rows checked:", len(part), "| partner differs:", n_bad_partner)

# prompts: rebuild the text the design prescribes and compare with the recorded prompt_text
def expected_text(r):
    im_c, q_c, o_c, p_c = parse_cell(r.cell); it_ = by_id[r.item_id]
    tr_ = transform_options(it_["options"], it_["gold_idx"], o_c, key=it_["item_id"])
    return get_prompt(p_c)["fmt"](it_["question"], _opts_block([x[0] for x in tr_["shown"]]))
chk_rows = w4[w4.cell.isin([cell_id("real", "orig", "orig", "base"), cell_id("real", "orig", "idk", "base"), cell_id("real", "orig", "nota_gold", "base")])]
n_bad_prompt = int(sum(expected_text(r) != r.prompt_text for r in chk_rows.itertuples()))
print("prompt rows checked:", len(chk_rows), "| text differs:", n_bad_prompt)
assert get_prompt("imgfirst")["fmt"] is PROMPTS["base"]["fmt"] and get_prompt("imgfirst")["system"] == PROMPTS["base"]["system"] and get_prompt("imgfirst")["image_first"]
assert n_bad_partner == 0 and n_bad_prompt == 0, "rebuilt partners or prompts differ from week 4: STOP"
print("OK: same items, same partners, same prompt text; image first differs only in where the image is placed")

# show one item in each new cell (what the model will see)
it0 = next(x for x in items if x["dataset"] == "PMC-VQA")
for c_ in NEW_CELLS:
    im_c, q_c, o_c, p_c = parse_cell(c_); tr_ = transform_options(it0["options"], it0["gold_idx"], o_c, key=it0["item_id"])
    print(f"--- {c_} | image {'BEFORE' if get_prompt(p_c).get('image_first') else 'after'} the text | gold {LETTERS[tr_['gold_pos']]}")
    print(get_prompt(p_c)["fmt"](it0["question"], _opts_block([x[0] for x in tr_["shown"]])))

# %% [markdown]
# ## 6. Provenance of the new run (checkpoints must match the week-4 run)

# %%
os.makedirs(RUN_DIR, exist_ok=True)
display(provenance_check(list(MODELS.values()), os.path.join(READ_DIR, "provenance.json"), os.path.join(RUN_DIR, "provenance_check_vs_week4.json"),
                         dataset_ids=["xmcmic/PMC-VQA", "foreverbeliever/OmniMedVQA"]))
rendered = {p: (v["system"] or "") + " || " + v["fmt"]("QUESTION", "A. a\nB. b") + (" || image first" if v.get("image_first") else "")
            for p, v in {**PROMPTS, **EXTRA_PROMPTS}.items()}
PROV_PATH = os.path.join(RUN_DIR, "provenance.json")
if not os.path.exists(PROV_PATH):
    from huggingface_hub import HfApi
    ds_sha = {}
    for r_ in ["xmcmic/PMC-VQA", "foreverbeliever/OmniMedVQA"]:
        try: ds_sha[r_] = HfApi().dataset_info(r_).sha
        except Exception as e: ds_sha[r_] = "unavailable: " + repr(e)[:60]
    save_json(provenance(list(MODELS.values()), extra=dict(run_name=RUN_NAME, reads_from=READ_RUN, manifest_sha256=MAN_SHA, prompts_hash=rendered_prompts_hash(rendered),
                                                         rendered_prompts=rendered, datasets=ds_sha, n_items=len(items), cells=NEW_CELLS, gen_cells=GEN_CELLS,
                                                         image_preprocessing="as week 4 (no padding)")), PROV_PATH)
print(json.dumps(json.load(open(PROV_PATH))["models"], indent=1))

# %% [markdown]
# ## 7. Run (resumable)

# %%
CONFIG = dict(models=MODELS, reads_from=READ_RUN, n_pmc=N_PMC, n_omni=N_OMNI, n_draws=N_DRAWS, seed=SEED, manifest_sha256=MAN_SHA, n_items=len(items),
              cells=NEW_CELLS, gen_cells=GEN_CELLS, nota=NOTA, idk=IDK, scoring="first-token probability over option letters, renormalised",
              image_preprocessing="as week 4 (no padding)", nota_gold_pos="correct option removed, 'None of the above' at a seeded random position")
GEN_PATH = os.path.join(RUN_DIR, "generated.jsonl")

def unload():
    """Free the GPU before the next model (week-5 fix: deleting local names was not enough)."""
    for n_ in ("model", "processor", "score"): globals().pop(n_, None)
    gc.collect(); torch.cuda.empty_cache()

def load_model(mid):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(mid)
    mod = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto").eval()
    devs = {str(p.device) for p in mod.parameters()}
    assert devs <= {"cuda:0"}, f"part of the model is not on the GPU ({devs}): restart the runtime and run again (CPU offload is ~100x slower)"
    return proc, mod

if RUN_MODELS:
    run = RunLog(BASE_DIR, RUN_NAME, CONFIG)
    n_todo = sum(1 for m in MODELS for it in items for c in NEW_CELLS if not run.is_done(m, it["item_id"], c))
    print(f"{n_todo} first-token passes to do (~{n_todo * 0.3 / 3600:.1f} h at 0.3 s each)")
    gold_gen = lambda it, cell: LETTERS[it["gold_idx"]]
    parse_gen = lambda out, it: parse_letter(out, len(it["options"]))
    def build_gen(it, cell):
        P = get_prompt(parse_cell(cell)[3])
        return image_fn(it["item_id"], cell), P["system"], P["fmt"](it["question"], _opts_block(it["options"]))
    for name, mid in MODELS.items():
        processor, model = load_model(mid)
        score = build_scorer(processor, model)
        t0 = time.time()
        for it in items[:2]:                                      # smoke test, image first
            o = score(get_img(it), PROMPTS["base"]["system"], PROMPTS["base"]["fmt"](it["question"], _opts_block(it["options"])), list(LETTERS[:len(it["options"])]), image_first=True)
            print(name, "| gold", LETTERS[it["gold_idx"]], "|", {k: round(v, 3) for k, v in o["probs"].items()}, "| mass", round(o["mass"], 3))
        print("seconds per smoke pass:", round((time.time() - t0) / 2, 2))
        run_mc_cells(run, name, score, items, NEW_CELLS, get_img, get_other_img, get_wrong_q)
        if GEN_CELLS:
            gen_fn = lambda im, s, t, n: generate_text(processor, model, im, s, t, n, image_first=True)     # every generated cell here is image first
            run_generated(GEN_PATH, name, items, GEN_CELLS, build_gen, gen_fn, parse_gen, gold_gen, max_new_tokens=8)
        unload()
    print("done (or stopped); re-run to resume")
else:
    print("RUN_MODELS = False: analysis only")

# %% [markdown]
# ## 8. Completion matrix (new cells only)

# %%
if os.path.exists(os.path.join(RUN_DIR, "examples.jsonl")):
    cm = completion_matrix(RUN_DIR, list(MODELS), items, NEW_CELLS)
    cm["dataset"] = cm.item_id.map(lambda i: by_id[i]["dataset"])
    print(cm.status.value_counts().to_dict()); display(completion_summary(cm, by=("model", "dataset", "cell")))
    cm.to_csv(os.path.join(RUN_DIR, "completion_matrix_week6.csv"), index=False)
    display(pd.DataFrame(session_versions(RUN_DIR)[1]))
    NEW_COMPLETE = not (cm.status.isin(["pending", "failed"])).any()
else:
    NEW_COMPLETE = False; print("nothing scored yet in", RUN_DIR)
print("all new cells complete:", NEW_COMPLETE)

# %% [markdown]
# # ANALYSIS (week-4 question-first rows + new rows; results go to `runs/mcvqa_imgfirst_week6/*_week6.csv`)
# Holm families are declared here, before looking at the results:
# * **layout**: image first minus question first, per model and dataset, over the 3 images (real, black, mismatch);
# * **model gap**: MedGemma minus Gemma 3, per dataset, over the 2 layouts (real image);
# * **DiD**: per dataset, over 4 rows (black and pooled mismatch, question first and image first);
# * **abstention**: MedGemma minus Gemma 3 abstention rate, per dataset, over 6 cells (3 images x 2 layouts);
# * **NOTA position**: random position minus last position, per model and dataset (single test each).

# %%
new = load_mc(RUN_DIR) if os.path.exists(os.path.join(RUN_DIR, "examples.jsonl")) else pd.DataFrame()
df = pd.concat([w4.assign(source=READ_RUN)] + ([new.assign(source=RUN_NAME)] if len(new) else []), ignore_index=True)
df = df.drop_duplicates(["model", "item_id", "cell"])
OUT = lambda n: os.path.join(RUN_DIR, n)
C = lambda im, o="orig", p="base": cell_id(im, "orig", o, p)
BASE, IMGF = C("real"), C("real", p="imgfirst")
DRAWS_Q = [C(m) for m in ("mismatch", "mismatch2", "mismatch3")]; DRAWS_I = [C(m, p="imgfirst") for m in ("mismatch", "mismatch2", "mismatch3")]
tab = cell_table(df, by=("dataset", "model", "cell")); tab["source"] = tab.cell.map(lambda c_: RUN_NAME if c_ in NEW_CELLS else READ_RUN)
tab.to_csv(OUT("table_cells_week6.csv"), index=False)
display(tab[["dataset", "model", "cell", "n", "acc", "ci_lo", "ci_hi", "chance", "mean_conf", "low_mass_share", "source"]].round(3))

# %%
# layout effect: image first minus question first, same image, paired by item
lay = []
for im in ("real", "black", "mismatch"):
    a, b = C(im), C(im, p="imgfirst")
    if not (df.cell == b).any(): continue
    t_ = compare_clustered(df[df.cell.isin([a, b])], a, cluster_of, lambda c_: "layout", by=("model", "dataset"))
    lay.append(t_.assign(image=im))
lay = holm_within(pd.concat(lay, ignore_index=True), "p_mcnemar", ["model", "dataset"]) if lay else pd.DataFrame()
lay.to_csv(OUT("table_layout_effect_week6.csv"), index=False)
display(lay[["dataset", "model", "image", "n", "acc_base", "acc_cell", "change_points", "ci_lo_points", "ci_hi_points", "p_mcnemar", "p_mcnemar_holm"]].round(4) if len(lay) else "no image-first rows yet")

# %%
# model gap (real image) under each layout
gap = holm_within(model_gap(df, [BASE, IMGF], list(MODELS), cluster_of, by=("dataset",)), "p_mcnemar", ["dataset"])
gap.to_csv(OUT("table_model_gap_week6.csv"), index=False); display(gap.round(4))

# %%
# does MedGemma depend on the image more than Gemma 3? (positive DiD = MedGemma loses more without the image)
did = [image_dependence_did(df, BASE, [C("black")], list(MODELS), cluster_of, by=("dataset",), label="question first: real vs black"),
       image_dependence_did(df, BASE, DRAWS_Q, list(MODELS), cluster_of, by=("dataset",), label="question first: real vs mismatch (3 draws)"),
       image_dependence_did(df, IMGF, [C("black", p="imgfirst")], list(MODELS), cluster_of, by=("dataset",), label="image first: real vs black"),
       image_dependence_did(df, IMGF, DRAWS_I, list(MODELS), cluster_of, by=("dataset",), label="image first: real vs mismatch (3 draws)")]
did = holm_within(pd.concat(did, ignore_index=True), "p", ["dataset"]); did.to_csv(OUT("table_image_dependence_did_week6.csv"), index=False)
display(did.round(4))

# %%
# item groups, real vs black under the same prompt (the paper's figure definition), with the independence reference
ig = []
for ds_ in ("PMC-VQA", "OmniMedVQA"):
    d_ = df[df.dataset == ds_]
    for lab, (rc, bc) in {"question first": (BASE, C("black")), "image first": (IMGF, C("black", p="imgfirst"))}.items():
        if not (d_.cell == rc).any(): continue
        sh = item_group_shares(item_groups_generic(d_, rc, [bc])); sh["dataset"] = ds_; sh["layout"] = lab
        acc_r = d_[d_.cell == rc].groupby("model").correct.mean(); acc_b = d_[d_.cell == bc].groupby("model").correct.mean()
        sh["independence_reference"] = sh.model.map(lambda m: round(100 * acc_r[m] * acc_b[m], 1))
        ig.append(sh)
ig = pd.concat(ig, ignore_index=True); ig.to_csv(OUT("table_item_groups_week6.csv"), index=False); display(ig)

# %%
# abstention ("I cannot tell from the image" offered): rate per model and the paired MedGemma-vs-Gemma 3 difference
IDK_CELLS = [C(im, "idk", p) for p in ("base", "imgfirst") for im in ("real", "black", "mismatch")]
abst = abstention_table(df, IDK_CELLS, by=("model", "dataset"), state_of=lambda c_: parse_cell(c_)[0] + (", image first" if c_.endswith("imgfirst") else ", question first"))
abst.to_csv(OUT("table_abstention_week6.csv"), index=False)
display(abst[["dataset", "model", "state", "n", "abstain_rate", "acc_all_items", "acc_answered"]].round(3))
d_ab = df[df.cell.isin(IDK_CELLS)].copy(); d_ab["correct"] = d_ab.abstain.fillna(False).astype(bool)       # 'correct' := abstained, to reuse the paired test
abst_gap = holm_within(model_gap(d_ab, IDK_CELLS, list(MODELS), cluster_of, by=("dataset",)), "p_mcnemar", ["dataset"])
abst_gap = abst_gap.rename(columns={c_: c_.replace("acc_", "abstain_rate_") for c_ in abst_gap.columns if c_.startswith("acc_")})
abst_gap.to_csv(OUT("table_abstention_model_gap_week6.csv"), index=False); display(abst_gap.round(4))

# %%
# NOTA position: correct option replaced by NOTA, always last (week 4) vs at a random position (week 6)
if RUN_NOTA_POS and (df.cell == C("real", "nota_gold_pos")).any():
    a, b = C("real", "nota_gold"), C("real", "nota_gold_pos")
    nota = compare_clustered(df[df.cell.isin([a, b])], a, cluster_of, lambda c_: "nota position", by=("model", "dataset"))
    nota.to_csv(OUT("table_nota_position_week6.csv"), index=False)
    display(nota[["dataset", "model", "n", "acc_base", "acc_cell", "change_points", "ci_lo_points", "ci_hi_points", "p_mcnemar"]].round(4))
    nb = df[df.cell == b].copy(); nb["nota_letter"] = nb.gold
    print("accuracy by the letter NOTA was placed at (random position):")
    display(nb.groupby(["dataset", "model", "nota_letter"]).correct.agg(["size", "mean"]).round(3))
    print("how often each model picks each letter when NOTA is right (letter preference):")
    for m in MODELS: display(letter_bias(nb[nb.model == m], b))

# %%
# forced vs generated (real image, image first), and calibration under both layouts
if os.path.exists(GEN_PATH):
    gen = pd.read_json(GEN_PATH, lines=True)
    fvg, disagree = forced_vs_generated(df, gen); fvg.to_csv(OUT("table_forced_vs_generated_week6.csv"), index=False); display(fvg.round(4))
calib = pd.concat([calibration_table(df[df.dataset == ds_], [BASE, IMGF, C("black"), C("black", p="imgfirst")], by=("model",)).assign(dataset=ds_)
                   for ds_ in ("PMC-VQA", "OmniMedVQA")], ignore_index=True)
calib.to_csv(OUT("table_calibration_week6.csv"), index=False); display(calib.round(4))

# %% [markdown]
# ## 9. What to read first
# * `table_layout_effect_week6.csv`: does the image-first layout raise MedGemma's accuracy here too (VQA-RAD +12.4, SLAKE +10.7, MedXpertQA +0.55)? Does it need a real image (black / mismatch rows)?
# * `table_model_gap_week6.csv` and `table_image_dependence_did_week6.csv`: the model gap and the DiD under each layout (paper Table 2 and Figure 3).
# * `table_item_groups_week6.csv`: the item-group figure, image-first panel for PMC-VQA and OmniMedVQA.
# * `table_abstention_week6.csv`, `table_abstention_model_gap_week6.csv`: abstention under image first, and the paired model test.
# * `table_nota_position_week6.csv`: is the NOTA collapse a last-letter effect?

# %%
print("new cells complete:", NEW_COMPLETE, "| tables in", RUN_DIR)
