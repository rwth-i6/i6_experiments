"""Guard: the PersonaPlex held-out loss (``personaplex.heldout_loss`` / ``heldout_set``, Sisyphus jobs in
``persona_heldout.py``) is the TRAINING loss, on a fixed set, in eval mode (2026-09-25).

A held-out number that is computed differently from the logged training loss is worse than none: the train vs
held-out gap it shows would be an artifact. Each check drives the real code:

  [1] defaults: every config key ``heldout_loss.loss_settings`` reads has the SAME default as
      ``finetune_launcher.main``'s ``cfg.get`` (AST of the real launcher), so a key absent from a run's config means
      what it meant in training; ``heldout_set.PERSONA_MINIMAL`` == ``persona_prompts.PERSONA_MINIMAL``.
  [2] parity on TRAINING windows: 4 real rows of p4's training table (``build_train_sample``) and 4 held-out rows
      (``build_heldout``), a tiny real PersonaPlex LM (+ LoRA, non-zero B, fp32, CPU). Training side = the REAL
      training loader (``build_data_loader``, batch 1) + the launcher's REAL ``loss_step`` (its source cut out of
      ``finetune_launcher.py`` and executed with the variables ``main()`` binds from p5's / p4's real config.yaml),
      model in TRAIN mode. Job side = ``heldout_loss.evaluate_set``. Loss and every component equal (rel 1e-6), with
      and without ``depformer_skip_masked``; the rows carry EPAD targets (else the EPAD weight could not matter).
      ``compare`` matches every training row and fails on a component missing or None on one side or not finite;
      CAN FAIL: a job row with loss NaN, and one without a component (both passed: ``max(0.0, nan)`` is 0.0).
  [3] eval mode: a forward-pre-hook spy sees ``training=False`` on every module during ``evaluate_set``.
      CAN FAIL: the module with ``core.eval()`` -> ``core.train()`` is flagged by the spy.
  [4] CAN FAIL: a ``loss_settings`` that drops ``text_epad_weight`` (EPAD back at the PAD weight), and one that
      ignores ``loss_norm``, both break the parity of [2].
  [5] fixed-set determinism: ``build_train_sample`` twice with seed 0 -> the same ids and codes, seed 1 -> other ids;
      ``build_heldout`` (n=400, the real pool): 400 distinct ids, none in p4's training table, no episode of p2's or
      p3's corpus, every row with a voice clip, reproducible; ``evaluate_set`` twice under different global RNG
      states -> bit-identical numbers; ``summarize`` reproduces its bootstrap CI.
  [7] the launcher's cheap in-loop cadence (2026-09-25): ``subset_indices`` fixed / sorted / distinct (another seed
      differs); ``evaluate_set(indices=, cache=)`` == the whole-set rows at those indices, cached or not; a cache of
      another set is rebuilt; CAN FAIL: another set's cached items under this set's path change the numbers; the
      eval leaves the global torch RNG untouched (the launcher also forks it).
  [8] the training loader's weight tensor (the RL SFT anchor, ``rl.sft_anchor``): ``make_loss_step(row_weights=True,
      word_spans=True)`` == the launcher's real ``loss_step`` with ``train_row_weights`` / ``train_word_spans`` set, on
      the real loader over synthetic per-row weights and flagged-word spans (word weight 0, pad 1 frame); the weights
      change the loss (non-vacuous); CAN FAIL: a step that drops the word weights is caught.
  [6] ``persona_heldout._consolidated_complete`` (how an eval waits for a checkpoint of a run that is still
      training): weights without ``config.json`` -> not available, with it -> available.

moshi_family venv, CPU, ~3 min (the real window tables, the HF-cached mimi + tokenizer):
    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd /home/tt201262/setups/2026-01-speech-llm && HF_HUB_OFFLINE=1 \
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_heldout_loss.py'
"""

import ast
import copy
import json
import math
import os
import sys
import tempfile
import textwrap
import types
from pathlib import Path
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib, _launcher_readers, _loss_fixture
from _guardlib import FakePath, moved_source  # noqa: E402

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "sisyphus"))
from speech_llm.full_duplex.tests.common.training.train_loop._launcher_readers import (  # noqa: E402
    CFG_READERS,
    function_named,
    ppx_loss_names,
)

import numpy as np
import torch
import yaml

from speech_llm.full_duplex.common.moshi_lib.build import LoraConfig, apply_lora_to
from speech_llm.full_duplex.internal_models.personaplex.eval import heldout_loss as HL
from speech_llm.full_duplex.internal_models.personaplex.eval import heldout_set as HS
from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm
from speech_llm.full_duplex.internal_models.personaplex.models import loaders
from speech_llm.full_duplex.internal_models.personaplex.train_data import build_data_loader
from speech_llm.full_duplex.common.training.train_data_common import TEXT_EPAD_ID

SETUP = os.getcwd()
LAUNCHER = moved_source(SETUP, "personaplex/finetune_launcher.py")
HL_SRC = moved_source(SETUP, "personaplex/eval/heldout_loss.py")
I6 = os.path.join(SETUP, "recipe", "i6_experiments", "users", "dorian_koch", "speech_llm")
OUT = os.path.join(SETUP, "output")
WORK = os.path.join(SETUP, "work", "i6_experiments", "users", "dorian_koch", "speech_llm", "finetune")
CONFIGS = {
    "p5": os.path.join(WORK, "SpeechFinetune.SWboYEq1ncUk", "output", "config.yaml"),
    "p4": os.path.join(WORK, "SpeechFinetune.xXTXBmQ1i3gM", "output", "config.yaml"),
}

fails = []


def ck(cond, label, extra=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {label}{'  ' + extra if extra else ''}", flush=True)
    if not cond:
        fails.append(label)


# ---------------------------------------------------------------------------------------------------------------
print("[1] config defaults == the launcher's; the minimal prompt == persona_prompts'")
tree = ast.parse(Path(LAUNCHER).read_text())
# The config is read in main() and, since the shared train loader, in train_loader_args / make_train_loader.
cfg_fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in CFG_READERS]
assert {f.name for f in cfg_fns} >= {"main"}, "launcher has no main()"
launcher_defaults = {}
for n in (m for f in cfg_fns for m in ast.walk(f)):
    if (
        isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "get"
        and getattr(n.func.value, "id", None) == "cfg"
        and isinstance(n.args[0], ast.Constant)  # cfg.get(<variable>) loops read the keys listed elsewhere
    ):
        key = n.args[0].value
        try:
            launcher_defaults[key] = ast.literal_eval(n.args[1]) if len(n.args) > 1 else None
        except ValueError:  # an expression default (e.g. gradient_checkpointing's); not a key read here
            launcher_defaults[key] = f"<expr {ast.unparse(n.args[1])}>"
for key, d in HL.LAUNCHER_DEFAULTS.items():
    ck(key in launcher_defaults, f"launcher reads {key!r}")
    ck(
        launcher_defaults.get(key, "<unread>") == d,
        f"default of {key!r}",
        f"launcher {launcher_defaults.get(key)!r} / heldout {d!r}",
    )
pp = ast.parse(Path(os.path.join(I6, "persona_prompts.py")).read_text())
pm = next(
    ast.literal_eval(n.value)
    for n in pp.body
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "PERSONA_MINIMAL"
)
ck(pm == HS.PERSONA_MINIMAL, "PERSONA_MINIMAL identical", repr(pm))

# ---------------------------------------------------------------------------------------------------------------
print("[5a] fixed sets on the real data: reproducible, disjoint from training")
tmp = tempfile.mkdtemp(prefix="check_heldout_", dir=os.environ.get("TMPDIR"))
ts0, s0 = HS.build_train_sample(os.path.join(OUT, "persona_v4", "p1_data"), n=4, seed=0)
ts0b, _ = HS.build_train_sample(os.path.join(OUT, "persona_v4", "p1_data"), n=4, seed=0)
ts1, _ = HS.build_train_sample(os.path.join(OUT, "persona_v4", "p1_data"), n=4, seed=1)
ck(
    list(ts0["id"]) == list(ts0b["id"]) and list(ts0["codes_user"]) == list(ts0b["codes_user"]),
    "train_sample: seed 0 twice -> same rows",
)
ck(set(list(ts0["id"])) != set(list(ts1["id"])), "train_sample: seed 1 -> other rows (non-vacuous)")
held_args = (
    os.path.join(OUT, "podcast_train", "jre_full_w20_60_t3_s30"),
    os.path.join(OUT, "persona_v4", "window_context_both"),
    os.path.join(OUT, "persona_v4", "voice_codes"),
    [os.path.join(OUT, "persona_v2", "window_context"), os.path.join(OUT, "persona_v3", "window_context")],
    [os.path.join(OUT, "persona_v4", "p1_data")],
)
hd, hsum = HS.build_heldout(*held_args, n=400, seed=0)
hd_again, _ = HS.build_heldout(*held_args, n=400, seed=0)
from datasets import load_from_disk  # noqa: E402

train_ids = set(load_from_disk(os.path.join(OUT, "persona_v4", "p1_data")).select_columns(["id"])["id"])
excl_eps = set()
for p in held_args[3]:
    excl_eps |= set(load_from_disk(p).select_columns(["episode_id"])["episode_id"])
ids = list(hd["id"])
ck(hsum["pool"] == 835, "held-out pool = 835 windows (the user-reliance pool)", str(hsum["pool"]))
ck(len(ids) == 400 and len(set(ids)) == 400, "400 distinct held-out windows")
ck(not (set(ids) & train_ids), "no held-out id in p4's (= p5's) training table")
ck(not (set(list(hd["episode_id"])) & excl_eps), "no held-out episode in p2's / p3's corpus")
ck(all(len(v) > 0 for v in list(hd["voice_codes"])), "every held-out row has a voice clip")
ck(ids == list(hd_again["id"]), "held-out: same seed -> same 400 ids")
ck(set(list(ts0["id"])) <= train_ids, "train_sample rows are training rows")
held4 = hd.select(range(4))
set_dirs = {"train_sample": os.path.join(tmp, "train_sample"), "heldout": os.path.join(tmp, "heldout")}
ts0.save_to_disk(set_dirs["train_sample"])
held4.save_to_disk(set_dirs["heldout"])

# ---------------------------------------------------------------------------------------------------------------
print("[2] parity with the launcher's real loss_step on the real training loader (tiny LM, CPU, fp32)")
torch.manual_seed(0)
kw = dict(loaders._lm_kwargs)
kw.update(
    dim=64,
    num_heads=4,
    num_layers=2,
    hidden_scale=2.0,
    context=1024,
    depformer_dim=32,
    depformer_dim_feedforward=64,
    depformer_num_heads=2,
    depformer_num_layers=2,
    dep_q=16,
)
core = ppx_lm.LMModel(device="cpu", dtype=torch.float32, **kw)
apply_lora_to(core, LoraConfig(rank=4, scaling=2.0), dtype=torch.float32)
with torch.no_grad():
    for n_, p in core.named_parameters():
        if "lora_B" in n_:
            p.normal_(0, 0.05)

# The launcher's loss_step, verbatim: its source cut out of the launcher and executed with main()'s variables.
ls_node = function_named(tree, "loss_step")
LOSS_STEP_SRC = textwrap.dedent(ast.get_source_segment(Path(LAUNCHER).read_text(), ls_node))
from speech_llm.full_duplex.internal_models.personaplex.finetune_launcher import _ForwardTrain  # noqa: E402


def launcher_loss_step(cfg: dict, model, **over):
    """``main()``'s variables from ``cfg`` (as main() reads them), then its ``loss_step``. ``over``: variables set
    otherwise (check [8]: the row weights and word spans on)."""
    ns = {
        "model": model,
        "device": "cpu",
        "dep_q": core.dep_q,
        # the loss weights of the run's keys (loss-weight overrides ab2_pad05 / ab2_usersem, 2026-09-25), read as
        # main() reads them
        **ppx_loss_names(
            loss_norm=str(cfg.get("loss_norm", "count")),
            emit_epad=cfg.get("emit_epad"),
            text_epad_weight=None if cfg.get("text_epad_weight") is None else float(cfg["text_epad_weight"]),
            text_pad_weight=0.3 if cfg.get("text_pad_weight") is None else float(cfg["text_pad_weight"]),
            user_semantic_weight=None
            if cfg.get("user_semantic_weight") is None
            else float(cfg["user_semantic_weight"]),
        ),
        "floor_weight": None,  # the held-out rows carry no floor weight (documented difference)
        "depformer_skip_masked": bool(cfg.get("depformer_skip_masked", False)),
        # the assistant turn-tail weight (ab2_turntail03, 2026-09-25) is training-only: the held-out loss is unweighted
        "turn_tail_weight": None,
        # ... and so is the per-row loss weight (train_row_weights, 2026-09-28)
        "train_row_weights": None,
        # ... and the flagged-word span weights (train_word_spans, 2026-09-28b)
        "train_word_spans": None,
        # ... and the user-text head (user_text_loss_weight, eef4e848, default off): main()'s user_head is None
        "user_head": None,
        "stream": None,  # the user-text input stream (user_text_input_stream), off
        "distill": None,  # SALAD-style distillation (distill_alpha, 2026-12-05), off: training-only
        **over,
    }
    exec(LOSS_STEP_SRC, ns)
    return ns["loss_step"]


def training_rows(cfg: dict, set_dir: str, tok) -> list[tuple]:
    """``(codes, total, comps)`` per row via the training loader + the launcher's loss_step, model in TRAIN mode."""
    core.train()
    step = launcher_loss_step(cfg, _ForwardTrain(core))
    out = []
    loader = build_data_loader(
        set_dir,
        tok,
        batch_size=1,
        seed=0,
        system_prompt_key="context",
        voice_codes_key="voice_codes",
        swap_channels=False,
        stored_user_augment=False,
        infinite=False,
    )
    for batch in loader:
        with torch.no_grad():
            total, comps = step(batch)
        out.append((batch[0][0], float(total), comps))
    core.eval()
    return out


def compare(job_rows, train_rows, items) -> tuple[int, float]:
    """(matched rows, max relative difference over the loss and every component). A component the job row lacks, None
    on one side only, or not finite on either counts as an infinite difference (``max(0.0, nan)`` is 0.0)."""
    worst, matched = 0.0, 0
    for codes, total, comps in train_rows:
        j = next(i for i, (c, _m) in enumerate(items) if c.shape == codes.shape and torch.equal(c, codes))
        r = job_rows[j]
        matched += 1
        for k, v in {"loss": total, **comps}.items():
            if k not in r or (v is None) != (r[k] is None):
                worst = math.inf
            elif v is not None:
                a, b = float(r[k]), float(v)
                finite = math.isfinite(a) and math.isfinite(b)
                worst = max(worst, abs(a - b) / max(1e-6, abs(b)) if finite else math.inf)
    return matched, worst


results = {}
for cfg_name, cfg_path in CONFIGS.items():
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    settings = HL.loss_settings(cfg)
    ck(
        settings["text_epad_weight"] == 1.0 and settings["loss_norm"] == "weight",
        f"{cfg_name}: EPAD 1.0, loss_norm weight",
    )
    tok = HL.make_tokenizer({**settings, "hf_repo_id": "nvidia/personaplex-7b-v1"}, "cpu")
    for skip in (False, True):
        s2 = {**settings, "depformer_skip_masked": skip}
        cfg2 = {**cfg, "depformer_skip_masked": skip}
        for set_name, set_dir in set_dirs.items():
            ids_, build = HL.set_items(set_dir, tok)
            items = [build(i) for i in range(len(ids_))]
            n_epad = sum(int(((c[0] == TEXT_EPAD_ID) & m).sum()) for c, m in items)
            job = HL.evaluate_set(core, set_dir, tok, s2, device="cpu")
            tr = training_rows(cfg2, set_dir, tok)
            matched, worst = compare(job, tr, items)
            ck(
                matched == len(tr) == len(job) == len(ids_) and worst < 1e-6,
                f"{cfg_name} skip_masked={skip} {set_name}: job == training loss_step on {matched} windows",
                f"max rel diff {worst:.2e}, {n_epad} EPAD targets",
            )
            ck(n_epad > 0, f"{cfg_name} {set_name}: EPAD targets present (non-vacuous)")
            results[(cfg_name, skip, set_name)] = (job, tr, items)


job_, tr_, items_ = results[("p5", False, "heldout")]
_, base_worst = compare(job_, tr_, items_)
nan_rows, cut_rows = copy.deepcopy(job_), copy.deepcopy(job_)
nan_rows[0]["loss"] = float("nan")
dropped = next(k for k, v in tr_[0][2].items() if v is not None)
del cut_rows[0][dropped]
_, nan_worst = compare(nan_rows, tr_, items_)
_, cut_worst = compare(cut_rows, tr_, items_)
ck(base_worst < 1e-6 and not nan_worst < 1e-6 and not cut_worst < 1e-6,
   "CAN FAIL: a job row with loss NaN, and one without a component, break the parity",
   f"{base_worst:.1e} / NaN loss {nan_worst} / without {dropped!r} {cut_worst}")  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
def mutant(old: str, new: str, label: str):
    src = Path(HL_SRC).read_text()
    assert old in src, f"mutation anchor gone for {label!r}: {old!r}"
    mod = types.ModuleType("heldout_loss_mutant")
    exec(compile(src.replace(old, new, 1), HL_SRC, "exec"), mod.__dict__)
    return mod


print("[3] eval mode during evaluate_set (spy), and the train-mode mutant is caught")


def spy_training(mod) -> bool:
    """True if any module ran a forward in training mode during mod.evaluate_set."""
    seen = []
    hooks = [m.register_forward_pre_hook(lambda m_, _a: seen.append(m_.training)) for m in core.modules()]
    try:
        cfg = yaml.safe_load(Path(CONFIGS["p5"]).read_text())
        s = mod.loss_settings(cfg)
        tok = mod.make_tokenizer(s, "cpu")
        core.train()  # the caller's state must not matter
        mod.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu", limit=1)
    finally:
        for h in hooks:
            h.remove()
    assert seen, "spy saw no forward"
    return any(seen)


ck(not spy_training(HL), "evaluate_set runs every module in eval mode")
ck(
    spy_training(
        mutant(
            "    core.eval()\n    step = make_loss_step", "    core.train()\n    step = make_loss_step", "train mode"
        )
    ),
    "CAN FAIL: a train-mode evaluate_set is flagged",
)

print("[4] CAN FAIL: another EPAD weight / loss_norm breaks the parity")
cfg = yaml.safe_load(Path(CONFIGS["p5"]).read_text())
for old, new, label in (
    (
        '    if s["text_epad_weight"] is not None:\n',
        '    s["text_epad_weight"] = None\n    if s["text_epad_weight"] is not None:\n',
        "EPAD at the PAD weight",
    ),
    ('    s["loss_norm"] = str(s["loss_norm"])\n', '    s["loss_norm"] = "count"\n', "loss_norm ignored"),
):
    mod = mutant(old, new, label)
    s = mod.loss_settings(cfg)
    tok = mod.make_tokenizer(s, "cpu")
    job = mod.evaluate_set(core, set_dirs["train_sample"], tok, s, device="cpu")
    _, tr, items = results[("p5", True, "train_sample")]
    _, worst = compare(job, tr, items)
    ck(worst > 1e-3, f"mutant ({label}) is caught", f"max rel diff {worst:.2e}")

print("[5b] evaluate_set and summarize are deterministic")
s = HL.loss_settings(cfg)
tok = HL.make_tokenizer(s, "cpu")
torch.manual_seed(123)
np.random.seed(7)
a = HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu")
torch.manual_seed(999)
np.random.seed(99)
_ = torch.rand(10)
b = HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu")
ck(a == b, "evaluate_set twice under different global RNG states: identical numbers")
ck(HL.summarize(a, seed=0) == HL.summarize(b, seed=0), "summarize reproduces its bootstrap CI")
m = HL.summarize(a, seed=0)["loss"]
ck(m["ci95"][0] <= m["mean"] <= m["ci95"][1], "the mean lies inside its CI", str(m))

print("[7] the in-loop cheap eval: a fixed subset and the item cache give the whole-set rows exactly")
sub400 = HL.subset_indices(400, 128)
ck(
    sub400 == HL.subset_indices(400, 128) and sub400 == sorted(set(sub400)) and len(sub400) == 128,
    "subset_indices(400, 128): fixed, sorted, distinct",
)
ck(HL.subset_indices(400, 128, seed=1) != sub400, "another seed -> another subset (non-vacuous)")
ck(HL.subset_indices(4, 9) == [0, 1, 2, 3], "k >= n -> the whole set")
sub = HL.subset_indices(len(a), 2)
cache = {}
r1 = HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu", indices=sub, cache=cache)
r2 = HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu", indices=sub, cache=cache)
ck(r1 == [a[i] for i in sub], "subset rows == the whole-set rows at those indices (same numbers, same ids)")
ck(r2 == r1 and len(cache["items"]) == len(sub), "a cached second eval gives the same numbers")
ck(HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu", cache=cache) == a, "cached whole set == a")
c2 = {}
HL.evaluate_set(core, set_dirs["train_sample"], tok, s, device="cpu", cache=c2)
ck(HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu", cache=c2) == a, "a cache of ANOTHER set is rebuilt")
c2["path"] = set_dirs["heldout"]  # mutant: a stale cache (train_sample's items) labelled as the held-out set
HL.evaluate_set(core, set_dirs["train_sample"], tok, s, device="cpu", cache=c2)
c2["path"] = set_dirs["heldout"]
bad = HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu", cache=c2)
ck([r["loss"] for r in bad] != [r["loss"] for r in a], "CAN FAIL: reusing another set's cached items is visible")
st0 = torch.get_rng_state()
HL.evaluate_set(core, set_dirs["heldout"], tok, s, device="cpu", indices=sub, cache=cache)
ck(torch.equal(st0, torch.get_rng_state()), "evaluate_set leaves the global torch RNG untouched (CPU)")

# ---------------------------------------------------------------------------------------------------------------
print("[8] the loader's row / flagged-word weights: make_loss_step == the launcher's loss_step")
import itertools  # noqa: E402

n_rows = int(ts0.num_rows)
w8 = os.path.join(tmp, "row_weights.npy")
np.save(w8, np.array([0.3, 1.0, 0.5, 1.0][:n_rows] + [1.0] * max(0, n_rows - 4), dtype=np.float32))
sp8 = os.path.join(tmp, "spans.json")
from speech_llm.full_duplex.common.training.train_data_common import normalize_alignments  # noqa: E402


def _hits(i):
    """Two real assistant words of row ``i`` as flagged hits (the loader rejects spans that match no word)."""
    words = normalize_alignments(ts0[i]["alignments"])
    return [[[float(a), float(b)]] for _w, (a, b), _sp in (words[2], words[5])]


Path(sp8).write_text(json.dumps({"num_rows": n_rows, "rows": {str(i): {"assistant": _hits(i)} for i in range(n_rows)}}))
cfg8 = yaml.safe_load(Path(CONFIGS["p5"]).read_text())
s8 = HL.loss_settings(cfg8)
tok8 = HL.make_tokenizer({**s8, "hf_repo_id": "nvidia/personaplex-7b-v1"}, "cpu")
core.eval()
launch8 = launcher_loss_step(cfg8, _ForwardTrain(core), train_row_weights=w8, train_word_spans=sp8)


def anchor_step(mod):
    return mod.make_loss_step(_ForwardTrain(core), device="cpu", dep_q=core.dep_q, settings=s8, row_weights=True,
                              word_spans=True)  # fmt: skip


step8, plain8 = anchor_step(HL), HL.make_loss_step(_ForwardTrain(core), device="cpu", dep_q=core.dep_q, settings=s8)
loader8 = build_data_loader(
    set_dirs["train_sample"],
    tok8,
    batch_size=1,
    seed=0,
    system_prompt_key="context",
    voice_codes_key="voice_codes",
    swap_channels=False,
    stored_user_augment=False,
    infinite=False,
    train_row_weights=w8,
    train_word_spans=sp8,
    train_word_weight=0.0,
    train_word_pad_frames=1,
)
batches8 = list(itertools.islice(loader8, 4))
worst8, moved8, weighted8 = 0.0, 0.0, 0
for b in batches8:
    with torch.no_grad():
        lt, ct = launch8(b)
        la, ca = step8(b)
        lp, _ = plain8(b[:2])
    weighted8 += int(bool((b[2] != 1).any()))
    for k, v in {"loss": float(lt), **ct}.items():
        if v is None or ca.get(k) is None or not isinstance(v, (int, float, torch.Tensor)):
            continue
        av = float(la) if k == "loss" else float(ca[k])
        worst8 = max(worst8, abs(av - float(v)) / max(1e-6, abs(float(v))))
    moved8 = max(moved8, abs(float(la) - float(lp)))
ck(len(batches8) >= 2 and worst8 < 1e-6, f"anchor step == launcher loss_step on {len(batches8)} weighted windows",
   f"max rel diff {worst8:.2e}")  # fmt: skip
ck(
    weighted8 >= 1 and moved8 > 1e-4,
    "the weights change the loss (non-vacuous)",
    f"max |weighted - plain| {moved8:.2e}",
)
mut8 = anchor_step(mutant('            asst_sample_weight=extra[..., 1:3].to(device) if word_spans else None,\n', "",
                          "word weights dropped"))  # fmt: skip
worst_m = 0.0
for b in batches8:
    with torch.no_grad():
        worst_m = max(worst_m, abs(float(mut8(b)[0]) - float(launch8(b)[0])))
ck(worst_m > 1e-4, "CAN FAIL: a step that drops the word weights is caught", f"max diff {worst_m:.2e}")

# ---------------------------------------------------------------------------------------------------------------
print("[6] a checkpoint path is available only once consolidated/config.json is written")
# The job module imports the whole i6 recipe tree (returnn, ...), which this venv lacks: run the function's own source.
_ph_src = Path(os.path.join(I6, "persona_heldout.py")).read_text()
_fn = next(n for n in ast.parse(_ph_src).body if isinstance(n, ast.FunctionDef) and n.name == "_consolidated_complete")
_ns = {"os": os}
exec(ast.get_source_segment(_ph_src, _fn), _ns)
_consolidated_complete = _ns["_consolidated_complete"]


d = os.path.join(tmp, "checkpoint_000010", "consolidated")
os.makedirs(d)
w = os.path.join(d, "model.safetensors")
ck(not _consolidated_complete(FakePath(w)), "nothing written -> not available")
Path(w).write_bytes(b"")
ck(not _consolidated_complete(FakePath(w)), "weights without config.json -> not available")
Path(os.path.join(d, "config.json")).write_text("{}")
ck(_consolidated_complete(FakePath(w)), "weights + config.json -> available")

print()
if fails:
    print(f"FAILED ({len(fails)}): {fails}")
    sys.exit(1)
print("all held-out loss checks passed")
