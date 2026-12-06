"""Guard: the MT v9 English-SFT-anchor ablation (``track_rl_v2.RL_MT_V9_EN_SFT_ANCHOR``) is MT v9 except for the SFT
anchor's data.

WHY. An ablation is read as "this one change": any other difference (a task, the train config, the schedule, the
model) would be credited to the anchor data. Both arms are built by the real recipe, so a later edit to MT v9 that
the ablation does not follow (or the other way round) trips here.

  1. GRAPH: the whole recipe (``synthetic_train_data.py``) is loaded with ``RL_MT_V9`` and ``RL_MT_V9_EN_SFT_ANCHOR``
     switched on in this process only (in the module MT v9 is on, since its launch, and the ablation stays off until
     a PersonaPlex English-SFT read-out: checked first); the two ``RLFinetuneV2`` jobs
     are taken from the real ``register_mt``'s return values.
  2. CONFIG DIFF: ``config_dict()`` of both, flattened (``out_dir`` dropped): every differing leaf is under
     ``train.sft_anchor``; the other hashed job arguments are equal. CAN FAIL: the same diff of MT v9 against a
     mutant ablation that also changes the learning rate flags ``train.lr``.
  3. THE ANCHOR: an ``AnchorMix`` of the Open Yap part (v9's anchor with its windows and weight scaled by the share)
     and the English SFT part (v9's loss settings, prompt / voice keys, micro-batch and stored augmentation; no swap;
     no row filters, row weights or flagged-word mask; its own seed), the parts' windows and weights summing to v9's;
     the SFT part's data is the ``SftDialogueCodes`` output over the nine English cells of the corpus haru_isft_v1
     trains on, English system prompts, ``RL_MT_V9_EN_SFT_PER_CELL`` per cell; the tasks' conversation prefix is
     v9's (the two-sided Fisher slice, never the Open Yap corpus: its licence bars it from a policy's own channel).
     CAN FAIL: ``--mutant prefix_openyap`` (the ablation's prefix reads the Open Yap anchor corpus).

Run from the setup root (or a worktree view; loads the graph, ~2 min):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/check_mt_v9_en_sft_anchor.py
"""

import importlib
import logging
import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

importlib.import_module("sisyphus.job")  # sisyphus before the recipe

from speech_llm.full_duplex.rl_spec.components import AnchorMix, SftAnchor  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2 as m  # noqa: E402

fails = []


def ck(cond, label, extra=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {label} {extra}", flush=True)
    if not cond:
        fails.append(label)


def flat(x, path=""):
    """``{dotted path: leaf}`` of nested dicts / lists."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flat(v, f"{path}.{k}" if path else str(k)))
        return out
    if isinstance(x, (list, tuple)):
        out = {}
        for i, v in enumerate(x):
            out.update(flat(v, f"{path}[{i}]"))
        return out or {path: []}
    return {path: x}


def config_diff(a, b) -> list[str]:
    """The leaf paths where two RLFinetuneV2 jobs' rendered configs differ (``out_dir`` aside)."""
    fa, fb = flat(a.config_dict()), flat(b.config_dict())
    return sorted(k for k in set(fa) | set(fb) if k != "out_dir" and fa.get(k, "<absent>") != fb.get(k, "<absent>"))


def kwargs_diff(a, b) -> list[str]:
    """The hashed job arguments other than ``train`` / ``card`` that differ (by sisyphus hash)."""
    from sisyphus.hash import sis_hash_helper

    ka, kb = a._sis_kwargs, b._sis_kwargs
    keys = (set(ka) | set(kb)) - {"train", "card"}
    return sorted(k for k in keys if sis_hash_helper(ka.get(k)) != sis_hash_helper(kb.get(k)))


# ---- 1. the real graph with both switches on ------------------------------------------------------------------------
print("[1] graph")
ck(m.RL_MT_V9 is True and m.RL_MT_V9_EN_SFT_ANCHOR is False,
   "recipe state: MT v9 on (launched 2026-12-06), the English-SFT-anchor ablation off (waits for the PersonaPlex "
   "English-SFT read-out)")  # fmt: skip
captured = {}  # {"v9" | "ablation": (the registered jobs, the MtArm)}
real_register = m.register_mt


def capture(arm, **kw):
    out = real_register(arm, **kw)
    key = {m.RL_MT_V9_ARM: "v9", m.RL_MT_V9_EN_SFT_ANCHOR_ARM: "ablation"}.get(arm.name)
    if key and arm.name in out:
        captured[key] = (out, arm)
    return out


m.RL_MT_V9 = m.RL_MT_V9_EN_SFT_ANCHOR = True
m.register_mt = capture
logging.disable(logging.WARNING)
os.chdir(SETUP)
from sisyphus.loader import config_manager  # noqa: E402

config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
ck(set(captured) == {"v9", "ablation"}, "both arms registered", sorted(captured))
if fails:
    raise SystemExit(f"FAILED: {fails}")
v9 = captured["v9"][0][m.RL_MT_V9_ARM]
ab = captured["ablation"][0][m.RL_MT_V9_EN_SFT_ANCHOR_ARM]
ab_arm = captured["ablation"][1]

# ---- 2. the config diff -------------------------------------------------------------------------------------------
print("[2] config diff")
diff = config_diff(v9, ab)
outside = [k for k in diff if not k.startswith("train.sft_anchor")]
ck(diff and not outside, f"{len(diff)} differing leaves, all under train.sft_anchor", outside[:10])
ck(not kwargs_diff(v9, ab), "the other hashed job arguments are equal", kwargs_diff(v9, ab))
ck(v9.train.replace(sft_anchor=None) == ab.train.replace(sft_anchor=None), "Train equal outside the anchor")
mutant = m.RLFinetuneV2(venv_python_path=v9.venv_python_path,
                        **{**ab_arm.run, "train": ab_arm.run["train"].replace(lr=2 * v9.train.lr)})  # fmt: skip
mdiff = [k for k in config_diff(v9, mutant) if not k.startswith("train.sft_anchor")]
ck(mdiff == ["train.lr"], "can fail: a mutant ablation that also changes lr is flagged", mdiff)

# ---- 3. the anchor ------------------------------------------------------------------------------------------------
print("[3] anchor")
oy0, mix = v9.train.sft_anchor, ab.train.sft_anchor
ck(isinstance(oy0, SftAnchor) and oy0.name == "openyap", "v9's anchor is the Open Yap SftAnchor")
ck(isinstance(mix, AnchorMix) and [p.name for p in mix.parts] == ["openyap", "sft_en"], "the ablation's is a mix",
   [p.name for p in getattr(mix, "parts", ())])  # fmt: skip
oy, sft = mix.parts
n_sft = round(oy0.batch * m.RL_MT_V9_EN_SFT_SHARE)
ck(oy == oy0.replace(batch=oy0.batch - n_sft, weight=oy0.weight * (oy0.batch - n_sft) / oy0.batch),
   "Open Yap part = v9's anchor at its share of windows and weight", f"{oy.batch} x {oy.weight:g}")  # fmt: skip
ck(oy.batch + sft.batch == oy0.batch and abs(oy.weight + sft.weight - oy0.weight) < 1e-12,
   "the parts' windows and weights sum to v9's", f"{oy0.batch} windows, weight {oy0.weight:g}")  # fmt: skip
same = ("loss", "system_prompt_key", "voice_codes_key", "stored_user_augment", "micro_batch")
ck(all(getattr(sft, k) == getattr(oy0, k) for k in same), f"SFT part: v9's {same}")
ck(
    not sft.swap_channels
    and sft.rows is None
    and sft.row_weights is None
    and sft.word_spans is None
    and sft.seed != oy0.seed,
    "SFT part: no swap, no Open Yap row filters / weights / word mask, its own seed",
)
conv = sft.data.creator
from i6_experiments.users.dorian_koch.speech_llm.persona_knowledge import SftDialogueCodes  # noqa: E402

from speech_llm.full_duplex.sis_recipe.doriank.tracks.models.track_haru_isft import isft_v1_corpus  # noqa: E402

want_cells = sorted((f"{sc}_{lg}", p) for (sc, lg), p in isft_v1_corpus().cells.items() if lg == "en")
ck(isinstance(conv, SftDialogueCodes) and sft.data == conv.out_dir, "SFT part reads the SftDialogueCodes output")
ck([(n, p.get_path()) for n, p in conv.cells] == [(n, p.get_path()) for n, p in want_cells] and len(want_cells) == 9,
   "its cells = the nine English cells of haru_isft_v1's corpus")  # fmt: skip
ck(conv.prompt_lang == "en" and conv.per_cell == m.RL_MT_V9_EN_SFT_PER_CELL, "English prompts, per_cell",
   f"{conv.per_cell}")  # fmt: skip
v9_prefix = [t.rollout.prefix for t in v9.tasks_ if getattr(t.rollout, "prefix", None) is not None]
ab_prefix = [t.rollout.prefix for t in ab.tasks_ if getattr(t.rollout, "prefix", None) is not None]
if "--mutant" in sys.argv and sys.argv[sys.argv.index("--mutant") + 1] == "prefix_openyap":
    ab_prefix = [p.replace(data=oy0.data) for p in ab_prefix]
creators = {type(getattr(p.data, "creator", None)).__name__ for p in ab_prefix}
ck(
    v9_prefix == ab_prefix
    and ab_prefix
    and creators == {"FisherTwoSidedSlice"}
    and all(p.data != oy0.data for p in ab_prefix),
    "the tasks' conversation prefix is v9's: the two-sided Fisher slice, not Open Yap",
    f"{sorted(creators)}",
)

if fails:
    raise SystemExit(f"FAILED: {fails}")
print("\nall checks passed")
