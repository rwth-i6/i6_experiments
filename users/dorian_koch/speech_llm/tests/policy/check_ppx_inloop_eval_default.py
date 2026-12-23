"""Guard: the in-loop held-out eval is the DEFAULT for new PersonaPlex runs, and it moved no existing one (2026-09-25:
held-out validation every 100 steps for all future PersonaPlex runs and the 2 h ablation helper, without moving
hashes of running/finished jobs).

The mechanism is a policy epoch (``runs.RULE_PPX_INLOOP_HELDOUT = POLICY_2026_09_25``): ``track_persona._ppx_arm`` gives
a single-GPU arm declared at that epoch or later ``eval_data`` = the shared held-out set and
``runs.PPX_INLOOP_EVAL_HPARAMS``; ``ablation_2h`` declares new arms at ``AB2H_EVAL_POLICY`` and keeps the arms that
existed before (``AB2H_PRE_INLOOP_EVAL``) at 09-23. Each way this could rot is a check, on the REAL graph:

  [1] every ``_ppx_arm`` (``tp.PPX_ARMS`` / ``tp.PPX_POLICY``): in-loop eval iff (policy >= the rule, 1 GPU, not
      opted out) -- then ``eval_data`` IS the shared held-out set and the hparams carry the cadence; else no eval
      unless the arm is registered in ``tp.PPX_INLOOP_EVAL_OWN_SET`` (its own ``eval_data``, the same cadence). p6 and
      ab2_accum4 have it; the LR sweep and the five earlier ab2_* do not (their hashes: hash_snapshot, 0 moved).
      An own-set arm's ``eval_data`` is exactly its expected held-out set (``OWN_SET_OF``: the English SFT arms ->
      ``en_sft_heldout``), never its training data or train sample. CAN FAIL: an English SFT arm pointed at
      ``en_sft_train_sample`` (the check before only required "not the JRE set").
  [2] ``ablation_2h``: every arm not in ``AB2H_PRE_INLOOP_EVAL`` is at ``AB2H_EVAL_POLICY`` and has the eval; the
      pinned set is exactly the arms that existed on 2026-09-25 (a new arm silently added there would lose it).
  [3] rendered configs (the adapter's real ``render_config``): ``ab2_accum4`` vs the baseline ``lrsweep_x1`` differ
      ONLY in max_steps / grad_accum / warmup_steps / save_every (+ out_dir and the eval keys), read the same rows
      (steps x accum x batch equal), keep the warmup FRACTION; every eval-default config renders
      ``eval_every: 100`` / ``eval_subset: 128`` / ``eval_full_every: 500``.
  [4] CAN FAIL: the same arm declared at 09-24, or on 2 GPUs, gets NO eval (the gate is real, not always-on).
  [5] ``ablation_2h(policy=)``: the baseline follows the declared policy, not the name's default epoch. Every 2-hour
      arm's recorded policy gives the baseline it was declared with (the English SFT arms at POLICY_LATEST: unchanged,
      ab2_base_0929); an arm declared at ``AB2H_USERSEM_POLICY`` is rated against ab2_usersem. CAN FAIL: the call
      ignoring ``policy`` rates it against ab2_base_0929.

Run from the setup root (~2 min, one config load, no GPU):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy/check_ppx_inloop_eval_default.py
"""

import difflib
import logging
import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

import yaml  # noqa: E402
from sisyphus.loader import config_manager  # noqa: E402

config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])


def mod(suffix):
    (m,) = [v for k, v in sys.modules.items() if k.endswith(suffix) and "sis_recipe.doriank" in k]
    return m


tp, runs, ab2h, held, en = (
    mod(".track_persona"),
    mod(".doriank.runs"),
    mod(".track_persona_ab2h"),
    mod(".track_persona_heldout"),
    mod(".track_persona_en_sft"),
)
FAILURES = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILURES.append(what)


HELD = str(held.heldout_sets()["heldout"])
CAD = runs.PPX_INLOOP_EVAL_HPARAMS
EN = {k: str(v) for k, v in en.en_sft_sets().items()}
#: ``{arm: its own in-loop eval set}`` for ``tp.PPX_INLOOP_EVAL_OWN_SET`` (an arm missing here fails [1])
OWN_SET_OF = {
    a: EN["en_sft_heldout"]
    for a in (
        en.PPX_EN_SFT_ARM,
        en.PPX_EN_SFT_SALAD_ARM,
        en.PPX_EN_SFT_PASSES_ARM,
        en.PPX_EN_SFT_SPEECH_BRANCH_ARM,
        en.PPX_EN_SFT_FROZEN_BOTTOM_ARM,
    )
}
#: what an in-loop eval must never read: the arms' training data and train samples
NOT_EVAL = {EN["train"], EN["en_sft_train_sample"]}


def has_eval(run):
    return run.eval_data is not None


def expected(tag, run):
    pol = tp.PPX_POLICY[tag]
    gpu = int((run.compute or {}).get("gpu", 1))
    return (
        runs._policy_applies(pol, runs.RULE_PPX_INLOOP_HELDOUT) and gpu == 1 and tag not in tp.PPX_INLOOP_EVAL_OPT_OUT
    )


print("[1] every _ppx_arm: in-loop eval iff policy >= RULE_PPX_INLOOP_HELDOUT, 1 GPU, not opted out")
check(set(tp.PPX_ARMS) == set(tp.PPX_POLICY), f"{len(tp.PPX_ARMS)} arms, each with its policy recorded")
bad = []
for tag, run in sorted(tp.PPX_ARMS.items()):
    if expected(tag, run):
        ok = str(run.eval_data) == HELD and all(run.hparams.get(k) == v for k, v in CAD.items())
    elif tag in tp.PPX_INLOOP_EVAL_OWN_SET:
        own = str(run.eval_data)
        ok = own == OWN_SET_OF.get(tag) and own not in NOT_EVAL | {str(run.train_data)}
        ok = ok and all(run.hparams.get(k) == v for k, v in CAD.items())
    else:
        ok = not has_eval(run)
    if not ok:
        bad.append(tag)
check(not bad, f"eval present exactly where the rule says ({sum(expected(t, r) for t, r in tp.PPX_ARMS.items())} arms)"
      + (f"; wrong: {bad}" if bad else ""))  # fmt: skip
for tag in ("p6_alljre_firsthalf", "ab2_accum4"):
    r = tp.PPX_ARMS.get(tag)
    check(r is not None and str(r.eval_data) == HELD, f"{tag} validates in-loop on the shared held-out set")
for tag in sorted(ab2h.AB2H_PRE_INLOOP_EVAL):
    r = tp.PPX_ARMS.get(tag)
    check(r is not None and not has_eval(r) and tp.PPX_POLICY[tag] == runs.POLICY_2026_09_23, f"{tag}: pinned, no eval")

print("[2] ablation_2h: new arms at AB2H_EVAL_POLICY with the eval; the pinned set is the 2026-09-25 arms only")
PINNED_0925 = {f"lrsweep_x{m}" for m in (1, 4, 16, 64)} | {
    "ab2_firsthalf", "ab2_know30", "ab2_know30_concat", "ab2_pad05", "ab2_usersem",
}  # fmt: skip
check(set(ab2h.AB2H_PRE_INLOOP_EVAL) == PINNED_0925, "AB2H_PRE_INLOOP_EVAL == the arms declared before the default")
for name, run in sorted(ab2h.AB2H_RUNS.items()):
    if name in ab2h.AB2H_PRE_INLOOP_EVAL:
        continue
    check(runs._policy_applies(tp.PPX_POLICY[name], ab2h.AB2H_EVAL_POLICY) and has_eval(run), f"{name}: >= 09-25 "
        "epoch, in-loop eval")

print("[3] rendered configs")


def render(run):
    return run.adapter.render_config(run, run.adapter.batch_size, run.max_steps)


x1, acc = tp.PPX_ARMS["lrsweep_x1"], tp.PPX_ARMS["ab2_accum4"]
cx1, cacc = yaml.safe_load(render(x1)), yaml.safe_load(render(acc))
diff_keys = {k for k in set(cx1) | set(cacc) if cx1.get(k) != cacc.get(k)}
allowed = {"max_steps", "grad_accum", "warmup_steps", "save_every", "out_dir", *CAD, "eval_data"}
check(diff_keys <= allowed, f"ab2_accum4 vs lrsweep_x1 differ only in {sorted(diff_keys)}")
check(
    cacc["max_steps"] * cacc["grad_accum"] * cacc["per_gpu_batch"]
    == cx1["max_steps"] * cx1["grad_accum"] * cx1["per_gpu_batch"],
    f"same rows read: {cacc['max_steps']} x {cacc['grad_accum']} x {cacc['per_gpu_batch']} == "
    f"{cx1['max_steps']} x {cx1['grad_accum']} x {cx1['per_gpu_batch']}",
)
check(
    abs(cacc["warmup_steps"] / cacc["max_steps"] - cx1["warmup_steps"] / cx1["max_steps"]) < 1e-3
    and (cacc["lr_temporal"], cacc["lr_depformer"]) == (cx1["lr_temporal"], cx1["lr_depformer"]),
    "same warmup fraction and peak LRs",
)
for tag, run in sorted(tp.PPX_ARMS.items()):
    if expected(tag, run):
        c = yaml.safe_load(render(run))
        check(
            c.get("eval_data") == HELD and all(c.get(k) == v for k, v in CAD.items()),
            f"{tag}: config renders eval_data + {CAD}",
        )
print("  --- ab2_accum4 vs lrsweep_x1 (rendered) ---")
for ln in difflib.unified_diff(render(x1).splitlines(), render(acc).splitlines(), "lrsweep_x1", "ab2_accum4", n=0):
    print("   ", ln)

print("[4] CAN FAIL: the gate")
p6 = tp.PPX_ARMS["p6_alljre_firsthalf"]
hp = {k: v for k, v in p6.hparams.items() if k not in CAD}
kw = {"hparams": hp, "steps": 8, "benchmark": False}
old = tp._ppx_arm("guard_tmp_0924", p6.train_data, policy=runs.POLICY_2026_09_24, compute={"rqmt_time_h": 1}, **kw)
two = tp._ppx_arm("guard_tmp_2gpu", p6.train_data, policy=runs.POLICY_2026_09_25, compute={"gpu": 2}, **kw)
new = tp._ppx_arm("guard_tmp_0925", p6.train_data, policy=runs.POLICY_2026_09_25, compute={"rqmt_time_h": 1}, **kw)
check(not has_eval(old) and "eval_every" not in old.hparams, "declared at 09-24: no eval")
check(not has_eval(two) and "eval_every" not in two.hparams, "on 2 GPUs: no eval (the in-loop eval is single-process)")
check(str(new.eval_data) == HELD and new.hparams.get("eval_subset") == 128, "declared at 09-25: eval (non-vacuous)")

print("[5] ablation_2h(policy=): the baseline of the declared policy")
moved = sorted(n for n in ab2h.AB2H_RUNS if ab2h.ab2h_baseline(n, tp.PPX_POLICY[n]) != ab2h.ab2h_baseline(n))
own_arms = [a for a in (en.PPX_EN_SFT_ARM, en.PPX_EN_SFT_SALAD_ARM) if a in ab2h.AB2H_RUNS]
check(not moved and own_arms and all(ab2h._GROUP_BASE.get(a) == ab2h.AB2H_BASELINE_0929 for a in own_arms),
      f"every 2-hour arm: its recorded policy gives its old baseline ({len(ab2h.AB2H_RUNS)} arms, the {len(own_arms)} "
      f"English SFT arms at POLICY_LATEST -> {ab2h.AB2H_BASELINE_0929}); moved: {moved}")  # fmt: skip
check(ab2h.ab2h_baseline("guard_tmp_usersem", ab2h.AB2H_USERSEM_POLICY) == ab2h.AB2H_BASELINE_USERSEM
      and ab2h.ab2h_baseline("guard_tmp_usersem") == ab2h.AB2H_BASELINE_0929,
      "ab2h_baseline(name, AB2H_USERSEM_POLICY) -> ab2_usersem; the name's default epoch -> ab2_base_0929")  # fmt: skip


def declared_baseline(name: str) -> str:
    """Declare ``name`` through the REAL ``ablation_2h`` at ``AB2H_USERSEM_POLICY``: its judge group's baseline."""
    ab2h._STATE["finalized"] = False  # after the config load: declare one more arm
    try:
        ab2h.ablation_2h(name, judge_group=name, policy=ab2h.AB2H_USERSEM_POLICY, text_pad_weight=0.4)
    finally:
        ab2h._STATE["finalized"] = True
    return ab2h._GROUP_BASE[name]


got = declared_baseline("guard_tmp_usersem_policy")
check(got == ab2h.AB2H_BASELINE_USERSEM, f"an arm declared at AB2H_USERSEM_POLICY is rated against {got}")
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # the tests/ root: _guardlib
from _guardlib import source_mutant  # noqa: E402

with source_mutant(ab2h, "ablation_2h", "baseline = ab2h_baseline(name, policy)", "baseline = ab2h_baseline(name)"):
    old = declared_baseline("guard_tmp_usersem_policy_old")
check(old == ab2h.AB2H_BASELINE_0929, f"CAN FAIL: ablation_2h ignoring policy= rates it against {old}")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("all checks passed")
