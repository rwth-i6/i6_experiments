"""Guard: Audex's stage-1 duration curriculum spans ``max_steps`` OPTIMIZER steps (launcher key
``curriculum_optimizer_steps``, ``LAUNCHER_FIX_PRESETS["audex_stage1"]``).

``stage1_full_loader`` advances the curriculum once per yielded micro-batch and compared that count with the optimizer's
``max_steps``: with ``grad_accum`` 8 the schedule ended at optimizer step ``max_steps / 8`` (A2 review, 2026-12-08).
Driven through the real ``read_knobs`` + ``AudexAdapter.make_loader`` + ``stage1_full_loader`` (fake tokenizer, fake
duplex / replay row streams; every batch carries the clip length in force when it was built), grad_accum 8,
max_steps 40, curriculum ``[[0.25, 6], [0.5, 12], [1.0, 20]]``, replay 0.25:

  [1] key on: every micro-batch of optimizer step s has the duration the curriculum gives ``s / max_steps``; 20 s
      first at step 21 (0.525), the 6 s stage holds 11 steps.
  [2] key on, resumed at optimizer step 17 (``skip_batches = 17 * grad_accum``, as the core seeks): the same
      durations as the uninterrupted run from there on.
  [3] key absent (every Audex run so far): the old schedule exactly, ``micro-batch / max_steps``, i.e. 8x too fast
      (20 s from step 2 on): the old behaviour is kept for existing configs.
  [4] the preset carries the key, a new stage-1 arm's launcher fixes have it, it renders only when set (the Audex
      job's rendering of its preset: ``check_launcher_fix_policy.py`` [4]).

CAN FAIL: ``--mutant micro_batches`` (the launcher passes grad_accum 1 whatever the key says, the pre-fix wiring)
fails [1] and [2].

Setup venv, CPU, seconds::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy/check_audex_curriculum_steps.py [--mutant ...]
"""

import argparse
import inspect
import json
import os
import sys
import textwrap
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
sys.path.insert(0, str(SETUP / "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402

import speech_llm.full_duplex.internal_models.audex.finetune_launcher as afl  # noqa: E402
import speech_llm.full_duplex.internal_models.audex.train_data as atd  # noqa: E402

FAILS: list[str] = []
MAX_STEPS, GRAD_ACCUM = 40, 8
CURRICULUM = [[0.25, 6.0], [0.5, 12.0], [1.0, 20.0]]
FRAME_RATE = 12.5


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def expected(frac: float) -> float:
    """The curriculum's duration at training fraction ``frac`` (written out, not the module's helper)."""
    return next((d for until, d in CURRICULUM if frac <= until), CURRICULUM[-1][1])


class Tok:
    """The tokenizer surface ``stage1_full_loader`` touches (``train_data_common``'s geometry, without a Mimi)."""

    _audex_tok = None

    def __init__(self):
        self.cfg = type("C", (), {"duration_sec": 20.0})()
        self.num_frames = 250

    def _init_frame_geometry(self, duration_sec):
        self.num_frames = round(duration_sec * FRAME_RATE)
        self.duration_sec = float(duration_sec)


def fake_duplex(dataset_path, tok, *, batch_size, seed=0, skip_batches=0, **_unused):
    while True:  # lazy like the real one: a batch is built (at the tokenizer's current length) when it is taken
        yield torch.zeros(batch_size, 17, tok.num_frames), torch.ones(batch_size, tok.num_frames, dtype=torch.bool)


def durations(curriculum_key, n_micro: int, skip_steps: int = 0) -> list[float]:
    """Clip length of each micro-batch the real launcher's loader yields, from optimizer step ``skip_steps``."""
    cfg = {
        "stage": "stage1",
        "max_steps": MAX_STEPS,
        "grad_accum": GRAD_ACCUM,
        "text_replay_frac": 0.25,
        "curriculum_json": json.dumps(CURRICULUM),
        "train_data": "x",
        "device": "cpu",
    }
    if curriculum_key is not None:
        cfg["curriculum_optimizer_steps"] = curriculum_key
    ad = afl.AudexAdapter(afl.read_knobs(cfg))
    tok = ad.tok = Tok()
    ad._log = print

    def fake_replay(path, audex_tok, *, text_pad_id=0, batch_size=1, max_tokens=256, seed=0):
        while True:
            yield torch.zeros(batch_size, 17, tok.num_frames), torch.ones(batch_size, tok.num_frames, dtype=torch.bool)

    saved = atd.stage1_audex_loader, atd.text_replay_loader
    atd.stage1_audex_loader, atd.text_replay_loader = fake_duplex, fake_replay
    try:
        loader = ad.make_loader(skip_batches=skip_steps * GRAD_ACCUM)
        out = []
        for _ in range(n_micro):
            _kind, codes, _mask = next(loader)
            out.append(codes.shape[-1] / FRAME_RATE)
        return out
    finally:
        atd.stage1_audex_loader, atd.text_replay_loader = saved


def by_step(durs: list[float], first_step: int = 0) -> dict[int, set]:
    steps: dict[int, set] = {}
    for i, d in enumerate(durs):
        steps.setdefault(first_step + i // GRAD_ACCUM, set()).add(d)
    return steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["micro_batches"])
    if ap.parse_args().mutant:  # the launcher's pre-fix wiring: the loader counts micro-batches whatever the key says
        src = textwrap.dedent(inspect.getsource(afl.AudexAdapter.make_loader))
        old = "grad_accum=k.grad_accum if k.curriculum_optimizer_steps else 1,"
        assert src.count(old) == 1, old
        ns = dict(afl.__dict__)
        exec(compile(src.replace(old, "grad_accum=1,"), "<mutant>", "exec"), ns)
        afl.AudexAdapter.make_loader = ns["make_loader"]

    n = MAX_STEPS * GRAD_ACCUM
    new = by_step(durations(True, n))
    want = {s: {expected(s / MAX_STEPS)} for s in range(MAX_STEPS)}
    check(
        new == want,
        "1a CAN FAIL: key on: each optimizer step's micro-batches have the curriculum's length at "
        f"step / max_steps ({ {s: sorted(v) for s, v in new.items() if new[s] != want[s]} } differ)",
    )
    first20 = min((s for s, v in new.items() if 20.0 in v), default=None)
    check(first20 == 21, f"1b CAN FAIL: key on: 20 s clips first at optimizer step 21 of 40 ({first20})")
    check(sum(v == {6.0} for v in new.values()) == 11, "1c key on: the 6 s stage holds steps 0..10")

    resumed = by_step(durations(True, n - 17 * GRAD_ACCUM, skip_steps=17), first_step=17)
    check(
        resumed == {s: want[s] for s in range(17, MAX_STEPS)},
        "2 CAN FAIL: key on, resumed at step 17: the uninterrupted schedule from there on",
    )

    old = durations(None, n)
    check(old == [expected(i / MAX_STEPS) for i in range(n)], "3a key absent: the old micro-batch schedule exactly")
    first20_old = min((s for s, v in by_step(old).items() if 20.0 in v), default=None)
    check(first20_old == 2, f"3b key absent: 20 s from optimizer step 2 on, 8x too fast ({first20_old})")
    check(durations(False, n) == old, "3c key false: same as absent")

    from i6_experiments.users.dorian_koch.speech_llm import finetune
    from speech_llm.full_duplex.sis_recipe.doriank.policies import POLICY_LATEST, launcher_fix_hparams

    check(finetune.LAUNCHER_FIX_PRESETS["audex_stage1"].get("curriculum_optimizer_steps") is True, "4a in the preset")
    check(launcher_fix_hparams(POLICY_LATEST, "audex_stage1").get("curriculum_optimizer_steps") is True,
          "4b a new stage-1 arm's launcher fixes carry it")  # fmt: skip
    plain = finetune.render_launcher_fix_keys(None, ("curriculum_optimizer_steps",), who="Audex")
    on = finetune.render_launcher_fix_keys({"curriculum_optimizer_steps": True}, ("curriculum_optimizer_steps",),
                                           who="Audex")  # fmt: skip
    check(plain == "" and "curriculum_optimizer_steps: true" in on, f"4c rendered only when set ({plain!r}, {on!r})")

    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
