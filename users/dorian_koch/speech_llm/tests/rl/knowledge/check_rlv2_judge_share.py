"""Guard: the judge on the reward ASR's card leaves memory free for every reward model on that card, sized at run time.

The REAL ``RLFinetuneV2`` (its ``__init__`` derives the placement, its ``run()`` starts vLLM; stub servers) on reference
arms (``rl_spec.tests.refs``): self-play + ASR reserves ASR + speaker-sim per measurer
(``placement.ASR_CARD_RESERVE_GIB``; a probe eval loads a second, an ASR from a speech-rate term counts), ASR
alone keeps V1's 0.85 on the smallest card, no ASR leaves the judge alone; ``run()`` hands vLLM the share of the card
it got; a ``job.save`` from before the reserve keeps its fixed share; the reserve never reaches the job id. Why and the
measurements: rl_v2.md "Judge card memory". Mutants (``--mutant M``, each must fail): ``MUTANTS``.

Setup venv, CPU, ~2 s, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/knowledge/check_rlv2_judge_share.py
"""

from __future__ import annotations

import argparse
import contextlib
from typing import TYPE_CHECKING
import os
import pickle
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

TESTS = Path(__file__).absolute().parent.parent.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, source_mutant  # noqa: E402

if TYPE_CHECKING:
    from speech_llm.full_duplex.common.rl_spec.job import RLFinetuneV2

FAILS: list[str] = []
#: name -> (module, function, old source, new source): no reserve for the measurer, the measurer never detected, the
#: share fixed at graph time
MUTANTS = {
    "no_share": ("placement", "plan", '"speaker_sim": speaker_sim}', '"speaker_sim": 0}'),
    "no_detect": ("placement", "measures_speaker_sim", "return selfplay and", "return False and"),
    "static_share": ("job", "_start_judges", "gpu_memory_utilization=slot.utilization(card_gib)",
                     "gpu_memory_utilization=slot.gpu_memory_utilization"),
    "duplicate_probe": (
        "placement",
        "speaker_sim_measurers",
        "return int(any(measures_speaker_sim(t) for t in tasks))",
        'return sum(1 + (getattr(t.probe, "selfplay_eval", None) is not None) '
        "for t in tasks if measures_speaker_sim(t))",
    ),
    "stale_worker_reserve": (
        "placement",
        "with_worker_reserve",
        "return p",
        "return dataclasses.replace("
        "p, judges=(dataclasses.replace(p.judges[0], reserve_gib=p.judges[0].reserve_gib + 3.5 * workers), "
        "*p.judges[1:])) if (workers and p.judges and p.asr_card == p.judges[0].card "
        "and p.judges[0].reserve_gib) else p",
    ),
}  # fmt: skip
C25G, C23G = 79.18, 93.1  # GiB, as torch counts the two judge cards


def check(ok: bool, what: str) -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {what}", flush=True)
    if not ok:
        FAILS.append(what)


def mutated(mutant: str | None):
    """The named mutant patched into the real module (``MUTANTS``), else nothing."""
    from speech_llm.full_duplex.common.rl_spec import job as J
    from speech_llm.full_duplex.common.rl_spec import placement as P

    if mutant is None:
        return contextlib.nullcontext()
    mod, fn, old, new = MUTANTS[mutant]
    owner = {"placement": P, "job": J.RLFinetuneV2 if fn in ("run", "_start_judges") else J}[mod]
    return source_mutant(owner, fn, old, new)


def build(arm: dict, runtime: str = "native", rollout_workers: int = 0) -> RLFinetuneV2:
    """The real ``RLFinetuneV2`` of a reference arm (a fresh object: Sisyphus returns a cached job of the same id)."""
    import sisyphus.job
    from sisyphus import tk

    from speech_llm.full_duplex.common.rl_spec.job import RLFinetuneV2
    from speech_llm.full_duplex.common.rl_spec.tests import refs

    sisyphus.job.created_jobs.clear()
    venv = tk.Path("/dev/null/venv", hash_overwrite="judge_share_guard_venv")
    return RLFinetuneV2(
        venv_python_path=venv, policy=refs.POL, runtime=runtime, rollout_workers=rollout_workers, **arm
    )


def run_shares(job, card_gib: float) -> list[float]:
    """The ``gpu_memory_utilization`` the real ``run()`` hands each judge's vLLM on cards of ``card_gib``."""
    from speech_llm.full_duplex.common.rl_spec import job as J
    from speech_llm.full_duplex.common.rl_spec import placement as P

    got = []

    @contextlib.contextmanager
    def server(model, max_model_len=None, gpu_memory_utilization=0.9, **_unused):
        got.append(gpu_memory_utilization)
        yield "http://stub"

    with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
        stack.enter_context(patched(J, "vllm_server", server))
        stack.enter_context(patched(J, "launch_training", lambda *a, **k: None))
        stack.enter_context(patched(P, "card_gib", lambda _device: card_gib))
        if hasattr(job, "out_resources"):  # the native runtime writes the judges' URLs
            stack.enter_context(patched(job, "out_resources", types.SimpleNamespace(get_path=lambda: f"{d}/r.json")))
        stack.enter_context(mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ",".join(map(str, range(9)))}))
        job.run()
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant

    import sisyphus.job  # noqa: F401  (sisyphus before the recipe)

    from speech_llm.full_duplex.common.rl_spec import placement as P
    from speech_llm.full_duplex.common.rl_spec.components import (
        AsrTranscript,
        Center,
        Parakeet,
        SelfPlayProbeEval,
        SelfPlayRubric,
        SpeechRate,
        TextStream,
        Weighted,
    )
    from speech_llm.full_duplex.common.rl_spec.tests import refs

    R = P.ASR_CARD_RESERVE_GIB
    mt = refs.mt_v2()
    know, sp = mt["tasks"]
    parakeet = Parakeet(python="/dev/null/py")
    mt_parakeet = {**mt, "tasks": (know, sp.replace(transcript=AsrTranscript(asr=parakeet)))}
    # a self-play probe eval loads a second measurer
    ev = SelfPlayProbeEval(judge=SelfPlayRubric(judge_server=sp.reward.terms[0].term.judge_server), conversation_s=60.0,
                           text_sampler="released", partner=False)  # fmt: skip
    mt_probe = {**mt, "tasks": (know, sp.replace(probe=sp.probe.replace(selfplay_eval=ev)))}
    # self-play heard only through its speech-rate term (lowered: native refuses an ungated speech-rate term)
    rate_w = Weighted(term=SpeechRate(asr=know.transcript.asr), norm=Center())  # the run's one ASR
    rate = sp.replace(transcript=TextStream(), reward=sp.reward.replace(terms=(*sp.reward.terms, rate_w)))
    mt_rate = {**mt, "tasks": (know, rate)}
    with mutated(mutant):
        jobs = {"mt_v2": build(mt), "mt_v2_parakeet": build(mt_parakeet), "mt_v2_probe": build(mt_probe),
                "mt_v2_4gpu": build(mt_probe, rollout_workers=2), "mt_v2_rate": build(mt_rate, "lowered"),
                "know_asr": build(refs.know_asr_greedy_b04()), "sp_mono": build(refs.sp_mono_v2())}  # fmt: skip
        shares = {name: (run_shares(j, C25G), run_shares(j, C23G)) for name, j in jobs.items()}
    for name, n in (("mt_v2", 1), ("mt_v2_parakeet", 1), ("mt_v2_probe", 1), ("mt_v2_4gpu", 1), ("mt_v2_rate", 1)):
        want = [round(1 - (R["asr"] + n * R["speaker_sim"]) / c, 3) for c in (C25G, C23G)]
        got = [s[0] for s in shares[name]]
        check(got == want, f"1 {name} (self-play + ASR, {n} measurer(s)): vLLM leaves ASR + speaker-sim free: {got} on "
                           f"c25g / c23g (want {want})")  # fmt: skip
    got = [s[0] for s in shares["know_asr"]]
    check(
        got[0] == 0.85 and got[1] > 0.85, f"2 know_asr (ASR, no self-play): V1's 0.85 on c25g, ASR's GiB on c23g {got}"
    )
    check(shares["sp_mono"] == ([P.OWN_JUDGE_GPU_MEM], [P.OWN_JUDGE_GPU_MEM]),
          f"3 sp_mono (no ASR): the judge alone on its card {shares['sp_mono']}")  # fmt: skip
    old = jobs["mt_v2"].placement.judges[0]
    legacy = pickle.loads(pickle.dumps(old))
    del legacy.__dict__["reserve_gib"]  # a slot pickled before the field
    check(legacy.utilization(C23G) == old.gpu_memory_utilization, "4 a job.save before the reserve: its fixed share")
    with mutated("no_share"):
        other = build(mt)._sis_id()
    check(other == jobs["mt_v2"]._sis_id(), f"5 the reserve is not hashed: same job id with and without it ({other})")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
