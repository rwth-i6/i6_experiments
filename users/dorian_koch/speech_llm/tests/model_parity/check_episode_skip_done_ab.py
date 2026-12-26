"""Guard: the online user channel skips the rows of a multi-question episode that are done (``ppx_policy``: the
``active`` rows of ``_online_hear``, ``_online_feed_overlap``'s ``play``) and the learner's batches stay bit for bit
those of the channel stepping every row, on the real tiny PersonaPlex rollout path (``check_ppx_rl_logprob``'s tiny
model and generator; ``iter_generate`` on episode segments of 1 to 4 questions, a real ``WebChannel`` with every
stage on, the text head biased to PAD so rows end their replies, and so their episodes, at different frames).

Per channel mode (``overlap`` off, on), skip ON (the code) vs OFF (the skip removed: the channel before it):
  [a] every ``GRPOBatch`` leaf (codes, masks, log-probs, reward inputs, rollout info) equal (NaN-aware, dtype, shape);
  [b] the channel: the rows ON steps are a subset of OFF's at every call, each stepped row's input, far end and output
      equal, and at least one row-frame skipped (the A/B tests something).
--mutant NAME: ``skip_waiting`` / ``skip_waiting_overlap`` (rows waiting for their reply skipped too, the non-overlap /
overlap path): the guard must FAIL.

From the setup root (or a worktree view), CPU, ~2 min:
    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --only check_episode_skip_done_ab
"""

import argparse
import contextlib
import dataclasses
import importlib.util
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _guardlib

import numpy as np  # noqa: E402
import torch  # noqa: E402

from _guardlib import patched, source_mutant  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollout import AXIS_KNOWLEDGE, Segment  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_policy as pp  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts.generator import RolloutBatch  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import web_channel as W  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.train_data_common import TEXT_PADDING_ID  # noqa: E402

_spec = importlib.util.spec_from_file_location("check_ppx_rl_logprob", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "rl", "rollouts", "check_ppx_rl_logprob.py"))  # fmt: skip
tiny = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tiny)

ROWS = 8
#: the skip removed (the channel steps every row, as before it)
SKIP_OFF = ((pp.PpxRolloutGenerator, "_online_hear", "if active is not None:", "if False:"),
            (pp.PpxRolloutGenerator, "_online_feed_overlap", 'if feed.st[b]["phase"] != "done"]', "]"))  # fmt: skip
MUTANTS = {
    "skip_waiting": (pp.PpxRolloutGenerator, "_run_feed", 'active=lambda b: feed.st[b]["phase"] != "done"',
                     'active=lambda b: feed.st[b]["phase"] not in ("done", "wait")'),
    "skip_waiting_overlap": (pp.PpxRolloutGenerator, "_online_feed_overlap", 'if feed.st[b]["phase"] != "done"]',
                             'if feed.st[b]["phase"] not in ("done", "wait")]'),
}  # fmt: skip


def make_gen(overlap: bool) -> pp.PpxRolloutGenerator:
    pad_bias_logit = 4.0  # PAD likely: a reply ends at its first PAD after a word, so rows finish at different frames
    #: every stage of the web channel on (``web_channel.SPEC_KEYS``)
    channel = {"gain": {"prob": 1.0}, "echo": {"prob": 1.0}, "reverb": {"prob": 1.0}, "clip": {"prob": 1.0},
               "aec": {"prob": 1.0}, "ns": {"prob": 1.0}, "agc": {"prob": 1.0}, "gate": {"prob": 1.0},
               "band": {"prob": 1.0}, "opus": {"prob": 1.0},
               "delay": {"prob": 1.0, "min_ms": 0.0, "max_ms": 240.0}, "jitter": {"prob": 1.0, "per_min": 30.0},
               "loss": {"prob": 1.0, "iso": 0.05, "burst_start": 0.02}}  # fmt: skip
    torch.manual_seed(0)
    model = tiny.make_generator().model  # the tiny LM; a generator with ROWS rows on it
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        gen = pp.PpxRolloutGenerator(model, num_samples=2, rows_per_call=ROWS, capture_s=tiny.CAP, decode_audio=True)

    def pad_bias(_mod, _inp, out):
        out = out.clone()
        out[..., TEXT_PADDING_ID] += pad_bias_logit
        return out

    model.lm_gen.lm_model.text_linear.register_forward_hook(pad_bias)
    gen.answer_end_pad_s, gen.capture_s = 0.08, 2.0
    gen._init_user_channel({**channel, "overlap": overlap})
    gen.set_step(1)
    return gen


def segments() -> list[Segment]:
    r = np.random.default_rng(11)
    out = []
    for i, qs in enumerate([(0.5,), (0.6, 0.9, 0.4), (1.1, 0.3), (0.4, 0.4, 0.4, 0.4)]):
        pcms = [(0.3 * r.standard_normal(int(s * tiny.SR))).astype(np.float32) for s in qs]
        out.append(Segment(segment_id=f"ep{i}", axis=AXIS_KNOWLEDGE, user_pcm=pcms[0], sample_rate=tiny.SR,
                           meta={"question_pcms": pcms, "episode": [{"question": f"q{i}{k}"} for k in range(len(qs))],
                                 "question_end_s": qs[0], "question_id": i}))  # fmt: skip
    return out


@dataclasses.dataclass
class ChannelCall:
    rows: list[int] | None  #: the rows the channel stepped (None: all)
    partner: torch.Tensor
    own: torch.Tensor  #: the far end
    heard: torch.Tensor


@dataclasses.dataclass
class Run:
    batches: list[RolloutBatch]
    calls: list[ChannelCall]


def run(overlap: bool, skip: bool, mutant: str | None = None) -> Run:
    """The tiny episode rollouts with the skip on or off, and every channel call."""
    calls: list[ChannelCall] = []
    orig = W.WebChannel.hear_audio

    def spy(
        self: W.WebChannel, partner: torch.Tensor, own: torch.Tensor, trace: list | None = None,
        rows: list[int] | None = None,
    ) -> torch.Tensor:  # fmt: skip
        out = orig(self, partner, own, trace=trace, rows=rows)
        calls.append(ChannelCall(None if rows is None else list(rows), partner.clone(), own.clone(), out.clone()))
        return out

    with contextlib.ExitStack() as st:
        st.enter_context(patched(W.WebChannel, "hear_audio", spy))
        if not skip:
            for m in SKIP_OFF:
                st.enter_context(source_mutant(*m))
        if mutant:
            st.enter_context(source_mutant(*MUTANTS[mutant]))
        gen = make_gen(overlap)
        torch.manual_seed(1234)
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            batches = list(gen.iter_generate(segments()))
    return Run(batches, calls)


def flat(x, pre: str = "") -> dict:
    """Every tensor / array / scalar in a batch, keyed by path (the segment object itself skipped)."""
    if isinstance(x, torch.Tensor):
        return {pre: x.detach().cpu()}
    if isinstance(x, np.ndarray):
        return {pre: torch.from_numpy(np.ascontiguousarray(x))}
    if isinstance(x, dict):
        return {k: v for key, val in x.items() for k, v in flat(val, f"{pre}.{key}").items()}
    if isinstance(x, (list, tuple)):
        return {k: v for i, val in enumerate(x) for k, v in flat(val, f"{pre}[{i}]").items()}
    if isinstance(x, (int, float, str, bool)) or x is None:
        return {pre: x}
    if hasattr(x, "__dict__"):
        return {k: v for key, val in vars(x).items() if key != "segment" for k, v in flat(val, f"{pre}.{key}").items()}
    return {}


def equal(a, b) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.is_floating_point():
            na, nb = torch.isnan(a), torch.isnan(b)
            return bool(torch.equal(na, nb) and torch.equal(a[~na], b[~nb]))
        return bool(torch.equal(a, b))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return type(a) is type(b) and a == b


def check(overlap: bool, mutant: str | None) -> None:
    on, off = run(overlap, True, mutant), run(overlap, False)
    b_on, c_on, b_off, c_off = on.batches, on.calls, off.batches, off.calls
    assert len(b_on) == len(b_off), f"overlap={overlap}: {len(b_on)} vs {len(b_off)} batches"
    n, bad = 0, []
    for i, (x, y) in enumerate(zip(b_on, b_off)):
        fx, fy = flat(x, f"b{i}"), flat(y, f"b{i}")
        assert fx.keys() == fy.keys(), f"overlap={overlap}: leaves {sorted(set(fx) ^ set(fy))[:5]}"
        n += len(fx)
        bad += [k for k in fx if not equal(fx[k], fy[k])]
    assert not bad, f"[a] overlap={overlap}: {len(bad)} of {n} batch leaves differ with the skip, first {bad[:8]}"
    finish = [[r.info.get("finish") for r in b.rollouts] for b in b_on]
    print(f"[a] overlap={overlap}: {len(b_on)} batches, {n} leaves bit-equal skip on vs off (finish frames {finish})")
    assert len(c_on) == len(c_off), f"[b] overlap={overlap}: {len(c_on)} vs {len(c_off)} channel calls"
    skipped, compared = 0, 0
    for k, (a, b) in enumerate(zip(c_on, c_off)):
        sa = set(range(a.partner.shape[0]) if a.rows is None else a.rows)
        sb = set(range(b.partner.shape[0]) if b.rows is None else b.rows)
        assert sa <= sb, f"[b] overlap={overlap}: call {k} stepped rows {sorted(sa - sb)} the full channel did not"
        skipped += len(sb - sa)
        for r in sa:
            compared += 1
            same = all(torch.equal(getattr(a, f)[r], getattr(b, f)[r]) for f in ("partner", "own", "heard"))
            assert same, f"[b] overlap={overlap}: call {k} row {r}: channel input / far end / output differ"
    assert skipped > 0, f"[b] overlap={overlap}: no finished row was skipped (nothing tested)"
    print(f"[b] overlap={overlap}: {len(c_on)} channel calls, {compared} stepped row-frames equal, {skipped} "
          f"row-frames of finished rows skipped")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=sorted(MUTANTS))
    args = p.parse_args()
    print(f"web channel: {W.ROW_THREADS} row threads, {W.ROW_PROCS} procs", flush=True)
    if args.mutant:
        print(f"MUTANT {args.mutant}: the guard must fail")
    for overlap in (False, True):
        check(overlap, args.mutant)
    print("PASS")


if __name__ == "__main__":
    main()
