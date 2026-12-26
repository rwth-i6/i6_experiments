"""Guard: the rollout prompt prefill (``FastTrainPerf.rollout_prompt_prefill``, ``rl.rollouts.ppx_rollout`` "Prompt
prefill") on the REAL PersonaPlex (bf16, GPU, CUDA graphs, the latest policy's perf and sampler), through the
launcher's own generator (``load_policy`` + ``MonologueRolloutRt`` + ``apply_sampler``). The exactness proofs on tiny
float64 models: ``check_ppx_rollout_parity.py --prompt-prefill``, ``check_ppx_selfplay_rl.py --prompt-prefill``.

  [a] One engine call of 8 rows over 4 system prompts of DIFFERENT lengths (the default persona, the aux echo prompt,
      two system-question prompts), stepped vs prefilled, same seed, text and audio top-k 1: at the first stepped
      frame every layer's KV within bf16 rounding (rel max error < 0.05, as ``check_prompt_cache_real``); the LMGen
      token cache, provided flags, offsets, user-stream input, each row's prompt end (its user-input start) and the
      CUDA random state equal; every row's recorded prefix (head + prompt: what the log-probs replay) bit-equal; the
      next 25 text tokens of every row equal.
  [b] ``aux_tasks.prompt_selftest`` (the launcher's start-up check) passes with the prefill on.
  [c] Teacher-forced vs sampled log-probs (the trainer's ``tf_vs_sample_logp_absdiff``, the policy's sampler) of
      prefilled rollouts: within 2x + 1e-3 of the stepped rollouts' (both are bf16 gaps; the CPU guards prove 0).
  [d] Speed: one ``sample_rows`` call of 32 rows (the production ``rows_per_call``, ``capture_s`` 12 s), stepped vs
      prefilled, one prompt for all rows and the 4 mixed; the median of 3 calls each after a warm-up.
  --mutant NAME (no_discard, discard_short, no_kv): the guard must FAIL.

GPU test node, ~8 min (model load ~2 min), from the setup root:
    ./hpc-run.py python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --testnode \\
        --only check_rollout_prompt_prefill_real
"""

import argparse
import contextlib
import dataclasses
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # tests/: _guardlib

import numpy as np  # noqa: E402
import torch  # noqa: E402

from _guardlib import patched  # noqa: E402
from speech_llm.full_duplex.moshi_family.models import prompt_cache as prompt_kv  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules import transformer as tr  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules.paged_kv import PagedKVCache  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.models.lm import LMGen  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.data import aux_tasks  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollout import AXIS_KNOWLEDGE, Segment  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_rollout as pr  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_policy import PpxRolloutGenerator  # noqa: E402

assert torch.cuda.is_available(), "check_rollout_prompt_prefill_real needs a GPU"
SR, SEED = 24000, 1234


def mutant_ctx(name: str | None) -> contextlib.ExitStack:
    """The deferred steps' draws not drawn / one frame's fewer; their KV never written."""
    ctx = contextlib.ExitStack()
    if name == "no_discard":
        ctx.enter_context(patched(LMGen, "discard_step_draws", lambda self, n, out: None))
    if name == "discard_short":
        orig = LMGen.discard_step_draws
        ctx.enter_context(patched(LMGen, "discard_step_draws", lambda self, n, out: orig(self, n - 1, out)))
    if name == "no_kv":
        ctx.enter_context(patched(prompt_kv, "prefill_hidden", lambda lm, x, chunk: torch.zeros_like(x[:, -1:])))
    return ctx


def build() -> PpxRolloutGenerator:
    from speech_llm.full_duplex.moshi_family.rl.v2.build import Ctx
    from speech_llm.full_duplex.moshi_family.rl.v2.launcher_v2 import set_process_switches
    from speech_llm.full_duplex.moshi_family.rl.v2.model import apply_sampler, load_policy
    from speech_llm.full_duplex.moshi_family.rl.v2.rollouts import MonologueRolloutRt
    from speech_llm.full_duplex.common.rl_spec import policy as P
    from speech_llm.full_duplex.common.rl_spec import presets
    from speech_llm.full_duplex.common.rl_spec.components import MonologueRollout

    spec = presets.personaplex(P.RL2_POLICY_LATEST)
    assert spec.perf.rollout_prompt_prefill, f"{P.RL2_POLICY_LATEST}: the prefill is not in the latest policy"
    set_process_switches(spec, lean=False)
    ctx = Ctx(log=lambda m: print(f"  [load] {m}", flush=True), seed=0, model_spec=spec,
              out_dir=Path(tempfile.mkdtemp(prefix="rlpp_")))  # fmt: skip
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    policy = load_policy(spec, ctx)
    gen = MonologueRolloutRt(MonologueRollout(), ctx, policy=policy, num_samples=2, decode_audio=True, logp_chunk=8,
                             context_frames=spec.context_frames).generator  # fmt: skip
    apply_sampler(spec, gen, ctx)
    return gen


def questions() -> list[Segment]:
    import sphn

    questions = (
        "What is the capital of Australia?",
        "Who wrote the novel Moby Dick?",
        "How many bones are in the adult human body?",
        "Which element has the chemical symbol K?",
    )
    pcm, sr = sphn.read(f"{os.environ['SPEECH_LLM_VOICE_BANK']}/previews/jre03.wav")
    pcm = np.resize(sphn.resample(pcm, src_sample_rate=sr, dst_sample_rate=SR)[0].astype(np.float32), 20 * SR)
    segs = []
    for i, (off, sec) in enumerate(((0.0, 2.4), (3.0, 3.1), (7.0, 1.9), (10.0, 2.7))):
        meta = {"question_end_s": sec, "question_id": i, "question": questions[i]}
        clip = pcm[int(off * SR) : int((off + sec) * SR)]
        segs.append(Segment(segment_id=f"q{i}", axis=AXIS_KNOWLEDGE, user_pcm=clip, sample_rate=SR, meta=meta))
    return segs


def prompted(segs: list[Segment]) -> list[Segment]:
    """The 4 questions under 4 prompts of different lengths (the aux tasks' own transforms)."""
    from speech_llm.full_duplex.internal_models.personaplex.engine import DEFAULT_SYSTEM_PROMPT

    tasks = (aux_tasks.TASK_KNOWLEDGE, aux_tasks.TASK_ECHO, aux_tasks.TASK_SYSQ, aux_tasks.TASK_SYSQ)
    return [aux_tasks.transform(s, t, persona_prompt=DEFAULT_SYSTEM_PROMPT) for s, t in zip(segs, tasks)]


def attentions(gen: PpxRolloutGenerator) -> list[tr.StreamingMultiheadAttention]:
    return [m for m in gen.lm_gen.lm_model.transformer.modules() if isinstance(m, tr.StreamingMultiheadAttention)]


@dataclasses.dataclass
class Snapshot:
    """A lane's state right before its first stepped frame."""

    exact: dict[str, torch.Tensor | int]  # must be equal: LMGen buffers, offsets, prompt ends, the CUDA RNG state
    kv: list[torch.Tensor]  # per attention layer: its filled KV cache (equal within bf16 rounding)


def filled_kv(c) -> torch.Tensor:
    """A layer's filled KV ``[2, B, H, L, D]`` (L = the longest row's end). A paged cache (``paged_kv_cache``, 12-16)
    through its block table: its physical blocks are numbered in allocation order, which stepping and prefill differ
    in; a position past a row's end reads 0, as in a ring cache."""
    L = int(c.end_offset.max())
    if not isinstance(c, PagedKVCache):
        return c.cache[:, :, :, :L].clone()
    pos = torch.arange(L, device=c.cache.device) % c.capacity
    phys = c.manager.block_table.long()[:, pos // c.block_size]  # [B, L]
    kv = c.cache[:, phys, :, (pos % c.block_size).expand_as(phys), :].permute(2, 0, 3, 1, 4)  # [2, B, H, L, D]
    filled = torch.arange(L, device=pos.device) < c.end_offset.view(-1, 1)  # [B, L]
    return torch.where(filled[None, :, None, :, None], kv, torch.zeros_like(kv))


def snapshot(gen: PpxRolloutGenerator, lane: pr.Lane) -> Snapshot:
    st = lane.lm_gen._streaming_state
    torch.cuda.synchronize()
    exact = {
        "lmgen.cache": st.cache.clone(), "lmgen.provided": st.provided.clone(), "offset_cpu": st.offset_cpu,
        "lens": lane.lens.clone(), "cuda_rng": torch.cuda.get_rng_state(),
    }  # fmt: skip
    if st.user_in is not None:
        exact["lmgen.user_in"] = st.user_in.clone()
    kv = []
    for i, m in enumerate(attentions(gen)):
        c, s = m._streaming_state.kv_cache, m._streaming_state
        kv.append(filled_kv(c))
        exact[f"end{i}"], exact[f"offset{i}"] = c.end_offset.clone(), s.offset.clone()
    return Snapshot(exact, kv)


def call_at_prompt_end(
    gen: PpxRolloutGenerator, rows: list[Segment], prefill: bool
) -> tuple[Snapshot | None, list[dict]]:
    """One call; the state right before its first stepped frame (``t`` = the shortest row's prompt end)."""
    gen.prompt_prefill = prefill
    snap: list[Snapshot] = []
    orig = pr.step_frame

    def step_frame(lane: pr.Lane, t: int, user: torch.Tensor) -> torch.Tensor | None:
        if not snap and t == int(lane.lens.min()):
            pr.flush_prefill(lane)  # prefilled: the deferred frames' KV and draws now (run_frames already did)
            snap.append(snapshot(gen, lane))
        return orig(lane, t, user)

    with patched(pr, "step_frame", step_frame):
        torch.manual_seed(SEED)
        out = gen.sample_rows(rows)
    return (snap[0] if snap else None), out


def check_a(gen: PpxRolloutGenerator, segs: list[Segment]) -> None:
    n_greedy = 25  # text frames after the prompt that must match
    rows = [s for s in prompted(segs) for _ in range(2)]
    lg = gen.lm_gen
    saved = lg.top_k_text, lg.top_k
    lg.top_k_text, lg.top_k = 1, 1  # greedy (still one draw per sampler call)
    try:
        res = {}
        for name, prefill in (("stepped", False), ("prefill", True)):
            snap, out = call_at_prompt_end(gen, rows, prefill)
            pre = {r["prefix_key"]: gen._prefix_for(r["prefix_key"]).clone() for r in out}
            res[name] = (snap, out, pre)
    finally:
        lg.top_k_text, lg.top_k = saved
    (a, out_s, pre_s), (b, out_p, pre_p) = res["stepped"], res["prefill"]
    assert a and b, "no stepped frame after the prompt (a row's call ended inside its prompt)"
    assert a.exact.keys() == b.exact.keys(), sorted(set(a.exact) ^ set(b.exact))
    for key, x in a.exact.items():
        y = b.exact[key]
        assert (x == y) if isinstance(x, int) else torch.equal(x, y), f"prefill != stepped: {key}"
    worst = 0.0
    for i, (x, y) in enumerate(zip(a.kv, b.kv, strict=True)):
        assert x.shape == y.shape, (f"kv{i}", x.shape, y.shape)
        worst = max(worst, ((x.float() - y.float()).abs().max() / x.float().abs().max()).item())
    assert worst < 0.05, f"prefill KV != stepped KV: rel max {worst:.3f}"
    lens = a.exact["lens"].tolist()
    print(f"[a] prompt ends per row {lens} (user input starts there), {len(attentions(gen))} layers: KV rel max err "
          f"{worst:.2e}; token cache, provided flags, offsets, user input, CUDA RNG state equal")  # fmt: skip
    assert pre_s.keys() == pre_p.keys() and all(torch.equal(pre_s[k], pre_p[k]) for k in pre_s), "recorded prefixes"
    print(f"[a] recorded prefixes (head + prompt) bit-equal for {len(pre_s)} prompts, "
          f"{sorted(int(v.shape[1]) for v in pre_s.values())} frames")  # fmt: skip
    first = []
    for rs, rp in zip(out_s, out_p):
        ys, yp = rs["ids"].cpu(), rp["ids"].cpu()
        n = min(len(ys), len(yp))
        diff = (ys[:n] != yp[:n]).nonzero()
        first.append(int(diff[0]) if len(diff) else n)
    print(f"[a] greedy text tokens after the prompt equal for the first {first} frames (per row)")
    assert min(first) >= n_greedy, f"greedy rollouts part within {n_greedy} frames: {first}"


def check_b(gen: PpxRolloutGenerator, segs: list[Segment]) -> None:
    from speech_llm.full_duplex.internal_models.personaplex.engine import DEFAULT_SYSTEM_PROMPT

    gen.prompt_prefill = True
    lens = aux_tasks.prompt_selftest(gen, segs[0], persona_prompt=DEFAULT_SYSTEM_PROMPT)
    print(f"[b] prompt_selftest with the prefill: prefixes equal to step_system_prompts' ({lens} frames)")


def check_c(gen: PpxRolloutGenerator, segs: list[Segment]) -> None:
    gaps = {}
    for name, prefill in (("stepped", False), ("prefill", True)):
        gen.prompt_prefill = prefill
        torch.manual_seed(SEED)
        batches = list(gen.iter_generate(prompted(segs)))
        gaps[name] = (
            statistics.mean(b.stats["tf_vs_sample_logp_absdiff"] for b in batches),
            max(b.stats["tf_vs_sample_logp_absdiff_max"] for b in batches),
        )
    (ms, xs), (mp, xp) = gaps["stepped"], gaps["prefill"]
    print(f"[c] |teacher-forced - sampled| log-prob, {len(segs)} groups x {gen.num_samples}: stepped mean {ms:.2e} "
          f"max {xs:.2e}; prefilled mean {mp:.2e} max {xp:.2e}")  # fmt: skip
    assert mp <= 2 * ms + 1e-3, f"prefilled rollouts: tf vs sample gap {mp:.2e} > 2x stepped {ms:.2e} + 1e-3"


def check_d(gen: PpxRolloutGenerator, segs: list[Segment]) -> None:
    n_time = 3  # timed calls per mode and config, after one warm-up round
    B = gen.rows
    configs = {"one prompt": [s for s in segs for _ in range(B // len(segs))],
               "4 mixed prompts": [s for s in prompted(segs) for _ in range(B // len(segs))]}  # fmt: skip
    for label, rows in configs.items():
        times = {"stepped": [], "prefill": []}
        for i in range(n_time + 1):
            for name in ("stepped", "prefill"):
                gen.prompt_prefill = name == "prefill"
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen.sample_rows(rows)
                torch.cuda.synchronize()
                if i:  # the first round warms up
                    times[name].append(time.perf_counter() - t0)
        ts, tp = statistics.median(times["stepped"]), statistics.median(times["prefill"])
        print(f"[d] {label}, {len(rows)} rows, capture {gen.capture_s:.0f} s: stepped {ts:.2f} s, prefill {tp:.2f} s "
              f"per call ({ts / tp:.2f}x; median of n={n_time} each; all {[round(t, 2) for t in times['stepped']]} / "
              f"{[round(t, 2) for t in times['prefill']]} s)")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=("no_discard", "discard_short", "no_kv"))
    args = p.parse_args()
    t0 = time.perf_counter()
    gen = build()
    segs = questions()
    print(f"model loaded in {time.perf_counter() - t0:.0f} s")
    with mutant_ctx(args.mutant):
        if args.mutant:
            print(f"MUTANT {args.mutant}: the guard must fail")
        check_a(gen, segs)
        check_b(gen, segs)
        check_c(gen, segs)
        if not args.mutant:
            check_d(gen, segs)
    print(f"PASS ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
