"""Guard: the RL rollout frame loop makes no per-step host sync (rl_v2.md "Frame loop without host syncs",
2026-12-15) and the sync-free writes give the same rollouts token for token as the masked-index writes before them, on
the REAL PersonaPlex (bf16, GPU, CUDA graphs, the latest policy's perf and sampler) through the launcher's own
generators (``load_policy`` + ``MonologueRolloutRt`` / ``SelfPlayRolloutRt``), no user or partner channel.

  [a] NO SYNC. ``torch.cuda.set_sync_debug_mode("error")`` over the whole ``run_frames`` (every step, ``hear`` and
      ``after`` included), prompt prefill off so every prompt step is a forced step: a knowledge call of 8 rows over 4
      system prompts of different lengths (rows leave their prompts at different steps), and a self-play call (aligned
      exchange, 4 conversations padded to the shared batch, the two sides' prompts of different lengths). Any host
      sync raises.
  [b] SAME TOKENS. Same seed, the loop as it is vs with the helpers as they were before 2026-12-15 (``_OLD``, verbatim:
      ``selfplay._force_rows``, ``duplex.forced_step``, ``duplex.write_heard_column``, ``duplex.sampled_column``):
      every lane's recorded backbone inputs ``[B, 17, T]`` (text, agent and heard codes) and sampled text ``[B, T]``
      equal, for knowledge single questions (prefill off and on), multi-question episodes (3 questions per row) and
      self-play (aligned and the default 2-frame exchange); an episode row up to where its paged-KV blocks are
      released (``recorded``). A mismatch is re-run on the current code once to tell a changed rollout from a
      nondeterministic one.
  --mutant NAME: ``old_force_rows`` (the old ``_force_rows``, its ``rows.any()`` sync: [a]), ``no_provided`` (forced
  tokens written without their ``provided`` flag: [b]), ``heard_all_rows`` (the heard column written on rows still in
  their prompt: [b]). The guard must FAIL.

GPU test node, ~6 min (model load ~2 min), from the setup root:
    ./hpc-run.py python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --testnode \\
        --only check_rollout_host_syncs_real
"""

import argparse
import contextlib
import dataclasses
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from collections.abc import Callable, Iterator
from typing import NamedTuple

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _guardlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rl", "rollouts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from _guardlib import patched, source_mutant  # noqa: E402
from check_rollout_prompt_prefill_real import prompted, questions  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules import paged_kv  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex import duplex as dx  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex import selfplay as sp  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollout import Segment  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import aligned_exchange as ax  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_policy as pp  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_rollout as pr  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_selfplay as ps  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_policy import PpxRolloutGenerator  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_selfplay import PpxSelfPlayGenerator  # noqa: E402

assert torch.cuda.is_available(), "check_rollout_host_syncs_real needs a GPU"
SEED, N_CB = 1234, 8


class LaneRec(NamedTuple):
    """One lane of one engine call as recorded: backbone inputs ``[B, 17, T]`` and sampled text ``[B, T]`` (CPU)."""

    inputs: torch.Tensor
    sampled: torch.Tensor


#: a run's recordings: per ``run_frames`` call, per lane
CallRecs = list[list[LaneRec]]


# --- the helpers before 2026-12-15, verbatim (only renamed) -----------------------------------------------------------
def _force_rows_old(lm_gen, rows: torch.Tensor, text: torch.Tensor, agent: torch.Tensor) -> None:
    if not bool(rows.any()):
        return
    st = lm_gen._streaming_state
    delays = lm_gen.lm_model.delays
    ct = st.cache.shape[2]
    for k in range(1 + N_CB):
        pos = (st.offset_cpu + delays[k]) % ct
        val = text if k == 0 else agent[:, k - 1]
        st.cache[rows, k, pos] = val[rows].to(st.cache.dtype)
        st.provided[rows, k, pos] = True


def _forced_step_old(
    lm_gen, prefix: torch.Tensor, lens: torch.Tensor, t: int, user: torch.Tensor, _longest: int | None = None
) -> torch.Tensor | None:
    in_p = t < lens
    frame = prefix[:, :, min(t, prefix.shape[2] - 1)]  # [B, 17]
    sp._force_rows(lm_gen, in_p, frame[:, 0], frame[:, 1 : 1 + N_CB])
    heard = torch.where(in_p.view(-1, 1, 1), frame[:, 1 + N_CB :].unsqueeze(-1), user)
    return lm_gen.step(heard)


def _write_heard_column_old(lm_gen, heard: torch.Tensor, lens: torch.Tensor) -> None:
    st = lm_gen._streaming_state
    c = int(st.offset_cpu) - 1
    if c < 0:
        return
    delays, ct = lm_gen.lm_model.delays, st.cache.shape[2]
    for q in range(N_CB):
        k = 1 + N_CB + q
        rows = (c - delays[k]) >= lens
        st.cache[rows, k, c % ct] = heard[rows, q].to(st.cache.dtype)


def _sampled_column_old(lm_gen, pos: int, lens: torch.Tensor, silence: torch.Tensor) -> torch.Tensor:
    st = lm_gen._streaming_state
    delays = lm_gen.lm_model.delays
    col = st.cache[:, 1 : 1 + N_CB, pos % st.cache.shape[2]]
    assert list(delays[1 : 1 + N_CB]) == list(delays[1 + N_CB : 1 + 2 * N_CB]), "agent and user delays differ"
    frame = pos - torch.as_tensor(delays[1 : 1 + N_CB], device=col.device)
    return torch.where(frame[None, :] >= lens[:, None], col, silence[:, 0].to(col.dtype)).unsqueeze(1)


@contextlib.contextmanager
def old_helpers() -> Iterator[None]:
    """The loop with the pre-2026-12-15 helpers (each module's own reference patched)."""
    with contextlib.ExitStack() as st:
        st.enter_context(patched(sp, "_force_rows", _force_rows_old))
        st.enter_context(patched(pr, "forced_step", _forced_step_old))
        st.enter_context(patched(ax, "write_heard_column", _write_heard_column_old))
        st.enter_context(patched(ax, "sampled_column", _sampled_column_old))
        yield


def mutant_ctx(name: str | None) -> contextlib.ExitStack:
    ctx = contextlib.ExitStack()
    if name == "old_force_rows":
        ctx.enter_context(patched(sp, "_force_rows", _force_rows_old))
    if name == "no_provided":
        ctx.enter_context(source_mutant(sp, "_force_rows", "provided.scatter_(2, pos, provided.gather(2, pos) | on)",
                                        "None"))  # fmt: skip
    if name == "heard_all_rows":
        ctx.enter_context(source_mutant(dx, "write_heard_column", "torch.where(rows, heard.to(st.cache.dtype), col)",
                                        "heard.to(st.cache.dtype)"))  # fmt: skip
    return ctx


# --- the generators and their calls -----------------------------------------------------------------------------------
def build() -> tuple[PpxRolloutGenerator, PpxSelfPlayGenerator]:
    """The latest policy's knowledge and self-play generators on one loaded PersonaPlex, as the launcher builds them."""
    from speech_llm.full_duplex.moshi_family.rl.v2.build import Ctx
    from speech_llm.full_duplex.moshi_family.rl.v2.launcher_v2 import set_process_switches
    from speech_llm.full_duplex.moshi_family.rl.v2.model import apply_sampler, load_policy
    from speech_llm.full_duplex.moshi_family.rl.v2.rollouts import MonologueRolloutRt, SelfPlayRolloutRt
    from speech_llm.full_duplex.common.rl_spec import policy as P
    from speech_llm.full_duplex.common.rl_spec import presets
    from speech_llm.full_duplex.common.rl_spec.components import MonologueRollout, SelfPlayRollout

    spec = presets.personaplex(P.RL2_POLICY_LATEST)
    set_process_switches(spec, lean=False)
    ctx = Ctx(log=lambda m: print(f"  [load] {m}", flush=True), seed=0, model_spec=spec,
              out_dir=Path(tempfile.mkdtemp(prefix="rlhs_")))  # fmt: skip
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    policy = load_policy(spec, ctx)
    kgen = MonologueRolloutRt(MonologueRollout(), ctx, policy=policy, num_samples=2, decode_audio=False, logp_chunk=8,
                              context_frames=spec.context_frames).generator  # fmt: skip
    # one model, one streaming batch: the self-play call's 2 x convs_per_call rows == the knowledge generator's rows
    sgen = SelfPlayRolloutRt(SelfPlayRollout(conversation_s=4.0, convs_per_call=kgen.rows // 2, partner_aligned=True),
                             ctx, policy=policy, num_samples=2, decode_audio=False, logp_chunk=8).generator  # fmt: skip
    for g in (kgen, sgen):
        apply_sampler(spec, g, ctx)
    return kgen, sgen


def conversations() -> list[dict]:
    """4 conversations, each side its own voice (stored codes cut to different lengths) and prompt: every row's prompt
    differs in length, and so do a conversation's two sides."""
    voices = json.loads(Path(os.environ["SPEECH_LLM_VOICE_BANK"], "jre_voices.json").read_text())
    texts = ("You enjoy having a good conversation.",
             "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
             "You work for a bakery and take an order for a birthday cake.",
             "You are a customer.")  # fmt: skip
    out = []
    for c in range(4):
        side = []
        for s in (0, 1):
            v = np.asarray(voices[2 * c + s]["codes"], dtype=np.int64)[:N_CB]
            side.append((texts[(c + s) % 4], v[:, : v.shape[1] - 7 * c - 3 * s]))
        out.append({"prompts": (side[0][0], side[1][0]), "voices": (side[0][1], side[1][1])})
    return out


def episodes(segs: list[Segment]) -> list[Segment]:
    """8 multi-question episodes (3 questions each) over the 4 prompts of different lengths."""
    rows = [s for s in prompted(segs) for _ in range(2)]
    return [dataclasses.replace(s, segment_id=f"ep{b}", meta={**s.meta, "question_pcms": [
        segs[(b + j) % len(segs)].user_pcm for j in range(3)]}) for b, s in enumerate(rows)]  # fmt: skip


@contextlib.contextmanager
def recorded(out: CallRecs) -> Iterator[None]:
    """Every ``run_frames`` call's lanes: recorded inputs and sampled text (before ``collect`` clears them). An episode
    row that is done gives its paged-KV blocks back (``release_finished_row``, policy 12-16): its later frames attend
    to the shared sink block, undefined by design (the row ends at its ``finish``; released vs not, only those frames
    differ, 2026-12-17), so they are recorded as -1."""
    orig, orig_release = pr.run_frames, paged_kv.release_finished_row
    cur: list[pr.Lane] = []
    released: dict[int, int] = {}  # row -> its steps recorded when its blocks went back

    def release(lm: object, row: int) -> int:
        assert len(cur) == 1, "a row released in a multi-lane call"
        released.setdefault(row, len(cur[0].rec.inputs))
        return orig_release(lm, row)

    def run_frames(lanes: list[pr.Lane], **kw: object) -> int:  # each lane's ``rec``: inputs [B, 17, 1], sampled [B]
        cur[:] = lanes
        released.clear()
        n = orig(lanes, **kw)
        recs = [LaneRec(torch.cat(ln.rec.inputs, 2).cpu(), torch.stack(ln.rec.sampled, 1).cpu()) for ln in lanes]
        for row, s in released.items():
            recs[0].inputs[row, :, s:], recs[0].sampled[row, s:] = -1, -1
        out.append(recs)
        return n

    with contextlib.ExitStack() as st:
        for mod in (pp, ps):
            st.enter_context(patched(mod, "run_frames", run_frames))
        st.enter_context(patched(paged_kv, "release_finished_row", release))
        yield


@contextlib.contextmanager
def no_sync() -> Iterator[None]:
    """Any host sync inside ``run_frames`` raises (``torch.cuda.set_sync_debug_mode("error")``)."""
    orig = pr.run_frames

    def run_frames(lanes: list[pr.Lane], **kw: object) -> int:
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            return orig(lanes, **kw)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    with contextlib.ExitStack() as st:
        for mod in (pp, ps):
            st.enter_context(patched(mod, "run_frames", run_frames))
        yield


def calls(
    kgen: PpxRolloutGenerator, sgen: PpxSelfPlayGenerator, segs: list[Segment], convs: list[dict]
) -> dict[str, Callable[[], None]]:
    """name -> one engine call (the knowledge generator's 8 rows; the self-play generator's 4 conversations)."""
    rows = [s for s in prompted(segs) for _ in range(2)]

    def kn(prefill: bool) -> Callable[[], None]:
        def f() -> None:
            kgen.prompt_prefill = prefill
            kgen.sample_rows(rows)

        return f

    def ep() -> None:
        kgen.prompt_prefill = False
        kgen.sample_episode_rows(episodes(segs))

    def selfplay(aligned: bool) -> Callable[[], None]:
        def f() -> None:
            sgen.prompt_prefill, sgen.partner_aligned = False, aligned
            sgen._run(convs, 50)

        return f

    return {"knowledge": kn(False), "knowledge prefill": kn(True), "episodes": ep,
            "self-play aligned": selfplay(True), "self-play 2-frame": selfplay(False)}  # fmt: skip


def run(fn: Callable[[], None]) -> CallRecs:
    rec: CallRecs = []
    with recorded(rec):
        torch.manual_seed(SEED)
        fn()
    return rec


def first_diff(a: CallRecs, b: CallRecs) -> str | None:
    """None if every call's lanes recorded the same inputs and samples, else where they first differ."""
    if len(a) != len(b):
        return f"{len(a)} vs {len(b)} engine calls"
    for i, (la, lb) in enumerate(zip(a, b)):
        for j, (ra, rb) in enumerate(zip(la, lb, strict=True)):
            for what in LaneRec._fields:
                u, v = getattr(ra, what), getattr(rb, what)
                if u.shape != v.shape:
                    return f"call {i} lane {j} {what}: shapes {tuple(u.shape)} vs {tuple(v.shape)}"
                bad = (u != v).nonzero()
                if len(bad):
                    return f"call {i} lane {j} {what}: {len(bad)} entries differ, first at {bad[0].tolist()}"
    return None


def check_a(kgen: PpxRolloutGenerator, sgen: PpxSelfPlayGenerator, segs: list[Segment], convs: list[dict]) -> None:
    todo = calls(kgen, sgen, segs, convs)
    for name in ("knowledge", "self-play aligned"):
        todo[name]()  # warm-up: graph capture (and its syncs) outside the checked loop
        with no_sync():
            t0 = time.perf_counter()
            torch.manual_seed(SEED)
            try:
                todo[name]()
            except RuntimeError as e:
                if "synchronizing CUDA operation" not in str(e):
                    raise
                raise AssertionError(f"[a] {name}: host sync in the frame loop: {e}") from e
        print(f"[a] {name}: no host sync in the frame loop ({time.perf_counter() - t0:.1f} s call)", flush=True)


def check_b(kgen: PpxRolloutGenerator, sgen: PpxSelfPlayGenerator, segs: list[Segment], convs: list[dict]) -> None:
    for name, fn in calls(kgen, sgen, segs, convs).items():
        fn()  # warm-up
        new = run(fn)
        with old_helpers():
            old = run(fn)
        diff = first_diff(new, old)
        if diff is not None:
            again = first_diff(new, run(fn))
            raise AssertionError(f"[b] {name}: new != old helpers ({diff}); new vs new: "
                                 f"{again or 'equal (a changed rollout, not noise)'}")  # fmt: skip
        n = sum(r.inputs.shape[0] * r.inputs.shape[2] for lanes in new for r in lanes)
        print(f"[b] {name}: {len(new)} call(s), {sum(len(lanes) for lanes in new)} lane(s), {n} row-steps: inputs and "
              f"samples equal to the old helpers'", flush=True)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=("old_force_rows", "no_provided", "heard_all_rows"))
    args = p.parse_args()
    t0 = time.perf_counter()
    kgen, sgen = build()
    segs, convs = questions(), conversations()
    print(f"model loaded in {time.perf_counter() - t0:.0f} s")
    with mutant_ctx(args.mutant):
        if args.mutant:
            print(f"MUTANT {args.mutant}: the guard must fail")
        check_a(kgen, sgen, segs, convs)
        check_b(kgen, sgen, segs, convs)
    print(f"PASS ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
