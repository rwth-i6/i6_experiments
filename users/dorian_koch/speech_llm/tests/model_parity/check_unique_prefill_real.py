"""Guard: the unique-prefix prompt prefill (``FastTrainPerf.paged_kv_unique_prefill``, off in every policy;
``ppx_rollout.flush_prefill``: only the U distinct prefix rows run the transformer, their paged KV shared / tail-copied
to the sibling rows) on the REAL PersonaPlex (bf16, GPU, CUDA graphs) through the launcher's own generator
(``load_policy`` + ``MonologueRolloutRt`` + ``apply_sampler`` + ``_apply_prompt_prefill``; the latest policy:
merged-LoRA decode, compiled depformer, paged KV of 128-frame blocks), the LoRA set to a nonzero adapter (a trained
policy's; at init it is the identity).

  [0] COLD START, the launcher's order: the first engine call of a fresh model is a prefilled one and runs (its
      deferred depformer draws are the first depformer calls); with the policy's default the unique path never runs.
  [a] GRID, unique ON vs the default full-batch prefill (``prompt_kv.prefill_hidden`` + the CoW dedup), same seed:
      one ``run_frames`` call of the generator's rows over a forced prefix of T frames (group u: the u-th of 8 system
      prompts' forced frames as a rollout forces them, repeated to T; row ``b`` in group ``b % U``, groups
      interleave), deferred and prefilled, then decoded with text and audio top-k 1. After the prefill: the
      KV/stream offsets, LMGen token cache / provided flags, CUDA RNG
      state and block-pool summary EQUAL; the pool consistent (each block's refcount = the table entries naming it,
      the free list = the zero-ref blocks, device table = host table, a row's partial write block unshared); every
      layer's KV within bf16 rounding: rel L2 error <= max(1e-3, 2 x the calibration's), the calibration being the
      same prefix STEPPED vs the full-batch prefill (U = 1; both bf16 re-roundings). Bit-equal it is NOT: the GEMMs at
      U rows round differently from B rows (2026-12-17), hence the knob. After the decode: the pool consistent and
      equal again; the greedy text agreement (median frames per row) is printed, for the calibration too (bf16
      rounding parts greedy text early on random user codes: not asserted). T over {37, 128, 129, 256,
      511, 512, 513, 640} KV frames (short, block multiples, the 512-frame chunks) x U over {1, 2, 3, 8}, decoding past
      the next block boundary; T = 700 decoded 150 frames past the 750-frame ring (wrap; the steps past
      ``run_frames``' context bound by ``step_frame``). Prints per case the bit-equal layers and the KV error.
  [n] a NaN / inf in either KV fails the comparison (``--nan-only``: just this, on the CPU).
  --mutant NAME: ``nan_blind`` (the finiteness check dropped: [n]), ``no_sibling_offsets`` (sibling rows' attention
  offsets not set), ``no_tail_copy`` (a sibling row's partial tail block not copied), ``default_on`` (the policy
  default runs the unique path: [0]). The guard must FAIL.

GPU test node, ~5 min (model load ~20 s), from the setup root:
    ./hpc-run.py python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --testnode \\
        --only check_unique_prefill_real
"""

import argparse
import collections
import contextlib
import dataclasses
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _guardlib
_TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_TESTS, "rl", "rollouts"))  # its helpers

import torch  # noqa: E402

from _guardlib import patched, source_mutant  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules import lora as lora_mod  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules import paged_kv  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules import transformer as tr  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_rollout as pr  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_policy import PpxRolloutGenerator  # noqa: E402

SEED, N_CB, N_DEC = 1234, 8, 140
MUTANTS = {
    "no_sibling_offsets": (pr, "_prefill_unique_rows", "layer.self_attn._streaming_state.offset[sibs] = T", "pass"),
    "no_tail_copy": (paged_kv.PagedKVManager, "share_prefix", "if rem > 0:", "if False:"),
    "default_on": (pr, "flush_prefill", 'getattr(lm.transformer, "paged_kv_unique_prefill", False)', "True"),
    "nan_blind": (sys.modules[__name__], "kv_error", "torch.isfinite(x).all() and torch.isfinite(y).all()", "True"),
}  # fmt: skip


def build() -> PpxRolloutGenerator:
    from speech_llm.full_duplex.moshi_family.rl.v2.build import Ctx
    from speech_llm.full_duplex.moshi_family.rl.v2.launcher_v2 import _apply_prompt_prefill, set_process_switches
    from speech_llm.full_duplex.moshi_family.rl.v2.model import apply_sampler, load_policy
    from speech_llm.full_duplex.moshi_family.rl.v2.rollouts import MonologueRolloutRt
    from speech_llm.full_duplex.common.rl_spec import policy as P
    from speech_llm.full_duplex.common.rl_spec import presets
    from speech_llm.full_duplex.common.rl_spec.components import MonologueRollout

    spec = presets.personaplex(P.RL2_POLICY_LATEST)
    assert spec.perf.paged_kv_cache and spec.perf.rollout_prompt_prefill, f"{P.RL2_POLICY_LATEST}: no paged KV prefill"
    set_process_switches(spec, lean=False)
    ctx = Ctx(log=lambda m: print(f"  [load] {m}", flush=True), seed=0, model_spec=spec,
              out_dir=Path(tempfile.mkdtemp(prefix="rlup_")))  # fmt: skip
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    policy = load_policy(spec, ctx)
    gen = MonologueRolloutRt(MonologueRollout(), ctx, policy=policy, num_samples=2, decode_audio=False, logp_chunk=8,
                             context_frames=spec.context_frames).generator  # fmt: skip
    apply_sampler(spec, gen, ctx)
    _apply_prompt_prefill(spec, gen, ctx.log)
    return gen


def trained_lora(gen: PpxRolloutGenerator) -> int:
    """Every LoRA adapter's B nonzero (seeded), the merged decode weights rebuilt -> the layers changed."""
    lm = gen.lm_gen.lm_model
    g = torch.Generator(device="cpu").manual_seed(7)
    n = 0
    with torch.no_grad():
        for m in lm.modules():
            if isinstance(m, lora_mod.LoRALinear):
                w = m.lora_B.weight
                w.copy_((torch.randn(w.shape, generator=g) * 2e-3).to(w.dtype))
                n += 1
    lora_mod.invalidate_decode_merge(lm)
    return n


@contextlib.contextmanager
def counted_unique() -> list:
    """-> a one-item list: the calls of ``_prefill_unique_rows`` inside the block."""
    n = [0]
    orig = pr._prefill_unique_rows

    def f(*a, **k):
        n[0] += 1
        return orig(*a, **k)

    with patched(pr, "_prefill_unique_rows", f):
        yield n


# --- state --------------------------------------------------------------------------------------------------------
def attentions(gen: PpxRolloutGenerator) -> list[tr.StreamingMultiheadAttention]:
    return [m for m in gen.lm_gen.lm_model.transformer.modules()
            if isinstance(m, tr.StreamingMultiheadAttention) and m._streaming_state is not None]  # fmt: skip


@dataclasses.dataclass
class Snapshot:
    """The state right before the first stepped frame after the prefix."""

    exact: dict[str, object]  #: name -> value that must be equal (offsets, token cache, RNG, per-layer ends)
    kv: list[torch.Tensor]  #: per layer: its filled KV frames
    pool: dict  #: ``pool_check``'s summary


@dataclasses.dataclass
class CallResult:
    snap: Snapshot
    sampled: torch.Tensor  #: ``[B, steps]`` sampled text tokens (the prefix's frames included)
    pool_end: dict  #: ``pool_check``'s summary after the decode
    n_unique: int  #: ``_prefill_unique_rows`` calls


@dataclasses.dataclass
class KVDiff:
    bit_equal: int  #: layers with bit-equal KV
    layers: int
    rel_max: float  #: worst layer's max |diff| / max |ref|
    rel_l2: float  #: worst layer's ||diff|| / ||ref||
    greedy_median: float  #: median over rows of the frames the greedy text agrees for


def pool_check(mgr: paged_kv.PagedKVManager, where: str) -> dict:
    """The block pool's invariants; -> its comparable summary."""
    refs = collections.Counter(blk for row in mgr._bt_host for blk in row if blk)
    bad = [blk for blk in range(1, mgr.num_blocks) if mgr._ref[blk] != refs.get(blk, 0)]
    assert not bad, f"{where}: refcount != block-table entries for blocks {bad[:5]}"
    free = [blk for blk in range(1, mgr.num_blocks) if mgr._ref[blk] == 0]
    assert len(set(mgr._free)) == len(mgr._free) and sorted(mgr._free) == free, f"{where}: free list != zero-ref blocks"
    assert torch.equal(mgr.block_table.cpu(), torch.tensor(mgr._bt_host, dtype=torch.int32)), f"{where}: device table"
    for b in range(mgr.batch_size):
        if mgr._row_released[b] or mgr._row_pos[b] % mgr.block_size == 0:
            continue
        blk = mgr._bt_host[b][(mgr._row_pos[b] % mgr.capacity) // mgr.block_size]
        assert mgr._ref[blk] == 1, f"{where}: row {b}'s partial write block {blk} is shared ({mgr._ref[blk]} refs)"
    return {"used": mgr.used_blocks, "row_pos": list(mgr._row_pos),
            "ref_hist": sorted(collections.Counter(mgr._ref[1:]).items())}  # fmt: skip


def snapshot(gen: PpxRolloutGenerator, lane: pr.Lane) -> Snapshot:
    from check_rollout_prompt_prefill_real import filled_kv  # GPU-only at import

    torch.cuda.synchronize()
    st, ms = lane.lm_gen._streaming_state, attentions(gen)
    exact = {"lmgen.cache": st.cache.clone(), "lmgen.provided": st.provided.clone(), "offset_cpu": st.offset_cpu,
             "tf.offsets": gen.lm_gen.lm_model.transformer._streaming_state.offsets.clone(),
             "cuda_rng": torch.cuda.get_rng_state()}  # fmt: skip
    kv = []
    for i, m in enumerate(ms):
        c = m._streaming_state.kv_cache
        assert isinstance(c, paged_kv.PagedKVCache), f"layer {i}: {type(c).__name__}, not paged"
        kv.append(filled_kv(c))
        exact[f"end{i}"], exact[f"offset{i}"] = c.end_offset.clone(), m._streaming_state.offset.clone()
    return Snapshot(exact, kv, pool_check(ms[0]._streaming_state.kv_cache.manager, "after the prefill"))


# --- one call -----------------------------------------------------------------------------------------------------
def prefix_codes(gen: PpxRolloutGenerator, B: int, U: int, T: int) -> torch.Tensor:
    """``[B, 17, T]`` forced prefix: per group u the u-th prompt's forced frames (text + silence, as a rollout forces
    them, ``_tail``), repeated to T frames; row b in group b % U (groups interleave)."""
    prompts = ("You enjoy having a good conversation.",
               "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
               "You work for a bakery and take an order for a birthday cake.", "You are a customer.",
               "You are a helpful assistant. Answer the question briefly.", "You are a tour guide in Rome.",
               "You are a doctor's receptionist booking an appointment.", "You are a chess coach.")  # fmt: skip
    out = []
    for u in range(U):
        tail = gen._tail(prompts[u]).to(gen.model.device)  # [17, L]
        out.append(tail.repeat(1, -(-T // tail.shape[1]))[:, :T])
    return torch.stack(out)[torch.arange(B) % U]


def call(gen: PpxRolloutGenerator, U: int, T_kv: int, past: int, unique: bool, prefill: bool = True) -> CallResult:
    """One prefilled (``prefill``; else stepped) call: T_kv + 1 forced frames (a fresh stream's first step makes no
    backbone call), decoded to ``N_DEC`` frames within the context and ``past`` beyond it, greedy."""
    lg, B = gen.lm_gen, gen.rows
    T = T_kv + 1
    prefix = prefix_codes(gen, B, U, T)
    lens = torch.full((B,), T, dtype=torch.long, device=prefix.device)
    steps = min(T + N_DEC, lg.lm_model.context)
    g = torch.Generator(device="cpu").manual_seed(99)
    users = torch.randint(0, lg.lm_model.card, (B, N_CB, steps + past), generator=g).to(prefix.device)
    snap: list[Snapshot] = []
    orig_step = pr.step_frame

    def step_frame(lane: pr.Lane, t: int, user: torch.Tensor):
        if t == T and not snap:  # the first frame after the prefix (stepped: the prefix was stepped before)
            snap.append(snapshot(gen, lane))
        return orig_step(lane, t, user)

    @pr.decode_scoped(lambda g_: [g_.lm_gen.lm_model], lambda g_: g_.rows, "knowledge")
    @torch.no_grad()
    def run(self: PpxRolloutGenerator) -> tuple[torch.Tensor, dict]:
        self.model.mimi.reset_streaming()
        self.model.other_mimi.reset_streaming()
        lg.reset_streaming()
        rec = self._rec.install()
        rec.clear()
        lane = pr.Lane(lg, rec, prefix, lens, prefill=prefill)
        with patched(pr, "step_frame", step_frame):
            n = pr.run_frames([lane], hear=lambda t: [users[:, :, t : t + 1]], steps=steps)
            rec.phase = "on"
            try:
                for t in range(n, n + past):  # past the ring: the KV wraps (run_frames stops at the context)
                    pr.step_frame(lane, t, users[:, :, t : t + 1])
            finally:
                rec.phase = "off"
        sampled = rec.collect(steps + past)["sampled"].cpu()
        return sampled, pool_check(paged_kv.paged_kv_manager(lg.lm_model), "after the decode")

    tf = lg.lm_model.transformer
    saved = lg.top_k_text, lg.top_k
    lg.top_k_text, lg.top_k = 1, 1  # greedy (still one draw per sampler call)
    try:
        with patched(tf, "paged_kv_unique_prefill", unique), counted_unique() as n_unique:
            torch.manual_seed(SEED)
            try:
                sampled, pool_end = run(gen)
            except RuntimeError as e:
                if "prefill wrote" not in str(e):
                    raise
                raise AssertionError(f"T={T_kv} U={U} unique={unique}: prefill KV-frame check: {e}") from e
    finally:
        lg.top_k_text, lg.top_k = saved
    assert snap, "no stepped frame after the prefix"
    return CallResult(snap[0], sampled, pool_end, n_unique[0])


def kv_error(x: torch.Tensor, y: torch.Tensor, where: str) -> tuple[float, float]:
    """-> (rel max, rel L2) error of KV ``x`` vs the reference ``y``; both must be finite (a NaN would compare as no
    error under ``max``)."""
    assert x.shape == y.shape, (where, x.shape, y.shape)
    assert torch.isfinite(x).all() and torch.isfinite(y).all(), f"{where}: non-finite KV"
    d, y = x.float() - y.float(), y.float()
    return (d.abs().max() / y.abs().max().clamp(min=1e-6)).item(), (d.norm() / y.norm().clamp(min=1e-6)).item()


def check_nan_fails() -> None:
    """[n] a NaN or inf in either KV fails the comparison."""
    y = torch.ones(2, 3, 4)
    for bad in (float("nan"), float("inf")):
        for args in ((y.clone().index_fill_(0, torch.tensor([1]), bad), y), (y, y.clone().fill_(bad))):
            try:
                kv_error(*args, "[n]")
            except AssertionError:
                continue
            raise AssertionError(f"[n] a KV holding {bad} passed the comparison")
    print("[n] a NaN / inf KV (either side) fails the comparison", flush=True)


def compare(new: CallResult, ref: CallResult, where: str, T_kv: int, pool: bool = True) -> KVDiff:
    """Raises on an exact mismatch (``pool``: also the block pool's, which a stepped prompt does not dedup)."""
    for k, x in new.snap.exact.items():
        y = ref.snap.exact[k]
        same = torch.equal(x, y) if torch.is_tensor(x) else x == y
        assert same, f"{where}: after the prefill {k} differs" + ("" if torch.is_tensor(x) else f" ({x} vs {y})")
    if pool:
        assert new.snap.pool == ref.snap.pool, f"{where}: pool after the prefill {new.snap.pool} vs {ref.snap.pool}"
        assert new.pool_end == ref.pool_end, f"{where}: pool after the decode {new.pool_end} vs {ref.pool_end}"
    n_eq, worst, worst_l2 = 0, 0.0, 0.0
    for i, (x, y) in enumerate(zip(new.snap.kv, ref.snap.kv, strict=True)):
        n_eq += bool(torch.equal(x, y))
        e_max, e_l2 = kv_error(x, y, f"{where}: kv{i}")
        worst, worst_l2 = max(worst, e_max), max(worst_l2, e_l2)
    s, r = new.sampled[:, T_kv + 1 :], ref.sampled[:, T_kv + 1 :]
    agree = []
    for row in range(s.shape[0]):
        d = (s[row] != r[row]).nonzero()
        agree.append(int(d[0]) if len(d) else s.shape[1])
    return KVDiff(n_eq, len(new.snap.kv), worst, worst_l2, float(statistics.median(agree)))


def check_cold(gen: PpxRolloutGenerator) -> None:
    from check_rollout_prompt_prefill_real import prompted, questions  # GPU-only at import

    assert gen.prompt_prefill, "the latest policy's generator is not prefilled"
    assert not gen.lm_gen.lm_model.transformer.paged_kv_unique_prefill, "the policy default runs the unique prefill"
    t0 = time.perf_counter()
    with counted_unique() as n:
        gen.sample_rows([s for s in prompted(questions()) for _ in range(2)])  # 4 prompts, 2 rows each
    dt = time.perf_counter() - t0
    print(f"[0] cold start: the first engine call (prefilled, 8 rows of 4 prompts) ran in {dt:.1f} s; unique-path "
          f"calls {n[0]} (policy default: off)", flush=True)  # fmt: skip
    assert n[0] == 0, f"the policy default ran the unique prefill ({n[0]} calls)"


def check_grid(gen: PpxRolloutGenerator) -> None:
    """Per T: the calibration (the prompt stepped vs the full-batch prefill, U = 1: both bf16 re-roundings of the same
    KV), then every U, unique vs full batch."""
    grid_t, grid_u = (37, 128, 129, 256, 511, 512, 513, 640), (1, 2, 3, 8)  # KV frames prefilled, groups
    wrap_t, wrap_past, wrap_u = 700, 150, (1, 3)  # decoded past the 750-frame ring
    rel_l2 = 1e-3  # the tolerance's floor
    for T in (*grid_t, wrap_t):
        past = wrap_past if T == wrap_t else 0
        ref1 = call(gen, 1, T, past, False)
        cal = compare(call(gen, 1, T, past, False, prefill=False), ref1, f"[a] T={T} stepped", T, pool=False)
        tol = max(rel_l2, 2 * cal.rel_l2)
        print(f"[a] T={T}{f' +{past} past the ring' if past else ''}: stepped vs full-batch prefill (calibration): KV "
              f"rel max err {cal.rel_max:.2e}, rel L2 {cal.rel_l2:.2e}; greedy text equal for a median "
              f"{cal.greedy_median:.0f} frames", flush=True)  # fmt: skip
        for U in wrap_u if past else grid_u:
            where = f"[a] T={T} U={U}"
            new, ref = call(gen, U, T, past, True), (ref1 if U == 1 else call(gen, U, T, past, False))
            assert new.n_unique == 1 and ref.n_unique == 0, (where, new.n_unique, ref.n_unique)
            k = compare(new, ref, where, T)
            print(f"{where}: unique vs full batch: offsets, token cache, RNG, pool ({new.snap.pool['used']} blocks) "
                  f"equal; KV bit-equal in {k.bit_equal}/{k.layers} layers, rel max err {k.rel_max:.2e}, rel L2 "
                  f"{k.rel_l2:.2e} (tol {tol:.2e}); greedy text equal for a median {k.greedy_median:.0f} frames",
                  flush=True)  # fmt: skip
            assert k.rel_l2 <= tol, f"{where}: KV rel L2 error {k.rel_l2:.2e} > {tol:.2e} (2 x the stepped calibration)"
            del new, ref
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=sorted(MUTANTS))
    p.add_argument("--nan-only", action="store_true", help="only [n] (CPU)")
    args = p.parse_args()
    t0 = time.perf_counter()
    with source_mutant(*MUTANTS[args.mutant]) if args.mutant else contextlib.nullcontext():
        if args.mutant:
            print(f"MUTANT {args.mutant}: the guard must fail")
        check_nan_fails()
        if args.nan_only:
            return
        assert torch.cuda.is_available(), "check_unique_prefill_real needs a GPU"
        gen = build()
        mgr = paged_kv.paged_kv_manager(gen.lm_gen.lm_model)
        blk = mgr.block_size if mgr is not None else None
        ctx_frames = gen.lm_gen.lm_model.context
        print(f"model loaded in {time.perf_counter() - t0:.0f} s; rows {gen.rows}, context {ctx_frames}, KV {blk}")
        check_cold(gen)
        print(f"LoRA: {trained_lora(gen)} adapters set nonzero", flush=True)
        check_grid(gen)
    print(f"PASS ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
