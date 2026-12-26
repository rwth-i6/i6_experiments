"""Guard: the engaged counters (``moshi_family.training.engaged``, ``eng_*`` in ``metrics.train.jsonl``) show what every
rollout speed knob of policy ``rl2-2026-12-16`` really did, and WARN when one is on but idle or a live pool grows.

Why (rl_v2.md "Engaged counters", 2026-12-18): 12-16's in-place merged LoRA merged 0 of 545 layers under row gates,
and closed paged KV pools were not freed until a cyclic GC ran (before a0262054). Nothing reported either.

Default (GPU, ~5 min): the tiny random PersonaPlex of ``check_ppx_rollout_parity`` on CUDA (float32, every linear a
LoRA with a non-zero adapter), the 12-16 ``FastTrainPerf`` applied through the launcher's own ``rl.v2.model
._fast_train_perf``, the REAL knowledge and self-play generators on one model. One "step" is: a knowledge call at 4
rows, a merged row call at 8 rows (``stream_scope``: the pools closed and re-opened), a self-play call at 4 rows with
base partners (row gates at 4). Five steps, the cyclic GC off (a leak then shows as it did in production), and
``engaged.Watch.step`` after each, as ``RLTrainer._log_window`` calls it.

  [1] Step 1 writes "engaged: <knob>: on, engaged N/M" for every knob 12-16 turns on, and for the CUDA graphs.
  [2] Counters: every temporal attention opened on the decode kernel and a paged pool (N == M > 0), every depformer
      state compiled and agent-only, prompt prefill in every frame loop, CUDA graph captures and replays, pools opened
      and freed; merged LoRA per call kind: the 8-row knowledge call all layers, the self-play call (gated) none.
  [3] No WARN line over the five steps (no idle knob, no growing gauge).
  [4] gc.collect() while the counter lock is held (a finalizer inside take / export / merge): no deadlock.
  --mutant merge_off (the merge silently skipped: every in-place layer treated as gated): [2] and [3] fail, the
      "decode_merged_lora is on but engaged 0" WARN is written.
  --mutant pool_leak (the paged KV pools before a0262054: ``PagedKVManager.close`` a no-op, the manager <-> cache
      cycle kept): [3] fails on the "paged_kv_live_bytes grew 3 steps in a row" WARN.
  --mutant finalizer_locked (the first version: a finalizer that takes the counter lock itself): [4] fails (the GC
      pass inside the lock deadlocks); the rest is skipped, the lock stays held.

``--real`` (GPU, ~8 min): the REAL PersonaPlex at the latest policy through the launcher's generators
(``check_rollout_host_syncs_real.build``): each engine call kind once, its counters printed (the read-out of what the
knobs do on the real model), and every 12-16 knob engaged > 0 over the calls.

    ./hpc-run.py python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --testnode \\
        --only check_perf_engaged
"""

import argparse
import contextlib
import gc
import os
import sys
import weakref

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _guardlib
for _sub in ("rl/rollouts", "model_parity"):  # the real model's builders (--real)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _sub))

import torch  # noqa: E402

from speech_llm.full_duplex.moshi_family.modules import lora as L  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules import paged_kv  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.tests.testlib import patched, source_mutant  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.tests.trainer import check_ppx_rollout_parity as par  # noqa: E402
from speech_llm.full_duplex.moshi_family.training import engaged  # noqa: E402

assert torch.cuda.is_available(), "check_perf_engaged needs a GPU"
FAIL: list[str] = []
#: the knobs 12-16 turns on (``rl_spec.policy.train_perf``), and the CUDA graphs every rollout step runs through
ON_1216 = ("decode_attention", "paged_kv_cache", "decode_compile_depformer", "decode_skip_user_depformer",
           "decode_merged_lora", "rollout_prompt_prefill")  # fmt: skip
STEPS = 5


@contextlib.contextmanager
def autotune_quiet():
    """fd 2 into a temp file for the block; afterwards its lines without inductor's max-autotune tables (thousands of
    lines; run_guards keeps only the tail of a guard's output) go to stderr."""
    import tempfile

    noise = ("AUTOTUNE", "triton_mm", "strides:", "dtypes:", "Autotune Choices", '{"num_choices"', "  mm ", "  bmm ")

    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            for line in tmp.read().decode(errors="replace").splitlines():
                if not any(n in line for n in noise):
                    print(line, file=sys.stderr)


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}".rstrip(), flush=True)
    if not ok:
        FAIL.append(name)


class CudaStubMimi(par.StubMimi):
    """``par.StubMimi`` on the input's device (the stub builds its codebook offsets on the CPU)."""

    def encode(self, x):
        base = (x.to(torch.float64).abs().mean(-1) * 99991).long()
        return ((base + torch.arange(8, device=x.device) * 13) % 2048)[..., None]


def policy_1216():
    from speech_llm.full_duplex.common.rl_spec import policy as P

    return P.train_perf(P.RL2_POLICY_2026_12_16)


def tiny_model():
    """The tiny PersonaPlex on CUDA with a non-zero LoRA everywhere and 12-16's perf, as ``load_policy`` applies it."""
    from speech_llm.full_duplex.moshi_family.rl.v2.model import _fast_train_perf

    torch.manual_seed(0)
    model = par.make_model()
    lm, g = model.lm_gen.lm_model, model.lm_gen
    L.replace_all_linear_with_lora(lm, rank=4, scaling=2.0)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in L._lora_layers(lm):
            m.lora_B.weight.copy_(0.05 * torch.randn(m.lora_B.weight.shape, generator=gen, dtype=m.lora_B.weight.dtype))
    lm.to(device="cuda", dtype=torch.float32)
    g.delays_cuda = g.delays_cuda.to("cuda")
    g.voice_prompt_embeddings = g.voice_prompt_embeddings.to("cuda", torch.float32)
    g.voice_prompt_cache = g.voice_prompt_cache.to("cuda")
    model.device = "cuda"
    model.mimi, model.other_mimi = CudaStubMimi(), CudaStubMimi()
    model._stream_batch = -1  # re-open at the generators' batch on CUDA
    _fast_train_perf(policy_1216(), "personaplex", (lm, None), _Ctx())
    return model


class _Ctx:
    @staticmethod
    def log(msg: str) -> None:
        print(f"  [load] {msg}", flush=True)


def run_tiny(mutant: str | None) -> None:
    from speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_selfplay import PpxSelfPlayGenerator

    model = tiny_model()
    kgen = par.knowledge_gen(model)  # 4 rows
    kgen.merge_rows, kgen.merge_context = 8, 0  # merged row calls at 8 rows (stream_scope at the model's context)
    pm_base = {"base": 1.0, "recorded": 0.0, "sources": [], "open_prompts": [], "seed": 5}
    with par.quiet():
        sgen = PpxSelfPlayGenerator([model], num_samples=2, convs_per_call=2, conversation_s=1.2, partner_mix=pm_base)
    for gen in (kgen, sgen):
        gen.prompt_prefill = True  # launcher_v2._apply_prompt_prefill
    sgen.set_step(3)
    segs = par.segments()[:2]
    watch, lines, recs = engaged.Watch(), [], []

    def log(msg: str) -> None:
        print(f"  [log] {msg}", flush=True)
        lines.append(msg)

    gc.collect()
    gc.disable()
    try:
        with par.quiet():
            for step in range(1, STEPS + 1):
                torch.manual_seed(step)
                list(kgen.iter_generate(segs))
                list(kgen.iter_generate_rows_multi("knowledge", [(segs, 2, True, par.CAP)]))
                list(sgen.iter_generate(par.selfplay_segments()))
                recs.append(watch.step(log))
                print(f"  step {step}: " + ", ".join(f"{k} {v}" for k, v in recs[-1].items()), flush=True)
    finally:
        gc.enable()

    first = [ln for ln in lines if ln.startswith("engaged: ") and ": on, engaged " in ln]
    named = {ln.split(":")[1].strip() for ln in first}
    check("[1] step 1: an 'on, engaged N/M' line for every 12-16 knob and the CUDA graphs",
          set(ON_1216) | {"cuda_graphs"} <= named, f"(lines for {sorted(named)})")  # fmt: skip
    tot = {k: sum(r.get(k, 0) for r in recs) for r in recs for k in r}

    def full(n: str, m: str) -> bool:
        return tot.get(f"eng_{n}", 0) == tot.get(f"eng_{m}", 0) > 0

    check("[2a] temporal attentions: all on the decode kernel and a paged pool",
          full("attn_decode_kernel", "attn_temporal") and full("attn_paged", "attn_temporal"),
          f"({tot.get('eng_attn_decode_kernel')}, {tot.get('eng_attn_paged')} of {tot.get('eng_attn_temporal')})")
    check("[2b] depformer states: all compiled and agent-only",
          full("depformer_compiled", "depformer_states") and full("depformer_agent_only", "depformer_states"),
          f"({tot.get('eng_depformer_compiled')}, {tot.get('eng_depformer_agent_only')} of "
          f"{tot.get('eng_depformer_states')})")  # fmt: skip
    check("[2c] prompt prefill in every frame loop", full("prefill_loops", "frame_loops"),
          f"({tot.get('eng_prefill_loops')} of {tot.get('eng_frame_loops')})")  # fmt: skip
    check("[2d] CUDA graphs captured and replayed",
          tot.get("eng_cuda_graph_captures", 0) > 0 and tot.get("eng_cuda_graph_replays", 0) > 0,
          f"(captures {tot.get('eng_cuda_graph_captures')}, replays {tot.get('eng_cuda_graph_replays')} of "
          f"{tot.get('eng_cuda_graph_calls')} calls)")  # fmt: skip
    check("[2e] paged KV pools opened and freed (merged-row calls re-open the streams)",
          tot.get("eng_paged_kv_pools_opened", 0) > 0 and tot.get("eng_paged_kv_pools_freed", 0) > 0,
          f"(opened {tot.get('eng_paged_kv_pools_opened')}, freed {tot.get('eng_paged_kv_pools_freed')})")
    kn, sp = (tot.get("eng_lora_merged_knowledge", 0), tot.get("eng_lora_offered_knowledge", 0)), (
        tot.get("eng_lora_merged_selfplay", 0), tot.get("eng_lora_offered_selfplay", 0))  # fmt: skip
    check("[2f] merged LoRA: knowledge calls merge (the 8-row call all layers), gated self-play none",
          0 < kn[0] < kn[1] and sp[1] > 0 and sp[0] == 0, f"(knowledge {kn[0]}/{kn[1]}, self-play {sp[0]}/{sp[1]})")
    check("[3] no WARN line over the steps (no idle knob, no growing gauge)", not watch.warnings,
          f"({watch.warnings})")  # fmt: skip
    if mutant:
        want = {"merge_off": "decode_merged_lora is on but engaged 0", "pool_leak": "paged_kv_live_bytes grew"}[mutant]
        print(f"mutant {mutant}: the expected WARN was written: {any(want in w for w in watch.warnings)}", flush=True)


def run_real() -> None:
    """``--real``: each engine call kind once on the real model at the latest policy, its counters."""
    from check_rollout_host_syncs_real import build, calls, conversations
    from check_rollout_prompt_prefill_real import questions

    from speech_llm.full_duplex.common.rl_spec import policy as P

    assert P.RL2_POLICY_LATEST >= P.RL2_POLICY_2026_12_16, P.RL2_POLICY_LATEST
    kgen, sgen = build()
    tot = engaged.take()  # the generators' streaming opens (at construction)
    print("  load: " + ", ".join(f"{k} {v}" for k, v in sorted(tot.items())), flush=True)
    for name, fn in calls(kgen, sgen, questions(), conversations()).items():
        torch.manual_seed(0)
        fn()
        c = engaged.take()
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v
        print(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())), flush=True)
    for knob in ON_1216:
        eng, could = engaged.KNOBS[knob]
        check(f"[real] {knob}: engaged over the calls", tot.get(eng, 0) > 0, f"({tot.get(eng, 0)}/{tot.get(could, 0)})")


def check_gc_under_lock() -> None:
    """[4] A GC pass that runs a tracked object's finalizer while this thread holds the counter lock (inside take /
    export / merge) must not deadlock: the finalizer only queues its update, ``take`` applies it."""
    import threading

    engaged.take()

    class Cyclic:
        pass

    def run() -> None:
        obj = Cyclic()
        obj.self = obj  # freed only by the cyclic GC
        engaged.track(obj, "gc_probe_bytes", 7)
        engaged.counted_finalize(obj, "gc_probe_freed")
        del obj
        with engaged._LOCK:  # as inside take(): the collection runs the finalizers here
            gc.collect()
        out.update(engaged.take())

    out: dict = {}
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=20)
    check("[4] gc.collect() inside the locked section: no deadlock, the finalizers' updates land",
          not t.is_alive() and out.get("gc_probe_bytes") == 0 and out.get("gc_probe_freed") == 1,
          f"(alive {t.is_alive()}, {out})")  # fmt: skip


def mutant_ctx(name: str | None):
    if name == "merge_off":  # every in-place layer treated as gated: nothing merges, nothing fails
        return source_mutant(L, "refresh_decode_merge", "if _gated_at(m, batch):", "if inplace:")
    if name == "finalizer_locked":

        def track(obj, gauge, size):
            engaged._LIVE[gauge] = engaged._LIVE.get(gauge, 0) + size

            def locked(g=gauge, n=-size):
                with engaged._LOCK:
                    engaged._LIVE[g] = engaged._LIVE.get(g, 0) + n

            weakref.finalize(obj, locked).atexit = False

        return patched(engaged, "track", track)
    if name == "pool_leak":  # before a0262054: no close, the manager <-> cache cycle keeps every closed pool
        return patched(paged_kv.PagedKVManager, "close", lambda self: None)
    return contextlib.nullcontext()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=("merge_off", "pool_leak", "finalizer_locked"))
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()
    with autotune_quiet():
        if args.real:
            run_real()
        else:
            with mutant_ctx(args.mutant):
                if args.mutant:
                    print(f"MUTANT {args.mutant}: the guard must fail", flush=True)
                check_gc_under_lock()
                if args.mutant != "finalizer_locked":
                    run_tiny(args.mutant)
    print("FAIL: " + ", ".join(FAIL) if FAIL else "PASS", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
