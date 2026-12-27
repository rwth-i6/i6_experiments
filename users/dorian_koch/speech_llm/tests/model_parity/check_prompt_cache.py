"""Guard: system-prompt prefill and KV pinning (``models.prompt_cache``, ``PinnedRingKVCache``; port of NVIDIA
PersonaPlex 16419a2) are exact, on tiny float64 models (CPU).

WHY. Both change only where keys sit and how the prompt is computed, so a wrong position, a missed bookkeeping
step or an evicted prefix still gives fluent audio; only a direct comparison can tell.

  [1] ``rope.rotate_rope_keys``: a key encoded by ``apply_rope`` at p and rotated by s == a float64 RoPE at p + s
      (both layouts, fp32 rel < 2e-6 up to s = 1e7; bf16 within 2 bf16 roundings of it).
  [2] ``PinnedRingKVCache`` with nothing pinned == ``RingKVCache``: a 2-layer transformer streamed 130 steps over
      3 ring wraps, with exec_mask skips and a per-row reset, output bit-equal.
  [3] pinned semantics: a 1-layer transformer (its keys depend on the frame alone) streams a 10-frame prefix,
      pins it, then 110 frames (context 40): every step's output == a plain forward over [prefix; the newest
      context - 10 frames], and the cached prefix keys == RoPE recomputed at the shifted positions.
  [4] PersonaPlex ``LMGen`` prefill == stepping (voice codes + text prompt + silences; and a ``.pt``-style
      embeddings voice), B = 1 and 2: every KV cache, offset and the token buffers equal (float64, 1e-9), then
      the same greedy tokens for 40 frames.
  [5] PersonaPlex ``LMGen`` pinned vs not, greedy: a conversation inside the context gives the same tokens; one
      past it runs, and each layer's prefix keys == the snapshot rotated by the shift.
  [6] per-lane roles (``engine.step_system_prompts_per_row``, B = 2): each lane pins its own prompt; 2 contexts
      long, each lane's tokens == a B=1 pinned run with its role.
  --mutant NAME (``MUTANTS``): a one-line change of the live code; the guard must FAIL (exit 1).

moshi_family venv, CPU, ~1 min:
    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/model_parity/check_prompt_cache.py'
"""

import argparse
import contextlib
import copy
import math
import os
import sys

os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("NO_CUDA_GRAPH", "1")
sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _guardlib

import torch  # noqa: E402

from speech_llm.full_duplex.common.moshi_lib.models import prompt_cache as pc  # noqa: E402
from speech_llm.full_duplex.common.moshi_lib.modules import rope as rp  # noqa: E402
from speech_llm.full_duplex.common.moshi_lib.modules import transformer as tr  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.models import loaders  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm  # noqa: E402
import speech_llm.full_duplex.internal_models.personaplex.selfplay as sp  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex import engine  # noqa: E402
from _guardlib import source_mutant  # noqa: E402

torch.set_default_dtype(torch.float64)

#: name -> (owner, function name, anchor, replacement): a one-line change of the live code (``_guardlib.source_mutant``)
MUTANTS = {
    "no_shift": (
        tr.PinnedRingKVCache,
        "complete",
        "shift = torch.clamp(end - self.capacity, min=0)",
        "shift = torch.zeros_like(end)",
    ),
    "shift_off_by_one": (
        tr.PinnedRingKVCache,
        "complete",
        "shift = torch.clamp(end - self.capacity, min=0)",
        "shift = torch.clamp(end - self.capacity + 1, min=0)",
    ),
    "ring_evicts_prefix": (
        tr.PinnedRingKVCache,
        "complete",
        "slots = torch.where(abs_pos < n, abs_pos, n + torch.remainder(abs_pos - n, self.capacity - n))",
        "slots = torch.remainder(abs_pos, self.capacity)",
    ),
    "angle_f32": (
        rp,
        "rotate_rope_keys",
        "angle = torch.remainder(freqs.double() * shift.double().view(B, 1, 1, 1), 2 * math.pi)",
        "angle = freqs * shift.float().view(B, 1, 1, 1)",
    ),
    "provided_kept": (
        ppx_lm.LMGen,
        "_advance_forced_frame",
        "state.provided[:, :, model_input_position] = False",
        "pass",
    ),
    "per_row_unpinned": (
        engine,
        "step_system_prompts_per_row",
        "lm_gen._finish_system_prompts(prompt_cache.kv_frames(lm_model))",
        "pass",
    ),
    "prompt_no_sine": (
        ppx_lm.LMGen,
        "_collect_system_prompt_embeddings",
        "input_ = self._advance_forced_frame(self._encode_sine_frame(), moshi_tokens, text_token)",
        "input_ = self._advance_forced_frame(self._encode_zero_frame(), moshi_tokens, text_token)",
    ),
}


# [1] ---------------------------------------------------------------------------------------------------------------
def rope64(x: torch.Tensor, pos: torch.Tensor, max_period: float, interleave: bool) -> torch.Tensor:
    """float64 RoPE of ``x [B, H, T, D]`` at ``pos [B, T]`` with the model's (float32) frequencies, angle mod 2 pi."""
    D = x.shape[-1]
    freqs = torch.exp(torch.arange(D // 2, dtype=torch.float32) * (-math.log(max_period) * 2 / D)).double()
    ang = torch.remainder(pos.double()[:, None, :, None] * freqs, 2 * math.pi)
    c, s = torch.cos(ang), torch.sin(ang)
    x = x.double()
    if interleave:
        xr, xi = x[..., 0::2], x[..., 1::2]
        return torch.stack([xr * c - xi * s, xr * s + xi * c], dim=-1).flatten(-2)
    xr, xi = x[..., : D // 2], x[..., D // 2 :]
    return torch.cat([xr * c - xi * s, xr * s + xi * c], dim=-1)


def check_rotation() -> None:
    g = torch.Generator().manual_seed(0)
    B, H, T, D, P = 2, 3, 20, 64, 10000.0
    k = torch.randn(B, H, T, D, generator=g, dtype=torch.float32)
    p0 = torch.arange(T)
    for interleave in (True, False):
        for shift in (0, 1, 77, 2048, 10**7):
            sh = torch.tensor([shift, shift // 2 + 3])
            ref = rope64(k, (p0[None] + sh[:, None]), P, interleave)
            for dtype, tol in ((torch.float32, 2e-6), (torch.bfloat16, None)):
                enc = rope64(k, p0[None].expand(B, -1), P, interleave).to(dtype)  # encoded at p, as the cache holds
                got = rp.rotate_rope_keys(enc, sh, P, interleave)
                assert got.dtype == dtype and got.shape == k.shape
                err = ((got.double() - ref).abs().max() / ref.abs().max()).item()
                lim = tol if tol is not None else 2 * 2**-8  # two bf16 roundings (encode, rotate)
                assert err < lim, f"rotate != RoPE at p + {shift} ({dtype}, interleave={interleave}): rel {err:.2e}"
            # the model's own float32 recompute at p + s, for comparison (loses precision at large positions)
            q = k.clone()
            _, own = rp.apply_rope(q.transpose(1, 2), k.transpose(1, 2), sh, P, interleave, time_before_heads=True)
            own_err = ((own.transpose(1, 2).double() - ref).abs().max() / ref.abs().max()).item()
            print(
                f"[1] interleave={interleave!s:5s} shift {shift:>8}: rotated == float64 RoPE at p + s (bf16 rel "
                f"{err:.1e}); the model's own float32 RoPE recomputed at p + s: rel {own_err:.1e}"
            )


# [2] / [3] ---------------------------------------------------------------------------------------------------------
def build(num_layers: int, context: int, pin_max: int, seed: int = 0) -> tr.StreamingTransformer:
    torch.manual_seed(seed)
    m = tr.StreamingTransformer(
        d_model=64,
        num_heads=4,
        num_layers=num_layers,
        dim_feedforward=128,
        causal=True,
        context=context,
        positional_embedding="rope",
        device="cpu",
        dtype=torch.float64,
    ).eval()
    if pin_max:
        assert tr.enable_kv_prefix_pinning(m, pin_max) == num_layers
    return m


def check_unpinned_equals_ring() -> None:
    B, steps, ctx = 3, 130, 40
    g = torch.Generator().manual_seed(1)
    sched = []
    for t in range(steps):
        ex = torch.ones(B, dtype=torch.bool)
        if t % 7 == 3:
            ex[1] = False
        rs = torch.zeros(B, dtype=torch.bool)
        if t == 70:
            rs[2] = True
        sched.append((torch.randn(B, 1, 64, generator=g), ex, rs))
    outs = []
    for pin_max in (0, 12):
        m, o = build(2, ctx, pin_max), []
        with torch.no_grad(), m.streaming(B):
            cache = m.layers[0].self_attn._streaming_state.kv_cache
            assert isinstance(cache, tr.PinnedRingKVCache) == bool(pin_max), type(cache)
            for x, ex, rs in sched:
                if rs.any():
                    m.reset_streaming(rs)
                m.set_exec_mask(ex)
                o.append(m(x))
        outs.append(torch.cat(o, 1))
    ok = torch.isfinite(outs[0])
    assert torch.equal(ok, torch.isfinite(outs[1])) and torch.equal(outs[0][ok], outs[1][ok]), (
        "PinnedRingKVCache with nothing pinned != RingKVCache"
    )
    print(f"[2] nothing pinned == RingKVCache: {steps} steps, context {ctx}, skips + reset, bit-equal")


def check_pinned_semantics() -> None:
    B, ctx, n, steps = 2, 40, 10, 110
    g = torch.Generator().manual_seed(2)
    xs = torch.randn(B, n + steps, 64, generator=g)
    m = build(1, ctx, 16, seed=3)
    attn = m.layers[0].self_attn
    worst, worst_k = 0.0, 0.0
    with torch.no_grad(), m.streaming(B):
        m(xs[:, :n])  # the prefix in one call, like a prefill
        pc.pin(m, [n] * B)  # a bare transformer is its own (only) temporal stack
        for t in range(steps):
            E = n + t + 1
            y = m(xs[:, E - 1 : E])
            ring = min(E - n, ctx - n)
            ref = m_plain(m, torch.cat([xs[:, :n], xs[:, E - ring : E]], 1))[:, -1:]
            worst = max(worst, (y - ref).abs().max().item())
            cache = attn._streaming_state.kv_cache
            shift = max(E - ctx, 0)
            k_unrot = unrotated_keys(m, xs[:, :n])
            want = rope64(
                k_unrot, torch.arange(n)[None].expand(B, -1) + shift, attn.rope.max_period, attn.rope.interleave
            )
            worst_k = max(worst_k, (cache.cache[0][:, :, :n] - want).abs().max().item())
    # RoPE runs in float32 inside the float64 model: positions differ between the two runs, so ~1e-7 (a bug: O(1))
    assert worst < 1e-6, f"pinned streaming != a forward over [prefix; newest frames]: max abs {worst:.2e}"
    assert worst_k < 1e-6, f"cached prefix keys != RoPE at the shifted positions: max abs {worst_k:.2e}"
    print(
        f"[3] pinned prefix {n}, context {ctx}, {steps} steps ({steps + n - ctx} past the wrap): output == plain "
        f"forward over [prefix; newest] (max abs {worst:.1e}); prefix keys == RoPE at shifted positions "
        f"({worst_k:.1e})"
    )


def m_plain(m: tr.StreamingTransformer, x: torch.Tensor) -> torch.Tensor:
    """A forward of ``m`` outside its streaming state (positions 0..T-1)."""
    saved = {}
    for name, mod in m.named_modules():
        if hasattr(mod, "_streaming_state"):
            saved[name] = mod._streaming_state
            mod._streaming_state = None
    try:
        return m(x)
    finally:
        for name, mod in m.named_modules():
            if name in saved:
                mod._streaming_state = saved[name]


def unrotated_keys(m: tr.StreamingTransformer, x: torch.Tensor) -> torch.Tensor:
    layer = m.layers[0]
    h = layer.norm1(x)
    proj = layer.self_attn.in_projs[0](h)
    B, T, _ = proj.shape
    H = layer.self_attn.num_heads
    return proj.view(B, T, 3, H, -1)[:, :, 1].transpose(1, 2)


# [4] / [5] ---------------------------------------------------------------------------------------------------------
KW = dict(loaders._lm_kwargs)
KW.update(
    dim=64,
    num_heads=4,
    num_layers=2,
    hidden_scale=2.0,
    text_card=100,
    context=120,
    depformer_dim=32,
    depformer_dim_feedforward=64,
    depformer_num_heads=2,
    depformer_num_layers=1,
    dep_q=16,
)
torch.manual_seed(0)
BASE_LM = ppx_lm.LMModel(device="cpu", dtype=torch.float64, **KW).eval()
VOICE = torch.randint(0, 2048, (8, 12), generator=torch.Generator().manual_seed(4))
TEXT = [5, 17, 9, 44, 2, 61, 8]


def make_gen(B: int, cache: pc.PromptCache | None) -> ppx_lm.LMGen:
    lm = copy.deepcopy(BASE_LM)
    gen = ppx_lm.LMGen(
        lm,
        device="cpu",
        use_sampling=False,
        audio_silence_frame_cnt=3,
        sample_rate=24000,
        frame_rate=12.5,
        prompt_cache=cache,
    )
    gen.streaming_forever(B)
    return gen


def snapshot(gen: ppx_lm.LMGen) -> dict:
    out = {}
    st = gen._streaming_state
    out["lmgen.cache"], out["lmgen.provided"], out["offset_cpu"] = st.cache.clone(), st.provided.clone(), st.offset_cpu
    for name, mod in gen.lm_model.transformer.named_modules():
        s = getattr(mod, "_streaming_state", None)
        if isinstance(mod, tr.StreamingMultiheadAttention) and s is not None:
            c = s.kv_cache
            filled = int(c.end_offset.max())
            out[f"{name}.kv"] = c.cache[:, :, :, :filled].clone()
            out[f"{name}.end"], out[f"{name}.offset"] = c.end_offset.clone(), s.offset.clone()
        elif name == "" and s is not None:
            out["transformer.offsets"] = s.offsets.clone()
    return out


def run(gen: ppx_lm.LMGen, B: int, frames: int, voice: str) -> tuple[dict, torch.Tensor]:
    gen.reset_streaming()
    if voice == "codes":
        sp.prime_from_codes(gen, None, VOICE, TEXT)
    else:  # a .pt voice: stored embeddings + token cache
        gen.__dict__.pop("_encode_voice_prompt_frames", None)
        gen.voice_prompt_audio, gen.voice_prompt_embeddings = None, PT_EMB.expand(-1, B, -1, -1)  # as _enter_batch
        gen.voice_prompt_cache = PT_CACHE.expand(B, -1, -1).clone()
        gen.text_prompt_tokens = TEXT
        gen.step_system_prompts(None)
    snap = snapshot(gen)
    g = torch.Generator().manual_seed(5)
    toks = []
    for _ in range(frames):
        user = torch.randint(0, 2048, (B, 8, 1), generator=g)
        out = gen.step(user)
        if out is not None:
            toks.append(out[:, :, 0])
    return snap, torch.stack(toks, -1)


def _pt_voice() -> tuple[torch.Tensor, torch.Tensor]:
    gen = make_gen(1, None)
    with torch.no_grad():
        gen.reset_streaming()
        sp.set_voice_codes(gen, VOICE)
        embs = []
        for codes in gen._encode_voice_prompt_frames(None):
            out = gen.step(
                moshi_tokens=codes,
                text_token=gen.zero_text_code,
                input_tokens=gen._encode_sine_frame(),
                return_embeddings=True,
            )
            if out is not None and isinstance(out, tuple):
                embs.append(out[1])
        return torch.stack(embs, 0), gen._streaming_state.cache[:1].clone()


PT_EMB, PT_CACHE = _pt_voice()


def check_prefill() -> None:
    for voice in ("codes", "pt"):
        for B in (1, 2):
            with torch.no_grad():
                a, ta = run(make_gen(B, None), B, 40, voice)
                b, tb = run(make_gen(B, pc.PromptCache(prefill=True, chunk=7)), B, 40, voice)
            assert a.keys() == b.keys()
            worst = 0.0
            for key in a:
                x, y = a[key], b[key]
                if isinstance(x, int) or x.dtype in (torch.long, torch.bool):
                    assert (x == y) if isinstance(x, int) else torch.equal(x, y), f"prefill != stepped: {key}"
                else:
                    assert x.shape == y.shape, (key, x.shape, y.shape)
                    worst = max(worst, (x - y).abs().max().item())
            assert worst < 1e-9, f"prefill KV != stepped ({voice}, B={B}): max abs {worst:.2e}"
            assert torch.equal(ta, tb), f"greedy tokens after prefill != after stepping ({voice}, B={B})"
            n = a["offset_cpu"]
            print(
                f"[4] prefill == stepped: voice {voice}, B={B}, {n} prompt steps, KV max abs {worst:.1e}, "
                f"{ta.shape[-1]} greedy frames equal"
            )


def check_pinned_lmgen() -> None:
    ctx = KW["context"]
    with torch.no_grad():
        _, a = run(make_gen(1, None), 1, 60, "codes")
        pinned = make_gen(1, pc.PromptCache(pin=True, max_pinned_frames=40))
        b_snap, b = run(pinned, 1, 60, "codes")
        (n,) = pinned.system_prompt_frames
        assert 0 < n <= 40 and n == b_snap["offset_cpu"] - 1, (n, b_snap["offset_cpu"])
        assert torch.equal(a, b), "pinned != unpinned inside the context"
        print(f"[5] pinned ({n} prompt frames) == unpinned inside context {ctx}: 60 greedy frames equal")
        layers = [m for m in pinned.lm_model.transformer.modules() if isinstance(m, tr.StreamingMultiheadAttention)]
        snaps = [m._streaming_state.kv_cache.pinned_keys[:, :, :n].clone() for m in layers]
        pinned.reset_streaming()
        sp.prime_from_codes(pinned, None, VOICE, TEXT)
        g = torch.Generator().manual_seed(6)
        T = 2 * ctx + 17
        for _ in range(T):
            out = pinned.step(torch.randint(0, 2048, (1, 8, 1), generator=g))
            assert out is None or torch.isfinite(out.float()).all()
        E = n + T
        for m, snap in zip(layers, snaps):
            c = m._streaming_state.kv_cache
            assert int(c.end_offset[0]) == E and int(c.pinned_n[0]) == n
            want = rp.rotate_rope_keys(snap, torch.tensor([E - ctx]), m.rope.max_period, m.rope.interleave)
            assert torch.equal(c.cache[0][:, :, :n], want), "prefix keys != the snapshot rotated by the shift"
            ref = rope64(
                rope64(snap, -torch.arange(n)[None], m.rope.max_period, m.rope.interleave),
                torch.arange(n)[None] + E - ctx,
                m.rope.max_period,
                m.rope.interleave,
            )
            err = (c.cache[0][:, :, :n] - ref).abs().max().item()
            assert err < 1e-6, f"prefix keys != RoPE at the shifted positions: {err:.2e}"
        print(
            f"[5] {T} frames past a {n}-frame pin (context {ctx}, shift {E - ctx}): runs; every layer's prefix keys "
            "== snapshot rotated == RoPE at the shifted positions"
        )


def check_per_row_pinned() -> None:
    """Per-lane roles (``engine.step_system_prompts_per_row``): each lane pins its own prompt and, past the context,
    gives the tokens of a B=1 pinned run with that role."""
    ctx, roles, T = KW["context"], [TEXT, TEXT[:3]], 2 * KW["context"] + 9
    cache = pc.PromptCache(pin=True, max_pinned_frames=40)
    g = torch.Generator().manual_seed(7)
    user = torch.randint(0, 2048, (2, 8, T), generator=g)

    def steps(gen: ppx_lm.LMGen, u: torch.Tensor) -> torch.Tensor:
        out = [gen.step(u[:, :, t : t + 1]) for t in range(T)]
        return torch.stack([o[:, :, 0] for o in out if o is not None], -1)

    with torch.no_grad():
        gen = make_gen(2, cache)
        gen.reset_streaming()
        sp.set_voice_codes(gen, VOICE)
        engine.step_system_prompts_per_row(gen, None, roles, 2)
        frames = gen.system_prompt_frames
        assert len(frames) == 2, f"one pinned prompt length per lane expected: {frames}"
        assert frames[0] - frames[1] == len(roles[0]) - len(roles[1]) > 0, frames
        lanes = steps(gen, user)
        for b, role in enumerate(roles):
            one = make_gen(1, cache)
            one.reset_streaming()
            sp.prime_from_codes(one, None, VOICE, role)
            assert one.system_prompt_frames == [frames[b]], (one.system_prompt_frames, frames)
            assert torch.equal(steps(one, user[b : b + 1])[0], lanes[b]), f"lane {b} != its B=1 pinned run"
    print(f"[6] per-lane roles: lanes pin {frames} frames; {T} frames (past context {ctx}) == each lane's B=1 run")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=sorted(MUTANTS))
    args = p.parse_args()
    with contextlib.ExitStack() as stack:
        if args.mutant:
            stack.enter_context(source_mutant(*MUTANTS[args.mutant]))
            print(f"MUTANT {args.mutant}: the guard must fail")
        check_rotation()
        check_unpinned_equals_ring()
        check_pinned_semantics()
        check_prefill()
        check_pinned_lmgen()
        check_per_row_pinned()
    print("PASS")


if __name__ == "__main__":
    main()
