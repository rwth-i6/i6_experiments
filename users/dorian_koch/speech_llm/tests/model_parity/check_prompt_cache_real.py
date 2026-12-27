"""Guard: system-prompt prefill and KV pinning on the REAL PersonaPlex (bf16, GPU, CUDA graphs), through the live
path (``PersonaPlexDuplex`` session: the live default voice ``wav:`` + role, then user frames), at the live
context 2048. The exactness proofs are ``check_prompt_cache.py`` (tiny float64 models); this one checks that the
real model, its kernels and the graphs agree.

  [a] prefill vs stepped prompt, plain ``RingKVCache``: every layer's KV of the prompt (rel max error, bf16),
      offsets and token buffers equal; prompt load time stepped vs prefill (median of 3); greedy text agreement
      over 300 frames (reported: bf16 rounding differs, so tokens may part later).
  [b] pinned vs plain ring cache, both prefilled, greedy, 300 frames (inside the context): text ids and audio
      bit-identical. Then 2048 + 300 frames pinned: runs, and every layer's prefix keys == the keys right after
      the pin rotated by the shift (float64 reference, within one bf16 rounding); a second session with another
      role re-pins (graph replays with the new prefix length).
  --mutant NAME: a one-line change of the live code (``MUTANTS``); the guard must FAIL.

GPU test node, ~6 min (model load ~2 min), from the setup root:
    ./hpc-run.py python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --testnode \\
        --only check_prompt_cache_real
"""

import argparse
import contextlib
import math
import os
import statistics
import sys
import time
from collections.abc import Callable
from typing import NamedTuple

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _guardlib

import numpy as np  # noqa: E402
import torch  # noqa: E402

from _guardlib import source_mutant  # noqa: E402
from speech_llm.full_duplex.common.live.server import DEFAULT_TEXT_PROMPT  # noqa: E402
from speech_llm.full_duplex.common.moshi_lib.models.prompt_cache import PromptCache  # noqa: E402
from speech_llm.full_duplex.common.moshi_lib.modules import transformer as tr  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex import engine  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.duplex import PersonaPlexDuplex  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.live import DEFAULT_REPO, default_voice  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm  # noqa: E402

assert torch.cuda.is_available(), "check_prompt_cache_real needs a GPU"
CTX, PIN_MAX, SHORT = 2048, 512, 300
MUTANTS = {
    "no_shift": (
        tr.PinnedRingKVCache,
        "complete",
        "shift = torch.clamp(end - self.capacity, min=0)",
        "shift = torch.zeros_like(end)",
    ),
    "provided_kept": (
        ppx_lm.LMGen,
        "_advance_forced_frame",
        "state.provided[:, :, model_input_position] = False",
        "pass",
    ),
}


def attentions(model: engine.PersonaPlexModel) -> list[tr.StreamingMultiheadAttention]:
    return [m for m in model.lm_gen.lm_model.transformer.modules() if isinstance(m, tr.StreamingMultiheadAttention)]


def set_pinning(model: engine.PersonaPlexModel, on: bool) -> None:
    """Pinned caches (``kv_pin_max``) or plain ``RingKVCache`` from the next streaming scope on (re-opened here)."""
    for m in attentions(model):
        m.kv_pin_max = PIN_MAX if on else 0
    engine._reopen_streaming(model, 1)
    kind = tr.PinnedRingKVCache if on else tr.RingKVCache
    assert all(type(m._streaming_state.kv_cache) is kind for m in attentions(model))


def user_audio(frames: int, fs: int) -> np.ndarray:
    import sphn

    wav = f"{os.environ['SPEECH_LLM_VOICE_BANK']}/previews/jre03.wav"
    pcm, sr = sphn.read(wav)
    pcm = sphn.resample(pcm, src_sample_rate=sr, dst_sample_rate=24000)[0]
    return np.resize(pcm.astype(np.float32), frames * fs).reshape(frames, fs)  # looped


def snapshot(model: engine.PersonaPlexModel) -> dict:
    st = model.lm_gen._streaming_state
    out = {"lmgen.cache": st.cache.clone(), "lmgen.provided": st.provided.clone(), "offset_cpu": st.offset_cpu}
    for i, m in enumerate(attentions(model)):
        c, s = m._streaming_state.kv_cache, m._streaming_state
        filled = int(c.end_offset.max())
        out[f"kv{i}"] = c.cache[:, :, :, :filled].clone()
        out[f"end{i}"], out[f"offset{i}"] = c.end_offset.clone(), s.offset.clone()
    return out


class Conversation(NamedTuple):
    prompt_s: float  # seconds in step_system_prompts
    text_ids: np.ndarray  # [frames]
    audio: np.ndarray  # [samples]


def session(
    adapter: PersonaPlexDuplex,
    cache: PromptCache | None,
    pcm: np.ndarray,
    role: str = DEFAULT_TEXT_PROMPT,
    on_start: Callable[[], object] | None = None,
) -> Conversation:
    """One conversation: the prompt, then ``len(pcm)`` user frames (``pcm`` ``[frames, frame_samples]``);
    ``on_start`` runs right after the prompt."""
    gen = adapter.model.lm_gen
    gen.prompt_cache = cache
    took = []

    def timed(mimi: object) -> None:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        type(gen).step_system_prompts(gen, mimi)
        torch.cuda.synchronize()
        took.append(time.perf_counter() - t0)

    s = adapter.open(1)
    gen.step_system_prompts = timed  # what prime_from_codes calls
    try:
        s.start(default_voice(), role)
    finally:
        del gen.step_system_prompts
    (dt,) = took
    if on_start is not None:
        on_start()
    ids, audio = [], []
    for frame in pcm:
        f = s.step(frame[None])
        ids.append(f.text_ids[0])
        audio.append(f.audio[0])
    return Conversation(dt, np.concatenate(ids), np.concatenate(audio))


def check_prefill(adapter: PersonaPlexDuplex, pcm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model = adapter.model
    set_pinning(model, False)
    stepped = PromptCache(prefill=False)  # not None: still records system_prompt_frames
    prefill = PromptCache(prefill=True)
    snaps = {}
    times = {"stepped": [], "prefill": []}
    for name, cache in (("stepped", stepped), ("prefill", prefill)) * 3:
        dt, *_ = session(adapter, cache, pcm[:1], on_start=lambda n=name: snaps.setdefault(n, snapshot(model)))
        times[name].append(dt)
    a, b = snaps["stepped"], snaps["prefill"]
    assert a.keys() == b.keys()
    worst = 0.0
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, int) or x.dtype in (torch.long, torch.bool):
            assert (x == y) if isinstance(x, int) else torch.equal(x, y), f"prefill != stepped: {key}"
        else:
            assert x.shape == y.shape, (key, x.shape, y.shape)
            worst = max(worst, ((x.float() - y.float()).abs().max() / x.float().abs().max()).item())
    # bf16: one rounding is 2^-8 relative; a batched GEMM rounds differently from per-frame ones in every layer
    assert worst < 0.05, f"prefill KV != stepped KV: rel max {worst:.3f}"
    (n,) = model.lm_gen.system_prompt_frames
    ts, tp = statistics.median(times["stepped"]), statistics.median(times["prefill"])
    print(f"[a] {n} prompt frames: KV rel max err {worst:.2e}, offsets + token buffers equal")
    print(
        f"[a] prompt load (step_system_prompts, {n} frames): stepped {ts * 1000:.0f} ms, prefill {tp * 1000:.0f} ms "
        f"({ts / tp:.1f}x); all: {[round(t * 1000) for t in times['stepped']]} / "
        f"{[round(t * 1000) for t in times['prefill']]} ms"
    )
    _, ids_s, _ = session(adapter, stepped, pcm[:SHORT])
    t0 = time.perf_counter()
    _, ids_p, aud_p = session(adapter, prefill, pcm[:SHORT])
    ms = (time.perf_counter() - t0) / SHORT * 1000
    print(f"[a] plain ring cache, warm: {ms:.1f} ms/frame (prefill + {SHORT} frames)")
    agree = float((ids_s == ids_p).mean())
    first = int(np.argmax(ids_s != ids_p)) if agree < 1 else None
    print(f"[a] greedy text ids, stepped vs prefilled prompt, {SHORT} frames: {agree:.1%} equal (first diff: {first})")
    return ids_p, aud_p


def check_pinning(adapter: PersonaPlexDuplex, pcm: np.ndarray, ref_ids: np.ndarray, ref_audio: np.ndarray) -> None:
    model = adapter.model
    set_pinning(model, True)
    cache = PromptCache(prefill=True, pin=True, max_pinned_frames=PIN_MAX)
    session(adapter, cache, pcm[:SHORT])  # graph capture after the re-open: the timed run below is warm
    t0 = time.perf_counter()
    _, ids, audio = session(adapter, cache, pcm[:SHORT])
    t_pin = time.perf_counter() - t0
    (n,) = model.lm_gen.system_prompt_frames
    assert np.array_equal(ids, ref_ids) and np.array_equal(audio, ref_audio), (
        f"pinned != plain ring inside the context: text {(ids == ref_ids).mean():.1%} equal"
    )
    print(
        f"[b] pinned ({n} prompt frames) == plain ring cache, {SHORT} frames inside context {CTX}: text and audio "
        f"bit-identical; warm: {t_pin / SHORT * 1000:.1f} ms/frame (prefill + {SHORT} frames)"
    )

    snaps = []
    long_frames = CTX + SHORT
    t0 = time.perf_counter()
    session(
        adapter,
        cache,
        pcm[:long_frames],
        on_start=lambda: snaps.extend(
            m._streaming_state.kv_cache.pinned_keys[:, :, :n].clone() for m in attentions(model)
        ),
    )
    dt = time.perf_counter() - t0
    worst, E = 0.0, 0
    for m, snap in zip(attentions(model), snaps):
        c = m._streaming_state.kv_cache
        E = int(c.end_offset[0])
        assert int(c.pinned_n[0]) == n
        D = snap.shape[-1]
        freqs = torch.exp(
            torch.arange(D // 2, device=snap.device, dtype=torch.float32) * (-math.log(m.rope.max_period) * 2 / D)
        ).double()
        ang = torch.remainder(freqs * (E - CTX), 2 * math.pi)
        x = snap.double().view(*snap.shape[:-1], D // 2, 2)  # interleaved (PersonaPlex's RoPE)
        assert m.rope.interleave
        xr, xi = x[..., 0], x[..., 1]
        want = torch.stack([xr * ang.cos() - xi * ang.sin(), xr * ang.sin() + xi * ang.cos()], -1).view(snap.shape)
        got = c.cache[0][:, :, :n].double()
        worst = max(worst, ((got - want).abs() / want.abs().clamp_min(1e-2)).max().item())
    assert E > CTX, E
    assert worst <= 2**-8, f"prefix keys != the post-pin keys rotated by {E - CTX}: rel {worst:.2e}"
    print(
        f"[b] {long_frames} frames pinned ({E} KV frames, shift {E - CTX}): runs ({dt / long_frames * 1000:.1f} "
        f"ms/frame); every layer's prefix keys == post-pin keys rotated (rel max {worst:.1e} <= one bf16 rounding)"
    )

    session(adapter, cache, pcm[:5], role="You are a helpful assistant. Keep your answers short.")
    (n2,) = model.lm_gen.system_prompt_frames
    pinned = {int(m._streaming_state.kv_cache.pinned_n[0]) for m in attentions(model)}
    assert n2 != n and pinned == {n2}, (n, n2, pinned)
    print(f"[b] second session, another role: re-pinned {n2} frames (was {n})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=sorted(MUTANTS))
    args = p.parse_args()
    t0 = time.perf_counter()
    model = engine.PersonaPlexModel(
        DEFAULT_REPO, greedy=True, context=CTX, prompt_cache=PromptCache(pin=True, max_pinned_frames=PIN_MAX)
    )
    adapter = PersonaPlexDuplex(
        model,
        hf_repo=DEFAULT_REPO,
        voice_prompt_dir=engine.resolve_voice_dir(DEFAULT_REPO),
        jre_voices={},
        voice_index=None,
    )
    print(f"model loaded in {time.perf_counter() - t0:.0f} s")
    pcm = user_audio(CTX + SHORT, model.frame_size)
    with contextlib.ExitStack() as stack:
        if args.mutant:
            stack.enter_context(source_mutant(*MUTANTS[args.mutant]))
            print(f"MUTANT {args.mutant}: the guard must fail")
        ids, audio = check_prefill(adapter, pcm)
        check_pinning(adapter, pcm, ids, audio)
    print(f"PASS ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
