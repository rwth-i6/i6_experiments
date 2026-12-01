"""Guard: the live PersonaPlex core conditions on voice AUDIO by default (user decision 2026-12-01: voices from Mimi
codes of a clip, never PersonaPlex's stored ``.pt`` embeddings).

Through the REAL ``personaplex.live.build_live_core`` (its ``PersonaPlexModel`` swapped for the tiny random LM of
``rl.tests.check_ppx_rollout_parity``, float64 CPU, with a recording stub Mimi) and the real ``SessionCore`` /
``PersonaPlexDuplex`` / ``LiveServer._resolve_voice``:

  1. the default voice is ``wav:<file>``, the file exists and is byte-identical to a clip of the RL self-play voice
     pool (``output/rl_selfplay/voices`` ``clip_flac``);
  2. a session on the default voice primes the LM from CODES (``prime_from_codes``), those codes are the clip's
     encode (``persona_voice_codes.encode_voice_file`` on a fresh Mimi), no ``.pt`` embedding is loaded, and the
     session record says how many frames were encoded;
  3. the encode is single-pass and one frame per Mimi call (every ``encode`` call during the voice prompt gets
     ``[1, 1, frame]``): never the multi-frame streaming encode (CLAUDE.md trap);
  4. the server resolves ``wav:`` (record: file + digest) and refuses a missing file;
  5. with the REAL Mimi (CPU): the default clip re-encoded == the pool's stored codes on most frames (the pool's codes
     were encoded from the float clip, the file is its 16-bit FLAC);
  6. CAN FAIL: mutant ``pt_default`` (the default back to NATF2.pt) fails 1 and 2; mutant ``chunked_encode`` (the
     clip encoded in one multi-frame streaming call) fails 3.

moshi_family venv, CPU, ~1 min, from the setup root::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \\
        PYTHONPATH=recipe/speech_llm/full_duplex:recipe python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_live_voice_audio.py'
"""

import asyncio
import contextlib
import os
import sys
import tempfile
import types

import numpy as np
import torch

from moshi_family import persona_voice_codes as pvc
from moshi_family.live import server as ls
from moshi_family.personaplex import engine
from moshi_family.personaplex import live as pl
from moshi_family.personaplex import selfplay as sp
from moshi_family.rl.tests import check_ppx_rollout_parity as tiny

POOL = "output/rl_selfplay/voices"
FAILS: list[str] = []
_real_encode = pvc.encode_voice_file  # before any mutant patches the module


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class RecMimi(tiny.StubMimi):
    """The parity guard's stub Mimi with a streaming context and a log of every ``encode`` input shape."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self._device_anchor = torch.nn.Parameter(torch.zeros(1))  # encode_from_sphn reads the device off a parameter

    def encode(self, x):
        self.calls.append(tuple(x.shape))
        return super().encode(x)

    @contextlib.contextmanager
    def streaming(self, b):
        self._streaming_state = types.SimpleNamespace(batch_size=b)
        try:
            yield
        finally:
            self._streaming_state = None

    def streaming_forever(self, b):
        self._streaming_state = types.SimpleNamespace(batch_size=b)


@contextlib.contextmanager
def patched(obj, name, value):
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def build_core(td: str):
    """``build_live_core`` with the tiny model (and a recording Mimi that streams at batch 1, as the live one)."""
    m = tiny.make_model(greedy=True)
    m.mimi, m.other_mimi = RecMimi(), RecMimi()
    m.mimi.streaming_forever(1)
    m.hf_repo = "tiny"
    args = types.SimpleNamespace(hf_repo="tiny", overlay=None, lora_rank=None, lora_scaling=2.0, temp_text=0.7,
                                 temp_audio=0.8, voice_prompt_dir=None)  # fmt: skip
    with patched(engine, "PersonaPlexModel", lambda *a, **k: m), patched(engine, "resolve_voice_dir", lambda *a: td):
        return pl.build_live_core(args, jre_voices={}, voice_index=None), m


def session(core, m, voice):
    """One session start on ``voice``: -> (the codes prime_from_codes got or None, Mimi encode shapes, info)."""
    got = {}
    orig = sp.prime_from_codes

    def prime(lm_gen, mimi, codes, text_ids):
        got["codes"] = np.asarray(codes)
        return orig(lm_gen, mimi, codes, text_ids)

    m.mimi.calls.clear()
    try:
        with patched(sp, "prime_from_codes", prime), contextlib.redirect_stdout(open(os.devnull, "w")):
            core.begin_sync(voice, "You enjoy having a good conversation.")
    except Exception as e:  # noqa: BLE001  (a mutant may not get this far)
        return None, list(m.mimi.calls), {"error": f"{type(e).__name__}: {e}"}
    return got.get("codes"), list(m.mimi.calls), dict(core.session_info)


def pool_clips() -> dict:
    from datasets import load_from_disk

    ds = load_from_disk(POOL).select_columns(["label", "codes", "clip_flac"])
    return {bytes(r["clip_flac"]): (r["label"], np.asarray(r["codes"], np.int64).reshape(8, -1)) for r in ds}


def run_checks(mutant=None) -> dict:
    """Checks 1-3 on the default voice (``mutant``: pt_default / chunked_encode). -> name -> ok."""
    out = {}
    ctx = contextlib.ExitStack()
    if mutant == "pt_default":
        ctx.enter_context(patched(pl, "DEFAULT_VOICE", "NATF2.pt"))
    if mutant == "chunked_encode":  # the whole clip in ONE streaming encode call (the trap)
        def chunked(mimi, path, voice_sec=4.0):
            import soundfile as sf

            pcm, sr = sf.read(path, dtype="float32", always_2d=True)
            x = torch.as_tensor(pcm.mean(1)[: round(voice_sec * sr)])[None, None]
            return mimi.encode(x)[0].numpy()

        ctx.enter_context(patched(pvc, "encode_voice_file", chunked))
    with ctx, tempfile.TemporaryDirectory() as td:
        core, m = build_core(td)
        voice = core.default_voice
        path = voice[4:] if voice and voice.startswith("wav:") else None
        out["1 default voice is an audio file"] = bool(path) and os.path.isfile(path)
        codes, calls, info = session(core, m, voice)
        ref = None
        if path and os.path.isfile(path):  # the clip's encode on a fresh (not yet streaming) Mimi, unpatched
            ref = np.asarray(_real_encode(RecMimi(), path), np.int64)
        out["2 primed from codes == the clip's encode"] = (
            codes is not None and ref is not None and np.array_equal(codes, ref)
        )
        out["2 no .pt embedding loaded"] = m.lm_gen.voice_prompt_embeddings is None
        out["2 record: encoded frames"] = info.get("voice_encoded_frames") == (None if ref is None else ref.shape[1])
        fs = int(tiny.SR / tiny.FR)
        out["3 encode: one frame per Mimi call"] = bool(calls) and all(c == (1, 1, fs) for c in calls)
        out["_detail"] = f"voice {voice!r}, {len(calls)} encode calls {sorted(set(calls))[:3]}, info {info}"
    return out


async def resolve(core, voice):
    closed = []

    class WS:
        async def close(self, message=b""):
            closed.append(message)

    r = await ls.LiveServer._resolve_voice(types.SimpleNamespace(core=core), WS(), voice)
    return r, closed


def check_server():
    with tempfile.TemporaryDirectory() as td:
        core, _ = build_core(td)
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            r, _ = asyncio.run(resolve(core, core.default_voice))
            r_bad, closed_bad = asyncio.run(resolve(core, "wav:/nonexistent/clip.wav"))
    info = (r or (None, None, {}))[2] or {}
    check(r is not None and info.get("pool") == "wav" and len(info.get("sha256", "")) == 12,
          f"4 server: wav: resolved, record names the file + digest ({info.get('path')})")  # fmt: skip
    check(r_bad is None and closed_bad, "4 server: a missing wav: file is refused")


def check_real_mimi(path: str, stored: np.ndarray):
    from huggingface_hub import hf_hub_download

    from moshi_family.personaplex.models import loaders

    torch.set_default_dtype(torch.float32)
    mimi = loaders.get_mimi(hf_hub_download(pl.DEFAULT_REPO, loaders.MIMI_NAME), "cpu")
    codes = np.asarray(_real_encode(mimi, path), np.int64)
    eq = float((codes == stored).mean()) if codes.shape == stored.shape else 0.0
    eq0 = float((codes[0] == stored[0]).mean()) if codes.shape == stored.shape else 0.0
    check(codes.shape == stored.shape and eq0 >= 0.9,
          f"5 real Mimi: re-encoded clip vs the pool's codes: all tokens {eq:.3f}, codebook 0 {eq0:.3f} "
          f"({codes.shape[1]} frames)")  # fmt: skip


def main() -> int:
    res = run_checks()
    for k, v in res.items():
        if not k.startswith("_"):
            check(v, k)
    print("   ", res["_detail"])
    path = pl.DEFAULT_VOICE[4:]
    clips = pool_clips()
    with open(path, "rb") as f:
        hit = clips.get(f.read())
    check(hit is not None, f"1 the default clip is a clip of the self-play voice pool ({hit[0] if hit else None})")
    check_server()
    for mutant, must_fail in (("pt_default", ("1 default voice is an audio file", "2 primed from codes == the clip's encode")),
                              ("chunked_encode", ("3 encode: one frame per Mimi call",))):  # fmt: skip
        r = run_checks(mutant)
        failed = [k for k in must_fail if not r[k]]
        check(len(failed) == len(must_fail), f"6 mutant {mutant} fails {list(must_fail)} ({r['_detail']})")
    if hit is not None:
        check_real_mimi(path, hit[1])
    if FAILS:
        print("\nFAILED:\n  " + "\n  ".join(FAILS))
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
