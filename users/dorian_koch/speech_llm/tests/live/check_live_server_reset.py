"""Guard: the live-mic server starts every conversation from a fresh model (no state carried over).

The server keeps ONE model loaded and serves conversation after conversation. PersonaPlex's LM is
streaming-detached from its LMGen, so a reset that does not reach it silently continues the previous
conversation's KV cache and positions (the 2026-08-01 -> 09-22 reset bug, check_ppx_reset.py).
This drives the server's own session code: a session of ``personaplex.duplex.PersonaPlexDuplex`` (the live core,
``live.cores.SessionCore``, is one lane of it: ``begin_sync`` = ``open(1).start(voice, prompt)``) + ``step_codes``,
on a tiny random PersonaPlex LM (real LMModel + LMGen, greedy, float64):

  1. SECOND SESSION == FRESH. Session 1 (prompt A, 30 frames of codes), then session 2 (prompt B, other
     codes) on the same core must equal session 2 on a freshly built core, token for token.
  2. THE PROMPT IS IN. Two sessions with different role prompts and the same input differ.
  3. CAN FAIL. A session whose start does not reset the LM (``lm_gen.reset_streaming()``) must violate check 1.
  4. JRE VOICE == SELF-PLAY PRIMING. A ``jre:<id>`` session on the core equals ``selfplay.prime_from_codes``
     with the same stored codes and encoded prompt followed by the same steps, token for token.
  5. NO VOICE LEAK. JRE -> no voice -> JRE on one core: the middle session equals a fresh no-voice session
     (``prime_from_codes`` overrides the voice source on the instance; ``forget_stored_codes`` must undo
     it) and the last equals a fresh JRE session. CAN FAIL: an adapter that keeps the override violates it.

moshi_family venv, CPU, seconds (no checkpoint download):
    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && \
        PYTHONPATH=recipe \
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/live/check_live_server_reset.py'
"""

import contextlib
import copy
import os
import sys
import types

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))

import numpy as np
import torch

from speech_llm.full_duplex.internal_models.personaplex.duplex import PersonaPlexDuplex
from speech_llm.full_duplex.internal_models.personaplex.models import loaders
from speech_llm.full_duplex.internal_models.personaplex.models.lm import LMGen, LMModel

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
KW = dict(loaders._lm_kwargs)
KW.update(
    dim=64,
    num_heads=4,
    num_layers=2,
    hidden_scale=2.0,
    text_card=100,
    context=256,
    depformer_dim=32,
    depformer_dim_feedforward=64,
    depformer_num_heads=2,
    depformer_num_layers=1,
    dep_q=16,
)
BASE_LM = LMModel(device="cpu", dtype=torch.float64, **KW).eval()
# At the default init the tiny model's output barely depends on its history (measured: a different
# role prompt, or no reset at all, changed no token), which would make checks 1-3 vacuous. Scaling the
# matrices x3 makes attention sharp enough that history matters (a different prompt changes ~96%
# of the generated tokens).
with torch.no_grad():
    for _name, _p in BASE_LM.named_parameters():
        if _p.dim() >= 2 and "emb" not in _name:
            _p.mul_(3.0)


class _NoMimi:
    _streaming_state = None

    def reset_streaming(self):
        pass

    def streaming_forever(self, _b):
        pass


class _Tok:
    """Stand-in tokenizer: characters -> ids inside the tiny model's text card."""

    def encode(self, text):
        return [4 + (ord(c) % 90) for c in text]


JRE = {
    "v0": np.random.default_rng(7).integers(0, 2048, size=(8, 20)),
    "v1": np.random.default_rng(8).integers(0, 2048, size=(8, 20)),
}


class _KeepsOverride(PersonaPlexDuplex):
    """The failure mode: a session after a JRE one keeps the stored-codes voice source."""

    def forget_stored_codes(self):
        pass


def make_core(cls=PersonaPlexDuplex, reset=True):
    """The adapter on a tiny model. ``reset=False``: the failure mode, a session start that does not reset the LM."""
    g = LMGen(
        copy.deepcopy(BASE_LM),
        device="cpu",
        use_sampling=False,
        audio_silence_frame_cnt=6,
        sample_rate=24000,
        frame_rate=12.5,
    )
    g.streaming_forever(1)
    if not reset:
        g.reset_streaming = lambda *a, **k: None
    model = types.SimpleNamespace(
        lm_gen=g,
        mimi=_NoMimi(),
        other_mimi=_NoMimi(),
        text_tokenizer=_Tok(),
        sample_rate=24000,
        device=torch.device("cpu"),
        # the engine's ``set_voice`` (a file voice); stored-codes voices never reach it. A no-op here: an adapter that
        # keeps the stored-codes source (``_KeepsOverride``) then reaches it and must fail on its outputs, not on a
        # missing attribute
        set_voice=lambda _path: None,
    )
    return cls(model, jre_voices=JRE)


def make_no_reset():
    return make_core(reset=False)


def codes(seed, n=30):
    return torch.as_tensor(np.random.default_rng(seed).integers(0, 2048, size=(1, 8, n)))


def step_codes(step, c):
    """Feed codes ``[1, 8, T]`` one frame at a time; the model's output token frames."""
    out = [step(c[:, :, k : k + 1]) for k in range(c.shape[-1])]
    return [o for o in out if o is not None]


def session(core, prompt, seed, voice=None):
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        s = core.open(1)
        s.start(voice, prompt)
        out = step_codes(s.step_codes, codes(seed))
    return torch.cat(out, dim=-1).numpy()


def second_equals_fresh(make) -> bool:
    fresh = session(make(), "You are a pirate.", 2)
    core = make()
    session(core, "You enjoy having a good conversation.", 1)
    second = session(core, "You are a pirate.", 2)
    return fresh.shape == second.shape and np.array_equal(fresh, second)


def main():
    assert second_equals_fresh(make_core), "a second session differs from a fresh core: state leaked across sessions"
    print("[ok] 1 second session on the same core == the same session on a fresh core")

    a = session(make_core(), "You are a pirate.", 3)
    b = session(make_core(), "You are a nurse on a night shift.", 3)
    # rows 0..8 = the model's own text + audio (rows 9.. echo the user codes it was given)
    assert not np.array_equal(a[:, :9], b[:, :9]), "the role prompt had no effect on the output"
    print("[ok] 2 different role prompts give different outputs (the prompt reaches the model)")

    assert not second_equals_fresh(make_no_reset), "check 1 cannot fail: it passes without the reset"
    print("[ok] 3 without lm_gen.reset_streaming() check 1 fails (the guard can fail)")

    from speech_llm.full_duplex.internal_models.personaplex.components import encode_system_prompt
    from speech_llm.full_duplex.internal_models.personaplex.selfplay import prime_from_codes

    live = session(make_core(), "You are a pirate.", 4, voice="jre:v0")
    ref = make_core().model
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        ref.lm_gen.reset_streaming()
        prime_from_codes(
            ref.lm_gen, ref.mimi, JRE["v0"], encode_system_prompt(ref.text_tokenizer, "You are a pirate.") or []
        )
        manual = torch.cat(step_codes(ref.lm_gen.step, codes(4)), dim=-1).numpy()
    assert np.array_equal(live, manual), "a jre: session differs from self-play's prime_from_codes"
    other = session(make_core(), "You are a pirate.", 4, voice="jre:v1")
    assert not np.array_equal(live[:, :9], other[:, :9]), "the JRE voice had no effect on the output"
    print("[ok] 4 a jre: session == prime_from_codes + the same steps (and the voice matters)")

    def leak_free(cls) -> bool:
        core = make_core(cls)
        session(core, "You enjoy having a good conversation.", 5, voice="jre:v0")
        mid = session(core, "You are a pirate.", 6)
        last = session(core, "You are a nurse on a night shift.", 7, voice="jre:v1")
        fresh_mid = session(make_core(cls), "You are a pirate.", 6)
        fresh_last = session(make_core(cls), "You are a nurse on a night shift.", 7, voice="jre:v1")
        return np.array_equal(mid, fresh_mid) and np.array_equal(last, fresh_last)

    assert leak_free(PersonaPlexDuplex), "a session after a JRE voice differs from a fresh one: the voice leaked"
    assert not leak_free(_KeepsOverride), "check 5 passes with the override kept: it cannot fail"
    print("[ok] 5 JRE -> no voice -> JRE == fresh sessions; an adapter that keeps the override fails (can fail)")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
