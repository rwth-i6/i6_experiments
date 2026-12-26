"""Guard: PersonaPlex self-play (``internal_models.personaplex.selfplay``) -- prompt parity and the cross-feed.

  1. PRIME PARITY. ``prime_from_codes`` drives the real ``LMGen.step_system_prompts`` with the voice
     given as stored codes; the frames it hands ``step()`` must equal ``train_data.system_prompt_prefix``
     from frame 1 on, and training's frame 0 must be the initial token (a reversed voice must NOT
     match). Then (2026-09-22) what the MODEL SEES, at every position: a tiny real LMModel records
     its transformer input under ``forward_train`` (prefix + teacher-forced dialogue) and under
     ``LMGen`` (``prime_from_codes`` + the same dialogue step by step). Training positions 1.. must
     equal inference's inputs exactly, incl. positions 1-2, where ``prepare_step_input`` substitutes
     the initial token for frame 0 (all rows at offset 0, the delayed codebooks at offset 1). The
     pre-fix prefix (frame 0 = the first voice frame) must fail exactly there.
  2. CROSS-FEED. With two recording stand-in models (real ``converse``): each side's input at frame t
     is the OTHER side's output of frame t-1, silence codes until the other has produced output, and
     a side's own output is never fed back to itself. Outputs are collected per side in order.
  3. BATCHED == B=1. A tiny random PersonaPlex LM (real LMModel + LMGen, greedy, float64): three
     conversations whose prompts differ in length across rows go through ``converse_batched`` at
     once, and every row must equal its own B=1 ``converse`` run token for token -- rows still in
     their prompt are forced, rows past it keep their own output. With the per-row forcing switched
     off the comparison must FAIL.
  4. SMALL CONTEXT. The same weights built with a context just large enough for the frames stepped
     give exactly the full-context output (the context sizes only the KV cache and the attention
     window); a context smaller than that is refused, not silently wrapped.
  5. UNEVEN PROMPTS. One conversation whose two sides have prompts of different length (the seam's loop,
     ``duplex.selfplay.selfplay_native``): the side past its prompt first hears silence until its partner is past
     its own, then the partner's previous-step frame. Passing a side's prompt frames on must FAIL.
  6. FRAME ALIGNMENT (2026-12-07). What each side's backbone reads as its USER rows, column by column, against the
     partner's AGENT rows: the default exchange hears the partner exactly 2 frames late (column c holds the partner's
     column c - 2: its output frame is complete one step after it is sampled and is heard at the next step);
     ``aligned=True`` (``PersonaPlexExchangeSession``) hears it at lag 0 (the training layout), silence on the
     partner's prompt frames. Writing the heard column one column late must FAIL.

moshi_family venv, CPU, seconds (no checkpoint download):
    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_persona_selfplay.py'
"""

import contextlib
import os
import sys
import types

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))

import numpy as np
import torch

from speech_llm.full_duplex.internal_models.personaplex.models.lm import SILENCE_TOKENS, SINE_TOKENS, LMGen
from speech_llm.full_duplex.internal_models.personaplex.selfplay import converse, prime_from_codes
from speech_llm.full_duplex.internal_models.personaplex.train_data import system_prompt_prefix

N_Q, SIL = 16, 6
rng = np.random.default_rng(0)
voice = rng.integers(0, 2048, size=(8, 50))
text_ids = [11, 222, 3333, 44, 5]


def rec_lmgen():
    class Rec:
        pass

    for name in (
        "step_system_prompts",
        "_prefills",
        "_step_voice_prompt",
        "_step_voice_prompt_core",
        "_step_voice_prompt_frame",
        "_step_audio_silence",
        "_step_audio_silence_core",
        "_step_text_prompt",
        "_step_text_prompt_core",
        "_encode_zero_frame",
        "_encode_sine_frame",
    ):
        setattr(Rec, name, getattr(LMGen, name))
    r = Rec()
    r.lm_model = types.SimpleNamespace(device="cpu")
    r.zero_text_code = 3
    r.prompt_cache = None  # stepped, the default
    r.audio_silence_frame_cnt = SIL
    r.save_voice_prompt_embeddings = False
    r.frames = []

    def step(moshi_tokens=None, text_token=None, input_tokens=None, return_embeddings=False):
        t = int(text_token) if not torch.is_tensor(text_token) else int(text_token.reshape(-1)[0])
        r.frames.append(np.concatenate([[t], moshi_tokens.reshape(-1).numpy(), input_tokens.reshape(-1).numpy()]))

    r.step = step
    return r


# ---- 1 ----
import copy  # noqa: E402

from speech_llm.full_duplex.internal_models.personaplex.models import loaders  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.models.lm import LMModel  # noqa: E402

want = system_prompt_prefix(text_ids, voice, n_q=N_Q, silence_frames=SIL).numpy()
r = rec_lmgen()
with contextlib.redirect_stdout(open(os.devnull, "w")):
    prime_from_codes(r, None, voice, text_ids)
got = np.stack(r.frames, axis=1)
init_frame = np.array([loaders._lm_kwargs["text_card"]] + [loaders._lm_kwargs["card"]] * N_Q)
assert np.array_equal(want[:, 0], init_frame), f"training frame 0 is not the initial token: {want[:, 0]}"
assert got.shape == want.shape and np.array_equal(got[:, 1:], want[:, 1:]), "self-play prime != training prefix"
r2 = rec_lmgen()
with contextlib.redirect_stdout(open(os.devnull, "w")):
    prime_from_codes(r2, None, voice[:, ::-1].copy(), text_ids)
assert not np.array_equal(np.stack(r2.frames, axis=1)[:, 1:], want[:, 1:]), "guard is vacuous: a reversed voice matched"

# 1b. what the model SEES. A tiny random PersonaPlex LM (the shipping config's cards/delays, small dims).
torch.manual_seed(0)
kw = dict(loaders._lm_kwargs)
kw.update(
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
torch.set_default_dtype(torch.float64)  # greedy parity without float32 near-ties between batch shapes
base_lm = LMModel(device="cpu", dtype=torch.float64, **kw).eval()
small_text = [11, 22, 33, 44, 5]  # < the tiny text_card
D = 12  # teacher-forced dialogue frames after the prompt
dialogue = np.concatenate([rng.integers(4, 100, size=(1, D)), rng.integers(0, 2048, size=(N_Q, D))], axis=0)


def model_inputs_train(prefix: np.ndarray) -> np.ndarray:
    """``forward_train``'s transformer input [17, P + D] for prefix + dialogue."""
    lm, rec = copy.deepcopy(base_lm), []
    orig = lm.embed_codes
    lm.embed_codes = lambda seq, *a: (rec.append(seq.detach().clone()), orig(seq, *a))[1]
    codes = torch.as_tensor(np.concatenate([prefix, dialogue], axis=1))[None]
    with torch.no_grad():
        lm.forward_train(codes)
    return rec[0][0].numpy()


def model_inputs_infer() -> np.ndarray:
    """``LMGen``'s transformer inputs, one per model call: the real prime, then the dialogue forced."""
    lm, rec = copy.deepcopy(base_lm), []
    orig = lm.embed_codes
    lm.embed_codes = lambda seq, *a: (rec.append(seq.detach().clone()), orig(seq, *a))[1]
    g = LMGen(lm, device="cpu", use_sampling=False, audio_silence_frame_cnt=SIL, sample_rate=24000, frame_rate=12.5)
    g.streaming_forever(1)
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        prime_from_codes(g, None, voice, small_text)
    for t in range(D):
        f = torch.as_tensor(dialogue[:, t])
        g.step(input_tokens=f[9:].view(1, 8, 1), moshi_tokens=f[1:9].view(1, 8, 1), text_token=int(f[0]))
    return torch.cat([x[0] for x in rec], dim=1).numpy()


prefix = system_prompt_prefix(small_text, voice, n_q=N_Q, silence_frames=SIL, initial_ids=(100, 2048)).numpy()
tr, inf = model_inputs_train(prefix), model_inputs_infer()
P = prefix.shape[1]
# LMGen runs no model call at offset 0, so its call j (input = cache position j) is training position j + 1.
assert inf.shape == (1 + N_Q, P + D - 1), inf.shape
assert (tr[0, 0], set(tr[1:, 0].tolist())) == (100, {2048}), "training position 0 is not the initial token"
bad = sorted(set(np.nonzero((tr[:, 1:] != inf).any(0))[0].tolist()))
assert not bad, f"training != inference model input at training positions {[j + 1 for j in bad]}"
old = prefix.copy()
old[:, 0] = np.concatenate([[3], voice[:, 0], SINE_TOKENS])  # the pre-fix frame 0: first voice frame, SINE user
bad_old = sorted(j + 1 for j in set(np.nonzero((model_inputs_train(old)[:, 1:] != inf).any(0))[0].tolist()))
assert bad_old == [1, 2], f"guard cannot see the old frame-0 prefix (mismatching positions {bad_old})"
print(
    f"[1] prime_from_codes == system_prompt_prefix from frame 1 ({want.shape[1]} frames; frame 0 = initial); a "
    "reversed "
    f"voice is rejected. Model input: training positions 1..{P + D - 1} == all {inf.shape[1]} LMGen calls "
    f"(prompt {P} + dialogue {D}); the old frame-0 prefix differs at positions {bad_old}"
)

# ---- 2 ----
DELAY = 2


class FakeGen:
    """Stands in for LMGen after priming: records its inputs, emits (side, frame) codes after DELAY."""

    def __init__(self, side):
        self.side, self.t, self.inputs = side, 0, []
        self.lm_model = types.SimpleNamespace(device="cpu")

    def _encode_zero_frame(self):
        return torch.as_tensor(SILENCE_TOKENS).view(1, 8, 1)

    def step(self, input_tokens):
        self.inputs.append(input_tokens.reshape(-1).clone())
        t, self.t = self.t, self.t + 1
        if t < DELAY:
            return None
        return torch.full((1, 9, 1), 1000 * (self.side + 1) + t, dtype=torch.long)

    def reset_streaming(self):
        pass


def fake_model(side):
    g = FakeGen(side)
    mimi = types.SimpleNamespace(reset_streaming=lambda: None)
    g._frame_size = 1920
    return types.SimpleNamespace(lm_gen=g, mimi=mimi, other_mimi=mimi, sample_rate=24000, text_tokenizer=None)


import speech_llm.full_duplex.internal_models.personaplex.selfplay as sp  # noqa: E402

sp.prime_from_codes = lambda *a, **k: None  # priming is covered by [1]
A, B = fake_model(0), fake_model(1)
T = 12
(ca, ta), (cb, tb) = converse(A, B, voice_a=voice, voice_b=voice, text_a=text_ids, text_b=text_ids, n_frames=T)
sil = torch.as_tensor(SILENCE_TOKENS)
for me, _other, base_other in ((A, B, 2000), (B, A, 1000)):
    ins = me.lm_gen.inputs
    assert len(ins) == T
    for t in range(T):
        prev_out = t - 1  # the other side's output of the previous frame
        if prev_out < DELAY:
            assert torch.equal(ins[t], sil), f"frame {t}: expected silence before the other side speaks"
        else:
            assert torch.equal(ins[t], torch.full((8,), base_other + prev_out)), (
                f"frame {t}: input is not the other side's frame {prev_out}"
            )
assert ca.shape == (8, T - DELAY) and list(ca[0]) == [1000 + t for t in range(DELAY, T)]
assert list(tb) == [2000 + t for t in range(DELAY, T)]
print(
    f"[2] cross-feed: each side hears the other's previous frame (silence for the first {DELAY + 1}), outputs in order"
)
# ---- 3 ----
sp.prime_from_codes = prime_from_codes  # undo [2]'s stub
# base_lm / kw: the tiny random LM built in [1]


class Dummy:
    """Stands in for the two mimi (self-play never encodes or decodes)."""

    _streaming_state = None

    def reset_streaming(self):
        pass

    def streaming_forever(self, _b):
        pass

    def _stop_streaming(self):
        pass


def make_model():
    g = LMGen(
        copy.deepcopy(base_lm),
        device="cpu",
        use_sampling=False,
        audio_silence_frame_cnt=SIL,
        sample_rate=24000,
        frame_rate=12.5,
    )
    g.streaming_forever(1)
    g._frame_size = 1920
    return types.SimpleNamespace(lm_gen=g, mimi=Dummy(), other_mimi=Dummy(), sample_rate=24000, text_tokenizer=None)


# Rows differ in prompt length ACROSS rows (voice 50/44/47 frames, text 5/9/2 tokens); within a row
# both sides have equal length, which is where B=1 and batched are the same protocol.
rows = []
for vlen, tlen in ((50, 5), (44, 9), (47, 2)):
    va = rng.integers(0, 2048, size=(8, vlen))
    vb = rng.integers(0, 2048, size=(8, vlen))
    ta = [int(x) for x in rng.integers(4, 100, size=tlen)]
    tb = [int(x) for x in rng.integers(4, 100, size=tlen)]
    rows.append((va, ta, vb, tb))
NF = 20
ref = []
for va, ta, vb, tb in rows:
    a, b = make_model(), make_model()
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        ref.append(converse(a, b, voice_a=va, voice_b=vb, text_a=ta, text_b=tb, n_frames=NF))


def run_batched():
    a, b = make_model(), make_model()
    return sp.converse_batched(
        a,
        b,
        voices_a=[r[0] for r in rows],
        texts_a=[r[1] for r in rows],
        voices_b=[r[2] for r in rows],
        texts_b=[r[3] for r in rows],
        n_frames=NF,
        silence_frames=SIL,
    )


(((ca, ta_), (cb, tb_)), (la, lb)) = run_batched()
for i, ((rca, rta), (rcb, rtb)) in enumerate(ref):
    assert np.array_equal(ca[i], rca[:, :NF]) and np.array_equal(cb[i], rcb[:, :NF]), f"row {i}: batched codes != B=1"
    assert np.array_equal(ta_[i], rta[:NF]) and np.array_equal(tb_[i], rtb[:NF]), f"row {i}: batched text != B=1"
assert len(set(la.tolist())) == 3, la
real_force = sp._force_rows
sp._force_rows = lambda *a, **k: None
try:
    (((ca2, _), _), _) = run_batched()
finally:
    sp._force_rows = real_force
assert not all(np.array_equal(ca2[i], ref[i][0][0][:, :NF]) for i in range(3)), (
    "guard is vacuous: unforced prompts matched"
)
print(
    f"[3] batched == B=1 for 3 rows with prompt lengths {la.tolist()} ({NF} frames each); without per-row forcing it "
    "differs"
)
# ---- 4 ----
def make_model_ctx(ctx):
    kw_c = dict(kw, context=ctx)
    lm = LMModel(device="cpu", dtype=torch.float64, **kw_c).eval()
    lm.load_state_dict(base_lm.state_dict())
    g = LMGen(lm, device="cpu", use_sampling=False, audio_silence_frame_cnt=SIL, sample_rate=24000, frame_rate=12.5)
    g.streaming_forever(1)
    g._frame_size = 1920
    return types.SimpleNamespace(lm_gen=g, mimi=Dummy(), other_mimi=Dummy(), sample_rate=24000, text_tokenizer=None)


steps = int(max(la.max(), lb.max())) + NF
kw_rows = {
    "voices_a": [r[0] for r in rows],
    "texts_a": [r[1] for r in rows],
    "voices_b": [r[2] for r in rows],
    "texts_b": [r[3] for r in rows],
    "n_frames": NF,
    "silence_frames": SIL,
}
(((cs, _), (cs_b, _)), _) = sp.converse_batched(make_model_ctx(steps), make_model_ctx(steps), **kw_rows)
assert np.array_equal(cs, ca) and np.array_equal(cs_b, cb), "a just-sufficient context changed the output"
try:
    sp.converse_batched(make_model_ctx(steps - 1), make_model_ctx(steps - 1), **kw_rows)
    raise RuntimeError("a context shorter than the run was accepted")
except AssertionError as e:
    assert "exceed the LM context" in str(e), e
print(f"[4] context {steps} (= frames stepped) == context {kw['context']}; context {steps - 1} is refused")
# ---- 5 ----
# The two sides of ONE conversation with prompts of different length: the side that is past its prompt first hears
# silence until its partner is past its own, then the partner's previous-step frame.
import inspect  # noqa: E402

import speech_llm.full_duplex.moshi_family.duplex.selfplay as seam_sp  # noqa: E402


def run_uneven():
    a, b = make_model(), make_model()
    heard = []
    real_step = a.lm_gen.step
    a.lm_gen.step = lambda x: (heard.append(x[0, :, 0].clone()), real_step(x))[1]
    va, vb = rng2.integers(0, 2048, size=(8, 30)), rng2.integers(0, 2048, size=(8, 50))
    ((_, _), (cb5, _)), (la5, lb5) = sp.converse_batched(
        a, b, voices_a=[va], texts_a=[[7, 8]], voices_b=[vb], texts_b=[[9, 10, 11, 12, 13, 14]], n_frames=NF,
        silence_frames=SIL,
    )
    la5, lb5 = int(la5[0]), int(lb5[0])
    sil5 = a.lm_gen._encode_zero_frame()[0, :, 0]
    quiet = all(torch.equal(heard[t], sil5) for t in range(la5, lb5 + 1))
    cross = all(torch.equal(heard[lb5 + 1 + j], torch.as_tensor(cb5[0][:, j]).long()) for j in range(NF - 1))
    return la5, lb5, quiet, cross


rng2 = np.random.default_rng(5)
la5, lb5, quiet, cross = run_uneven()
assert lb5 - la5 >= 10, (la5, lb5)
assert quiet, "a side past its prompt heard its partner's prompt frames"
assert cross, "after both prompts a side does not hear its partner's previous-step frame"
src = inspect.getsource(seam_sp.selfplay_native)
gate = "last[k] = torch.where(t >= speaks[k], f.rep, silence)"
assert src.count(gate) == 1, "the mutant's line is gone: update this check"
real_native, ns = seam_sp.selfplay_native, dict(vars(seam_sp))
exec(src.replace(gate, "last[k] = f.rep"), ns)  # mutant: a side's prompt frames are passed on to its partner
seam_sp.selfplay_native = ns["selfplay_native"]
try:
    rng2 = np.random.default_rng(5)
    _, _, quiet_m, _ = run_uneven()
finally:
    seam_sp.selfplay_native = real_native
assert not quiet_m, "guard is vacuous: passing prompt frames on was not seen"
print(
    f"[5] one conversation, prompts of {la5} and {lb5} frames: the early side hears silence for steps {la5}..{lb5}, "
    f"then its partner's previous frame; passing prompt frames on is caught"
)
# ---- 6 ----
import speech_llm.full_duplex.internal_models.personaplex.duplex as ppx_duplex  # noqa: E402

DELAYS = list(base_lm.delays)


def run_columns(aligned: bool):
    """Both sides' backbone inputs per cache column ([17, C]: call j reads column j) and the prompt lengths."""
    a, b = make_model(), make_model()
    recs = []
    for m in (a, b):
        rec, lm = [], m.lm_gen.lm_model
        lm.embed_codes = (lambda orig, r: lambda seq, *x: (r.append(seq.detach().clone()), orig(seq, *x))[1])(
            lm.embed_codes, rec
        )
        recs.append(rec)
    r6 = np.random.default_rng(11)
    va, vb = r6.integers(0, 2048, size=(8, 30)), r6.integers(0, 2048, size=(8, 44))
    _, (la6, lb6) = sp.converse_batched(
        a, b, voices_a=[va], texts_a=[[7, 8]], voices_b=[vb], texts_b=[[9, 10, 11, 12]], n_frames=NF,
        silence_frames=SIL, aligned=aligned,
    )
    return [torch.cat(r, dim=2)[0].numpy() for r in recs], (int(la6[0]), int(lb6[0]))


def partner_lag(ins, lens) -> tuple:
    """-> (the lags L in 0..3 at which every listener user slot of a conversation frame equals the speaker's agent slot
    L columns earlier, in both directions; the slots compared at the first; whether at lag 0 every user slot of a
    speaker prompt frame is silence)."""
    sil6 = make_model().lm_gen._encode_zero_frame()[0, :, 0].numpy()
    lags, counts, quiet = [], {}, True
    for lag in range(4):
        ok, n = True, 0
        for me, other in ((0, 1), (1, 0)):
            for c in range(ins[me].shape[1]):
                for q in range(8):
                    d = DELAYS[1 + 8 + q]
                    f = c - d  # the frame this user slot holds
                    if f < lens[me]:
                        continue  # still the listener's own prompt
                    if f - lag < lens[other]:  # the speaker's prompt frame (silence when aligned)
                        quiet &= lag != 0 or ins[me][9 + q, c] == sil6[q]
                        continue
                    if c - lag < 0:
                        continue
                    n += 1
                    ok &= ins[me][9 + q, c] == ins[other][1 + q, c - lag]
        counts[lag] = n
        if ok and n:
            lags.append(lag)
    return lags, (counts[lags[0]] if lags else 0), quiet


ins_old, lens6 = run_columns(False)
ins_new, _ = run_columns(True)
lag_old, n_old, _ = partner_lag(ins_old, lens6)
lag_new, n_new, quiet_new = partner_lag(ins_new, lens6)
varied = len(set(ins_new[0][1, max(lens6) :].tolist())) > 3
assert lag_old == [2], f"default exchange: expected the partner 2 frames late, found lags {lag_old}"
assert lag_new == [0] and quiet_new, f"aligned exchange: lags {lag_new}, silence on prompt frames {quiet_new}"
assert varied, "guard is vacuous: the agent codes barely vary"
w_src = inspect.getsource(ppx_duplex.write_heard_column)
w_old = "c = int(st.offset_cpu) - 1"
assert w_src.count(w_old) == 1, "the mutant's line is gone: update this check"
real_w, ns6 = ppx_duplex.write_heard_column, dict(vars(ppx_duplex))
exec(w_src.replace(w_old, "c = int(st.offset_cpu) - 2"), ns6)  # mutant: the heard column written one column late
ppx_duplex.write_heard_column = ns6["write_heard_column"]
try:
    lag_m, _, _ = partner_lag(run_columns(True)[0], lens6)
finally:
    ppx_duplex.write_heard_column = real_w
assert lag_m != [0], f"guard is vacuous: a late heard column still measured lag {lag_m}"
print(
    f"[6] frame alignment (prompts {lens6}): default exchange hears the partner {lag_old} frames late ({n_old} slots), "
    f"aligned at lag {lag_new} ({n_new} slots, prompt frames silent); a late heard column measures {lag_m}"
)
print("OK")
