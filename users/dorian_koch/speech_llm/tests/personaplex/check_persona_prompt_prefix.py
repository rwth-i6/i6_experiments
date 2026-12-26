"""Guard: the PersonaPlex TRAINING system-prompt prefix is what INFERENCE feeds, and the codes path works.

WHY. PersonaPlex is conditioned on a hybrid system prompt (voice + role text) that inference steps
through ``LMGen.step_system_prompts`` before the user speaks. Until 2026-09-21 training built a
different prefix -- audio code 0 on all 16 rows and no voice or silence segments -- so the model was
finetuned under a prompt it never sees at inference. Nothing in a loss curve shows that.

  1. PREFIX PARITY. Drive the REAL ``step_system_prompts`` (voice -> silence -> text -> silence) on a
     recording stub that captures every (text, agent, user) token it would feed, and require
     ``system_prompt_prefix`` to produce the identical [17, P] frames. Then rebuild the OLD code-0
     prefix and require it to FAIL the same comparison, so the guard is not vacuous.
  2. LOADER, codes corpus. A one-row arrow corpus in the podcast codes schema plus ``context`` and
     ``voice_codes`` columns goes through the real ``build_data_loader``: the prefix must equal (1),
     the loss mask must be 0 exactly over it, and the dialogue part must equal what the BASE-MOSHI
     codes path (``MoshiTokenizer.build_codes_stored``) builds from the same row with the same
     text-stream knobs -- one text-row convention, not two.

  5. ASCII PROMPTS (2026-09-22). A persona prompt with typographic characters (U+2011, curly quotes,
     em dash, NBSP, ...) gets the SAME ids on the training path (``system_prompt_text_tokens``) and
     the engine path (``SystemPrompt.configure_generation``) as its ASCII spelling, with no
     sentencepiece byte-fallback pieces; the raw pre-fix encode produces byte pieces (so the check
     can fail). No module under ``internal_models/personaplex`` encodes a system prompt any other way
     than ``components.encode_system_prompt`` (self-play's main and ``offline.main`` included).

Runs in moshi_family_venv (sphn/sentencepiece), CPU, ~1 min (loads the mimi + spm from the HF cache):
    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/personaplex/check_persona_prompt_prefix.py'
"""

import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))

import numpy as np
import torch

from speech_llm.full_duplex.internal_models.personaplex.models.lm import LMGen
from speech_llm.full_duplex.internal_models.personaplex.train_data import (
    PersonaPlexDataConfig,
    PersonaPlexTokenizer,
    build_data_loader,
    system_prompt_prefix,
)

N_Q, SIL = 16, 6
rng = np.random.default_rng(0)
voice = rng.integers(0, 2048, size=(8, 50))
text_ids = [11, 222, 3333, 44, 5]


# ---- 1. prefix parity against the real step_system_prompts -------------------------------------
class Rec:
    """Just enough of an LMGen for step_system_prompts: the real methods, a recording step()."""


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

rec = Rec()
rec.lm_model = types.SimpleNamespace(device="cpu")
rec.zero_text_code = 3
rec.prompt_cache = None  # stepped, the default
rec.audio_silence_frame_cnt = SIL
rec.text_prompt_tokens = text_ids
rec.voice_prompt = "x.wav"
rec.voice_prompt_audio = object()  # non-None -> the audio branch
rec.voice_prompt_embeddings = None
rec.save_voice_prompt_embeddings = False
rec._encode_voice_prompt_frames = lambda mimi: (
    torch.as_tensor(voice[:, i : i + 1]).view(1, 8, 1) for i in range(voice.shape[1])
)
frames = []


def step(moshi_tokens, text_token, input_tokens, return_embeddings=False):
    t = int(text_token) if not torch.is_tensor(text_token) else int(text_token.reshape(-1)[0])
    frames.append(np.concatenate([[t], moshi_tokens.reshape(-1).numpy(), input_tokens.reshape(-1).numpy()]))


rec.step = step
import contextlib  # noqa: E402

with contextlib.redirect_stdout(open(os.devnull, "w")):
    rec.step_system_prompts(mimi=None)
inference = np.stack(frames, axis=1)  # [17, P]
training = system_prompt_prefix(text_ids, voice, n_q=N_Q, silence_frames=SIL).numpy()
assert inference.shape == training.shape, (inference.shape, training.shape)
# Frame 0: LMGen.prepare_step_input replaces whatever step() is given at offset 0 with the initial
# token, so training's frame 0 is that token (the model-input parity itself: check_persona_selfplay [1]).
assert training[0, 0] == 32000 and (training[1:, 0] == 2048).all(), (
    f"frame 0 is not the initial token: {training[:, 0]}"
)
assert np.array_equal(inference[:, 1:], training[:, 1:]), "training prefix != what step_system_prompts feeds"
assert inference.shape[1] == voice.shape[1] + SIL + len(text_ids) + SIL

old = np.full((1 + N_Q, len(text_ids)), 3)
old[0] = text_ids
old[1:] = 0  # the pre-2026-09-21 prefix: code 0 on every audio row, no voice, no silence
assert old.shape != inference.shape or not np.array_equal(old, inference), "guard is vacuous"
print(
    f"[1] prefix == step_system_prompts, {inference.shape[1]} frames (voice {voice.shape[1]} + {SIL} + text "
    f"{len(text_ids)} + {SIL}; frame 0 = initial token); the old code-0 prefix is rejected"
)

# ---- 2. the codes loader --------------------------------------------------------------------
from datasets import Dataset  # noqa: E402

from speech_llm.full_duplex.moshi_family.training.moshi_train_data import MoshiDataConfig, MoshiTokenizer  # noqa: E402

K, F, FR = 8, 250, 12.5
ca = rng.integers(0, 2048, size=(K, F)).astype(np.int16)
cu = rng.integers(0, 2048, size=(K, F)).astype(np.int16)
al = [
    {"text": w, "start": 0.5 + i * 0.8, "end": 0.9 + i * 0.8, "speaker": "assistant"}
    for i, w in enumerate("the quick brown fox jumps over the lazy dog".split())
]
prompt = "You enjoy having a good conversation. Talk about foxes."
tmp = tempfile.mkdtemp(prefix="check_ppx_prefix_")
Dataset.from_list(
    [
        {
            "id": "ep#0@a#w0",
            "duration": F / FR,
            "n_codebooks": K,
            "n_frames": F,
            "frame_rate": FR,
            "codes_assistant": ca.reshape(-1).tolist(),
            "codes_user": cu.reshape(-1).tolist(),
            "alignments": al,
            "context": prompt,
            "voice_codes": voice.astype(np.int16).reshape(-1).tolist(),
        }
    ]
).save_to_disk(tmp)

knobs = {"emit_epad": True, "onset_floor": True}
tok = PersonaPlexTokenizer(
    "nvidia/personaplex-7b-v1", device="cpu", cfg=PersonaPlexDataConfig(duration_sec=60, silence_frames=SIL, **knobs)
)
codes, mask = next(
    build_data_loader(tmp, tok, batch_size=1, seed=0, system_prompt_key="context", voice_codes_key="voice_codes")
)
codes, mask = codes[0], mask[0]
want_prefix = system_prompt_prefix(tok.system_prompt_text_tokens(prompt), voice, n_q=N_Q, silence_frames=SIL)
P = want_prefix.shape[1]
assert torch.equal(codes[:, :P], want_prefix), "loader prefix differs from system_prompt_prefix"
assert not mask[:P].any() and mask[P:].all(), "loss mask must be 0 exactly over the prompt"
mtok = MoshiTokenizer("kyutai/moshiko-pytorch-bf16", device="cpu", cfg=MoshiDataConfig(duration_sec=60, **knobs))
ref, _ = mtok.build_codes_stored(ca, cu, al)
dlg = codes[:, P:]
assert dlg.shape == ref.shape and torch.equal(dlg, ref), "dialogue part differs from the base-Moshi codes path"
assert (dlg[0] != 3).any(), "text row is all PAD"
print(f"[2] codes loader: prefix {P} frames masked, dialogue {dlg.shape[1]} frames == base-Moshi build_codes_stored")
# ---- 3. a LIST-valued prompt column is drawn per read, uniformly ---------------------------------
# AttachPersonaPrompts(per_read=True) stores every level's prompt; the loader must pick one on EACH
# read (so epochs differ), not always the first. Prompts of different token lengths make the chosen
# one identifiable from the prefix. With one row, every read is a new epoch of that row.
choices = [prompt, "You enjoy having a good conversation.", prompt + " Mention the weather and the traffic on the way."]
tmp3 = tempfile.mkdtemp(prefix="check_ppx_perread_")
Dataset.from_list(
    [
        {
            "id": "ep#0@a#w0",
            "duration": F / FR,
            "n_codebooks": K,
            "n_frames": F,
            "frame_rate": FR,
            "codes_assistant": ca.reshape(-1).tolist(),
            "codes_user": cu.reshape(-1).tolist(),
            "alignments": al,
            "context": choices,
            "voice_codes": voice.astype(np.int16).reshape(-1).tolist(),
        }
    ]
).save_to_disk(tmp3)
wants = [system_prompt_prefix(tok.system_prompt_text_tokens(c), voice, n_q=N_Q, silence_frames=SIL) for c in choices]
assert len({w.shape[1] for w in wants}) == len(wants), "choices must differ in prefix length"
counts = [0] * len(choices)
it = build_data_loader(tmp3, tok, batch_size=1, seed=0, system_prompt_key="context", voice_codes_key="voice_codes")
N_READS = 300
for _ in range(N_READS):
    c, m = next(it)
    c, m = c[0], m[0]
    hit = [
        i
        for i, w in enumerate(wants)
        if c.shape[1] >= w.shape[1]
        and torch.equal(c[:, : w.shape[1]], w)
        and not m[: w.shape[1]].any()
        and m[w.shape[1]]
    ]
    assert len(hit) == 1, f"read matches {hit} of the listed prompts"
    counts[hit[0]] += 1
assert all(0.25 < k / N_READS < 0.42 for k in counts), f"per-read draw is not uniform over the list: {counts}"
print(f"[3] list-valued prompt: drawn per read, {counts} of {N_READS} reads over the {len(choices)} choices")
# ---- 4. swap_channels: the other side becomes the assistant on ~half the reads -------------------
# One row with a distinct prompt, voice and alignments per side. A swapped read must look exactly like
# the stored row built with the channels exchanged: prefix from the other side's prompt + voice, and a
# dialogue part equal to build_codes_stored(user codes, assistant codes, other alignments).
voice_o = (voice + 7) % 2048
al_o = [
    {"text": w, "start": 1.1 + i * 0.9, "end": 1.5 + i * 0.9, "speaker": "assistant"}
    for i, w in enumerate("now the other side talks for a while".split())
]
p_a, p_o = (
    "You enjoy having a good conversation. Talk about foxes.",
    "You enjoy having a good conversation. Talk about the weather and the long drive home.",
)


def swap_row(ok):
    return {
        "id": "ep#0@a#w0", "duration": F / FR, "n_codebooks": K, "n_frames": F, "frame_rate": FR,
        "codes_assistant": ca.reshape(-1).tolist(), "codes_user": cu.reshape(-1).tolist(), "alignments": al,
        "context": [p_a], "voice_codes": voice.astype(np.int16).reshape(-1).tolist(),
        "context_other": [p_o], "voice_codes_other": voice_o.astype(np.int16).reshape(-1).tolist(),
        "alignments_other": al_o, "other_ok": ok,
    }


want_a = system_prompt_prefix(tok.system_prompt_text_tokens(p_a), voice, n_q=N_Q, silence_frames=SIL)
want_o = system_prompt_prefix(tok.system_prompt_text_tokens(p_o), voice_o, n_q=N_Q, silence_frames=SIL)
dlg_a, _ = mtok.build_codes_stored(ca, cu, al)
dlg_o, _ = mtok.build_codes_stored(cu, ca, al_o)


def count_swaps(ok, swap, n_reads):
    d = tempfile.mkdtemp(prefix="check_ppx_swap_")
    Dataset.from_list([swap_row(ok)]).save_to_disk(d)
    it = build_data_loader(
        d, tok, batch_size=1, seed=0, system_prompt_key="context", voice_codes_key="voice_codes", swap_channels=swap
    )
    k = 0
    for _ in range(n_reads):
        c, _m = next(it)
        c = c[0]
        if c.shape[1] == want_o.shape[1] + dlg_o.shape[1] and torch.equal(c[:, : want_o.shape[1]], want_o):
            assert torch.equal(c[:, want_o.shape[1] :], dlg_o), "swapped read: dialogue != channels exchanged"
            k += 1
        else:
            assert torch.equal(c[:, : want_a.shape[1]], want_a) and torch.equal(c[:, want_a.shape[1] :], dlg_a), (
                "unswapped read differs from the stored row"
            )
    return k


n_sw = count_swaps(True, True, 200)
assert 0.38 < n_sw / 200 < 0.62, f"swap rate {n_sw}/200 is not ~1/2"
assert count_swaps(True, False, 40) == 0, "swap_channels=False swapped"
assert count_swaps(False, True, 40) == 0, "a row with other_ok=False was swapped"
print(f"[4] swap_channels: {n_sw}/200 reads used the other side (prompt, voice, codes, alignments); never when off or "
      "other_ok=False")

# ---- 5. persona text is ASCII-normalised on every path that tokenizes it ------------------------
import glob  # noqa: E402
import re  # noqa: E402

from speech_llm.full_duplex.internal_models.personaplex import components  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.offline import wrap_with_system_tags  # noqa: E402

for ch, rep in components.PROMPT_ASCII_MAP.items():
    assert components.normalize_prompt_text(f"a{ch}b") == f"a{rep}b", repr(ch)
    assert rep.isascii(), repr(rep)
fancy = (
    "You enjoy having a good conversation. Have a laid\u2011back chat about \u201clow\u2011tech\u201d "
    "farming\u2014and why it\u2019s worth it\u2026 You\u2019re 45\u201350\u00a0years old."
)
plain = (
    "You enjoy having a good conversation. Have a laid-back chat about \"low-tech\" farming - and why it's worth it... "
    "You're 45-50 years old."
)
assert components.normalize_prompt_text(fancy) == plain, components.normalize_prompt_text(fancy)
assert components.normalize_prompt_text(plain) == plain, "ASCII text must pass through unchanged"
spm = tok.text_tok


def byte_pieces(ids):
    return [spm.id_to_piece(i) for i in ids if re.fullmatch(r"<0x[0-9A-F]{2}>", spm.id_to_piece(i))]


want_ids = list(spm.encode(wrap_with_system_tags(plain)))
train_ids = tok.system_prompt_text_tokens(fancy)
eng = types.SimpleNamespace(text_prompt_tokens="unset")
components.SystemPrompt(fancy).configure_generation(eng, tokenizer=spm)
assert train_ids == want_ids, "training path does not normalise the persona text"
assert eng.text_prompt_tokens == want_ids, "engine SystemPrompt path does not normalise the persona text"
assert not byte_pieces(train_ids), byte_pieces(train_ids)
old_ids = list(spm.encode(wrap_with_system_tags(fancy)))  # the pre-fix encode
assert byte_pieces(old_ids), "guard is vacuous: the raw encode produced no byte-fallback pieces"
# Every other caller must go through the helper: no raw `encode(wrap_with_system_tags(` left.
pkg = os.path.dirname(components.__file__)


def _read(f):
    with open(f) as fh:
        return fh.read()


def _lines(f):
    with open(f) as fh:
        return list(fh)


raw = [
    f"{os.path.basename(f)}:{i + 1}"
    for f in sorted(glob.glob(os.path.join(pkg, "*.py")))
    for i, line in enumerate(_lines(f))
    if re.search(r"encode\(\s*wrap_with_system_tags\((?!normalize_prompt_text\()", line)
]
assert not raw, f"system prompt encoded without normalisation at {raw}"
users = [os.path.basename(f) for f in glob.glob(os.path.join(pkg, "*.py")) if "encode_system_prompt(" in _read(f)]
assert {"selfplay.py", "offline.py", "train_data.py", "components.py"} <= set(users), users
print(
    f"[5] persona text: {len(components.PROMPT_ASCII_MAP)} characters mapped to ASCII; training == engine == ASCII ids "
    f"({len(want_ids)} tokens, 0 byte pieces; the raw encode had {len(byte_pieces(old_ids))}); every caller uses "
    f"encode_system_prompt ({sorted(users)})"
)
print("OK")
