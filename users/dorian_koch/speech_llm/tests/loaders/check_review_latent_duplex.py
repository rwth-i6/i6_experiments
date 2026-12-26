"""Guard: the latent duplex / inference bugs of the 2026-12-03 code review (D4, D9-D12), each driven through its real
code, each shown able to fail on a mutant. No current run reaches the old behaviour; every fix keeps the paths current
runs take output-identical.

  1. D4 BATCH 1 AFTER BATCH B. A tiny float64 PersonaPlex (real ``LMModel`` + ``LMGen``, ``check_ppx_batch_parity``'s
     model) runs ``engine.run_pairs`` with a ``.pt`` voice at B=3 and then at B=1 on the SAME model: the B=1 replies
     equal a fresh model's, byte for byte (``_reopen_streaming`` restores the voice's batch-1 embeddings). Mutant
     ``d4_keep_batch``: without the restore the second B=1 run crashes or differs.
  2. D11 IDLE OTHER MIMI. The real ``PersonaPlexModel.__init__`` (checkpoint loaders stubbed, the tiny LM as
     ``base_lm``): with ``DECODE_OTHER_MIMI`` False ``other_mimi`` is the weightless ``_IdleMimi``, the second Mimi is
     still built (its weight init draws from the RNG), the RNG state after loading and the B=1 / B=3 replies equal
     the two-Mimi model's (``DECODE_OTHER_MIMI`` True, the old layout), byte for byte. Mutant ``d11_skip_build``
     (the Mimi not built at all): the RNG state and the sampled replies move.
  3. D9 LAUNCHER CHECKS. ``moshi_finetune_launcher.read_knobs``: ``text_pad_target_share`` outside (0, 1) and
     ``aug_noise_prob`` > 0 (no noise pool) are refused at startup; 0.5, None and the defaults read. Mutant
     ``d9_no_checks``. ``decode_duplex_row``: a row whose user wav has another rate than the assistant's raises;
     equal rates (and the legacy stereo column) decode as before. Mutant ``d9_ignore_sr``.
  4. D10 HYGIENE. ``engine.extract_tgz_once`` (voices.tgz, and the live server's ``dist.tgz`` through the real
     ``server._static_dir``): the directory appears only complete (renamed into place), a lost race keeps the
     winner's copy, an archive without it raises and leaves nothing behind. ``offline_cli._materialise_arrow_clips``
     never writes a ``*.wav`` name directly (temp + rename) and leaves no temp file. The PersonaPlex driver's
     ``--silence_user`` dir is removed when ``main`` returns; MoshiRAG's reference-encoder work dir lives as long as
     the server's ``Popen`` (a server that never comes up is stopped). A failed clip write leaves no temp file.
     MiniCPM-o takes ``wav:<path>`` like a path (also one named ``repo:...``). ``DECODE_OTHER_MIMI`` set after an
     idle model was loaded fails loud (2d). Mutants ``d10_extract_in_place``,
     ``d10_write_direct``, ``d10_mkdtemp``, ``d10_minicpm_prefix``.
  5. D12 TRACE SPECIALS. ``text_trace.text_pieces`` drops the tokenizer's own ``text_special_ids`` (as
     ``decode_monologue``); a tokenizer without them (every family that writes traces) gives exactly the old pieces,
     checked on the real PersonaPlex SentencePiece model over its whole vocab when the HF cache has it. Mutant
     ``d12_global``.

moshi_family venv, CPU, ~1 min::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup or view> && python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_review_latent_duplex.py [--mutant M]'
"""

import __future__
import argparse
import contextlib
import copy
import gc
import inspect
import io
import os
import sys
import tarfile
import tempfile
import textwrap
import types
from pathlib import Path

sys.path[:0] = [
    os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex"),
    os.path.join(os.getcwd(), "recipe", "i6_experiments", "users", "dorian_koch", "speech_llm", "tests"),
]

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

# check_ppx_batch_parity
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "personaplex"))
import check_ppx_batch_parity as bp  # noqa: E402  (the tiny float64 PersonaPlex; sets float64 as the default dtype)
from speech_llm.full_duplex.internal_models.personaplex import engine  # noqa: E402

FAILS: list[str] = []
MUTANTS = (
    "d4_keep_batch",
    "d11_skip_build",
    "d9_no_checks",
    "d9_ignore_sr",
    "d10_extract_in_place",
    "d10_write_direct",
    "d10_mkdtemp",
    "d10_minicpm_prefix",
    "d12_global",
)


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutate(owner, name: str, *pairs: str) -> None:
    """Re-define ``owner.name`` from its own source with each ``old`` -> ``new`` of ``pairs`` (each must apply)."""
    fn = inspect.getattr_static(owner, name)
    fn = getattr(fn, "__func__", fn)
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in zip(pairs[::2], pairs[1::2]):
        assert src.count(old) == 1, (name, old)
        src = src.replace(old, new)
    mod = sys.modules[fn.__module__]
    ns = mod.__dict__ if owner is mod else dict(mod.__dict__)
    exec(
        compile(src, f"<mutant {name}>", "exec", flags=__future__.annotations.compiler_flag), ns
    )  # TYPE_CHECKING-only names stay lazy
    setattr(owner, name, ns[name])


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def run_on(m, d, clips, B, tag):
    """``engine.run_pairs`` on the model ``m`` (``bp.run`` builds a fresh one per call)."""
    pairs = [(c, os.path.join(d, tag, f"{i}.wav")) for i, c in enumerate(clips)]
    with quiet():
        engine.run_pairs(m, pairs, hf_repo="unused", voice="stub.pt", voice_prompt_dir=d, system_prompt="be nice",
                         batch_size=B)  # fmt: skip
    return [open(os.path.join(d, tag, f"{i}.wav"), "rb").read() for i in range(len(clips))]


# ---------------------------------------------------------------------------------------------------- 1. D4
def check_d4(d, clips, mutant):
    if mutant == "d4_keep_batch":
        engine._voice_to_batch1 = lambda lm_gen: None
    fresh = run_on(bp.make_model(d), d, clips, 1, "d4_fresh")
    m = bp.make_model(d)
    run_on(m, d, clips, 3, "d4_b3")
    try:
        again = run_on(m, d, clips, 1, "d4_again")
        err = None
    except Exception as e:  # the unfixed path crashes on the batch mismatch
        again, err = None, repr(e)[:120]
    check(again == fresh, f"1 D4: B=1 after B=3 on one model (same .pt voice) == a fresh B=1 model ({err or 'ran'})")


# ---------------------------------------------------------------------------------------------------- 2. D11
class _RateMimi(bp.StubMimi):
    sample_rate, frame_rate = bp.SR, 12.5


@contextlib.contextmanager
def stubbed_loaders(built: list):
    """``PersonaPlexModel.__init__``'s downloads and checkpoints stubbed: each Mimi build draws from the RNG as a real
    weight init does."""
    import huggingface_hub
    import sentencepiece

    from speech_llm.full_duplex.moshi_family.training import io_prefetch
    from speech_llm.full_duplex.internal_models.personaplex.models import loaders

    def get_mimi(_path, _device):
        torch.randn(16)  # the weight init's draw
        built.append(1)
        m = _RateMimi()
        return m

    saved = (huggingface_hub.hf_hub_download, sentencepiece.SentencePieceProcessor, io_prefetch.prefetch,
             loaders.get_mimi)  # fmt: skip
    huggingface_hub.hf_hub_download = lambda *a, **k: "/nonexistent"
    sentencepiece.SentencePieceProcessor = lambda *_a: bp.Tok()
    io_prefetch.prefetch = lambda *_a, **_k: None
    loaders.get_mimi = get_mimi
    try:
        yield
    finally:
        (huggingface_hub.hf_hub_download, sentencepiece.SentencePieceProcessor, io_prefetch.prefetch,
         loaders.get_mimi) = saved  # fmt: skip


def build_model(decode_other: bool):
    built: list = []
    engine.DECODE_OTHER_MIMI = decode_other
    try:
        torch.manual_seed(5)
        with stubbed_loaders(built), quiet():
            m = engine.PersonaPlexModel("unused", device="cpu", base_lm=copy.deepcopy(bp.BASE_LM))
        return m, len(built), torch.get_rng_state().clone()
    finally:
        engine.DECODE_OTHER_MIMI = False


def check_d11(d, clips, mutant):
    if mutant == "d11_skip_build":
        mutate(
            engine.PersonaPlexModel,
            "__init__",
            "self.other_mimi = loaders.get_mimi(",
            "self.other_mimi = engine_idle() if True else loaders.get_mimi(",
        )
        engine.PersonaPlexModel.__init__.__globals__["engine_idle"] = engine._IdleMimi
    old, n_old, rng_old = build_model(True)
    new, n_new, rng_new = build_model(False)
    check(
        isinstance(new.other_mimi, engine._IdleMimi) and not isinstance(old.other_mimi, engine._IdleMimi),
        "2a D11: other_mimi is the idle stand-in when DECODE_OTHER_MIMI is False (a Mimi when True)",
    )
    check(n_new == n_old == 2 and torch.equal(rng_new, rng_old),
          f"2b D11: both Mimis still built ({n_new} vs {n_old}): the RNG state after loading is unchanged")  # fmt: skip
    for B in (1, 3):
        torch.manual_seed(9)
        a = run_on(old, d, clips, B, f"d11_old_b{B}")
        torch.manual_seed(9)
        b = run_on(new, d, clips, B, f"d11_new_b{B}")
        check(a == b, f"2c D11: sampled B={B} replies of the idle model == the two-Mimi model's")
    engine.DECODE_OTHER_MIMI = True  # set too late: the idle model has no second Mimi to decode with
    try:
        run_on(new, d, clips, 1, "d11_late_flag")
        late = None
    except RuntimeError as e:
        late = str(e)
    finally:
        engine.DECODE_OTHER_MIMI = False
    check(late is not None and "after the model was loaded" in late,
          "2d D11: DECODE_OTHER_MIMI set after loading the idle model fails loud")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- 3. D9
def check_d9(mutant):
    import pyarrow as pa

    from speech_llm.full_duplex.internal_models.moshi import finetune_launcher as L
    from speech_llm.full_duplex.moshi_family.training import train_data_common as tdc

    if mutant == "d9_no_checks":
        mutate(L, "_read_data_knobs", "    if aug_noise_prob > 0.0:\n", "    if False:\n",
               "if text_pad_target_share is not None and not", "if False and not")  # fmt: skip
    if mutant == "d9_ignore_sr":
        mutate(tdc, "decode_duplex_row", "if user_sr != sample_rate:", "if False:")

    def reads(**kw):
        try:
            L.read_knobs({"train_data": "/x", **kw})
            return True
        except ValueError:
            return False

    check(reads() and reads(text_pad_target_share=0.5) and reads(text_pad_target_share=None)
          and reads(text_pad_target_share="None") and reads(aug_noise_prob=0.0),
          "3a D9: the defaults, share 0.5 / None and aug_noise_prob 0 read")  # fmt: skip
    bad = [v for v in (1.0, 0.0, -0.2, 1.5) if reads(text_pad_target_share=v)]
    check(not bad, f"3b D9: text_pad_target_share outside (0, 1) refused at startup (read: {bad})")
    check(not reads(aug_noise_prob=0.3), "3c D9: aug_noise_prob > 0 without a noise pool refused at startup")

    def wav(x, sr):
        b = io.BytesIO()
        sf.write(b, x, sr, format="WAV")
        return {"bytes": b.getvalue(), "path": ""}

    x = (0.1 * np.random.default_rng(1).standard_normal(4800)).astype(np.float32)

    def row(sr_u):
        return {"audio_assistant": [wav(x, 24000)], "audio_user": [wav(x[::-1].copy(), sr_u)], "alignments": [[]]}

    a, u, sr, _ = tdc.decode_duplex_row(pa.table(row(24000)), 0)
    st = np.stack([x, x[::-1]], axis=1)
    b = io.BytesIO()
    sf.write(b, st, 24000, format="WAV")
    la, lu, lsr, _ = tdc.decode_duplex_row(pa.table({"audio": [{"bytes": b.getvalue(), "path": ""}],
                                                     "alignments": [[]]}), 0)  # fmt: skip
    check(sr == lsr == 24000 and np.array_equal(a, la) and np.array_equal(u, lu),
          "3d D9: equal rates and the legacy stereo column decode as before")  # fmt: skip
    try:
        tdc.decode_duplex_row(pa.table(row(16000)), 0)
        raised = False
    except ValueError:
        raised = True
    check(raised, "3e D9: a user wav at another rate than the assistant's raises")


# ---------------------------------------------------------------------------------------------------- 4. D10
def make_tgz(path: Path, name: str, files: dict) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for rel, data in files.items():
            info = tarfile.TarInfo(f"{name}/{rel}" if name else rel)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def check_d10(td: Path, mutant):
    from speech_llm.full_duplex.moshi_family import offline_cli
    from speech_llm.full_duplex.moshi_family.live import server as ls

    if mutant == "d10_extract_in_place":
        mutate(
            engine,
            "extract_tgz_once",
            "tar.extractall(path=tmp)",
            "tar.extractall(path=tgz.parent)",
            "os.rename(tmp / name, dest)",
            "pass",
            "if not (tmp / name).is_dir():",
            "if not dest.is_dir():",
        )
    seen = []
    real = tarfile.TarFile.extractall

    def spy(self, path=".", *a, **k):
        seen.append((Path(path), (td / "v" / "voices").exists()))
        return real(self, path, *a, **k)

    (td / "v").mkdir()
    tgz = make_tgz(td / "v" / "voices.tgz", "voices", {"NATM1.pt": b"m" * 100, "NATF2.pt": b"f" * 50})
    tarfile.TarFile.extractall = spy
    try:
        got = engine.extract_tgz_once(tgz, "voices")
    finally:
        tarfile.TarFile.extractall = real
    check(
        got == td / "v" / "voices" and sorted(p.name for p in got.iterdir()) == ["NATF2.pt", "NATM1.pt"]
        and seen and all(p != td / "v" and not exists for p, exists in seen)
        and sorted(p.name for p in (td / "v").iterdir()) == ["voices", "voices.tgz"],
        "4a D10: voices.tgz extracted into a temp dir and renamed into place (never half-extracted at its path)",
    )  # fmt: skip

    def racing(self, path=".", *a, **k):  # another process wins while this one extracts
        (td / "r" / "voices").mkdir(exist_ok=True)
        (td / "r" / "voices" / "winner").write_bytes(b"w")
        return real(self, path, *a, **k)

    (td / "r").mkdir()
    tgz = make_tgz(td / "r" / "voices.tgz", "voices", {"NATM1.pt": b"m"})
    tarfile.TarFile.extractall = racing
    try:
        got, err = engine.extract_tgz_once(tgz, "voices"), None
    except Exception as e:
        got, err = None, repr(e)
    finally:
        tarfile.TarFile.extractall = real
    check(
        got is not None and [p.name for p in got.iterdir()] == ["winner"]
        and sorted(p.name for p in (td / "r").iterdir()) == ["voices", "voices.tgz"],
        f"4b D10: a lost race keeps the winner's directory, no temp dir left ({err or 'ok'})",
    )  # fmt: skip
    (td / "e").mkdir()
    tgz = make_tgz(td / "e" / "voices.tgz", "other", {"x": b"x"})
    try:
        engine.extract_tgz_once(tgz, "voices")
        raised = False
    except RuntimeError:
        raised = True
    check(raised and sorted(p.name for p in (td / "e").iterdir()) == ["voices.tgz"],
          "4c D10: an archive without the directory raises and leaves nothing behind")  # fmt: skip

    import huggingface_hub

    (td / "s").mkdir()
    dist_tgz = make_tgz(td / "s" / "dist.tgz", "dist", {"index.html": b"<html/>"})
    saved = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = lambda *a, **k: str(dist_tgz)
    try:
        dist = ls._static_dir("unused", None)
    finally:
        huggingface_hub.hf_hub_download = saved
    check(dist == str(td / "s" / "dist") and (td / "s" / "dist" / "index.html").read_bytes() == b"<html/>",
          "4d D10: the live server's dist.tgz goes through the same extraction")  # fmt: skip

    # offline_cli: temp + rename (check_offline_cli_materialise pins the bytes)
    from datasets import Dataset

    if mutant == "d10_write_direct":
        mutate(offline_cli, "_materialise_arrow_clips", "tmp,\n", "dest,\n",
               "os.replace(tmp, dest)", "pass")  # fmt: skip
    src = td / "store"
    Dataset.from_dict(
        {"index": [0, 4], "audio": [[0.1] * 100, [-0.2] * 50], "sampling_rate": [24000, 16000]}
    ).save_to_disk(str(src))
    names, real_write = [], sf.write

    def spy_write(path, *a, **k):
        names.append(Path(path).name)
        return real_write(path, *a, **k)

    sf.write = spy_write
    try:
        with quiet():
            out = offline_cli._materialise_arrow_clips(src, td / "clips")
    finally:
        sf.write = real_write
    check(
        names and not any(n.endswith(".wav") for n in names)
        and sorted(p.name for p in out.iterdir()) == ["0.wav", "4.wav"],
        f"4e D10: arrow clips written under temp names and renamed ({names[:1]}), none left behind",
    )  # fmt: skip

    def failing_write(path, *a, **k):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    sf.write = failing_write
    try:
        with quiet():
            offline_cli._materialise_arrow_clips(src, td / "clips_fail")
        failed = False
    except OSError:
        failed = True
    finally:
        sf.write = real_write
    check(failed and not list((td / "clips_fail").iterdir()), "4e' D10: a failed clip write leaves no temp file")

    # PersonaPlex driver --silence_user
    import json

    from speech_llm.full_duplex.internal_models.personaplex import offline_inference as ppi

    if mutant == "d10_mkdtemp":
        mutate(ppi, "main", 'sil_tmp = tempfile.TemporaryDirectory(prefix="ppx_silence_user_")',
               'sil_tmp = types.SimpleNamespace(name=tempfile.mkdtemp(prefix="ppx_silence_user_"))')  # fmt: skip
        ppi.main.__globals__["types"] = types
    ind, outd = td / "ppx_in", td / "ppx_out"
    ind.mkdir()
    for i in range(2):
        sf.write(ind / f"{i}.wav", np.full(2400, 0.1, np.float32), 24000)
    qc = td / "qc.jsonl"
    qc.write_text("".join(json.dumps({"index": i, "question": f"q{i}?"}) + "\n" for i in range(2)))
    used = []

    def fake_run_pairs(model, pairs, **kw):
        used.extend(Path(w) for w, _ in pairs)
        assert all(p.is_file() and not sf.read(p)[0].any() for p in used), "silence wavs missing while running"

    saved = (ppi.PersonaPlexModel, ppi.run_pairs, sys.argv)
    ppi.PersonaPlexModel = lambda *a, **k: types.SimpleNamespace(user_text_oracle_words=None)
    ppi.run_pairs = fake_run_pairs
    sys.argv = ["x", "--in_dir", str(ind), "--out_dir", str(outd), "--question_context", str(qc), "--silence_user"]
    try:
        with quiet():
            ppi.main()
    finally:
        ppi.PersonaPlexModel, ppi.run_pairs, sys.argv = saved
    gc.collect()
    check(len(used) == 2 and not used[0].parent.exists(),
          "4f D10: the --silence_user wavs exist while run_pairs runs and are removed after main "
          f"({used[0].parent.name})")  # fmt: skip

    # MoshiRAG reference encoder work dir
    from speech_llm.full_duplex.external_models.moshirag import offline_inference as mri

    saved = (mri.subprocess.Popen, mri._materialize_arc_tokenizer, mri._patched_conditioner_config, mri._wait_for_port)
    mri.subprocess.Popen = lambda *a, **k: types.SimpleNamespace(poll=lambda: None)
    mri._materialize_arc_tokenizer = lambda dest: dest.mkdir(parents=True)
    mri._patched_conditioner_config = lambda repo, tok, dest: (dest.write_text("{}"), dest)[1]
    mri._wait_for_port = lambda *a, **k: None
    if mutant == "d10_mkdtemp":
        mutate(mri, "_start_reference_encoder",
               'work_tmp = tempfile.TemporaryDirectory(prefix="moshirag_refenc_")',
               'work_tmp = types.SimpleNamespace(name=tempfile.mkdtemp(prefix="moshirag_refenc_"))')  # fmt: skip
        mri._start_reference_encoder.__globals__["types"] = types
    try:
        with quiet():
            proc, _url = mri._start_reference_encoder("unused/repo")
    finally:
        mri.subprocess.Popen, mri._materialize_arc_tokenizer, mri._patched_conditioner_config, mri._wait_for_port = (
            saved
        )
    work = Path(proc.work_dir.name)
    alive = (work / "config.json").is_file()
    del proc
    gc.collect()
    check(alive and not work.exists(), "4g D10: MoshiRAG's encoder work dir lives with its Popen and is removed after")

    stopped = []

    def no_port(*a, **k):
        raise TimeoutError("reference encoder not ready")

    saved = (mri.subprocess.Popen, mri._materialize_arc_tokenizer, mri._patched_conditioner_config, mri._wait_for_port,
             mri._terminate)  # fmt: skip
    mri.subprocess.Popen = lambda *a, **k: types.SimpleNamespace(poll=lambda: None)
    mri._materialize_arc_tokenizer = lambda dest: dest.mkdir(parents=True)
    mri._patched_conditioner_config = lambda repo, tok, dest: (dest.write_text("{}"), dest)[1]
    mri._wait_for_port = no_port
    mri._terminate = stopped.append
    try:
        with quiet():
            mri._start_reference_encoder("unused/repo")
    except TimeoutError:
        pass
    finally:
        (mri.subprocess.Popen, mri._materialize_arc_tokenizer, mri._patched_conditioner_config, mri._wait_for_port,
         mri._terminate) = saved  # fmt: skip
    check(len(stopped) == 1, "4g' D10: a reference encoder that never comes up is stopped before the error propagates")

    # MiniCPM-o wav: voices
    from speech_llm.full_duplex.external_models.minicpm_o.duplex import MiniCPMODuplexAdapter

    if mutant == "d10_minicpm_prefix":
        mutate(MiniCPMODuplexAdapter, "voice_path", "voice = path\n", "pass\n")
    a = object.__new__(MiniCPMODuplexAdapter)
    a.snapshot = str(td)
    clip = td / "ref.wav"
    sf.write(clip, np.zeros(1600, np.float32), 16000)
    try:
        got = (a.voice_path(f"wav:{clip}"), a.voice_path(str(clip)))
    except ValueError as e:
        got = repr(e)[:80]
    check(got == (str(clip), str(clip)), f"4h D10: MiniCPM-o takes wav:<path> like the path ({got})")
    sf.write(td / "repo:odd.wav", np.zeros(1600, np.float32), 16000)
    here = os.getcwd()
    os.chdir(td)
    try:
        got = a.voice_path("wav:repo:odd.wav")
    except ValueError as e:
        got = repr(e)[:80]
    finally:
        os.chdir(here)
    check(got == "repo:odd.wav", f"4i D10: a relative wav: file named like repo:... is that file ({got})")


# ---------------------------------------------------------------------------------------------------- 5. D12
def check_d12(mutant):
    from speech_llm.full_duplex.moshi_family import text_trace as tt

    def legacy(tokenizer, ids):
        size = tokenizer.get_piece_size()
        return [
            "<pad>" if int(t) in tt.TEXT_SPECIAL_IDS or int(t) < 0 or int(t) >= size else tokenizer.id_to_piece(int(t))
            for t in ids
        ]

    if mutant == "d12_global":
        mutate(tt, "text_pieces", 'special = getattr(tokenizer, "text_special_ids", TEXT_SPECIAL_IDS)',
               "special = TEXT_SPECIAL_IDS")  # fmt: skip

    class Tok:
        def get_piece_size(self):
            return 10

        def id_to_piece(self, i):
            return f"p{i}"

    class OwnSpecials(Tok):
        text_special_ids = (0, 3)

    ids = [-1, 0, 1, 2, 3, 4, 9, 10]
    check(
        tt.text_pieces(Tok(), ids) == legacy(Tok(), ids), "5a D12: a tokenizer without text_special_ids: the old pieces"
    )
    got = tt.text_pieces(OwnSpecials(), ids)
    check(got == ["<pad>", "<pad>", "p1", "p2", "<pad>", "p4", "p9", "<pad>"],
          f"5b D12: the tokenizer's own specials (0, 3): ids 1 / 2 are its tokens ({got[2:4]})")  # fmt: skip
    try:
        import sentencepiece
        from huggingface_hub import hf_hub_download

        from speech_llm.full_duplex.internal_models.personaplex.models import loaders

        sp = sentencepiece.SentencePieceProcessor(
            hf_hub_download("nvidia/personaplex-7b-v1", loaders.TEXT_TOKENIZER_NAME)
        )
    except Exception as e:
        print(f"SKIP 5c (no PersonaPlex tokenizer: {e!r:.80})")
        return
    ids = list(range(-2, sp.get_piece_size() + 2))
    check(not hasattr(sp, "text_special_ids") and tt.text_pieces(sp, ids) == legacy(sp, ids),
          f"5c D12: the real PersonaPlex SentencePiece model: every id's piece unchanged ({len(ids)} ids)")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    mutant = ap.parse_args().mutant
    with tempfile.TemporaryDirectory() as d:
        bp.write_voice(d)
        clips = bp.write_clips(d)[:3]
        check_d4(d, clips, mutant)
        check_d11(d, clips, mutant)
        check_d9(mutant)
        check_d10(Path(d) / "d10", mutant) if (Path(d) / "d10").mkdir() is None else None
        check_d12(mutant)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
