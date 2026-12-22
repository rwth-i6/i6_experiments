"""Guard: lossless HF Arrow Fisher corpus packing, fallback resolution, and downstream reader parity.

Builds a synthetic two-part Fisher corpus (LDC2004S13 / LDC2005S13 + LDC2004T19 / LDC2005T19) with
valid NIST SPHERE headers and distinct channel A/B audio, packs it via ``fisher_arrow.pack_fisher_arrow``,
and verifies:
  [1] Lossless byte-for-byte packing, schema detection, and corruption detection.
  [2] Dual-mode path resolution (unpacked LDC vs direct Arrow vs missing-LDC fallback) and
      ``training_corpora.fisher_path`` hash preservation + Sisyphus ``available()`` on Arrow-only roots.
  [3] ``FisherSphToWav`` byte-for-byte wav parity across raw LDC, direct ``[arrow, arrow]``,
      fallback missing LDC, single-part fallback, and sharded runs.
  [4] ``cutset_jobs.create_fisher_manifest`` exact CutSet parity across raw, direct Arrow, and fallback.
  [5] ``fisher_twosided_main`` exact ``calls.json``, ``call_words``, and ``_decode_call`` parity
      (including cross-mode 2-root ``calls.json`` read from a single Arrow root).
  [6] Raw-only source order equals pinned verbatim copies of the listings (below): ``FisherSphToWav`` shards by
      the global absolute-path sort (duplicate stems kept), ``fisher_twosided_main`` raw index lets the last dir win.

Run from the setup root (setup .venv, CPU, ~10 s):
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/ingest/check_fisher_arrow.py [--mutant M]
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SETUP = os.path.abspath(__file__).rsplit("/recipe/", 1)[0]
sys.path.insert(0, os.path.join(SETUP, "recipe"))
sys.path.insert(0, os.path.join(SETUP, "recipe", "sisyphus"))
sys.path.insert(0, os.path.join(SETUP, "recipe", "speech_llm", "full_duplex"))

os.environ.setdefault("SPEECH_LLM_FISHER_ROOT", "/tmp")  # only for import; tests override _FISHER_ROOT

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import FakePath, patched, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import fisher_prep  # noqa: E402
from moshi_family.ingest import fisher_arrow, fisher_twosided_main as fts  # noqa: E402
from speech_llm.full_duplex.sis_recipe.datasets import cutset_jobs  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank import training_corpora  # noqa: E402

SR = 8000
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(f"{name}: {detail}" if detail else name)
    return ok


def _write_fake_sph2pipe(bin_dir: Path) -> Path:
    """Write an executable Python stub of ``sph2pipe`` that decodes our synthetic SPHERE PCM files."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "sph2pipe"
    code = textwrap.dedent(
        """\
        #!/usr/bin/env python3
        import io, re, struct, sys, wave

        args = sys.argv[1:]
        ch = 1
        i = 0
        pos = []
        while i < len(args):
            if args[i] == "-c":
                ch = int(args[i + 1])
                i += 2
            elif args[i] == "-f":
                i += 2
            elif args[i].startswith("-"):
                i += 1
            else:
                pos.append(args[i])
                i += 1
        infile = pos[0]
        outfile = pos[1] if len(pos) > 1 else None
        raw = open(infile, "rb").read()
        head = raw[:1024].decode("latin-1")
        hdr = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\\w+) -i (\\d+)$", head, flags=re.M)}
        n_ch = hdr["channel_count"]
        sr = hdr["sample_rate"]
        n_samp = hdr["sample_count"]
        pcm = struct.unpack(f"<{n_samp * n_ch}h", raw[1024 : 1024 + n_samp * n_ch * 2])
        mono = pcm[ch - 1 :: n_ch] if n_ch > 1 else pcm
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(struct.pack(f"<{len(mono)}h", *mono))
        data = buf.getvalue()
        if outfile:
            open(outfile, "wb").write(data)
        else:
            sys.stdout.buffer.write(data)
        """
    )
    script.write_text(code, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def _make_sph_bytes(seed: int, n_samples: int, channels: int = 2) -> bytes:
    """Create a synthetic NIST SPHERE file with a 1024-byte header and distinct per-channel int16 PCM."""
    header = (
        "NIST_1A\n   1024\n"
        f"sample_count -i {n_samples}\n"
        f"sample_rate -i {SR}\n"
        f"channel_count -i {channels}\n"
        "sample_n_bytes -i 2\n"
        "end_head\n"
    ).encode("latin-1")
    header = header.ljust(1024, b" ")
    rng = np.random.default_rng(seed)
    a = rng.integers(-12000, 12000, size=n_samples, dtype=np.int16)
    if channels == 1:
        return header + a.tobytes()
    b = rng.integers(-12000, 12000, size=n_samples, dtype=np.int16)
    interleaved = np.empty(n_samples * 2, dtype=np.int16)
    interleaved[0::2] = a
    interleaved[1::2] = b
    return header + interleaved.tobytes()


def _make_transcript(call_id: str, dur_s: float) -> str:
    return (
        f"# {call_id}.sph\n"
        "# Transcribed at the LDC\n\n"
        f"0.40 {min(1.80, dur_s - 0.2):.2f} A: hello from caller {call_id}\n\n"
        f"2.00 {min(3.50, dur_s - 0.1):.2f} B: hi there reply {call_id}\n"
    )


def _build_synthetic_fisher(root: Path) -> dict[str, tuple[int, str, str]]:
    """Build a synthetic two-part LDC Fisher directory tree; returns call specs."""
    specs = {
        "fe_03_00001": (1, "fisher_eng_tr_sp_d1/audio/000/fe_03_00001.sph", "000/fe_03_00001.txt", 4.0, 2),
        "fe_03_00002": (1, "fisher_eng_tr_sp_d1/audio/000/fe_03_00002.sph", "000/fe_03_00002.txt", 5.0, 2),
        "fe_03_00003": (1, "fisher_eng_tr_sp_d1/audio/000/fe_03_00003.sph", "000/fe_03_00003.txt", 4.0, 1),
        "fe_03_05851": (2, "fe_03_p2_sph1/audio/058/fe_03_05851.sph", "058/fe_03_05851.txt", 6.0, 2),
        "fe_03_05852": (2, "fe_03_p2_sph1/audio/058/fe_03_05852.sph", "058/fe_03_05852.txt", 7.0, 2),
    }
    for idx, (cid, (part, srel, trel, dur, ch)) in enumerate(specs.items()):
        sph_root = root / ("LDC2004S13" if part == 1 else "LDC2005S13")
        trans_root = root / (
            "LDC2004T19/fe_03_p1_tran/data/trans" if part == 1 else "LDC2005T19/fe_03_p2_tran/data/trans"
        )
        sp = sph_root / srel
        tp = trans_root / trel
        sp.parent.mkdir(parents=True, exist_ok=True)
        tp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_bytes(_make_sph_bytes(100 + idx, int(dur * SR), channels=ch))
        tp.write_text(_make_transcript(cid, dur), encoding="utf-8")
    return {cid: (p, sr, tr) for cid, (p, sr, tr, _, _) in specs.items()}


def _run_sph_to_wav(
    sph_dirs: list[Path],
    sph2pipe_dir: Path,
    out_dir: Path,
    shard: int | None = None,
    num_shards: int | None = None,
) -> dict[str, bytes]:
    """Drive the real ``FisherSphToWav.run`` via a Sisyphus-free shim; returns ``{wav_name: bytes}``."""
    shim_cls = type(
        "SphToWavShim", (), {k: v for k, v in fisher_prep.FisherSphToWav.__dict__.items() if not k.startswith("__")}
    )
    job = shim_cls()
    job.sph_dirs = [FakePath(d) for d in sph_dirs]
    job.sph2pipe_path = FakePath(sph2pipe_dir)
    job.shard = shard
    job.num_shards = num_shards
    job.out_audio = FakePath(out_dir)
    job.rqmt = {"cpu": 4, "mem": 4, "time": 1}
    items, _ = job._list_sources()
    stems = [src if arr is not None else Path(src).stem for src, arr in items]
    assert len(stems) == len(set(stems)), f"duplicate sph entries in FisherSphToWav: {stems}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        job.run()
    return {p.name: p.read_bytes() for p in sorted(out_dir.glob("*.wav"))}


def _run_all_checks() -> None:
    from datasets import Dataset

    with tempfile.TemporaryDirectory(prefix="check_fisher_arrow.") as tmp_str:
        tmp = Path(tmp_str)
        raw_root = tmp / "raw_fisher"
        arrow_dir = raw_root / "arrow"
        _build_synthetic_fisher(raw_root)
        sph2pipe_dir = _write_fake_sph2pipe(tmp / "bin")

        # --- [1] Pack, schema detection, lossless verification, corruption detection ---
        try:
            with (
                open(os.devnull, "w") as devnull,
                contextlib.redirect_stdout(devnull),
                contextlib.redirect_stderr(devnull),
            ):
                stats = fisher_arrow.pack_fisher_arrow(raw_root, arrow_dir)
                other_ds = tmp / "other_hf"
                Dataset.from_list([{"id": "x", "val": 1}]).save_to_disk(str(other_ds))
        except RuntimeError as e:
            check("[1a] pack, schema detection, lossless verify, zero-copy header", False, str(e))
            return

        ok1 = (
            stats["n_calls"] == 5
            and fisher_arrow.is_fisher_arrow(arrow_dir)
            and not fisher_arrow.is_fisher_arrow(other_ds)
            and not fisher_arrow.is_fisher_arrow(raw_root / "LDC2004S13")
            and fisher_arrow.verify_fisher_arrow(raw_root, arrow_dir) is None
        )
        store = fisher_arrow.FisherArrowStore(arrow_dir)
        raw_head = (raw_root / "LDC2004S13/fisher_eng_tr_sp_d1/audio/000/fe_03_00001.sph").read_bytes()[:1024]
        ok1 &= store.sph_header_bytes("fe_03_00001") == raw_head
        check("[1a] pack, schema detection, lossless verify, zero-copy header", ok1, f"n={stats['n_calls']}")

        # Corruption detection: flip 1 byte in a copy of raw_root (.sph and .txt)
        corrupt_root = tmp / "corrupt_fisher"
        shutil.copytree(raw_root / "LDC2004S13", corrupt_root / "LDC2004S13")
        shutil.copytree(raw_root / "LDC2005S13", corrupt_root / "LDC2005S13")
        shutil.copytree(raw_root / "LDC2004T19", corrupt_root / "LDC2004T19")
        shutil.copytree(raw_root / "LDC2005T19", corrupt_root / "LDC2005T19")
        sph_f = corrupt_root / "LDC2004S13/fisher_eng_tr_sp_d1/audio/000/fe_03_00001.sph"
        orig_sph = sph_f.read_bytes()
        sph_f.write_bytes(orig_sph[:-1] + bytes([orig_sph[-1] ^ 0xFF]))
        err_sph = fisher_arrow.verify_fisher_arrow(corrupt_root, arrow_dir)
        sph_f.write_bytes(orig_sph)
        txt_f = corrupt_root / "LDC2004T19/fe_03_p1_tran/data/trans/000/fe_03_00001.txt"
        txt_f.write_text(txt_f.read_text(encoding="utf-8") + "x", encoding="utf-8")
        err_txt = fisher_arrow.verify_fisher_arrow(corrupt_root, arrow_dir)
        check("[1b] verify catches 1-byte sph and transcript corruption", bool(err_sph and err_txt))

        # --- [2] Dual-mode path resolution, fallback, and Sisyphus hash pinning ---
        arrow_only = tmp / "arrow_only_fisher"
        shutil.copytree(arrow_dir, arrow_only / "arrow")
        res_raw = fisher_arrow.resolve_fisher_arrow(raw_root / "LDC2004S13")
        res_direct = fisher_arrow.resolve_fisher_arrow(arrow_dir)
        res_p1_s = fisher_arrow.resolve_fisher_arrow(arrow_only / "LDC2004S13")
        res_p2_s = fisher_arrow.resolve_fisher_arrow(arrow_only / "LDC2005S13")
        res_p1_t = fisher_arrow.resolve_fisher_arrow(arrow_only / "LDC2004T19/fe_03_p1_tran/data/trans")
        res_p2_t = fisher_arrow.resolve_fisher_arrow(arrow_only / "LDC2005T19/fe_03_p2_tran/data/trans")
        res_other = fisher_arrow.resolve_fisher_arrow(tmp / "not_fisher/missing")
        want_arrow = str(arrow_only / "arrow")
        ok2a = (
            res_raw is None
            and res_direct == (str(arrow_dir), None)
            and res_p1_s == (want_arrow, 1)
            and res_p2_s == (want_arrow, 2)
            and res_p1_t == (want_arrow, 1)
            and res_p2_t == (want_arrow, 2)
            and res_other is None
        )
        check("[2a] resolve_fisher_arrow: raw, direct, missing-LDC fallback, non-Fisher None", ok2a)

        rels = (
            "LDC2004S13",
            "LDC2005S13",
            "LDC2004T19/fe_03_p1_tran/data/trans",
            "LDC2005T19/fe_03_p2_tran/data/trans",
        )
        old_root = training_corpora._FISHER_ROOT
        try:
            training_corpora._FISHER_ROOT = str(raw_root)
            raw_paths = [training_corpora.fisher_path(r) for r in rels]
            training_corpora._FISHER_ROOT = str(arrow_only)
            arrow_paths = [training_corpora.fisher_path(r) for r in rels]
        finally:
            training_corpora._FISHER_ROOT = old_root

        ok2b = (
            all(p.get_path() == f"{raw_root}/{r}" and p.available() for p, r in zip(raw_paths, rels))
            and all(
                p.get_path() == f"{arrow_only}/{r}" and p.available() and pickle.loads(pickle.dumps(p)).available()
                for p, r in zip(arrow_paths, rels)
            )
            and all(a._sis_hash() == b._sis_hash() for a, b in zip(raw_paths, arrow_paths))
        )
        check("[2b] training_corpora.fisher_path keeps part path, available() & hash on Arrow-only root", ok2b)

        # --- [3] FisherSphToWav parity ---
        raw_sph_dirs = [raw_root / "LDC2004S13", raw_root / "LDC2005S13"]
        wavs_raw = _run_sph_to_wav(raw_sph_dirs, sph2pipe_dir, tmp / "wav_raw")
        wavs_direct = _run_sph_to_wav([arrow_dir, arrow_dir], sph2pipe_dir, tmp / "wav_direct")
        wavs_fallback = _run_sph_to_wav(
            [arrow_only / "LDC2004S13", arrow_only / "LDC2005S13"], sph2pipe_dir, tmp / "wav_fallback"
        )
        wavs_p1_only = _run_sph_to_wav([arrow_only / "LDC2004S13"], sph2pipe_dir, tmp / "wav_p1")
        wavs_sh0_raw = _run_sph_to_wav(raw_sph_dirs, sph2pipe_dir, tmp / "wav_sh0_r", shard=0, num_shards=2)
        wavs_sh0_arr = _run_sph_to_wav([arrow_dir, arrow_dir], sph2pipe_dir, tmp / "wav_sh0_a", shard=0, num_shards=2)
        wavs_sh1_arr = _run_sph_to_wav([arrow_dir, arrow_dir], sph2pipe_dir, tmp / "wav_sh1_a", shard=1, num_shards=2)
        # Mixed layouts: [raw_p1, full_arrow] (no duplicate p1) and [fallback_p1, raw_p2] (same shard order)
        wavs_mix_p1_full = _run_sph_to_wav([raw_root / "LDC2004S13", arrow_dir], sph2pipe_dir, tmp / "wav_mix_p1_full")
        wavs_sh0_mix = _run_sph_to_wav(
            [arrow_only / "LDC2004S13", raw_root / "LDC2005S13"],
            sph2pipe_dir,
            tmp / "wav_sh0_mix",
            shard=0,
            num_shards=2,
        )

        ok3 = (
            len(wavs_raw) == 10
            and wavs_direct == wavs_raw
            and wavs_fallback == wavs_raw
            and wavs_mix_p1_full == wavs_raw
            and sorted(wavs_p1_only)
            == [
                "fe_03_00001A.wav",
                "fe_03_00001B.wav",
                "fe_03_00002A.wav",
                "fe_03_00002B.wav",
                "fe_03_00003A.wav",
                "fe_03_00003B.wav",
            ]
            and wavs_sh0_arr == wavs_sh0_raw
            and wavs_sh0_mix == wavs_sh0_raw
            and {**wavs_sh0_arr, **wavs_sh1_arr} == wavs_raw
        )
        check("[3] FisherSphToWav byte-for-byte parity (raw, arrow, fallback, mixed, p1-only, shards)", ok3)

        # --- [4] cutset_jobs.create_fisher_manifest parity ---
        raw_t1 = raw_root / "LDC2004T19/fe_03_p1_tran/data/trans"
        raw_t2 = raw_root / "LDC2005T19/fe_03_p2_tran/data/trans"
        fb_t1 = arrow_only / "LDC2004T19/fe_03_p1_tran/data/trans"
        fb_t2 = arrow_only / "LDC2005T19/fe_03_p2_tran/data/trans"
        cs_raw = cutset_jobs.create_fisher_manifest(
            subset=2,
            fisher_recording_dir=tmp / "wav_raw",
            fisher_transcript_dir_1=raw_t1,
            fisher_transcript_dir_2=raw_t2,
        )
        cs_direct = cutset_jobs.create_fisher_manifest(
            subset=2,
            fisher_recording_dir=tmp / "wav_raw",
            fisher_transcript_dir_1=arrow_dir,
            fisher_transcript_dir_2=arrow_dir,
        )
        cs_fb = cutset_jobs.create_fisher_manifest(
            subset=2, fisher_recording_dir=tmp / "wav_raw", fisher_transcript_dir_1=fb_t1, fisher_transcript_dir_2=fb_t2
        )
        d_raw = [c.to_dict() for c in cs_raw]
        p2_raw_sups = cutset_jobs.create_supervisions_fe(
            "fe05851", raw_t2 / "058/fe_03_05851.txt", "fe05851_user", "fe05851_agent"
        )
        p2_arr_sups = cutset_jobs.create_supervisions_fe(
            "fe05851",
            fb_t2 / "058/fe_03_05851.txt",
            "fe05851_user",
            "fe05851_agent",
            transcript_text=store.trans_text("fe_03_05851", part=2),
        )
        ok4 = (
            len(d_raw) == 2
            and [c.to_dict() for c in cs_direct] == d_raw
            and [c.to_dict() for c in cs_fb] == d_raw
            and [s.to_dict() for s in p2_arr_sups] == [s.to_dict() for s in p2_raw_sups]
        )
        check("[4] cutset_jobs.create_fisher_manifest exact CutSet parity (raw, direct, fallback, p2)", ok4)

        # --- [5] fisher_twosided_main parity (select, words, decode) ---
        sel_raw, sel_dir, sel_fb, sel_mix, sel_one = (
            tmp / "calls_raw.json",
            tmp / "calls_direct.json",
            tmp / "calls_fb.json",
            tmp / "calls_mix.json",
            tmp / "calls_one.json",
        )
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            fts.main(
                [
                    "select",
                    "--sph_dirs",
                    str(raw_sph_dirs[0]),
                    str(raw_sph_dirs[1]),
                    "--trans_dirs",
                    str(raw_t1),
                    str(raw_t2),
                    "--hours",
                    "0",
                    "--seed",
                    "0",
                    "--min_call_s",
                    "1",
                    "--out",
                    str(sel_raw),
                ]
            )
            fts.main(
                [
                    "select",
                    "--sph_dirs",
                    str(arrow_dir),
                    str(arrow_dir),
                    "--trans_dirs",
                    str(arrow_dir),
                    str(arrow_dir),
                    "--hours",
                    "0",
                    "--seed",
                    "0",
                    "--min_call_s",
                    "1",
                    "--out",
                    str(sel_dir),
                ]
            )
            fts.main(
                [
                    "select",
                    "--sph_dirs",
                    str(arrow_only / "LDC2004S13"),
                    str(arrow_only / "LDC2005S13"),
                    "--trans_dirs",
                    str(fb_t1),
                    str(fb_t2),
                    "--hours",
                    "0",
                    "--seed",
                    "0",
                    "--min_call_s",
                    "1",
                    "--out",
                    str(sel_fb),
                ]
            )
            fts.main(
                [
                    "select",
                    "--sph_dirs",
                    str(raw_sph_dirs[0]),
                    str(arrow_dir),
                    "--trans_dirs",
                    str(raw_t1),
                    str(arrow_dir),
                    "--hours",
                    "0",
                    "--seed",
                    "0",
                    "--min_call_s",
                    "1",
                    "--out",
                    str(sel_mix),
                ]
            )
            fts.main(
                [
                    "select",
                    "--sph_dirs",
                    str(arrow_dir),
                    "--trans_dirs",
                    str(arrow_dir),
                    "--hours",
                    "0",
                    "--seed",
                    "0",
                    "--min_call_s",
                    "1",
                    "--out",
                    str(sel_one),
                ]
            )
        raw_txt = sel_raw.read_text(encoding="utf-8")
        raw_manifest = json.loads(raw_txt)
        one_manifest = json.loads(sel_one.read_text(encoding="utf-8"))
        ok5a = (
            [c["id"] for c in raw_manifest["calls"]] == ["fe_03_00001", "fe_03_00002", "fe_03_05851", "fe_03_05852"]
            and sel_dir.read_text(encoding="utf-8") == raw_txt
            and sel_fb.read_text(encoding="utf-8") == raw_txt
            and sel_mix.read_text(encoding="utf-8") == raw_txt
            and [c["id"] for c in one_manifest["calls"]] == [c["id"] for c in raw_manifest["calls"]]
            and [c["dur"] for c in one_manifest["calls"]] == [c["dur"] for c in raw_manifest["calls"]]
        )
        check(
            "[5a] fisher_twosided_main select: byte-identical calls.json (raw, [arrow,arrow], fallback, single)", ok5a
        )

        class _StubAsr:
            def transcribe_words_many(
                self, clips: list[np.ndarray], sr: int, batch_size: int | None = None
            ) -> list[list[dict[str, object]]]:
                return [
                    [{"text": f"w{i}_{len(c)}_{round(float(c[0]) * 1000)}", "start": 0.1, "end": 0.2}]
                    for i, c in enumerate(clips)
                ]

        sp_bin = str(sph2pipe_dir / "sph2pipe")
        asr = _StubAsr()
        calls_list = raw_manifest["calls"]
        configs = {
            "raw": ([str(raw_sph_dirs[0]), str(raw_sph_dirs[1])], [str(raw_t1), str(raw_t2)]),
            "direct": ([str(arrow_dir), str(arrow_dir)], [str(arrow_dir), str(arrow_dir)]),
            "fallback": ([str(arrow_only / "LDC2004S13"), str(arrow_only / "LDC2005S13")], [str(fb_t1), str(fb_t2)]),
            "single": ([str(arrow_dir)], [str(arrow_dir)]),
        }
        words_by_cfg = {}
        audio_by_cfg = {}
        try:
            for cfg_name, (s_dirs, t_dirs) in configs.items():
                stores: dict = {}
                words_by_cfg[cfg_name] = [fts.call_words(asr, c, sp_bin, 8, s_dirs, t_dirs, stores) for c in calls_list]
                audio_by_cfg[cfg_name] = [fts._decode_call(sp_bin, c, s_dirs, stores) for c in calls_list]
            ok5b = all(words_by_cfg[k] == words_by_cfg["raw"] for k in ("direct", "fallback", "single"))
            ok5b &= all(
                np.array_equal(a1, a0) and np.array_equal(b1, b0)
                for k in ("direct", "fallback", "single")
                for (a0, b0), (a1, b1) in zip(audio_by_cfg["raw"], audio_by_cfg[k])
            )
            check("[5b] fisher_twosided_main call_words & _decode_call exact parity across all modes", ok5b)
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            check("[5b] fisher_twosided_main call_words & _decode_call exact parity across all modes", False, str(e))

    _check_raw_order()


# --- [6] pinned verbatim copies of the listings: their order fixes finished jobs' outputs (output reference) ---
# fisher_prep.FisherSphToWav._list_sources
def _old_list_sources(self) -> tuple[list[tuple[str, str | None]], dict]:
    """List ``(path_or_call_id, arrow_dir_or_None)`` items for this shard across LDC dirs and Arrow datasets."""
    from speech_llm.full_duplex.moshi_family.ingest.fisher_arrow import (
        FisherArrowStore,
        infer_ldc_part,
        resolve_fisher_arrow,
    )

    stores: dict[str, FisherArrowStore] = {}
    # stem -> ((part, relpath), src, arrow_path_or_None); raw takes precedence over Arrow on duplicates
    by_stem: dict[str, tuple[tuple[int, str], str, str | None]] = {}
    seen_ids: set[str] = set()
    raw_roots: list[tuple[int, str]] = []
    arrow_roots: list[tuple[str, int | None]] = []
    for dir_idx, d in enumerate(self.sph_dirs):
        root = d.get_path()
        resolved = resolve_fisher_arrow(root)
        if resolved is not None:
            arrow_roots.append(resolved)
        else:
            raw_roots.append((dir_idx, root))

    if not arrow_roots:
        raw_paths: list[str] = []
        for _, root in raw_roots:
            for pat in ("**/*.sph", "**/*.SPH"):
                raw_paths.extend(glob.glob(os.path.join(root, pat), recursive=True))
        items: list[tuple[str, str | None]] = [(p, None) for p in sorted(set(raw_paths))]
        if self.num_shards is not None:
            items = items[self.shard :: self.num_shards]
        return items, stores

    for dir_idx, root in raw_roots:
        raw_part = infer_ldc_part(root) or (dir_idx + 1)
        matches: list[str] = []
        for pat in ("**/*.sph", "**/*.SPH"):
            matches.extend(glob.glob(os.path.join(root, pat), recursive=True))
        for p in sorted(set(matches)):
            stem = Path(p).stem
            if stem not in seen_ids:
                seen_ids.add(stem)
                rel = Path(p).relative_to(root).as_posix()
                by_stem[stem] = ((raw_part, rel), p, None)

    for arrow_path, part in arrow_roots:
        store = stores.setdefault(arrow_path, FisherArrowStore(arrow_path))
        for entry in store.entries(part=part):
            if entry.call_id not in seen_ids:
                seen_ids.add(entry.call_id)
                by_stem[entry.call_id] = ((entry.part, entry.sph_relpath), entry.call_id, arrow_path)

    ordered = sorted(by_stem.values(), key=lambda x: x[0])
    items = [(src, arr) for _, src, arr in ordered]
    if self.num_shards is not None:
        items = items[self.shard :: self.num_shards]
    return items, stores


# fisher_twosided_main._index_corpus
def _old_index_corpus(
    dirs: list[str], ext: str, stores: dict[str, fisher_arrow.FisherArrowStore]
) -> tuple[dict[str, tuple[int, str]], dict[str, str]]:
    """Index ``.sph`` or ``.txt`` calls across unpacked LDC dirs and/or Fisher Arrow datasets."""
    resolved = [fisher_arrow.resolve_fisher_arrow(d) for d in dirs]
    out: dict[str, tuple[int, str]] = {}
    arrow_by_call: dict[str, str] = {}
    same_unfiltered = (
        len(dirs) >= 2 and resolved[0] is not None and all(r == resolved[0] and r[1] is None for r in resolved)
    )
    if same_unfiltered:
        arrow_path = resolved[0][0]
        store = stores.setdefault(arrow_path, fisher_arrow.FisherArrowStore(arrow_path))
        for e in store.entries():
            rel = e.sph_relpath if ext == ".sph" else e.trans_relpath
            if not rel.endswith(ext):
                continue
            root_idx = min(max(e.part - 1, 0), len(dirs) - 1)
            out[e.call_id] = (root_idx, rel)
            arrow_by_call[e.call_id] = arrow_path
        return out, arrow_by_call

    # index raw dirs first so a mixed [raw_part1, full_arrow] call never clobbers raw entries
    for i, (d, res) in enumerate(zip(dirs, resolved)):
        if res is None:
            for p in glob.glob(os.path.join(d, "**", "*" + ext), recursive=True):
                out[os.path.basename(p)[: -len(ext)]] = (i, os.path.relpath(p, d))
    for i, res in enumerate(resolved):
        if res is not None:
            arrow_path, part = res
            store = stores.setdefault(arrow_path, fisher_arrow.FisherArrowStore(arrow_path))
            for e in store.entries(part=part):
                rel = e.sph_relpath if ext == ".sph" else e.trans_relpath
                if e.call_id not in out and rel.endswith(ext):
                    out[e.call_id] = (i, rel)
                    arrow_by_call[e.call_id] = arrow_path
    return out, arrow_by_call


def _check_raw_order() -> None:
    """[6] Two raw dirs given out of path order (``/z``, ``/a``) plus a stem in both: today's listings must equal the
    old ones (shard membership of a finished ``FisherSphToWav`` must never move under an unchanged hash)."""
    with tempfile.TemporaryDirectory() as td:
        z, a = Path(td) / "z" / "raw", Path(td) / "a" / "raw"
        for p in (z / "fe_03_00001.sph", a / "fe_03_00002.sph", z / "d1" / "fe_03_00003.sph", a / "fe_03_00003.sph"):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
        dirs = [str(z), str(a)]
        same, first = True, None
        for shard, n in ((None, None), (0, 2), (1, 2)):
            job = SimpleNamespace(sph_dirs=[FakePath(d) for d in dirs], shard=shard, num_shards=n)
            got = fisher_prep.FisherSphToWav._list_sources(job)[0]
            same &= got == _old_list_sources(job)[0] and len(got) == (4 if n is None else 2)
            first = got[0][0] if shard == 0 else first
        check(
            "[6a] FisherSphToWav raw-only listing = old global path sort (shards; a stem in both dirs listed twice)",
            same and first == str(a / "fe_03_00002.sph"),
            f"shard 0 of 2 starts with {first}",
        )
        got = fts._index_corpus(dirs, ".sph", {})[0]
        check(
            "[6b] fisher_twosided_main raw index = old one (a stem in both dirs: the last dir wins)",
            got == _old_index_corpus(dirs, ".sph", {})[0] and got["fe_03_00003"][0] == 1,
            str(got.get("fe_03_00003")),
        )


def _mutant(name: str | None):
    """The context in which mutant ``name`` (one bug the guard must catch) is live; None: no mutant."""
    if name is None:
        return contextlib.nullcontext()
    if name == "skip_fallback":
        return patched(
            fisher_arrow,
            "resolve_fisher_arrow",
            lambda path: (str(path), None) if fisher_arrow.is_fisher_arrow(path) else None,
        )
    store_cls = fisher_arrow.FisherArrowStore
    if name == "ignore_part_filter":
        entries = store_cls.entries
        return patched(store_cls, "entries", lambda self, part=None: entries(self, part=None))
    if name == "corrupt_sph_read":
        sph_bytes = store_cls.sph_bytes

        def flipped(self, call_id):
            raw = sph_bytes(self, call_id)
            return raw[:-1] + bytes([raw[-1] ^ 0x01])

        return patched(store_cls, "sph_bytes", flipped)
    if name == "drop_hash_pin":
        return source_mutant(training_corpora, "fisher_path", ', hash_overwrite=f"{_FISHER_HASH_ROOT}/{rel}"', "")
    if name == "no_arrow_redirect":
        from sisyphus import tk

        def broken(rel: str):
            return tk.Path(
                f"{training_corpora._FISHER_ROOT}/{rel}",
                hash_overwrite=f"{training_corpora._FISHER_HASH_ROOT}/{rel}",
            )

        return patched(training_corpora, "fisher_path", broken)
    if name == "unverified_pack":
        return patched(fisher_arrow, "verify_fisher_arrow", lambda *_a, **_kw: None)
    ordered = "ordered = sorted(by_stem.values(), key=lambda x: x[0])"
    if name == "duplicate_arrow_sph":
        new = "ordered = list(by_stem.values()) + list(by_stem.values())[:1]"
        return source_mutant(fisher_prep.FisherSphToWav, "_list_sources", ordered, new)
    if name == "mixed_raw_before_arrow":
        new = "ordered = sorted(by_stem.values(), key=lambda x: (x[2] is not None, x[0]))"
        return source_mutant(fisher_prep.FisherSphToWav, "_list_sources", ordered, new)
    if name == "raw_listing_by_name":
        old = "[(p, None) for p in sorted(set(raw_paths))]"
        new = "[(p, None) for p in sorted(set(raw_paths), key=os.path.basename)]"
        return source_mutant(fisher_prep.FisherSphToWav, "_list_sources", old, new)
    if name == "index_first_wins":
        old = "out[os.path.basename(p)[: -len(ext)]] = (i, os.path.relpath(p, d))"
        new = "out.setdefault(os.path.basename(p)[: -len(ext)], (i, os.path.relpath(p, d)))"
        return source_mutant(fts, "_index_corpus", old, new)
    raise ValueError(f"unknown mutant: {name}")


MUTANTS = (
    "skip_fallback",
    "ignore_part_filter",
    "corrupt_sph_read",
    "drop_hash_pin",
    "no_arrow_redirect",
    "unverified_pack",
    "duplicate_arrow_sph",
    "mixed_raw_before_arrow",
    "raw_listing_by_name",
    "index_first_wins",
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS, default=None)
    args = ap.parse_args(argv)

    with _mutant(args.mutant):
        try:
            _run_all_checks()
        except AssertionError as e:
            FAILS.append(f"AssertionError: {e}")

    if FAILS:
        print("FAILED: " + "; ".join(FAILS), file=sys.stderr)
        return 1
    print("check_fisher_arrow: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
