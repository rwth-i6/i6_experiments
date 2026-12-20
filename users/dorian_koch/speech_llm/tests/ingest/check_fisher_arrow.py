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

Run from the setup root (setup .venv, CPU, ~10 s):
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/ingest/check_fisher_arrow.py [--mutant M]
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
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

import numpy as np

SETUP = os.path.abspath(__file__).rsplit("/recipe/", 1)[0]
sys.path.insert(0, os.path.join(SETUP, "recipe"))
sys.path.insert(0, os.path.join(SETUP, "recipe", "sisyphus"))
sys.path.insert(0, os.path.join(SETUP, "recipe", "speech_llm", "full_duplex"))

os.environ.setdefault("SPEECH_LLM_FISHER_ROOT", "/tmp")  # only for import; tests override _FISHER_ROOT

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


class _FakeTkPath:
    def __init__(self, path: str | Path):
        self.path = str(path)

    def get_path(self) -> str:
        return self.path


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
    job.sph_dirs = [_FakeTkPath(d) for d in sph_dirs]
    job.sph2pipe_path = _FakeTkPath(sph2pipe_dir)
    job.shard = shard
    job.num_shards = num_shards
    job.out_audio = _FakeTkPath(out_dir)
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


def _apply_mutant(name: str):
    """Patch one module function in-memory to verify the guard catches that bug."""
    if name == "skip_fallback":
        orig = fisher_arrow.resolve_fisher_arrow

        def broken(path):
            p = Path(path)
            return (str(p), None) if fisher_arrow.is_fisher_arrow(p) else None

        fisher_arrow.resolve_fisher_arrow = broken
        return lambda: setattr(fisher_arrow, "resolve_fisher_arrow", orig)

    if name == "ignore_part_filter":
        orig = fisher_arrow.FisherArrowStore.entries

        def broken(self, part=None):
            return orig(self, part=None)

        fisher_arrow.FisherArrowStore.entries = broken
        return lambda: setattr(fisher_arrow.FisherArrowStore, "entries", orig)

    if name == "corrupt_sph_read":
        orig = fisher_arrow.FisherArrowStore.sph_bytes

        def broken(self, call_id):
            raw = orig(self, call_id)
            return raw[:-1] + bytes([raw[-1] ^ 0x01])

        fisher_arrow.FisherArrowStore.sph_bytes = broken
        return lambda: setattr(fisher_arrow.FisherArrowStore, "sph_bytes", orig)

    if name == "drop_hash_pin":
        orig = training_corpora.fisher_path
        src = inspect.getsource(orig)
        old = ', hash_overwrite=f"{_FISHER_HASH_ROOT}/{rel}"'
        assert src.count(old) == 1, "mutant anchor drop_hash_pin missing"
        ns = dict(training_corpora.__dict__)
        exec(src.replace(old, ""), ns)
        training_corpora.fisher_path = ns["fisher_path"]
        return lambda: setattr(training_corpora, "fisher_path", orig)

    if name == "no_arrow_redirect":
        orig = training_corpora.fisher_path
        from sisyphus import tk

        def broken(rel: str):
            return tk.Path(
                f"{training_corpora._FISHER_ROOT}/{rel}",
                hash_overwrite=f"{training_corpora._FISHER_HASH_ROOT}/{rel}",
            )

        training_corpora.fisher_path = broken
        return lambda: setattr(training_corpora, "fisher_path", orig)

    if name == "unverified_pack":
        orig = fisher_arrow.verify_fisher_arrow
        fisher_arrow.verify_fisher_arrow = lambda *_a, **_kw: None
        return lambda: setattr(fisher_arrow, "verify_fisher_arrow", orig)

    if name == "duplicate_arrow_sph":
        orig = fisher_prep.FisherSphToWav._list_sources
        src = textwrap.dedent(inspect.getsource(orig))
        old = "ordered = sorted(by_stem.values(), key=lambda x: x[0])"
        new = "ordered = list(by_stem.values()) + list(by_stem.values())[:1]"
        assert src.count(old) == 1, "mutant anchor duplicate_arrow_sph missing"
        ns = dict(fisher_prep.__dict__)
        exec(src.replace(old, new), ns)
        fisher_prep.FisherSphToWav._list_sources = ns["_list_sources"]
        return lambda: setattr(fisher_prep.FisherSphToWav, "_list_sources", orig)

    if name == "mixed_raw_before_arrow":
        orig = fisher_prep.FisherSphToWav._list_sources
        src = textwrap.dedent(inspect.getsource(orig))
        old = "ordered = sorted(by_stem.values(), key=lambda x: x[0])"
        new = "ordered = sorted(by_stem.values(), key=lambda x: (x[2] is not None, x[0]))"
        assert src.count(old) == 1, "mutant anchor mixed_raw_before_arrow missing"
        ns = dict(fisher_prep.__dict__)
        exec(src.replace(old, new), ns)
        fisher_prep.FisherSphToWav._list_sources = ns["_list_sources"]
        return lambda: setattr(fisher_prep.FisherSphToWav, "_list_sources", orig)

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
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS, default=None)
    args = ap.parse_args(argv)

    restore = _apply_mutant(args.mutant) if args.mutant else None
    try:
        try:
            _run_all_checks()
        except AssertionError as e:
            FAILS.append(f"AssertionError: {e}")
    finally:
        if restore is not None:
            restore()

    if FAILS:
        print("FAILED: " + "; ".join(FAILS), file=sys.stderr)
        return 1
    print("check_fisher_arrow: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
