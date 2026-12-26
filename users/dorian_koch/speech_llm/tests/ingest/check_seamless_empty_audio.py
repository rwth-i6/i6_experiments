"""Guard: a new Seamless download never lists an interaction with empty audio, the reader skips one that a finished
download did list, and concurrent downloads on one node do not delete each other's archives.

A finished improvised/dev download shard lists an interaction whose two FLACs are 0 bytes / 0 s (the source recording
had no samples). ``separation/benchmark_main`` raised on it (``LibsndfileError``), the encode worker only logged it as
a failed interaction.
  [1] the real worker (``seamless_download_main.main``, tar of one good and one empty recording pair): by default no
      FLAC for the empty pair and a manifest listing the good interaction only; with ``--list_empty_audio`` (the
      legacy behaviour of the finished jobs) the empty FLAC and its listing stay.
  [2] the real knob: ``seamless_audio_dir`` pins the four finished improvised/dev downloads to
      ``list_empty_audio=True`` with their old job ids and builds a new split's downloads with False; no job copies
      the pin; ``SeamlessAudioDownloadJob.run`` passes ``--list_empty_audio`` exactly when the knob is True.
  [3] the real reader (``transcript_util.seamless_interactions``) on a corpus of the finished shard's shape and on
      the finished shard itself: records with an empty file are skipped with one log line; a record naming a missing
      file is NOT skipped (the consumer raises on it, as before).
  [4] the real consumers on it: ``separation/benchmark_main.main`` (stub separator) and ``seamless_encode_main``
      (real Mimi, CPU) see the same interactions and no failure.
  [5] two downloads of the same archive on one node (same tmp dir, one inside the other's extraction) both finish.
  [6] CAN FAIL: a worker that writes the empty FLAC, a manifest that lists it, a reader without the skip, a reader
      that also skips a missing file, a pin never applied, a knob that never reaches the worker, a shared archive
      cache dir.

From the setup root, CPU (~2 min):
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/ingest/check_seamless_empty_audio.py
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus"]
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import FakePath, patched, source_mutant  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from speech_llm.full_duplex.data import transcript_util  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.legacy.data import seamless_download_main as dl  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.legacy.data import seamless_encode_main  # noqa: E402
from speech_llm.full_duplex.evaluations.separation import benchmark_main  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import seamless_jobs as SJ  # noqa: E402
from sisyphus import tk  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.hashing import legacy_pins as LP  # noqa: E402

FAILS: list[str] = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


@dataclass
class Download:
    """What one run of the download worker left: its output dir and the keys its manifest lists."""

    out: Path
    keys: list[str]
    flac_sizes: dict[str, int]


def tar_with(path: Path, samples: dict[str, int]) -> None:
    """A WebDataset-like tar with ``<fid>.wav`` (48 kHz, ``samples[fid]`` samples of noise) and ``<fid>.json``."""
    rng = np.random.default_rng(0)
    with tarfile.open(path, "w") as tf:
        for fid, n in samples.items():
            buf = io.BytesIO()
            sf.write(buf, (0.1 * rng.standard_normal(n)).astype(np.float32), 48000, format="WAV")
            for name, blob in ((f"{fid}.wav", buf.getvalue()), (f"{fid}.json", b'{"metadata:transcript": []}')):
                info = tarfile.TarInfo(f"a/{name}")
                info.size = len(blob)
                tf.addfile(info, io.BytesIO(blob))


def make_inputs(root: Path) -> tuple[Path, Path]:
    """(shard json, tar): interaction G of two good recordings, interaction E of two recordings without samples."""
    root.mkdir(parents=True, exist_ok=True)
    tar = root / "shard.tar"
    tar_with(tar, {"G_P1": 48000, "G_P2": 72000, "E_P1": 0, "E_P2": 0})
    interactions = [
        {"key": key, "files": [{"file_id": f"{key}_P{k}", "batch_idx": 0, "archive_idx": 0} for k in (1, 2)]}
        for key in ("G", "E")
    ]
    shard = root / "shard.json"
    shard.write_text(json.dumps({"label": "improvised", "split": "dev", "interactions": interactions}))
    return shard, tar


def run_main(main, *argv):
    old = sys.argv
    sys.argv = ["main", *argv]
    try:
        main()
    finally:
        sys.argv = old


def fake_download(tar: Path, caches: list[str]):
    """``_download_archive`` without the network: the tar is copied into the cache dir the worker gives (noted in
    ``caches``)."""

    def download(rel: str, cache: str) -> str:
        caches.append(cache)
        return shutil.copyfile(tar, os.path.join(cache, "shard.tar"))

    return download


def run_download(
    root: Path, name: str, *flags: str, tmp_dir: Path | None = None, caches: list[str] | None = None
) -> Download:
    """The real worker (``main``) on ``make_inputs``' shard; ``flags``: extra worker arguments; the archive cache dirs
    it used are appended to ``caches``."""
    shard, tar = make_inputs(root)
    out = root / name
    tmp_dir = tmp_dir or root / f"{name}_tmp"
    tmp_dir.mkdir(exist_ok=True)
    fake = fake_download(tar, [] if caches is None else caches)
    with patched(dl, "_download_archive", fake), contextlib.redirect_stdout(io.StringIO()):
        run_main(dl.main, "--shard_json", str(shard), "--out_dir", str(out), "--tmp_dir", str(tmp_dir), *flags)
    keys = [json.loads(ln)["key"] for ln in (out / "manifest.jsonl").read_text().splitlines()]
    return Download(out, keys, {p.name: p.stat().st_size for p in (out / "audio").iterdir()})


def worker_is_correct(root: Path, name: str) -> tuple[bool, str]:
    """No FLAC for the empty pair and only the good interaction listed, by default."""
    d = run_download(root, name)
    if d.keys != ["G"]:
        return False, f"manifest lists {d.keys}"
    if any(size == 0 for size in d.flac_sizes.values()):
        return False, f"0-byte FLAC written: {d.flac_sizes}"
    return True, ""


def concurrent_ok(root: Path, name: str) -> tuple[bool, str]:
    """Job B runs completely, in the middle of job A's extraction of the same archive, on the same tmp dir."""
    shard, tar = make_inputs(root)
    tmp_dir = root / f"{name}_tmp"
    tmp_dir.mkdir()
    caches: list[str] = []
    real_extract = dl._extract_archive
    inner = {"done": False}

    def extract_with_b_inside(*args, **kwargs):
        if not inner["done"]:
            inner["done"] = True
            run_main(dl.main, "--shard_json", str(shard), "--out_dir", str(root / f"{name}_b"),
                     "--tmp_dir", str(tmp_dir))  # fmt: skip
        return real_extract(*args, **kwargs)

    try:
        with (
            patched(dl, "_download_archive", fake_download(tar, caches)),
            patched(dl, "_extract_archive", extract_with_b_inside),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_main(dl.main, "--shard_json", str(shard), "--out_dir", str(root / f"{name}_a"),
                     "--tmp_dir", str(tmp_dir))  # fmt: skip
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    done = [(root / f"{name}_{x}" / "manifest.jsonl").exists() for x in "ab"]
    return all(done) and len(set(caches)) == 2, f"manifests {done}, {len(set(caches))} cache dirs"


def rerun_resumes_dir(root: Path, name: str) -> tuple[bool, str]:
    """A rerun of the same job (its output dir gone, as after a kill) uses the same archive cache dir again, where
    ``huggingface_hub`` resumes a partial download."""
    caches: list[str] = []
    for _ in range(2):
        run_download(root, name, tmp_dir=root / "tmp", caches=caches)
        shutil.rmtree(root / name)
    return len(caches) == 2 and caches[0] == caches[1], f"{[Path(c).name for c in caches]}"


def corpus(root: Path, *, with_missing: bool) -> Path:
    """A merged-corpus dir of the finished shards' shape: the shortest good interaction (>= 30 s) of a real shard and
    the real interaction with 0-byte FLACs; ``with_missing`` adds a record naming files that do not exist."""
    work = "work/i6_experiments/users/dorian_koch/speech_llm/seamless_jobs"
    good_shard = f"{work}/SeamlessAudioDownloadJob.oi0cFctpuCc3/output/data"
    empty_shard = f"{work}/SeamlessAudioDownloadJob.krqyMRk3a6FR/output/data"
    out = root / ("corpus_missing" if with_missing else "corpus")
    for sub in ("audio", "transcripts"):
        (out / sub).mkdir(parents=True)
    good = [json.loads(ln) for ln in (Path(SETUP) / good_shard / "manifest.jsonl").read_text().splitlines() if ln]
    good = min((r for r in good if min(r["durations"].values()) >= 30), key=lambda r: max(r["durations"].values()))
    empty = next(
        r
        for ln in (Path(SETUP) / empty_shard / "manifest.jsonl").read_text().splitlines()
        if (r := json.loads(ln))["key"] == EMPTY_KEY
    )
    for rec, shard in ((good, good_shard), (empty, empty_shard)):
        for fid in rec["files"]:
            for sub, ext in (("audio", "flac"), ("transcripts", "json")):
                shutil.copyfile(Path(SETUP) / shard / sub / f"{fid}.{ext}", out / sub / f"{fid}.{ext}")
    records = [good, empty]
    if with_missing:
        files = ["MISSING_P1", "MISSING_P2"]
        records.append({"key": "MISSING", "files": files, "durations": dict.fromkeys(files, 3.0)})
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return out


EMPTY_KEY = "V01_S0346_I00000725"  # the finished interaction with 0-byte FLACs


class _StubSeparator:
    def separate(self, mix, sr):
        return [0.7 * mix, 0.3 * mix]


def consumers(merged: Path, out: Path) -> tuple[str | None, int, str]:
    """(error of the benchmark or None, the interactions it ran, the encode worker's stdout) on ``merged``."""
    enc = out / "encode"
    enc.mkdir(parents=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_main(
            seamless_encode_main.main,
            "--audio_dir", str(merged), "--out_dir", str(enc),
            "--per_axis_cap", "2", "--vad_backend", "energy", "--both_directions",
        )  # fmt: skip
    sep = out / "separation"
    cwd = os.getcwd()
    os.chdir(out)  # the benchmark writes progress.json into its cwd
    err = None
    try:
        with (
            patched(benchmark_main, "build_separator", lambda name: _StubSeparator()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_main(
                benchmark_main.main,
                "--audio_dir", str(merged), "--out_dir", str(sep), "--separator", "stub", "--num_examples", "1",
            )  # fmt: skip
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        os.chdir(cwd)
    summary = sep / "summary.json"
    return err, json.loads(summary.read_text())["n_interactions"] if summary.exists() else 0, buf.getvalue()


def reader_with_log(merged: Path) -> tuple[list, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        recs = transcript_util.seamless_interactions(str(merged))
    return recs, buf.getvalue()


def downstream_ok(merged: Path, out: Path) -> tuple[bool, str]:
    err, n_ran, enc_log = consumers(merged, out)
    ok = err is None and n_ran == 1 and "failed" not in enc_log
    return ok, f"benchmark: {err}, {n_ran} interactions; encode failed lines: {enc_log.count('failed')}"


def missing_file_raises(merged: Path, root: Path) -> tuple[bool, str]:
    """The reader still returns the record naming a missing file, and the benchmark raises on it."""
    recs, _log = reader_with_log(merged)
    err, _n, _enc = consumers(merged, root)
    return len(recs) == 2 and err is not None, f"{len(recs)} records, benchmark: {err}"


def knob_reaches_worker(venv, shards: Path, value: bool) -> bool:
    """Whether ``SeamlessAudioDownloadJob(list_empty_audio=value).run`` gives the worker ``--list_empty_audio``."""
    job = SJ.SeamlessAudioDownloadJob(
        venv_python_path=venv, shards_dir=tk.Path(str(shards)), shard_index=0, list_empty_audio=value
    )
    job.__dict__.update(venv_python_path=FakePath("python"), shards_dir=FakePath(shards),
        out_dir=FakePath(shards / "o"))
    seen: list = []
    with patched(SJ, "run_worker_script", lambda python, script, args, **kw: seen.append(list(args))):
        job.run()
    return "--list_empty_audio" in seen[0]


def main():
    print("[2] the real knob")
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_family_venv

    venv = moshi_family_venv()
    old = SJ.seamless_audio_dir(venv_python_path=venv, label="improvised", split="dev")
    new = SJ.seamless_audio_dir(venv_python_path=venv, label="naturalistic", split="dev")
    ids = LP.LEGACY_PINS[("SeamlessAudioDownloadJob", "list_empty_audio", True)][1]

    def downloads(out_dir):
        merge = out_dir.creator
        return [d.creator for d in merge.in_dirs]

    old_jobs, new_jobs = downloads(old), downloads(new)
    check(
        all(j.list_empty_audio and j._sis_id().rsplit(".", 1)[1] in ids for j in old_jobs) and len(old_jobs) == 4,
        f"improvised/dev: 4 downloads, pinned with their finished ids ({[j._sis_id()[-12:] for j in old_jobs]})",
    )
    check(not any(j.list_empty_audio for j in new_jobs), "a new split's downloads skip empty audio")
    check(not LP.violations(old_jobs + new_jobs), "no job copies the legacy pin")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        check(
            knob_reaches_worker(venv, Path(tmp), True) and not knob_reaches_worker(venv, Path(tmp), False),
            "the worker gets --list_empty_audio exactly when the knob is True",
        )

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        root = Path(tmp)
        print("[1] the real worker on a tar with an empty recording pair")
        ok, why = worker_is_correct(root / "w", "default")
        check(ok, f"by default: no FLAC for the empty pair, the manifest lists the good interaction only ({why})")
        legacy = run_download(root / "w", "legacy", "--list_empty_audio")
        check(
            legacy.keys == ["G", "E"] and legacy.flac_sizes["E_P1.flac"] == 0,
            f"--list_empty_audio keeps the legacy output ({legacy.keys}, {legacy.flac_sizes['E_P1.flac']} bytes)",
        )

        print("[3] the real reader on the finished shard's shape")
        merged = corpus(root, with_missing=False)
        recs, log = reader_with_log(merged)
        check(len(recs) == 1 and EMPTY_KEY not in [r.key for r in recs], f"one interaction survives ({len(recs)})")
        check(
            log.count("\n") == 1 and "skipped 1 of 2 interactions with empty audio" in log,
            f"one log line with the count ({log.strip()!r})",
        )
        finished = (
            "work/i6_experiments/users/dorian_koch/speech_llm/seamless_jobs/SeamlessAudioDownloadJob.krqyMRk3a6FR"
        )
        real, real_log = reader_with_log(Path(SETUP) / finished / "output/data")
        check(
            bool(real) and EMPTY_KEY not in [r.key for r in real] and "skipped" in real_log,
            f"the finished shard itself: {len(real)} interactions, {real_log.strip()!r}",
        )
        with_missing = corpus(root, with_missing=True)
        ok, why = missing_file_raises(with_missing, root / "out_missing")
        check(ok, f"a record naming a missing file is not skipped: the benchmark raises ({why})")

        print("[4] the real consumers behave the same")
        ok, why = downstream_ok(merged, root / "out")
        check(ok, f"benchmark runs the one good interaction, encode logs no failure ({why})")

        print("[5] two downloads of one archive on one node")
        ok, why = concurrent_ok(root / "c", "concurrent")
        check(ok, f"both downloads finish, each in its own cache dir ({why})")
        ok, why = rerun_resumes_dir(root / "r", "rerun")
        check(ok, f"the same job twice gets the same cache dir ({why})")

        print("[6] CAN FAIL")
        write_old = "if skip_empty and len(data) == 0:"
        list_old = "(durations[fid] > 0 or not skip_empty)"
        mutants = (
            ("worker writes the empty FLAC", [("_extract_archive", write_old, "if False:")]),
            (
                "manifest lists a 0 s file",
                [("_extract_archive", write_old, "if False:"), ("_write_manifest", list_old, "True")],
            ),
        )
        for k, (label, edits) in enumerate(mutants):
            with contextlib.ExitStack() as stack:
                for name, a, b in edits:
                    stack.enter_context(source_mutant(dl, name, a, b))
                ok, why = worker_is_correct(root / f"m{k}", "default")
            check(not ok, f"mutant '{label}' is caught ({why})")
        cache_old = 'cache = os.path.join(args.tmp_dir, f"si_dl_{job_tag}_{batch_idx:04d}_{archive_idx:04d}")'
        shared = 'cache = os.path.join(args.tmp_dir, f"si_dl_{batch_idx:04d}_{archive_idx:04d}")'
        random = 'cache = __import__("tempfile").mkdtemp(prefix=f"si_dl_{batch_idx:04d}_", dir=args.tmp_dir)'
        for label, new, check_fn in (
            ("shared archive cache dir", shared, concurrent_ok),
            ("random archive cache dir", random, rerun_resumes_dir),
        ):
            with source_mutant(dl, "main", cache_old, new):
                ok, why = check_fn(root / f"m_{label[:6]}", "concurrent")
            check(not ok, f"mutant '{label}' is caught ({why})")

        skip_old = "if any(_is_empty_audio(p) for p in audio.values()):"
        for label, new_cond, detect in (
            ("reader without the skip", "if False:", lambda: downstream_ok(merged, root / "out_m1")[0]),
            (
                "reader also skips a missing file",
                "if any(not os.path.exists(p) or _is_empty_audio(p) for p in audio.values()):",
                lambda: missing_file_raises(with_missing, root / "out_m2")[0],
            ),
        ):
            with source_mutant(transcript_util, "seamless_interactions", skip_old, new_cond):
                fn = transcript_util.seamless_interactions
                with (
                    patched(seamless_encode_main, "seamless_interactions", fn),
                    patched(benchmark_main, "seamless_interactions", fn),
                ):
                    ok = detect()
            check(not ok, f"mutant '{label}' is caught")
        with source_mutant(LP, "pinned_or_default", "if legacy._sis_id()", "if True or legacy._sis_id()"):
            j = SJ.seamless_audio_dir(venv_python_path=venv, label="special", split="dev")
            flagged = LP.violations(downloads(j))
        check(bool(flagged), "mutant 'pin always applied': a new split's downloads are flagged")
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as tmp2,
            source_mutant(
                SJ.SeamlessAudioDownloadJob, "run", 'if getattr(self, "list_empty_audio", True):', "if False:"
            ),
        ):
            reached = knob_reaches_worker(venv, Path(tmp2), True)
        check(not reached, "mutant 'knob never reaches the worker' is caught")

    print("\nFAILURES: " + ("; ".join(FAILS) if FAILS else "none"))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
