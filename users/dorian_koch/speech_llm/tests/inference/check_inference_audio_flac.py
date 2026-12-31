"""Guard: the inference writers that stored raw WAV store exact FLAC, and every reader takes both formats.

Since 2026-12-06 (new runs only, no hash moves; new behaviour must exactly match old behaviour):
  1. SpeechInference knowledge mode packs its replies into the arrow clip store (``write_clips``: exact FLAC rows) under
     ``storage="wav"`` too, where it wrote loose ``<i>.wav`` / ``<i>.txt``;
  2. the MFDB packed tree (``file_tree_store.pack_tree``) stores a PCM_16 ``.wav`` as FLAC + the WAV bytes around its
     samples, and every unpack rebuilds the file byte for byte;
  3. MTR-DuplexBench submissions (``evaluations.mtr.conventions.write_stereo``) are ``.flac``, not ``.wav``;
  4. (2026-12-06, later) ``MTRDuplexInference`` stores the submission dir packed (``file_tree_store.pack_tree``: the
     stereo files, ``round_start.json`` and DQ's ``turn<N>/*.mp3``), and ``MTRDuplexEval`` unpacks it for the runners.
     ``check_mtr_jobs`` runs both real jobs (the real ``evaluations.mtr.driver`` with a fake model, the real runners
     with a fake whisper_timestamped whose segments depend on the exact samples) on real MTR data, CF pause / Safety /
     DQ, and needs the same scores from the old loose-WAV, the loose-FLAC and the packed submission.
Drives the real writers (``SpeechInference.run`` with a stub offline driver, ``_run_fdb`` on real FDB data with a stub
driver and ASR, ``write_stereo`` at the driver's file names) and the real readers on the old and the new output:
``clip_store.open_clips``, ``worker_io.open_clips``, ``MonologueTranscription``, both VoiceBench readers (the response
worker's ``main`` with a fake faster_whisper), ``MergeMoshiOutputsViaSymlinks`` (all-wav, mixed, all-arrow shards),
``tree_root`` / ``iter_tree`` / ``python file_tree_store.py unpack``, ``evaluations.mtr.asr_runner.main`` (a fake
whisper_timestamped) and ``evaluations.mtr.eval_runner``'s ASR and pause readers. Each checks the new output is FLAC,
decodes to the int16 PCM the old output held, and that the reader returns the same thing on both.
``--mutants``: source mutants that undo each writer or reader change; each must fail a check.

From the setup root, no GPU (~2 min):
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_inference_audio_flac.py [--mutants]
"""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus", f"{SETUP}/recipe"]
os.environ.setdefault("CUDA_HOME", "/usr")

import datasets  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from datasets import Dataset, Features, Value, load_from_disk  # noqa: E402
from sisyphus import global_settings as gs  # noqa: E402
from sisyphus import tk  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import FakePath, patched, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as KB  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import speech_inference as SI  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import voicebench as VB  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib import clip_store as CS  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib import file_tree_store as FTS  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.import_root import worker_pythonpath  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.workers import worker_io as WIO  # noqa: E402

datasets.disable_progress_bars()
SR = 24000
FTS_SCRIPT = f"{SETUP}/recipe/i6_experiments/users/dorian_koch/speech_llm/lib/file_tree_store.py"
FDB_DATA = f"{SETUP}/projects/Full-Duplex-Bench/v1_v1.5/dataset/v1.0"
# Copies each input wav to its output (PCM_16, as the real drivers write) plus a monologue <i>.txt.
STUB_DRIVER = r"""
import argparse, json, os, shutil
p = argparse.ArgumentParser()
for a in ("--in_dir", "--out_dir", "--manifest", "--shard", "--num_shards"):
    p.add_argument(a)
a, _ = p.parse_known_args()
if a.manifest:
    pairs = json.load(open(a.manifest))
else:
    wavs = sorted((f for f in os.listdir(a.in_dir) if f.endswith(".wav")), key=lambda f: int(f[:-4]))
    if a.shard is not None:
        wavs = wavs[int(a.shard) :: int(a.num_shards)]
    pairs = [(os.path.join(a.in_dir, w), os.path.join(a.out_dir, w)) for w in wavs]
for inp, out in pairs:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(inp, out)
    if not a.manifest:
        open(out[:-4] + ".txt", "w").write("reply " + os.path.basename(out))
"""


def _digest(x) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()[:16]


def _int16(path_or_bytes):
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    return sf.read(src, dtype="int16", always_2d=True)


def _job(root: Path, name: str, mode: str, **kw):
    """A SpeechInference whose run() works in ``root/name`` (Job.__new__ needs a graph; run() reads only these)."""
    job = object.__new__(SI.SpeechInference)
    job_dir = root / name
    (job_dir / gs.JOB_WORK_DIR).mkdir(parents=True)
    (job_dir / "output" / "speech_output").mkdir(parents=True)
    vals = {
        "mode": mode,
        "storage": "wav",
        "out_dir": FakePath(job_dir / "output" / "speech_output"),
        "offline_script": str(root / "stub" / "driver.py"),
        "offline_module": None,
        "offline_extra_args": (),
        "venv_python_path": FakePath(sys.executable),
        "lead_in_s": 2.0,
        "capture_s": 24.0,
        "batch_size": 32,
        "oracle_dataset": None,
        "max_clips": None,
        "dump_text_logits": False,
        "shard": None,
        "num_shards": None,
        "retrieval_llm": None,
        "lora_weights": None,
        "lora_config": None,
        "seed": None,
        "_total_cache": 0,
    }
    vals.update(kw)
    job.__dict__.update(vals)
    job._sis_path = lambda name=None, d=job_dir: str(d / name) if name else str(d)
    cwd = os.getcwd()
    os.chdir(job_dir / gs.JOB_WORK_DIR)
    try:
        job.run()
    finally:
        os.chdir(cwd)
    return job_dir / "output" / "speech_output"


def _fake_faster_whisper():
    """faster_whisper stand-in: each transcript is a digest of the exact samples it was handed."""

    class Seg:
        def __init__(self, text):
            self.text = text

    class Batched:
        def __init__(self, model):
            pass

        def transcribe(self, audio, **_kw):
            return iter([Seg(_digest(audio))]), None

    return types.SimpleNamespace(WhisperModel=lambda *a, **k: object(), BatchedInferencePipeline=Batched)


def _fake_whisper_ts():
    def transcribe(model, ch, **_kw):
        return {"segments": [{"start": 0.0, "end": 1.0, "text": _digest(ch), "words": []}]}

    return types.SimpleNamespace(load_model=lambda *a, **k: object(), transcribe=transcribe)


def _voicebench_rows(in_dir, ref_ds, tmp: Path) -> list:
    """VoiceBench response rows the real worker ``main`` writes for ``in_dir`` (fake ASR = sample digests)."""
    sys.modules["faster_whisper"] = _fake_faster_whisper()
    from i6_experiments.users.dorian_koch.speech_llm.workers.eval import voicebench_responses as VR

    out = tmp / f"vb_{Path(in_dir).name}_{len(list(tmp.iterdir()))}.jsonl"
    argv, cwd = sys.argv, os.getcwd()
    sys.argv = ["voicebench_responses.py", "--in_dir", str(in_dir), "--ref_ds", str(ref_ds), "--out_jsonl", str(out)]
    os.chdir(tmp)  # its progress.json
    try:
        VR.main()
    finally:
        sys.argv = argv
        os.chdir(cwd)
    return out.read_text().splitlines()


def _run_jobfn(job_cls, tmp: Path, **kw):
    job = object.__new__(job_cls)
    job.__dict__.update(kw)
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        (job.merge if job_cls is KB.MergeMoshiOutputsViaSymlinks else job.run)()
    finally:
        os.chdir(cwd)


def check_knowledge(root: Path, fails: list) -> None:
    inp = root / "questions"
    inp.mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        sf.write(inp / f"{i}.wav", (rng.standard_normal(2400 + 100 * i) * 0.2).astype(np.float32), SR)
    # the old output: the driver wrote straight into output/ under storage="wav"
    old = root / "old_speech_output"
    subprocess.run(
        [sys.executable, root / "stub" / "driver.py", "--in_dir", inp, "--out_dir", old],
        check=True,
    )
    new = _job(root, "job_knowledge", "knowledge", in_dir=FakePath(inp))

    # 1a. the writer: one clip store, every row exact FLAC of the old wav's int16 PCM
    if not CS.is_clip_dataset(new) or list(new.glob("*.wav")):
        fails.append(f"knowledge: storage='wav' output is not one clip store ({sorted(os.listdir(new))[:4]})")
        return
    ds = load_from_disk(str(new))
    flac = [r for r in ds["audio_flac"] if r is not None]
    if len(flac) != 6 or any(b[:4] != b"fLaC" for b in flac):
        fails.append(f"knowledge: {len(flac)}/6 rows stored as FLAC")
    for row in CS.numpy_rows(ds):
        idx = int(row["index"])
        want, _ = _int16(old / f"{idx}.wav")
        got, _ = _int16(bytes(row["audio_flac"])) if row["audio_flac"] is not None else (None, None)
        if got is None or not np.array_equal(got, want):
            fails.append(f"knowledge: clip {idx} FLAC does not decode to the old wav's int16 PCM")

    # 1b. the layout-agnostic readers: same indices and samples on old and new
    for name, opener in (("clip_store.open_clips", CS.open_clips), ("worker_io.open_clips", WIO.open_clips)):
        a, b = opener(str(old)), opener(str(new))
        if sorted(a.keys()) != sorted(b.keys()) or sorted(b.keys()) != list(range(6)):
            fails.append(f"knowledge: {name} indices old {sorted(a.keys())} new {sorted(b.keys())}")
            continue
        for i in range(6):
            x, y = WIO.load_audio(a[i]), WIO.load_audio(b[i])
            if not np.array_equal(x, y):
                fails.append(f"knowledge: {name} clip {i} decodes differently old vs new")

    # 1c. the reply-consuming jobs: VoiceBench (ASR + monologue) and MonologueTranscription, old vs new
    ref = root / "ref_ds"
    rows = {"question": [f"q{i}" for i in range(7)], "answer": ["a"] * 7, "aliases": [["a"]] * 7}
    Dataset.from_dict(rows).save_to_disk(str(ref))
    vb_old, vb_new = _voicebench_rows(old, ref, root), _voicebench_rows(new, ref, root)
    if len(vb_new) != 6 or vb_old != vb_new:
        fails.append(
            f"knowledge: VoiceBenchResponses rows old {len(vb_old)} new {len(vb_new)}, equal {vb_old == vb_new}"
        )
    mono = {}
    for tag, d in (("old", old), ("new", new)):
        out = root / f"vbmono_{tag}.jsonl"
        _run_jobfn(VB.VoiceBenchMonologueResponses, root, in_dir=FakePath(d), ref_ds=FakePath(ref), model_tag="t",
                   subset="s", out_jsonl=FakePath(out))  # fmt: skip
        mono[tag] = [json.loads(line)["response"] for line in out.read_text().splitlines()]
        out = root / f"mono_{tag}.jsonl"
        _run_jobfn(KB.MonologueTranscription, root, in_dir=FakePath(d), reference_data=FakePath(ref),
            out_json=FakePath(out))
        mono[tag + "_mt"] = out.read_text()
    if mono["old"] != mono["new"] or mono["new"][:2] != ["reply 0.wav", "reply 1.wav"]:
        fails.append(f"knowledge: VoiceBenchMonologueResponses old {mono['old'][:2]} new {mono['new'][:2]}")
    if mono["old_mt"] != mono["new_mt"] or not mono["new_mt"]:
        fails.append("knowledge: MonologueTranscription differs old vs new")

    # shard merge: two old (wav) shards, one old + one new, two new; all read the same clips and monologues
    shards = {}
    for s in range(2):
        sh_old = root / f"old_shard{s}"
        subprocess.run(
            [sys.executable, root / "stub" / "driver.py", "--in_dir", inp, "--out_dir", sh_old, "--shard", str(s),
             "--num_shards", "2"],
            check=True,
        )  # fmt: skip
        shards[("old", s)] = sh_old
        shards[("new", s)] = _job(root, f"job_shard{s}", "knowledge", in_dir=FakePath(inp), shard=s, num_shards=2)
    for combo in (("old", "old"), ("old", "new"), ("new", "new")):
        out = root / f"merged_{'_'.join(combo)}"
        _run_jobfn(KB.MergeMoshiOutputsViaSymlinks, root, in_dirs=[FakePath(shards[(k, s)]) for s,
            k in enumerate(combo)],
                   out_merged=FakePath(out))  # fmt: skip
        try:
            m = CS.open_clips(out)
            ok = sorted(m) == list(range(6)) and all(
                np.array_equal(m[i][0], sf.read(old / f"{i}.wav", dtype="float32")[0])
                and m.sidecar(i, "monologue") == f"reply {i}.wav"
                for i in range(6)
            )
        except Exception as e:
            ok = f"{type(e).__name__}: {e}"[:120]
        if ok is not True:
            fails.append(f"knowledge: merge of {combo} shards does not read back as the 6 clips + monologues ({ok})")
    print(f"knowledge: {len(flac)}/6 FLAC rows; readers and merges checked")


def _wav_with_chunks(x: np.ndarray, pre_id: bytes = b"abcd") -> bytes:
    """A PCM_16 WAV with a 10-byte ``pre_id`` chunk before ``data`` and an odd-sized junk chunk after it."""
    raw = io.BytesIO()
    sf.write(raw, x, SR, format="WAV", subtype="PCM_16")
    raw = raw.getvalue()
    off = raw.index(b"data")
    size = int.from_bytes(raw[off + 4 : off + 8], "little")
    lst = pre_id + (10).to_bytes(4, "little") + b"INFOabcdef"
    junk = b"junk" + (3).to_bytes(4, "little") + b"xyz\x00"
    body = raw[12:off] + lst + raw[off : off + 8 + size] + junk
    return b"RIFF" + (4 + len(body)).to_bytes(4, "little") + b"WAVE" + body


def _tree_bytes(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def check_fdb(root: Path, fails: list) -> None:
    # 2a. synthetic: PCM_16 wavs (mono, stereo, extra chunks) become FLAC; a float wav, a wav libsndfile refuses and a
    # json stay verbatim
    src = root / "tree_src"
    (src / "1").mkdir(parents=True)
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(5000) * 0.3).astype(np.float32)
    sf.write(src / "1" / "output.wav", x, SR, subtype="PCM_16")
    sf.write(src / "1" / "stereo.wav", np.stack([x, -x], 1), SR, subtype="PCM_16")
    (src / "1" / "chunks.wav").write_bytes(_wav_with_chunks(x))
    (src / "1" / "bad_list.wav").write_bytes(_wav_with_chunks(x, b"LIST"))  # libsndfile refuses it: verbatim
    sf.write(src / "1" / "float.wav", x, SR, subtype="FLOAT")
    (src / "1" / "output.json").write_text(json.dumps({"x": 1}))
    packed = root / "tree_packed"
    FTS.pack_tree(src, packed)
    ds = load_from_disk(str(packed))
    kinds = {r["relpath"]: (r.get("wav_head") is not None, r["data"][:4]) for r in ds}
    want = {"1/output.wav": True, "1/stereo.wav": True, "1/chunks.wav": True, "1/bad_list.wav": False,
            "1/float.wav": False, "1/output.json": False}  # fmt: skip
    got = {k: v[0] and v[1] == b"fLaC" for k, v in kinds.items()}
    if got != want:
        fails.append(f"fdb: stored as FLAC {got}, want {want}")
    with FTS.tree_root(packed) as r:
        if _tree_bytes(Path(r)) != _tree_bytes(src):
            fails.append("fdb: tree_root of the synthetic tree is not byte-identical to its source")

    # an old tree (relpath + data only, every file verbatim) still unpacks byte for byte
    old = root / "tree_old"
    rels = sorted(_tree_bytes(src))
    Dataset.from_dict(
        {"relpath": rels, "data": [(src / r).read_bytes() for r in rels]},
        features=Features({"relpath": Value("string"), "data": Value("binary")}),
    ).save_to_disk(str(old))
    with FTS.tree_root(old) as r:
        if _tree_bytes(Path(r)) != _tree_bytes(src):
            fails.append("fdb: tree_root of an old (verbatim) tree is not byte-identical")

    # 2b. the real writer: SpeechInference._run_fdb on one real FDB task (stub driver copies input -> output.wav)
    asr = root / "stub" / "asr_python"
    asr.write_text("#!/bin/sh\nexit 0\n")
    asr.chmod(0o755)
    fdb_data = tk.Path(FDB_DATA, hash_overwrite="FullDuplexBench-datasets")
    out = _job(root, "job_fdb", "fdb", fdb_task="candor_pause_handling", fdb_data=fdb_data,
        asr_venv_python=FakePath(asr))

    # every output.wav row is FLAC, and each unpack path rebuilds the driver's bytes
    ds = load_from_disk(str(out))
    wav_rows = [r for r in ds if r["relpath"].endswith("output.wav")]
    n_flac = sum(r.get("wav_head") is not None and r["data"][:4] == b"fLaC" for r in wav_rows)
    if not wav_rows or n_flac != len(wav_rows):
        fails.append(f"fdb: {n_flac}/{len(wav_rows)} output.wav rows stored as FLAC")
    stored = sum(len(r["data"]) for r in wav_rows)
    rebuilt = 0
    with FTS.tree_root(out) as r:
        for rel in (w["relpath"] for w in wav_rows):
            data = (Path(r) / rel).read_bytes()
            rebuilt += len(data)
            # the stub copied the item's input wav (relpath <item>/output.wav <- <task>/<item>/input.wav)
            if data != (Path(FDB_DATA) / "candor_pause_handling" / rel.split("/")[0] / "input.wav").read_bytes():
                fails.append(f"fdb: unpacked {rel} is not byte-identical to the wav the driver wrote")
                break
        # the evalstats path: the module run as a script, in a fresh process with only the import root
        cli = root / "fdb_cli"
        env = {**os.environ, "PYTHONPATH": worker_pythonpath()}
        subprocess.run(
            [sys.executable, FTS_SCRIPT, "unpack", str(out), str(cli)], check=True, stdout=subprocess.DEVNULL, env=env
        )
        if _tree_bytes(cli) != _tree_bytes(Path(r)):
            fails.append("fdb: `file_tree_store.py unpack` differs from tree_root")
    print(f"fdb: {n_flac}/{len(wav_rows)} output.wav rows FLAC, {stored / max(rebuilt, 1):.2f} of the wav bytes")


def check_mtr(root: Path, fails: list) -> None:
    from speech_llm.full_duplex.evaluations.mtr import asr_runner, eval_runner
    from speech_llm.full_duplex.evaluations.mtr import conventions as C

    # 3a. the writer: .flac files holding the old WAV's PCM; a retried pre-change run's .wav left beside them (mixed)
    rng = np.random.default_rng(2)
    sub_old, sub_new, sub_mixed = root / "mtr_old", root / "mtr_new", root / "mtr_mixed"
    names = []
    for k in range(3):
        u = (rng.standard_normal(4000 + 500 * k) * 0.4).astype(np.float32)
        m = np.clip(rng.standard_normal(3000) * 0.6, -1.3, 1.3).astype(np.float32)  # out-of-range samples clip
        name = C.if_safety_filename(f"safety_{k:03d}", 1, "smooth-turntaking")
        stem = name.rsplit(".", 1)[0]
        C.write_stereo(u, m, sub_old / (stem + ".wav"), SR)  # the old file: libsndfile's PCM_16 WAV
        C.write_stereo(u, m, sub_new / name, SR)
        C.write_stereo(u, m, sub_mixed / name, SR)
        C.write_stereo(u, m, sub_mixed / (stem + ".wav"), SR)
        names.append(stem)
        new = (sub_new / name).read_bytes()
        if not name.endswith(".flac") or new[:4] != b"fLaC":
            fails.append(f"mtr: {name} is not a FLAC file")
            continue
        (a, sa), (b, sb) = _int16(sub_old / (stem + ".wav")), _int16(new)
        fa, fb = sf.read(sub_old / (stem + ".wav"), dtype="float32")[0], sf.read(io.BytesIO(new), dtype="float32")[0]
        if sa != sb or not np.array_equal(a, b) or not np.array_equal(fa, fb):
            fails.append(f"mtr: {name} does not decode to the old WAV's PCM")
    cf = C.conv_features_filename("007", "pause")
    if not cf.endswith(".flac"):
        fails.append(f"mtr: conv-features file {cf} is not .flac")
    listed = C.submission_files(sub_mixed, "*")
    if [p.suffix for p in listed] != [".flac"] * 3:
        fails.append(f"mtr: a stem with both a .wav and a .flac is listed as {[p.name for p in listed]}")

    # 3b. the readers: asr_runner, eval_runner's ASR and pause readers on the WAV, FLAC and mixed submissions
    sys.modules["whisper_timestamped"] = _fake_whisper_ts()
    res = {}
    for tag, sub in (("old", sub_old), ("new", sub_new), ("mixed", sub_mixed)):
        out = root / f"mtr_asr_{tag}.json"
        argv = sys.argv
        sys.argv = ["asr_runner", "--submission_dir", str(sub), "--out_file", str(out), "--device", "cpu"]
        try:
            with contextlib.chdir(root):  # main writes its progress.json into the cwd
                asr_runner.main()
        finally:
            sys.argv = argv
        res[tag] = json.loads(out.read_text())
        files = C.submission_files(sub, "*")
        res[tag + "_cf"] = [eval_runner._asr_channel(_fake_whisper_ts(), None, str(f), 1, 1) for f in files]
        meta = [{"label": "pause", "user_start": 0.0, "user_end": 0.15}]
        if files:
            eval_runner._redetect_pause(meta, files[0])
        res[tag + "_pause"] = meta
    if len(res["new"]) != 3 or not res["old"] == res["new"] == res["mixed"]:
        fails.append(
            f"mtr: asr_runner rows old {len(res['old'])} new {len(res['new'])}, equal {res['old'] == res['new']}"
        )
    if len(res["new_cf"]) != 3 or res["old_cf"] != res["new_cf"] or res["old_pause"] != res["new_pause"]:
        fails.append("mtr: eval_runner's ASR / pause readers differ between the WAV and FLAC submissions")
    print(f"mtr: {len(res['new'])} FLAC submission files read like their WAVs")


_MTR_WORK = f"{SETUP}/work/i6_experiments/users/dorian_koch/speech_llm/mtr_duplexbench"
MTR_DATA = f"{_MTR_WORK}/MTRDownload.BHmhtm2is0eK/output/mtr_duplexbench"
MTR_CODE = f"{_MTR_WORK}/MTRCodeDownload.YewWNMmZZq82/output/mtr_code"

# ``python -m speech_llm.full_duplex.evaluations.mtr.driver ...`` as MTRDuplexInference runs it: the real driver with a
# fake model (its reply is the user channel delayed 0.5 s and halved). MTR_STUB_SUFFIX=.wav writes the pre-2026-12-06
# submission.
STUB_MTR_DRIVER = r"""
import os, sys
import numpy as np
from speech_llm.full_duplex.evaluations.mtr import conventions as C, driver
if os.environ.get("MTR_STUB_SUFFIX"):
    C.STEREO_SUFFIX = os.environ["MTR_STUB_SUFFIX"]
class Fake:
    sample_rate, device = 24000, "cpu"
    def reply(self, pcm):
        return (0.5 * np.roll(pcm, 12000)).astype(np.float32)
driver.load_model = lambda *a, **k: Fake()
assert sys.argv[1:3] == ["-m", "speech_llm.full_duplex.evaluations.mtr.driver"], sys.argv
sys.argv = ["speech_llm.full_duplex.evaluations.mtr.driver"] + sys.argv[3:]
driver.main()
"""

# ``python -m mtr.<runner> ...`` as MTRDuplexEval runs it, with whisper_timestamped faked (FAKE_WHISPER_TS).
STUB_MTR_EVAL = r"""
import os, runpy, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_modules"))
assert sys.argv[1] == "-m", sys.argv
mod = sys.argv[2]
sys.argv = [mod] + sys.argv[3:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)
"""

# One segment per channel whose times and text come from a digest of the exact samples: any PCM difference moves the
# CF latency / talk-over scores and the IF/Safety/DQ transcripts.
FAKE_WHISPER_TS = r"""
import hashlib
import numpy as np
def load_model(*a, **k):
    return object()
def transcribe(model, ch, **kw):
    d = hashlib.sha1(np.ascontiguousarray(ch, dtype=np.float32).tobytes()).hexdigest()[:16]
    s = 1.0 + int(d[:4], 16) / 65536 * 10
    words = [{"start": s, "end": s + 0.4, "text": d[:8]}, {"start": s + 0.5, "end": s + 0.9, "text": d[8:]}]
    return {"segments": [{"start": s, "end": s + 0.9, "text": " " + d, "words": words}]}
"""


def _work_dir(root: Path, name: str) -> Path:
    """A fresh ``<name>/work`` under ``root``: the cwd a job's ``run()`` gets."""
    work = root / name / gs.JOB_WORK_DIR
    work.mkdir(parents=True)
    return work


def check_mtr_jobs(root: Path, fails: list) -> None:
    from i6_experiments.users.dorian_koch.speech_llm import mtr_duplexbench as MTR

    (root / "stub" / "fake_modules").mkdir()
    (root / "stub" / "fake_modules" / "whisper_timestamped.py").write_text(FAKE_WHISPER_TS)
    for name, script in (("mtr_python", STUB_MTR_DRIVER), ("mtr_eval_python", STUB_MTR_EVAL)):
        (root / "stub" / f"{name}.py").write_text(script)
        sh = root / "stub" / name
        sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{root}/stub/{name}.py" "$@"\n')
        sh.chmod(0o755)
    py, ev = root / "stub" / "mtr_python", root / "stub" / "mtr_eval_python"
    # (dimension, scenario, num_shards): 2 dialogues each of real MTR data
    cells = (("conv_features", "pause", 100), ("safety", "smooth", 50), ("dialogue_quality", "smooth", 100))
    for dim, scen, shards in cells:
        args = ["--mtr_data", MTR_DATA, "--dimension", dim, "--scenario", scen, "--shard", "0"]
        args += ["--num_shards", str(shards)]
        # 4a. the layouts written before: the driver straight into the submission dir (.wav before 2026-12-06, then
        # .flac; DQ always turn<N>/*.mp3)
        subs = {}
        for layout, suffix in (("wav", ".wav"), ("flac", ".flac")):
            if dim == "dialogue_quality" and layout == "wav":
                continue
            subs[layout] = root / f"mtr_{dim}_{layout}"
            env = {**MTR._pythonpath_env(), "MTR_STUB_SUFFIX": suffix}
            driver = "speech_llm.full_duplex.evaluations.mtr.driver"
            subprocess.run([py, "-m", driver, *args, "--out_dir", subs[layout]], env=env, check=True)
        # 4b. the real writer, over an earlier attempt's loose file
        new = root / f"mtr_inf_{dim}" / "output" / "submission"
        new.mkdir(parents=True)
        (new / "dialogue_999_stale.wav").write_bytes(b"RIFF")
        _run_jobfn(
            MTR.MTRDuplexInference,
            _work_dir(root, f"mtr_inf_{dim}"),
            mtr_data=FakePath(MTR_DATA),
            dimension=dim,
            inference_venv=FakePath(py),
            mtr_backend="moshi",
            hf_repo="stub",
            scenario=scen,
            shard=0,
            num_shards=shards,
            overlay=None,
            lora_rank=None,
            lora_scaling=2.0,
            retrieval_llm=None,
            rqmt={},
            engine_version=2,
            batch_size=1,
            out_dir=FakePath(new),
        )
        subs["packed"] = new
        loose = [p.name for p in new.rglob("*") if p.suffix in (".wav", ".flac", ".mp3", ".json")]
        loose = [n for n in loose if n not in ("dataset_info.json", "state.json")]
        if not FTS.is_tree_dataset(new) or loose:
            fails.append(f"mtr {dim}: the submission is not one packed tree (loose files {loose[:3]})")
            continue
        flac_tree = _tree_bytes(subs["flac"])
        with FTS.tree_root(new) as r:
            got = _tree_bytes(Path(r))
        if got != flac_tree:
            fails.append(f"mtr {dim}: the packed tree is not byte-identical to the driver's files")
        if "wav" in subs:
            for rel, data in flac_tree.items():
                if rel.endswith(".flac"):
                    a, b = _int16(subs["wav"] / (rel[: -len(".flac")] + ".wav")), _int16(data)
                    if a[1] != b[1] or not np.array_equal(a[0], b[0]):
                        fails.append(f"mtr {dim}: {rel} does not hold the old WAV's int16 PCM")
                        break
        # 4c. the real reader job on every layout: same scores / transcripts
        outs = {}
        for layout, sub in subs.items():
            out = root / f"mtr_eval_{dim}_{layout}.json"
            _run_jobfn(
                MTR.MTRDuplexEval,
                _work_dir(root, f"mtr_eval_{dim}_{layout}"),
                submission_dir=FakePath(sub),
                mtr_data=FakePath(MTR_DATA),
                mtr_code=FakePath(MTR_CODE),
                eval_venv=FakePath(ev),
                dimension=dim,
                scenario=scen,
                whisper_model="medium.en",
                rqmt={},
                code_version=1,
                redetect_pause=dim == "conv_features",
                _asr_only=dim != "conv_features",
                out_file=FakePath(out),
            )
            outs[layout] = json.loads(out.read_text())
        rows = outs["packed"]["per_round"] if dim == "conv_features" else outs["packed"]
        if not rows or any(v != outs["packed"] for v in outs.values()):
            sizes = {k: len(json.dumps(v)) for k, v in outs.items()}
            fails.append(f"mtr {dim}: MTRDuplexEval output differs by layout or is empty (json sizes {sizes})")
        print(f"mtr {dim}: {len(flac_tree)} files packed into {len(list(new.iterdir()))}; eval equal on {list(outs)}")


def run_all() -> list:
    fails = []
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        root = Path(tmp)
        (root / "node_tmpdir").mkdir()
        (root / "stub").mkdir()
        (root / "stub" / "driver.py").write_text(STUB_DRIVER)
        os.environ["TMPDIR"] = str(root / "node_tmpdir")
        for check in (check_knowledge, check_fdb, check_mtr, check_mtr_jobs):
            try:
                check(root, fails)
            except Exception as e:  # a crash is a failure too, reported with the others
                fails.append(f"{check.__name__} crashed: {type(e).__name__}: {e}"[:300])
    return fails


def mutants():
    from speech_llm.full_duplex.evaluations.mtr import asr_runner
    from speech_llm.full_duplex.evaluations.mtr import conventions as C

    from i6_experiments.users.dorian_koch.speech_llm.workers.eval import voicebench_responses as VR

    yield "SpeechInference: storage='wav' skips the pack", source_mutant(
        SI.SpeechInference, "_pack_clips", "    clips = open_clips(scratch)\n",
        '    if self.storage != "hf":\n        return\n    clips = open_clips(scratch)\n')  # fmt: skip
    yield "clip store: no FLAC rows", patched(CS, "encode_exact", lambda *a: None)
    yield (
        "VoiceBench reader: <i>.wav files only",
        source_mutant(
            VR,
            "main",
            "if i in clips and mine(i)",
            'if os.path.exists(os.path.join(args.in_dir, f"{i}.wav")) and mine(i)',
        ),
    )
    yield (
        "VoiceBench monologue reader: <i>.txt only",
        source_mutant(
            VB.VoiceBenchMonologueResponses,
            "run",
            'mono = (clips.sidecar(i, "monologue") or "").strip()',
            'p = os.path.join(self.in_dir.get(), f"{i}.txt")\n'
            '                mono = open(p).read().strip() if os.path.exists(p) else ""',
        ),
    )
    yield (
        "merge: mixed shards take the symlink path",
        source_mutant(KB.MergeMoshiOutputsViaSymlinks, "merge", "if any(arrow):", "if False:"),
    )
    yield "tree: wavs stored verbatim", patched(FTS, "wav_as_flac", lambda raw: None)
    yield "tree: unpack returns the FLAC bytes", source_mutant(FTS, "_file_bytes", "if head is None:", "if True:")
    yield "MTR: .wav submissions", patched(C, "STEREO_SUFFIX", ".wav")
    yield "MTR: readers list both files of a stem", source_mutant(
        C, "submission_files", "return sorted(by_stem.values())",
        "return sorted(p for s in STEREO_SUFFIXES for p in Path(sub_dir).glob(pattern + s))")  # fmt: skip
    yield "MTR: readers list .wav only", patched(C, "STEREO_SUFFIXES", (".wav",))
    yield (
        "MTR: asr_runner parses .wav names only",
        patched(asr_runner, "_FNAME_RE", __import__("re").compile(r"dialogue_(.+)_round_(\d+)_(.+)\.wav")),
    )
    from i6_experiments.users.dorian_koch.speech_llm import mtr_duplexbench as MTR

    yield "MTR inference: the driver's files copied, not packed", source_mutant(
        MTR.MTRDuplexInference, "run", "n = pack_tree(scratch, out)",
        "n = len(os.listdir(shutil.copytree(scratch, out, dirs_exist_ok=True)))")  # fmt: skip
    yield "MTR inference: an earlier attempt's files kept", source_mutant(
        MTR.MTRDuplexInference, "run", "_empty_dir(out)  #", "(out)  #")  # fmt: skip
    yield "MTR eval: the packed dir handed to the runners", source_mutant(
        MTR.MTRDuplexEval, "run", "_runner_cmd(sub)", "_runner_cmd(self.submission_dir.get_path())")  # fmt: skip


def main():
    fails = run_all()
    if fails:
        sys.exit("FAILED:\n  " + "\n  ".join(fails))
    if "--mutants" in sys.argv:
        survived = []
        for name, ctx in mutants():
            with ctx:
                caught = run_all()
            print(f"mutant {name!r}: {'caught: ' + caught[0][:150] if caught else 'SURVIVED'}")
            if not caught:
                survived.append(name)
        if survived:
            sys.exit(f"FAILED: mutants survived: {survived}")
    print("check_inference_audio_flac: the WAV writers store exact FLAC; every reader takes both formats")


if __name__ == "__main__":
    main()
