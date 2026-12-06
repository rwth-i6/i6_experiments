"""Guard: an offline driver's reply scratch is node-local; the job dir only gets the packed arrow output.

On 2026-11-26 the BayLing-Duplex / Lychee-FD suite jobs wrote one reply wav per clip into the job's work dir on
/hpcwork (Lustre), and finished wavs came back zero-filled or with foreign bytes where the RIFF header belongs: packing
(``write_clips``) and FDB's ASR died with ``LibsndfileError`` after 1.3 h of GPU each, and one ``open(..., "wb")``
failed with ``[Errno 95]``. Fix: ``SpeechInference`` gives an offline driver a NODE-LOCAL scratch (``_scratch``, on
``$TMPDIR``) in both modes and mirrors the clip count into ``CLIP_PROGRESS`` for the manager.

Drives the real ``SpeechInference._run_knowledge`` / ``_run_fdb`` -> ``_offline`` -> ``run_offline_driver`` with a stub
driver (copies each input to its output) and a stub ASR interpreter. Checks:
  1. knowledge: the driver's ``--out_dir`` is under ``$TMPDIR``; no wav lands in the job dir; the output is ONE arrow
     dataset whose clips equal the inputs; ``CLIP_PROGRESS`` holds the count and ``completed_fraction()`` reads it;
  2. fdb: every manifest output path is under ``$TMPDIR``; no wav lands in the job dir; the output is a packed tree.
CAN FAIL: before the fix the driver wrote into ``<job>/work/clip_scratch`` / ``fdb_scratch`` (1 and 2 fail).

    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_offline_scratch_node_local.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus"]
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from sisyphus import global_settings as gs  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import speech_inference as SI  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.clip_store import open_clips  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.file_tree_store import is_tree_dataset  # noqa: E402

STUB_DRIVER = r"""
import argparse, json, os, shutil, sys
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
with open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "record.jsonl"), "a") as f:
    f.write(json.dumps({"out_dir": a.out_dir, "outs": [o for _, o in pairs]}) + "\n")
"""


class _Var:
    """A tk.Variable-like holder (``get``/``get_path``) for a plain path."""

    def __init__(self, p):
        self.p = str(p)

    def get(self):
        return self.p

    def get_path(self):
        return self.p


def wavs_under(d: Path) -> list:
    return [p for p in d.rglob("*.wav")]


def make_job(root: Path, mode: str, **kw) -> "SI.SpeechInference":
    job = object.__new__(SI.SpeechInference)  # Job.__new__ needs a graph; run() reads only these attributes
    job_dir = root / f"job_{mode}"
    (job_dir / gs.JOB_WORK_DIR).mkdir(parents=True)
    (job_dir / "output" / "speech_output").mkdir(parents=True)
    vals = {
        "mode": mode,
        "storage": "hf" if mode == "knowledge" else "wav",
        "out_dir": _Var(job_dir / "output" / "speech_output"),
        "offline_script": str(root / "stub" / "driver.py"),
        "offline_module": None,
        "offline_extra_args": (),
        "venv_python_path": _Var(sys.executable),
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
    return job, job_dir


def run_in_work(job, job_dir: Path, fn):
    cwd = os.getcwd()
    os.chdir(job_dir / gs.JOB_WORK_DIR)  # the task's cwd, as sisyphus runs it
    try:
        fn()
    finally:
        os.chdir(cwd)


fails = []
with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
    root = Path(tmp)
    node = root / "node_tmpdir"  # stands in for SLURM's node-local $TMPDIR
    node.mkdir()
    (root / "stub").mkdir()
    (root / "stub" / "driver.py").write_text(STUB_DRIVER)
    record = root / "stub" / "record.jsonl"
    os.environ["TMPDIR"] = str(node)

    # 1. knowledge
    inp = root / "questions"
    inp.mkdir()
    rng = np.random.default_rng(0)
    ref = {}
    for i in range(6):
        x = (rng.standard_normal(2400 + 100 * i) * 0.1).astype(np.float32)
        sf.write(inp / f"{i}.wav", x, 24000)
        ref[i] = sf.read(inp / f"{i}.wav", dtype="float32")[0]
    job, job_dir = make_job(root, "knowledge", in_dir=_Var(inp))
    run_in_work(job, job_dir, job.run)
    rec = [json.loads(line) for line in record.read_text().splitlines()]
    out_dir = rec[-1]["out_dir"]
    if not Path(out_dir).resolve().is_relative_to(node.resolve()):
        fails.append(f"knowledge: the driver wrote into {out_dir}, not under $TMPDIR {node}")
    left = wavs_under(job_dir)
    if left:
        fails.append(f"knowledge: {len(left)} wav files in the job dir, e.g. {left[0]}")
    clips = open_clips(job_dir / "output" / "speech_output")
    if sorted(clips) != list(range(6)):
        fails.append(f"knowledge: packed clips {sorted(clips)} != 0..5")
    else:
        bad = [i for i in clips if not np.array_equal(clips[i][0], ref[i])]
        if bad:
            fails.append(f"knowledge: packed audio differs from the driver's for clips {bad}")
    prog = job_dir / gs.JOB_WORK_DIR / getattr(SI, "CLIP_PROGRESS", "clip_progress")  # getattr: runs pre-fix too
    if not prog.is_file() or prog.read_text().strip() != "6":
        fails.append(f"knowledge: {prog} missing or not 6 ({prog.read_text() if prog.is_file() else None!r})")
    job._total_cache = 6
    if job.completed_fraction() != 1.0 or job.info() != "6/6 clips":
        fails.append(f"knowledge: progress hooks read {job.completed_fraction()} / {job.info()!r}, expected 1.0 / 6/6")
    print(f"knowledge: driver out_dir {out_dir}; job-dir wavs {len(left)}; packed {len(clips)}")

    # 2. fdb (real FDB data, one task; a stub ASR interpreter that exits 0)
    asr = root / "stub" / "asr_python"
    asr.write_text("#!/bin/sh\nexit 0\n")
    asr.chmod(0o755)
    job, job_dir = make_job(
        root,
        "fdb",
        fdb_task="candor_pause_handling",
        fdb_data=tk.Path(
            "/home/tt201262/setups/2026-01-speech-llm/projects/Full-Duplex-Bench/v1_v1.5/dataset/v1.0",
            hash_overwrite="FullDuplexBench-datasets",
        ),
        asr_venv_python=_Var(asr),
    )
    record.unlink()
    run_in_work(job, job_dir, job.run)
    rec = [json.loads(line) for line in record.read_text().splitlines()]
    outs = [o for r in rec for o in r["outs"]]
    off = [o for o in outs if not Path(o).resolve().is_relative_to(node.resolve())]
    if not outs or off:
        fails.append(f"fdb: {len(off)}/{len(outs)} manifest outputs not under $TMPDIR, e.g. {off[:1]}")
    left = wavs_under(job_dir)
    if left:
        fails.append(f"fdb: {len(left)} wav files in the job dir, e.g. {left[0]}")
    if not is_tree_dataset(job_dir / "output" / "speech_output"):
        fails.append("fdb: the output is not a packed tree dataset")
    print(f"fdb: {len(outs)} items, {len(off)} outside $TMPDIR; job-dir wavs {len(left)}")

if fails:
    sys.exit("FAILED:\n  " + "\n  ".join(fails))
print("check_offline_scratch_node_local: offline replies stay node-local, the job dir gets only the packed output")
