"""Guard: FZJ German cross-lingual recipe (``e2026_09_16__fzj_dlm/german_xling.py``) -- three review findings.

  [1] ``HfParquetToOggZipJob`` refuses a parquet with a repeated utterance id. Before (2026-12-05 review): both rows
      became zip members of the same name, the index paired the first row's transcript with the LAST row's audio,
      and the row-count check still passed. Drives the real ``run()`` on a tiny parquet (unique ids: zip written).
  [2] ``get_surgered_winner_checkpoint`` keeps a ``tk.Path`` argument a ``tk.Path``. Before: ``getattr(x, "path", x)``
      unwrapped it to tk.Path's plain relative ``.path`` str (no dependency edge, a torch.load relative to the work
      dir). A PtCheckpoint over the same path still gives the SAME job (hash unchanged for every existing caller).
      The fixture is a real job's output (a creator), so a regression that keeps the type but drops the creator
      (``tk.Path(x.get_path())``) fails too (2026-12-05 re-review: a creator-less fixture passed it).
  [3] No ``extra_config_updates=`` in this recipe carries ``cleanup_old_models``: it lives in post_config, so
      ReturnnConfig raises at graph build ("would overwrite existing entry in config"). Before: ``train_german_arm_c
      (keep_epochs=...)`` did exactly that.
  [4] ``SuppressRecog`` (sweep arms build no recog) refuses a block that reached only ONE of its two patched recog
      paths: before, one count covered both, so a sweep whose headline recog escaped the patch still passed.

Imports the recipe module on RZ: the setup venv lacks ``dm-tree`` (returnn.frontend imports ``tree`` at module
level), so a stub module stands in; nothing here calls into it. Run from the setup root, CPU, seconds:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/model_parity/check_fzj_german_xling.py
"""

import importlib
import ast
import io
import os
import shutil
import sys
import tempfile
import types
import zipfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.chdir(SETUP)  # sisyphus loads ./settings.py
os.environ.setdefault("CUDA_HOME", "/usr")
try:
    importlib.import_module("tree")  # probe: stubbed when missing
except ImportError:
    sys.modules["tree"] = types.ModuleType("tree")

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.e2026_09_16__fzj_dlm import german_xling as gx  # noqa: E402

RECIPE_DIR = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "e2026_09_16__fzj_dlm"
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}{'' if ok or not detail else f'  ({detail})'}", flush=True)
    if not ok:
        FAILS.append(name)


def wav(seconds, freq):
    t = np.arange(int(16_000 * seconds)) / 16_000
    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(2 * np.pi * freq * t)).astype("float32"), 16_000, format="WAV")
    return buf.getvalue()


def oggzip(ids, tmp):
    """Run the real HfParquetToOggZipJob.run on rows with these ids; (error, zip path)."""
    table = pa.table(
        {
            "id": ids,
            "transcript": [f"wort nummer {i}" for i in range(len(ids))],
            "audio": [wav(0.2 + 0.1 * i, 200 + 100 * i) for i in range(len(ids))],
        }
    )
    pq.write_table(table, tmp / "x.parquet")
    job = gx.HfParquetToOggZipJob(parquet=tk.Path(str(tmp / "x.parquet")))
    job.out_ogg_zip = tk.Path(str(tmp / "out.ogg.zip"))
    job.out_stats = tk.Path(str(tmp / "stats.json"))
    try:
        job.run()
        return None, tmp / "out.ogg.zip"
    except AssertionError as e:
        return e, None


def main():
    tmp = Path(tempfile.mkdtemp(prefix="fzj_gx_guard_"))
    try:
        (tmp / "a").mkdir()
        (tmp / "b").mkdir()
        err, z = oggzip(["s1_b1_0001", "s1_b1_0002"], tmp / "a")
        members = sorted(zipfile.ZipFile(z).namelist()) if z else []
        check("[1] unique ids: the ogg zip holds one member per row + the index", err is None and len(members) == 3,
              f"{err!r} {members}")  # fmt: skip
        err, _ = oggzip(["s1_b1_0001", "s1_b1_0001"], tmp / "b")
        check("[1] a repeated utterance id is refused", isinstance(err, AssertionError) and "duplicate" in str(err),
              "run() accepted it")  # fmt: skip
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # a tempfile dir of this process

    from i6_core.returnn.training import PtCheckpoint

    from i6_core.text.processing import WriteToTextFileJob

    p = WriteToTextFileJob(content="fzj_gx_guard_winner").out_file  # a job output: it has a creator
    job_p = gx.get_surgered_winner_checkpoint(p).creator
    job_c = gx.get_surgered_winner_checkpoint(PtCheckpoint(p)).creator
    ck = job_p.checkpoint  # sisyphus keeps a copy of the argument, not the object
    check(
        "[2] a tk.Path checkpoint stays a tk.Path with its creator (dependency edge kept)",
        isinstance(ck, tk.Path)
        and ck.get_path() == p.get_path()
        and ck.creator is not None
        and ck.creator._sis_id() == p.creator._sis_id(),
        f"got {type(job_p.checkpoint).__name__} {job_p.checkpoint!r}, creator {getattr(ck, 'creator', None)}",
    )
    check("[2] ...and a PtCheckpoint over it gives the same job (no existing hash moves)",
          job_p._sis_id() == job_c._sis_id(), f"{job_p._sis_id()} vs {job_c._sis_id()}")  # fmt: skip

    bad = []
    for f in sorted(RECIPE_DIR.glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.keyword) and node.arg == "extra_config_updates":
                bad += [
                    f"{f.name}:{c.lineno}"
                    for c in ast.walk(node.value)
                    if isinstance(c, ast.Dict)
                    for k in c.keys
                    if isinstance(k, ast.Constant) and k.value == "cleanup_old_models"
                ]
    check("[3] no extra_config_updates carries cleanup_old_models (a post_config key)", not bad, bad)

    from i6_experiments.users.zeyer import recog_batched as rb
    from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext import aed_ctc_batched as actc

    def suppress(*paths):
        """Run a SuppressRecog block that calls these patched paths (as `_train_asr_base_multigpu` does) -> the
        error."""
        try:
            with gx.SuppressRecog():
                for name in paths:
                    {
                        "exp": rb.recog_training_exp_batched,
                        "headline": actc.aed_ctc_timesync_recog_recomb_auto_scale_batched,
                    }[name]("x", task=None)
            return None
        except AssertionError as e:
            return e

    check("[4] SuppressRecog: both recog paths reached -> the block passes", suppress("exp", "headline") is None)
    check("[4] SuppressRecog: only the per-epoch recog reached -> refused (the headline recog escaped)",
          suppress("exp", "exp") is not None)  # fmt: skip
    check("[4] SuppressRecog: only the headline recog reached -> refused", suppress("headline") is not None)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
