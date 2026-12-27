"""Guard: ``HumDialStopWindow`` end to end with a fake model (no GPU), and its wiring.

Mutant ``no_interjection``: pass 2 gets the query alone.
Run from the setup root: CUDA_HOME=/usr .venv/bin/python <this file> [--mutant M]
"""

import argparse
import dataclasses
import json
import logging
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
from sisyphus import Job, tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import humdial as hd  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.file_tree_store import iter_tree  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.speech_backends import BackendSpec  # noqa: E402

sw = hd._humdial_lib("stop_window").stop_window
from speech_llm.full_duplex.evaluations.humdial.tests import check_stop_window as rt  # noqa: E402


class _Voices(Job):
    def __init__(self):
        self.out = self.output_path("voices", directory=True)

    def tasks(self):
        return []


def check_wiring() -> hd.HumDialStopWindow:
    voices = _Voices().out
    spec = BackendSpec(name="t", server=None, offline_module="speech_llm.full_duplex.moshi_family.x",
                       offline_extra_args=("--voice", "A.pt"), extra_inputs=(voices,))  # fmt: skip
    py = tk.Path("/usr/bin/python3")
    job = hd.humdial_stop_window_py("guard_stop_window", backend=spec, venv_python=py, seed=1)
    assert voices in job._sis_inputs, "the backend's extra_inputs are not a dependency of HumDialStopWindow"
    bare = hd.humdial_stop_window_py("guard_stop_window", backend=dataclasses.replace(spec, extra_inputs=()),
                                     venv_python=py, seed=1)  # fmt: skip
    assert bare._sis_id() == job._sis_id(), "extra_inputs entered the hash"
    kw = {"data_zip": job.data_zip, "venv_python_path": py, "offline_module": spec.offline_module, "seed": 1}
    variants = {"base": {}, "limit0": {"limit": 0}, "limit": {"limit": 5}, "thr": {"threshold_db": -50.0}}
    ids = {k: hd.HumDialStopWindow(**kw, **v)._sis_id() for k, v in variants.items()}
    assert ids["base"] == ids["limit0"] and len({ids["base"], ids["limit"], ids["thr"]}) == 3, ids
    print("[1] wiring: extra_inputs recorded and not hashed; a subset and the threshold change the hash")
    return job


def check_run(job: hd.HumDialStopWindow) -> None:
    calls = []

    def offline(*, python_exe, manifest, batch_size, driver_args=()):
        calls.append(tuple(driver_args))
        rt._fake_model(yields_to=0.2)([tuple(p) for p in json.loads(Path(manifest).read_text())])

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "src"
        src.mkdir()
        rt._dataset(src, sw.CATEGORIES, ("0001_0001", "0001_0002", "0001_0003"))
        with zipfile.ZipFile(Path(d) / "data.zip", "w") as z:
            for f in sorted(src.rglob("*.*")):
                z.write(f, f"test/en_test_nondev/{f.relative_to(src)}")
        job.data_zip = tk.Path(str(Path(d) / "data.zip"))
        job._offline = offline
        for name in ("summary.json", "rows.json", "traces.npz", "replies"):
            setattr(job, f"out_{name.split('.')[0]}", tk.Path(str(Path(d) / name)))
        (Path(d) / "work").mkdir()
        os.chdir(Path(d) / "work")  # the task's cwd: the manifests and progress.json land here
        try:
            job.run()
        finally:
            os.chdir(cwd)
        assert calls == [("--text_trace",)] * 2, calls
        s = json.loads((Path(d) / "summary.json").read_text())
        a = s["audio"]
        assert (a["I"], a["B"], a["n_I"], a["n_B"]) == (1.0, 1.0, 15, 3), a
        assert (s["control"]["I"], s["control"]["B"], s["text"]["I"]) == (0.0, 0.0, 1.0), s
        assert s["threshold_db"] == -45.0 and s["partial"] is False and s["same_prefix"] == 1.0, s
        rows = json.loads((Path(d) / "rows.json").read_text())
        assert len(rows) == 18 and all(r["stop"] and r["valid"] for r in rows), rows[:2]
        with np.load(Path(d) / "traces.npz") as tr:
            assert len(tr.files) == 72 and tr["ask/0001_0001|p2|speech"].dtype == bool, tr.files[:3]
        packed = sorted(rel for rel, _ in iter_tree(Path(d) / "replies"))
        assert len(packed) == 36 and packed[0] == "ask/0001_0001.json" and packed[1] == "ask/0001_0001.wav", packed[:3]
        assert json.loads((Path(d) / "work" / "progress.json").read_text()), "no progress marker"
    print("[2] run: two passes with --text_trace, summary, rows, traces, packed replies, progress")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=("no_interjection",))
    args = p.parse_args()
    if args.mutant:
        rt._mutate(args.mutant)
    check_run(check_wiring())
    print("check_humdial_stop_window: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
