"""Guard: ``bench_audio_export`` refuses a missing reply BEFORE it writes a clip (2026-12 review).

A tag without the reply of question ``i`` raised ``KeyError`` mid-loop, after the earlier questions' ``.mp4`` files were
written and before ``offsets.json``: a half-exported directory. Now ``main`` collects every missing ``(tag, i)`` first
and raises one ``RuntimeError`` naming them, with nothing written.

Runs the real ``main()`` from a throwaway ``analysis/``-like dir next to a link to this tree's ``recipe/`` (the tool
reads ``../recipe``), with the datasets, the speech detector and ffmpeg stubbed. Two tags; the second lacks question 1.
Mutant ``late_keyerror`` (``--mutant``) restores the old loop (no up-front check): must fail.

Run from the setup root (or a worktree view), setup venv, seconds:
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_bench_audio_export.py \\
        [--mutant late_keyerror]
"""

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus"), str(Path(__file__).absolute().parent.parent)]
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
from _guardlib import patched, source_mutant  # noqa: E402

SR = 16000
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class Rows(dict):
    """A table stand-in: a column by name (``rows["index"]``), a row by position (``rows[j]``)."""

    def __init__(self, indices: list[int]):
        super().__init__(index=indices)
        self.rows = [{"index": i, "sampling_rate": SR, "wav": np.full(SR, 0.1, np.float32)} for i in indices]
        self.column_names = ["index", "wav", "sampling_rate"]

    def __getitem__(self, k):
        return super().__getitem__(k) if isinstance(k, str) else self.rows[k]

    def select_columns(self, cols):
        return self


def run_main(mod: types.ModuleType, replies: dict, out: Path, mutant: str | None) -> str:
    """``mod.main()`` over ``replies`` (tag -> question indices it holds): the error text, or ``""``."""
    store = {"tts": Rows([0, 1])} | {f"{mod.ROOT}/{t}/moshi_output": Rows(ix) for t, ix in replies.items()}

    def fake_ffmpeg(cmd, **_kw):
        Path(cmd[-1]).write_bytes(b"mp4")

    with contextlib.ExitStack() as st:
        st.enter_context(patched(mod, "load_from_disk", lambda p: store["tts"] if p == mod.TTS else store[p]))
        for name, fn in {"numpy_rows": lambda r: r, "audio_columns": lambda cols: ["wav"],
                         "decode_row": lambda r: r["wav"], "last_speech": lambda y, sr: 0.5}.items():  # fmt: skip
            st.enter_context(patched(mod, name, fn))
        st.enter_context(patched(mod, "subprocess", types.SimpleNamespace(run=fake_ffmpeg)))
        if mutant == "late_keyerror":
            st.enter_context(source_mutant(mod, "main", "    if missing:", "    if False:"))
        sys.argv = ["bench_audio_export.py", str(out), "2", *replies]
        try:
            mod.main()
        except Exception as e:
            return f"{type(e).__name__}: {e}"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["late_keyerror"])
    mutant = ap.parse_args().mutant
    path = SETUP / "recipe/speech_llm/full_duplex/analysis_tools/bench_audio_export.py"
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix=".check_bench_audio_export_", dir=SETUP) as td:
        os.symlink(SETUP / "recipe", Path(td, "recipe"))
        os.mkdir(Path(td, "analysis"))
        os.chdir(Path(td, "analysis"))
        try:
            spec = importlib.util.spec_from_file_location("bench_audio_export_guard", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod  # source_mutant looks the module up by name
            spec.loader.exec_module(mod)
            mod.FFMPEG = "ffmpeg"
            out = Path(td, "out_bad")
            err = run_main(mod, {"a": [0, 1], "b": [0]}, out, mutant)
            written = sorted(p.name for p in out.iterdir()) if out.exists() else []
            check(
                err.startswith("RuntimeError") and "('b', 1)" in err,
                f"a tag without question 1 is named up front ({err[:100]})",
            )
            check(not written, f"...and nothing was written ({written})")
            out = Path(td, "out_ok")
            err = run_main(mod, {"a": [0, 1], "b": [0, 1]}, out, mutant)
            offsets = json.loads(Path(out, "offsets.json").read_text()) if Path(out, "offsets.json").exists() else {}
            check(err == "" and sorted(offsets) == ["0", "1"] and Path(out, "q1.mp4").exists(),
                  f"complete replies export both questions and offsets.json ({err[:100]})")  # fmt: skip
        finally:
            os.chdir(cwd)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
