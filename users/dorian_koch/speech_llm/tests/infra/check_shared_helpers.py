"""Guard: helpers that once existed as diverging copies stay single (code-duplication pass, 2026-11-04).

* ``completed_fraction``: every Job reads its progress markers through ``common.job_progress_fraction``. Seven copies
  read only ``<work>/progress.json`` and missed the per-GPU ``gpu<k>/progress.json`` files.
* torchcodec env: FFmpeg + CUDA NPP + libpython go on a worker's path only via ``common.add_torchcodec_to_env``.
  Three of six copies skipped a missing FFmpeg silently (the c25g libavutil crash).
* RL reward timing: rewards accumulate wall-clock only through ``judge_call.Timings`` (one subclass bypassed the
  parent's lock), and ``_ensure_client`` is defined once (``JsonJudge``).
* run merge: ``select_windows`` and ``row_filters.merged_runs`` share ``row_filters.merge_runs`` (the same-speaker
  merge of the window stretch rule).

Each rule is also run on a mutated copy that reintroduces the duplicate, to show it can fail.

The run-merge case imports the real ``row_filters`` / ``select_windows`` (sisyphus): setup venv, run from the setup
root:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_shared_helpers.py
"""

import ast
import sys
from pathlib import Path

SETUP = next((p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir()), Path.cwd())
I6 = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "speech_llm"
RL = SETUP / "recipe" / "speech_llm" / "full_duplex" / "moshi_family" / "rl"
FAILURES: list[str] = []


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILURES.append(msg)


def progress_copies(sources: dict) -> list:
    """Modules whose ``completed_fraction`` opens a progress file itself instead of calling job_progress_fraction."""
    out = []
    for name, src in sources.items():
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef) and node.name == "completed_fraction":
                body = ast.get_source_segment(src, node)
                if "progress" in body and ("json.load" in body or "open(" in body):
                    out.append(f"{name}:{node.lineno}")
    return out


def env_copies(sources: dict) -> list:
    """Calls that assemble torchcodec's libraries (CUDA NPP / libpython) outside common.add_torchcodec_to_env. A hook
    adding only the FFmpeg binaries (ingest workers that shell out to ffmpeg) is not a torchcodec hook."""
    out = []
    for name, src in sources.items():
        for i, line in enumerate(src.splitlines(), 1):
            code = line.split("#", 1)[0]
            if (
                ("add_cuda_npp_to_env(" in code or "add_venv_python_lib_to_env(" in code)
                and "def " not in code
                and name != "common.py"
            ):
                out.append(f"{name}:{i}")
    return out


def timing_copies(sources: dict) -> list:
    """RL rewards keeping their own timing counters or client factory."""
    out = []
    for name, src in sources.items():
        for i, line in enumerate(src.splitlines(), 1):
            if "self._t_asr" in line or "self._t_judge" in line:
                out.append(f"{name}:{i}")
            if line.strip().startswith("def _ensure_client") and name != "judge_call.py":
                out.append(f"{name}:{i}")
    return out


def run_merge_copies(sources: dict) -> list:
    """Same-speaker run merges (an assignment to ``<runs>[-1][2]``) anywhere but INSIDE ``row_filters.merge_runs``:
    every other function of every module, row_filters.py's own ``merged_runs`` included, is flagged (AST: the
    innermost function around each such assignment)."""
    out = []
    for name, src in sources.items():
        tree = ast.parse(src)
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))] + [tree]:
            inner = [c for c in ast.walk(fn) if c is not fn and isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
            nested = {id(x) for f in inner for x in ast.walk(f)}
            for n in ast.walk(fn):
                if id(n) in nested:
                    continue
                if isinstance(n, (ast.Assign, ast.AugAssign)):
                    tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
                    for t in tgts:
                        if (
                            isinstance(t, ast.Subscript)
                            and isinstance(t.slice, ast.Constant)
                            and t.slice.value == 2
                            and isinstance(t.value, ast.Subscript)
                            and isinstance(t.value.slice, ast.UnaryOp)
                            and isinstance(t.value.slice.operand, ast.Constant)
                            and t.value.slice.operand.value == 1
                        ):
                            who = getattr(fn, "name", "<module>")
                            if not (name == "row_filters.py" and who == "merge_runs"):
                                out.append(f"{name}:{n.lineno} ({who})")
    return sorted(set(out))


def run_merge_agree(RF, select_windows, merged_runs=None) -> bool:
    """Both callers must see the same stretch for same-speaker turns 0-10 s and 1-3 s (nested: a merge that overwrites
    the end with the latest turn's end reads 3 s): ``merged_runs`` -> 10 s, and ``select_windows`` accepts a window
    exactly from ``max_stretch_sec`` = that stretch on (and rejects just below it)."""
    merged_runs = merged_runs or RF.merged_runs
    turns = [{"speaker": "A", "start": 0.0, "end": 10.0}, {"speaker": "A", "start": 1.0, "end": 3.0},
             {"speaker": "B", "start": 10.5, "end": 14.0}]  # fmt: skip
    stretch, who = RF.longest_stretch(merged_runs(turns), 0.0, 14.0)
    kw = {"min_sec": 10, "max_sec": 14, "min_turns": 1, "turn_min_sec": 0.5}
    return (
        (stretch, who) == (10.0, "A")
        and bool(select_windows(turns, 14.0, max_stretch_sec=10, **kw))
        and not (select_windows(turns, 14.0, max_stretch_sec=9.5, **kw))
    )


def main():
    i6 = {p.name: p.read_text() for p in sorted(I6.glob("*.py"))}
    rl = {p.name: p.read_text() for p in sorted(RL.glob("*.py"))}
    check(len(i6) > 50 and len(rl) > 10, f"found the sources ({len(i6)} i6, {len(rl)} rl modules)")

    bad = progress_copies(i6)
    check(not bad, f"every completed_fraction goes through job_progress_fraction ({bad})")
    copy = {
        "x.py": 'class J:\n    def completed_fraction(self):\n        return json.load(open("progress.json"))["done"]\n'
    }
    check(progress_copies(copy) == ["x.py:2"], "...and a re-added copy is caught")

    bad = env_copies(i6)
    check(not bad, f"FFmpeg/NPP reach a worker only via add_torchcodec_to_env ({bad})")
    copy = {"x.py": "def env_hook(env):\n    InstallFFmpeg.add_to_env(p, env)\n    add_cuda_npp_to_env(py, env)\n"}
    check(env_copies(copy) == ["x.py:3"], "...and a re-added env hook is caught")

    bad = timing_copies(rl)
    check(not bad, f"RL rewards time through judge_call.Timings and one _ensure_client ({bad})")
    copy = {
        "x.py": "class R:\n    def score(self):\n        self._t_asr += 1.0\n    def _ensure_client(self):\n        "
        "pass\n"
    }
    check(timing_copies(copy) == ["x.py:3", "x.py:4"], "...and re-added counters / client factories are caught")

    bad = run_merge_copies(i6)
    check(not bad, f"the same-speaker run merge is row_filters.merge_runs only ({bad})")
    check(run_merge_copies({"row_filters.py": i6["row_filters.py"].replace("def merge_runs(", "def other(")}) != [],
          "...and it is still defined there (renaming merge_runs flags it)")  # fmt: skip
    copy = {"x.py": "def _merge(xs):\n    runs = []\n    runs[-1][2] = max(runs[-1][2], 1)\n"}
    check(run_merge_copies(copy) == ["x.py:3 (_merge)"], "...and a re-added copy is caught")
    priv = i6["row_filters.py"].replace(
        "    return merge_runs(ts)\n",
        "    runs = []\n    for t in ts:\n        if runs "
        "and runs[-1][0] == t[0]:\n            runs[-1][2] = t[2]\n        else:\n            runs.append(list(t))\n   "
        " return runs\n",
        1,
    )
    check(
        priv != i6["row_filters.py"] and any("(merged_runs)" in x for x in run_merge_copies({"row_filters.py": priv})),
        "...and a private loop inside row_filters.merged_runs is caught (only merge_runs is exempt)",
    )

    sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
    from i6_experiments.users.dorian_koch.speech_llm import row_filters as RF
    from i6_experiments.users.dorian_koch.speech_llm.podcast_ingest import select_windows

    check(
        run_merge_agree(RF, select_windows),
        "turns 0-10 s + 1-3 s (one speaker): merged_runs and select_windows agree on 10 s",
    )

    def overwriting(turns):  # the mutant: a private loop that overwrites the end with the latest turn's end
        ts = sorted(((str(t["speaker"]), float(t["start"]), float(t["end"])) for t in turns), key=lambda t: t[1])
        runs = []
        for t in ts:
            if runs and runs[-1][0] == t[0]:
                runs[-1][2] = t[2]
            else:
                runs.append(list(t))
        return runs

    check(
        not run_merge_agree(RF, select_windows, overwriting), "CAN FAIL: an overwriting merge reads 3 s and disagrees"
    )

    if FAILURES:
        print(f"\n{len(FAILURES)} FAILED")
        sys.exit(1)
    print("\nshared helpers stay single")


if __name__ == "__main__":
    main()
