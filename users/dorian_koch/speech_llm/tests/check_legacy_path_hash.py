"""Guard: job outputs passed as tk.Paths keep the hash of the legacy path strings, independent of the setup root.

Before 2026-11-30 some SpeechInference ``offline_extra_args`` named another job's output as an absolute path string
(``--question_context``, ``--user_text_oracle``, ``--voice_prompt_dir``): no dependency, and a hash that moved with
the setup root (a graph load from a worktree view re-hashed 72 jobs). Those sites now pass the job's ``tk.Path``
wrapped in ``legacy_path_hash.legacy_str_hashed``, which must hash byte for byte as the old string. What would go
wrong without this guard:
  * the wrapper hashes differently from the string -> every one of those evals (and their gradings) re-runs
  * the legacy string is built from the cwd (``get_path``) -> hashes move again when the graph loads elsewhere
  * the driver gets a different file at run time than the old string named

Checks, on the real graph:
  [1] every SpeechInference holding a wrapper: its job id == the id computed with each wrapper replaced by its
      legacy string (= what the old code passed), and the wrapper's legacy string == ``LEGACY_BASE_DIR`` + rel path
      (or the site's literal)
  [2] with ``gs.BASE_DIR`` pointed elsewhere, every wrapper rebuilt from its plain output gives the same legacy string
  [3] at run time (``inference_harness.resolve_args``) every wrapper names the same file as its legacy string
  [4] at least one wrapper of each frozen site exists (the guard is not vacuous)
``--mutant cwd_root``: the legacy string built from ``get_path()`` (the cwd) -> [2] must fail.
``--mutant path_hash``: the wrapper hashes as a plain tk.Path -> [1] must fail.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_legacy_path_hash.py
"""

import logging
import os
import sys

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from sisyphus import global_settings as gs  # noqa: E402
from sisyphus import tk  # noqa: E402
from sisyphus.job_path import AbstractPath  # noqa: E402
from sisyphus.loader import config_manager  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import legacy_path_hash as lph  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def main():
    mutant = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
    if mutant == "cwd_root":
        orig = lph.legacy_str_hashed

        def cwd_root(p, legacy_str=None):
            return lph.LegacyStrHashedPath(p.path, p.creator, legacy_str or p.get_path())

        lph.legacy_str_hashed = cwd_root
        assert orig is not cwd_root
    if mutant == "path_hash":
        lph.LegacyStrHashedPath._sis_hash = AbstractPath._sis_hash
    gs.JOB_ADD_STACKTRACE_WITH_DEPTH = 0
    config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    from i6_experiments.users.dorian_koch.speech_llm.inference_harness import resolve_args
    from i6_experiments.users.dorian_koch.speech_llm.speech_inference import SpeechInference

    jobs = [
        j
        for j in tk.sis_graph.jobs()
        if isinstance(j, SpeechInference)
        and any(isinstance(a, lph.LegacyStrHashedPath) for a in j._sis_kwargs.get("offline_extra_args", ()))
    ]
    flags = {"--question_context": 0, "--user_text_oracle": 0, "--voice_prompt_dir": 0}
    bad_id, bad_str, bad_root, bad_run = [], [], [], []
    real_base = gs.BASE_DIR
    for j in jobs:
        kw = j._sis_kwargs
        args = kw["offline_extra_args"]
        old = tuple(a.legacy_str if isinstance(a, lph.LegacyStrHashedPath) else a for a in args)
        if not j._sis_id().endswith("." + SpeechInference.hash({**kw, "offline_extra_args": old})):
            bad_id.append(j._sis_id())
        for i, a in enumerate(args):
            if not isinstance(a, lph.LegacyStrHashedPath):
                continue
            flags[args[i - 1]] = flags.get(args[i - 1], 0) + 1
            fixed = f"{lph.LEGACY_BASE_DIR}/{a.rel_path()}"
            if a.legacy_str != fixed and not (args[i - 1] == "--question_context" and "/hpcwork/" in a.legacy_str):
                bad_str.append((j._sis_id(), a.legacy_str))
            # [2] rebuilt with the graph loaded from another root
            plain = tk.Path(a.path, creator=a.creator)
            gs.BASE_DIR = "/somewhere/else/setup"
            try:
                rebuilt = lph.legacy_str_hashed(plain, None if a.legacy_str == fixed else a.legacy_str).legacy_str
            finally:
                gs.BASE_DIR = real_base
            if rebuilt != a.legacy_str:
                bad_root.append((j._sis_id(), rebuilt))
            # [3] the file the driver is given
            got = resolve_args((a,))[0]
            if os.path.realpath(got) != os.path.realpath(a.legacy_str):
                bad_run.append((j._sis_id(), got, a.legacy_str))
    check(f"[1] job id == id with the legacy strings ({len(jobs)} jobs)", jobs and not bad_id, bad_id[:3])
    check("[1] legacy string = fixed root + rel path (or the site literal)", not bad_str, bad_str[:2])
    check("[2] legacy string independent of gs.BASE_DIR", not bad_root, bad_root[:2])
    check("[3] run-time arg names the same file", not bad_run, bad_run[:2])
    check(
        "[4] every frozen site present",
        all(flags[f] for f in ("--question_context", "--user_text_oracle", "--voice_prompt_dir")),
        flags,
    )
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
