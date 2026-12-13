"""Guard: paths passed as tk.Paths keep the hash of the legacy path strings, independent of the setup root.

Before 2026-11-30 some job arguments named a path as an absolute path STRING: SpeechInference ``offline_extra_args``
named another job's output (``--question_context``, ``--user_text_oracle``, ``--voice_prompt_dir``): no dependency,
and a hash that moved with the setup root (a graph load from a worktree view re-hashed 72 jobs); and two data files
were plain strings (the Haru eval voice: ``--voice`` and ``HaruModel.voice``; the JRE feed: ``PodcastWorkIndex``
``rss_urls``). Those sites now pass a ``tk.Path`` wrapped in ``legacy_path_hash.legacy_str_hashed``, which must hash
byte for byte as the old string. What would go wrong without this guard:
  * the wrapper hashes differently from the string -> every one of those jobs (and everything downstream) re-runs
  * the legacy string is built from the cwd (``get_path``) -> hashes move again when the graph loads elsewhere
  * the job gets a different file at run time than the old string named

Checks, on the real graph (every job holding a wrapper anywhere in its arguments):
  [1] its job id, and its id recomputed now, == the id computed with each wrapper replaced by its legacy string (=
      what the old code passed), and
      the wrapper's legacy string == ``LEGACY_BASE_DIR`` + rel path (or the site's literal) for a job output, the
      file's absolute path for a creator-less file
  [2] with ``gs.BASE_DIR`` pointed elsewhere, every wrapper rebuilt from its plain path gives the same legacy string
  [3] at run time (``inference_harness.resolve_args``, i.e. ``get()``) every wrapper names the same file as its
      legacy string
  [4] at least one wrapper of each frozen site exists (the guard is not vacuous)
``--mutant cwd_root``: the legacy string built from ``get_path()`` (the cwd) -> [2] must fail (run from a worktree
view, whose cwd is not ``LEGACY_BASE_DIR``, [1]'s string check fails first).
``--mutant path_hash``: the wrapper hashes as a plain tk.Path (patched after the graph load: some registrations
depend on these ids) -> [1] must fail.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_legacy_path_hash.py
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

from i6_experiments.users.dorian_koch.speech_llm.hashing import legacy_path_hash as lph  # noqa: E402

FAILS = []
#: the frozen sites (``legacy_path_hash.LEGACY_SITES``), as the label the walk gives their wrappers
SITES = (
    "--question_context",
    "--user_text_oracle",
    "--voice_prompt_dir",
    "--voice",
    "HaruModel.voice",
    "PodcastWorkIndex.rss_urls",
)


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def main():
    mutant = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
    if mutant == "cwd_root":
        orig = lph.legacy_str_hashed

        def cwd_root(p, legacy_str=None):
            return lph.LegacyStrHashedPath(p.path, p.creator, legacy_str or p.get_path())  # get_path: cwd-based

        lph.legacy_str_hashed = cwd_root
        assert orig is not cwd_root
    gs.JOB_ADD_STACKTRACE_WITH_DEPTH = 0
    config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    from i6_experiments.users.dorian_koch.speech_llm.lib.inference_harness import resolve_args

    if mutant == "path_hash":  # after the load: the graph's own registrations may depend on these ids
        lph.LegacyStrHashedPath._sis_hash = AbstractPath._sis_hash

    #: site label (the preceding flag, or ``<dataclass>.<field>`` / ``<Job>.<argument>``) -> wrappers seen
    flags = dict.fromkeys(SITES, 0)
    jobs, bad_id, bad_str, bad_root, bad_run = 0, [], [], [], []
    real_base = gs.BASE_DIR
    for j in tk.sis_graph.jobs():
        kw = getattr(j, "_sis_kwargs", {})
        found = [(w or f"{type(j).__name__}.{k}", a) for k, v in kw.items() for w, a in lph.legacy_wrappers(v)]
        if not found:
            continue
        jobs += 1
        old = {k: lph.as_legacy_strings(v) for k, v in kw.items()}
        h = type(j).hash(old)
        if not j._sis_id().endswith("." + h) or type(j).hash(kw) != h:
            bad_id.append(j._sis_id())
        for where, a in found:
            flags[where] = flags.get(where, 0) + 1
            # a creator-less file: its pinned string, read at real_location(string) (the string itself on i6-rz)
            want = a.legacy_str if a.creator is None else f"{lph.LEGACY_BASE_DIR}/{a.rel_path()}"
            if a.creator is None and a.path != lph.real_location(a.legacy_str):
                bad_str.append((j._sis_id(), where, a.path))
            if a.legacy_str != want and not (where == "--question_context" and "/hpcwork/" in a.legacy_str):
                bad_str.append((j._sis_id(), where, a.legacy_str))
            # [2] rebuilt with the graph loaded from another root
            plain = tk.Path(a.legacy_str if a.creator is None else a.path, creator=a.creator)
            gs.BASE_DIR = "/somewhere/else/setup"
            try:
                rebuilt = lph.legacy_str_hashed(plain, None if a.legacy_str == want else a.legacy_str).legacy_str
            finally:
                gs.BASE_DIR = real_base
            if rebuilt != a.legacy_str:
                bad_root.append((j._sis_id(), rebuilt))
            # [3] the file the job is given
            got = resolve_args((a,))[0]
            if os.path.realpath(got) != os.path.realpath(lph.real_location(a.legacy_str)):
                bad_run.append((j._sis_id(), got, a.legacy_str))
    check(f"[1] job id == id with the legacy strings ({jobs} jobs)", jobs and not bad_id, bad_id[:3])
    check("[1] legacy string = fixed root + rel path, the site literal or the file's path", not bad_str, bad_str[:2])
    check("[2] legacy string independent of gs.BASE_DIR", not bad_root, bad_root[:2])
    check("[3] run-time arg names the same file", not bad_run, bad_run[:2])
    unknown = sorted(set(flags) - set(SITES))
    check("[4] every frozen site present, no other", all(flags[f] for f in SITES) and not unknown, (flags, unknown))
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
