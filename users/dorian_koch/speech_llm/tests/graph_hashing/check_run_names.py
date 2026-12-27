"""Guard: every training run carries a short name and a dashboard category (``sis_recipe/doriank/run_names.py``).

A run's output name is long and descriptive (rules.md "Naming"); the dashboard (trackio), ``!voice list`` and the
readers show its short name instead, read from ``output/run_names.json``, which the manager writes from what the arms
declared through ``run_names.register_run``. Names never reach a hash (only the output link and the report carry them).

Asserted:
  [1] ``register_run`` refuses a short name over 30 characters, an empty one, a second run under a name already taken,
      a second name for the same run and an unknown category; it links the output either way, and ``short=None`` (a
      guard's throwaway arm) links it without a name;
  [2] ``needs_name``: training classes only, smokes / parity twins / profiler runs / the listed Moshi-era runs
      excepted; ``split_short`` splits an arm spec's name off its builder keywords;
  [3] with ``--graph`` (run first; one config load, ~1 min): the real graph has no training run without a name
      (the config's own ``run_names.check_graph`` and ``unnamed_runs`` agree), more than 100 named runs, every
      category used, and the report the manager writes is that map as JSON, each RL run with its ``init``
      (``rl_init.init_evals``; what the tags are: ``tests/rl/policy/check_rl_init_evals.py``), every other run with
      None; a category only another manager's config uses (``OTHER_CONFIGS``) counts if that graph registers one.

CAN FAIL: ``--mutant long_name`` (the length check dropped: [1] fails), ``--mutant forgot_name`` (with ``--graph``: the
MT v8 arm registered without its short name; the config load refuses it), ``--mutant turn_category_unused`` (with
``--graph``: the other config's turn-taking ``register_run`` commented out; [3] fails).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_run_names.py [--graph] [--mutant M]
"""

import argparse
import contextlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
logging.disable(logging.WARNING)

from sisyphus import Job, tk  # noqa: E402

import speech_llm.full_duplex.sis_recipe.doriank.run_names as rn  # noqa: E402

MUTANTS = ("long_name", "forgot_name", "turn_category_unused")
MUTANT = None
#: categories whose runs only another manager's config registers (category -> that config, loaded in a subprocess)
OTHER_CONFIGS = {rn.PPX_RL_TURN: "recipe/speech_llm/full_duplex/sis_recipe/davydn/wl_arms.py"}


class _Run(Job):
    """A stand-in training job (``out_rundir`` like ``SpeechFinetune``'s)."""

    def __init__(self, i: int) -> None:
        self.i = i
        self.out_rundir = self.output_path("run_dir", directory=True)


class RLFinetuneV2(_Run):  # a class name in NAMED_CLASSES
    pass


def refused(fn: Callable[[], None]) -> bool:
    try:
        fn()
    except AssertionError:
        return True
    return False


def apply_mutant(name: str | None) -> None:
    if name == "long_name":
        rn.SHORT_MAX = 10_000
    elif name == "forgot_name":
        real = rn.register_run

        def register_run(output: str, job: Job, *, short: str | None, category: str) -> None:
            real(output, job, short=None if short == "MT v8" else short, category=category)

        rn.register_run = register_run


def check_unit() -> None:
    saved = dict(rn._RUNS)
    rn._RUNS.clear()
    a, b = RLFinetuneV2(1), RLFinetuneV2(2)
    links = len(tk.sis_graph.targets)
    rn.register_run("guard/a", a, short="Guard arm A", category=rn.PPX_RL_MT)
    assert rn.run_names()[a.job_id()] == {"short": "Guard arm A", "category": rn.PPX_RL_MT, "output": "guard/a"}
    assert len(tk.sis_graph.targets) == links + 1, "register_run must link the output"
    assert refused(lambda: rn.register_run("guard/b", b, short="x" * 31, category=rn.PPX_SFT)), "31 characters"
    assert refused(lambda: rn.register_run("guard/b", b, short="", category=rn.PPX_SFT)), "empty name"
    assert refused(lambda: rn.register_run("guard/b", b, short="Guard arm A", category=rn.PPX_SFT)), "name taken"
    assert refused(lambda: rn.register_run("guard/a2", a, short="Other", category=rn.PPX_SFT)), "second name"
    assert refused(lambda: rn.register_run("guard/b", b, short="B", category="Misc")), "unknown category"
    rn.register_run("guard/a_again", a, short="Guard arm A", category=rn.PPX_RL_MT)  # a second link, same name: fine
    rn.register_run("guard/b", b, short="x" * 30, category=rn.PPX_SFT)
    c = RLFinetuneV2(3)
    rn.register_run("guard/c", c, short=None, category=rn.PPX_SFT)
    assert c.job_id() not in rn.run_names(), "short=None links only"
    print("[1] ok register_run: length, uniqueness, one name per run, category; short=None links only")

    assert rn.needs_name(a, "rl_v2/some_arm")
    assert not rn.needs_name(a, "rl_v2/smoke_mt_v9") and not rn.needs_name(a, "persona_train/p5_smoke")
    assert not rn.needs_name(a, "rl_v2/parity_mt_native") and rn.needs_name(a, "moshi_train_a16_kl2")
    assert not rn.needs_name(a, "rl_multitask/profile_ppx_rl_mt_v2"), "profiler runs are throwaway"
    assert rn.split_short({"short": "S", "lr": 1e-5}) == ("S", {"lr": 1e-5})
    assert not rn.needs_name(_Run(4), "rl_v2/some_arm"), "only training classes"
    print("[2] ok needs_name: training classes, no smokes / parity twins / profiler / Moshi-era runs; split_short")
    rn._RUNS.clear()
    rn._RUNS.update(saved)


def categories_of(config: str) -> set:
    """The categories ``config``'s own graph registers runs in (its own process: one config load per process)."""
    mutant = ["--mutant", MUTANT] if MUTANT == "turn_category_unused" else []
    cmd = [sys.executable, __file__, "--categories-of", config, *mutant]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"{config} did not load: {r.stderr[-400:]}"
    return set(json.loads(r.stdout.splitlines()[-1]))


def print_categories(config: str, mutant: str | None) -> None:
    """``--categories-of``: load ``config`` alone, print the categories of the runs it registers."""
    from sisyphus.loader import config_manager

    with contextlib.ExitStack() as stack:
        if mutant == "turn_category_unused":  # the turn-taking registration commented out
            sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # the tests/ root: _guardlib
            from _guardlib import source_mutant

            from speech_llm.full_duplex.sis_recipe.davydn import wl_arms

            old = 'register_run(f"rl_v2/'
            stack.enter_context(source_mutant(wl_arms, "register", old, "# " + old))
        config_manager.load_configs([config])
    print(json.dumps(sorted({r["category"] for r in rn.run_names().values()})))


def check_graph() -> None:
    """[3] on the real graph: every run named, every category used, the report is the registry."""
    from sisyphus.loader import config_manager

    config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    missing = rn.unnamed_runs()
    names = rn.run_names()
    assert not missing, f"{len(missing)} unnamed training runs, e.g. {missing[:3]}"
    assert len(names) > 100, f"only {len(names)} named runs: the registry is not the config's"
    shorts = [r["short"] for r in names.values()]
    assert len(set(shorts)) == len(shorts) and max(map(len, shorts)) <= rn.SHORT_MAX
    unused = set(rn.CATEGORIES) - {r["category"] for r in names.values()}
    for cat, config in OTHER_CONFIGS.items():  # used there: that config's own registry
        if cat in categories_of(config):
            unused.discard(cat)
    assert not unused, f"categories no run uses: {sorted(unused)}"
    from speech_llm.full_duplex.sis_recipe.doriank import rl_init

    (report,) = [t for t in tk.sis_graph.targets if getattr(t, "_output_path", None) == "run_names.json"]
    written = json.loads(report._report_values())
    assert written == json.loads(json.dumps(rn.run_names(rl_init.init_evals))), "the report must be the registry"
    assert {k: {f: v for f, v in r.items() if f != "init"} for k, r in written.items()} == names
    rl = {k for k, r in written.items() if type(rn._JOBS[k]).__name__ in rl_init.RL_CLASSES}
    assert rl and all(written[k]["init"]["knowledge"] for k in rl), "an RL run without its init's knowledge tag"
    assert all(written[k]["init"] is None for k in set(written) - rl), "init on a run that is not RL"
    per = {c: sum(r["category"] == c for r in names.values()) for c in rn.CATEGORIES}
    print(f"[3] ok real graph: {len(names)} named runs, none unnamed; per category {per}; {len(rl)} RL runs with init")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--mutant", choices=MUTANTS)
    ap.add_argument("--categories-of", metavar="CONFIG", help="internal: categories_of's subprocess")
    args = ap.parse_args()
    if args.categories_of:
        print_categories(args.categories_of, args.mutant)
        sys.exit(0)
    MUTANT = args.mutant
    apply_mutant(args.mutant)
    if args.graph:  # first: the unit checks add their throwaway outputs to the graph
        check_graph()
    check_unit()
    print("check_run_names: ok")
