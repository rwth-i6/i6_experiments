"""Guard: what a run asks the SCHEDULER for must never reach its Sisyphus hash.

The bug this exists for (2026-09-16). ``rqmt`` is famously not part of a Sisyphus hash -- that is
what makes a memory or walltime bump free of a re-run cascade, and ``finetune.py`` said so in a
comment two lines below the line that broke it. But ``Compute`` never wrote ``rqmt``: it lowered
``hours``/``gpus`` into the ``rqmt_time_h``/``gpu`` **hparams**, and ``hparams`` IS a hashed
constructor argument of ``SpeechFinetune``. So the safe-sounding rule was true of the dict the job
ends up with and false of the channel the value travelled through.

Raising a running arm's ``hours`` 24 -> 48, to get it onto a longer-walltime partition, re-hashed it
(``ajEFO4gPOlEj`` -> ``6IeG9qqj4s3S``). Sisyphus treats a changed hash as a brand-new job, so that
would have orphaned ~3,000 completed steps and restarted a 35 h run from zero -- to change nothing
about the experiment. ``hash_snapshot.py`` caught it before the manager's next loop.

The fix is a second channel: ``SpeechFinetune(compute=...)``, hash-EXCLUDED, carrying exactly the
scheduling facts. From ``RULE_RQMT_NOT_HASHED`` a run's ``Compute`` lowers there instead of into
``hparams``. Older runs keep the old channel, because removing the keys from THEIR hparams would
re-hash precisely the finished and in-flight runs the split exists to protect -- so both shapes are
pinned below, and the legacy half is asserted to still behave the old way.

Four things are checked, and each one is a way the fix could rot:

  * **hash-free** -- two runs differing only in ``hours`` hash identically. ``gpus`` above 1 DOES re-hash: it is
    the DDP world size, which scales the effective batch, and a 4-GPU arm would otherwise reuse its 1-GPU twin;
  * **not merely dropped** -- ...and their ``rqmt`` still DIFFERS. A "fix" that routed the value
    nowhere would pass a hash-equality test perfectly while silently pinning every run to 23 h;
  * **non-vacuous** -- a run differing in a real experiment knob still re-hashes, so the equality
    above is a property of the scheduling keys and not of the comparison;
  * **no back door** -- ``extra_hparams={"rqmt_time_h": ...}`` is refused, since the bag is the
    escape hatch through which a scheduling key would re-enter the hash.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_rqmt_not_hashed.py
"""

import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.finetune import SpeechFinetune  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.runs import (  # noqa: E402
    POLICY_2026_09_16,
    POLICY_LATEST,
    RULE_NO_GRAD_ACCUM,
    RULE_RQMT_NOT_HASHED,
    SCHEDULING_HPARAMS,
    _policy_applies,
    train,
)
from speech_llm.full_duplex.sis_recipe.doriank.train_config import (  # noqa: E402
    MOSHI_LIB,
    Compute,
    Corpus,
    Optim,
)

FAILURES: list[str] = []


def check(cond, msg):
    if cond:
        print(f"  ok   {msg}")
    else:
        print(f"  FAIL {msg}")
        FAILURES.append(msg)


#: A stand-in corpus. ``mix`` only has to be a path in VALUE position -- the guard never runs the
#: job, it only builds it and reads the hash Sisyphus would give it.
CORPUS = Corpus(mix=tk.Path("/dev/null/corpus", hash_overwrite="rqmt_guard_corpus"), duration_sec=60)


def build(policy, *, compute=None, optim=None, extra_hparams=None, tag="rqmt_guard"):
    """Build one run through the REAL ``train()`` front door.

    ``register=False`` keeps it out of ``tk.register_output`` -- the guard must not add outputs to
    the graph it is inspecting.

    ⚠ The singleton cache is cleared first, and that is what makes the hash assertions mean
    anything. ``JobSingleton`` returns the SAME object for two constructions that hash alike, so
    once ``compute`` stopped being hashed, ``build(hours=24)`` and ``build(hours=48)`` handed back
    one identical job -- and ``hash(a) == hash(b)`` passed because ``a is b``, while the second
    ``hours`` was silently discarded. A vacuous pass in the exact place the guard exists to watch.
    Building each run in a fresh cache proves the hashes agree AND lets each keep its own ``rqmt``.

    (In the real recipe the sharing is harmless: two arms that hash alike differ in nothing but
    their scheduling request, so they are one experiment and were always one job.)
    """
    import sisyphus.job

    sisyphus.job.created_jobs.clear()
    # From RULE_NO_GRAD_ACCUM (2026-09-25) a run must state grad_accum=1 and its per_gpu_batch or ``make_finetune_run``
    # refuses it.
    if _policy_applies(policy, RULE_NO_GRAD_ACCUM):
        extra_hparams = {"grad_accum": 1, "per_gpu_batch": 16, **(extra_hparams or {})}
    return train(
        tag,
        model=MOSHI_LIB,
        corpus=CORPUS,
        policy=policy,
        steps=100,
        compute=compute,
        optim=optim,
        extra_hparams=extra_hparams,
        evals=False,
        register=False,
    )


def sis_hash(run):
    return run.job._sis_id()


def check_hours_and_gpus_are_hash_free():
    """The headline property, on a run at the current epoch."""
    a = build(POLICY_LATEST, compute=Compute(hours=24))
    b = build(POLICY_LATEST, compute=Compute(hours=48))
    check(sis_hash(a) == sis_hash(b), f"hours 24 vs 48 hash identically ({sis_hash(a)})")
    # ...and the value was not simply thrown away, which would pass the line above and silently pin
    # every run to the 23 h default.
    check(a.job.rqmt["time"] == 24, f"hours=24 reaches rqmt (got {a.job.rqmt['time']})")
    check(b.job.rqmt["time"] == 48, f"hours=48 reaches rqmt (got {b.job.rqmt['time']})")

    one = build(POLICY_LATEST, compute=Compute(gpus=1, hours=24))
    four = build(POLICY_LATEST, compute=Compute(gpus=4, hours=24))
    four_long = build(POLICY_LATEST, compute=Compute(gpus=4, hours=48))
    check(sis_hash(one) != sis_hash(four), "gpus 1 vs 4 re-hash (the DDP world size is part of the experiment)")
    check(sis_hash(four) == sis_hash(four_long), "...while hours stay hash-free on a 4-GPU run")
    check(four.job.rqmt["gpu"] == 4, f"gpus=4 reaches rqmt (got {four.job.rqmt['gpu']})")
    check(
        four.job.rqmt["cpu"] == 24 and four.job.rqmt["mem"] == 96,
        f"cpu/mem scale per GPU (got {four.job.rqmt['cpu']}/{four.job.rqmt['mem']})",
    )

    # No compute at all must still be a valid run on the module defaults, and must hash the same as
    # one that spells those defaults out -- otherwise "add an explicit Compute" becomes a re-hash.
    bare = build(POLICY_LATEST)
    check(sis_hash(bare) == sis_hash(a), "omitting Compute hashes like any other compute")
    check(
        bare.job.rqmt["time"] == 23 and bare.job.rqmt["gpu"] == 1,
        f"defaults hold with no Compute (got {bare.job.rqmt})",
    )


def check_non_vacuous():
    """A real experiment knob must STILL move the hash, or the equality above proves nothing."""
    a = build(POLICY_LATEST, compute=Compute(hours=24), optim=Optim(lr=1e-4))
    b = build(POLICY_LATEST, compute=Compute(hours=24), optim=Optim(lr=2e-4))
    check(sis_hash(a) != sis_hash(b), "a differing lr DOES re-hash (comparison can fail)")


def check_scheduling_keys_absent_from_hparams():
    run = build(POLICY_LATEST, compute=Compute(gpus=4, hours=48))
    leaked = SCHEDULING_HPARAMS & set(run.job.hparams)
    check(not leaked, f"no scheduling key in the hashed hparams (leaked: {sorted(leaked)})")
    check(run.job.compute == {"gpu": 4, "rqmt_time_h": 48}, f"compute carries them instead (got {run.job.compute})")


def check_extra_hparams_back_door_is_closed():
    """``extra_hparams`` is the bag through which a scheduling key would re-enter the hash."""
    for key, value in (("rqmt_time_h", 48), ("gpu", 4)):
        try:
            build(POLICY_LATEST, extra_hparams={key: value})
        except AssertionError as e:
            check(key in str(e), f"extra_hparams={{{key!r}: ...}} is refused ({str(e)[:60]}...)")
        else:
            check(False, f"extra_hparams={{{key!r}: ...}} was ACCEPTED into the hashed bag")


def check_legacy_epoch_is_pinned():
    """Pre-epoch runs must keep the OLD channel, exactly.

    This is the half that looks like a bug and is not. Those runs' hparams contain the two keys; a
    later "cleanup" that stripped them everywhere would re-hash every finished arm in the ledger and
    every in-flight one -- the damage the split exists to avoid. So the old behaviour is pinned, and
    the fallback read in ``SpeechFinetune.__init__`` is asserted to still work.
    """
    check(
        not _policy_applies(POLICY_2026_09_16, RULE_RQMT_NOT_HASHED),
        "the rule does not reach back into POLICY_2026_09_16",
    )
    a = build(POLICY_2026_09_16, compute=Compute(hours=24))
    b = build(POLICY_2026_09_16, compute=Compute(hours=48))
    check(sis_hash(a) != sis_hash(b), "a pre-epoch run still re-hashes on `hours` (old shape preserved)")
    check("rqmt_time_h" in a.job.hparams, "a pre-epoch run keeps rqmt_time_h in hparams")
    check(a.job.rqmt["time"] == 24, f"the hparams fallback still feeds rqmt (got {a.job.rqmt['time']})")


def check_compute_beats_hparams():
    """Both channels populated -> the hash-free one wins, so a legacy value cannot pin a new run."""
    job = SpeechFinetune(
        adapter=MOSHI_LIB.adapter,
        venv_python_path=MOSHI_LIB.venv(),
        train_data=CORPUS.mix,
        max_steps=100,
        hparams={"rqmt_time_h": 23, "gpu": 1},
        compute={"rqmt_time_h": 48, "gpu": 4},
    )
    check(job.rqmt["time"] == 48 and job.rqmt["gpu"] == 4, f"compute wins over a stale hparams value (got {job.rqmt})")


def check_source_pins_the_fix():
    """Source half: the two lines the behavioural half depends on cannot be tidied away.

    Both are the kind of edit that looks like cleanup and silently restores the bug -- the `pop`
    reads as redundant next to `__sis_hash_exclude__` (it is not; see `hash()`), and the `hparams`
    fallback reads as dead legacy code (it is not; removing it re-hashes every pre-epoch arm). The
    behavioural half above cannot see either regression: drop the `pop` and only a POPULATED compute
    re-hashes, which the singleton cache was hiding until this guard was fixed; drop the fallback and
    only OLD runs move, which no fixture here constructs.
    """
    import inspect

    src = inspect.getsource(SpeechFinetune)
    check('d.pop("compute", None)' in src, "SpeechFinetune.hash() still drops `compute` from the hashed args")
    check('d["train_world_size"]' in src, "SpeechFinetune.hash() keeps a training GPU count > 1 as train_world_size")

    init = inspect.getsource(SpeechFinetune.__init__)
    for msg in source_findings(init):
        check(False, msg)
    if not source_findings(init):
        check(True, "rqmt reads gpu/rqmt_time_h from `compute` and falls back to hparams for pre-epoch runs")

    # Non-vacuous: the same finder must flag a plausible regression.
    tidied = init.replace('self.compute.get("gpu", self.hparams.get("gpu", 1))', 'self.hparams.get("gpu", 1)')
    check(tidied != init and bool(source_findings(tidied)), "the source check can fail (a tidied-away `compute` read)")


def source_findings(init):
    """What is wrong with SpeechFinetune.__init__'s rqmt lines: an empty list when both keys read `compute` first."""
    out = []
    for key in ("gpu", "rqmt_time_h"):
        line = next((ln for ln in init.splitlines() if f'self.compute.get("{key}"' in ln), "")
        if not line:
            out.append(f"rqmt no longer reads {key} from the hash-excluded `compute` channel")
        elif f'self.hparams.get("{key}"' not in line:
            out.append(f"rqmt no longer falls back to hparams[{key!r}] for pre-epoch runs")
    return out


def main():
    for fn in (
        check_hours_and_gpus_are_hash_free,
        check_non_vacuous,
        check_scheduling_keys_absent_from_hparams,
        check_extra_hparams_back_door_is_closed,
        check_legacy_epoch_is_pinned,
        check_compute_beats_hparams,
        check_source_pins_the_fix,
        check_rl_v2_walltime_not_hashed,
    ):
        print(f"\n== {fn.__name__}")
        fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}):")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("all checks passed")


def check_rl_v2_walltime_not_hashed():
    """RLFinetuneV2 keeps its walltime / card memory out of the hash. The V1 RL / Audex jobs DO hash an ``rqmt`` passed
    to the constructor (excluded only at None) and are frozen that way: set ``job.rqmt`` after construction there."""
    sys.path.insert(0, "recipe")
    from speech_llm.full_duplex.common.rl_spec.job import RLFinetuneV2
    from speech_llm.full_duplex.common.rl_spec.tests import refs

    import sisyphus.job

    arm = refs.know_asr_greedy_b04()
    venv = tk.Path("/dev/null/venv", hash_overwrite="rqmt_guard_venv")
    sisyphus.job.created_jobs.clear()  # else the second construction IS the first (same hash) and keeps its rqmt
    a = RLFinetuneV2(venv_python_path=venv, policy=refs.POL, **arm, time_h=23.0)
    sisyphus.job.created_jobs.clear()
    b = RLFinetuneV2(venv_python_path=venv, policy=refs.POL, **arm, time_h=30.0, gpu_mem_gb=120)
    check(a._sis_id() == b._sis_id(), "RLFinetuneV2: time_h / gpu_mem_gb do not reach the hash")
    check(a.rqmt["time"] != b.rqmt["time"], "...and they still set the rqmt")


if __name__ == "__main__":
    main()
