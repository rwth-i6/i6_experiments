"""Guard: the window-likelihood arms' graph (``sis_recipe/davydn/wl_arms.py``) and the loader it starts from.

Needs the shared ``work/``. Run from the setup root: CUDA_HOME=/usr .venv/bin/python <this file> [--mutant M]
"""

import argparse
import contextlib
import logging
import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

#: job classes a manager on the arms' recipe may still have to run
OWN = {"RLFinetuneV2", "ResolveOverlayCheckpoint", "HumDialStopWindow", "FusedJobs", "ResultNotify",
       "ChatterboxInferenceV2", "WlCastUtterances", "WlInterjectionData"}  # fmt: skip

MUTANTS = ("no_reown", "outputs_unowned", "stage_late", "voices_by_path", "stays_registered")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    mutant = ap.parse_args().mutant

    from sisyphus import tk
    from sisyphus.job import created_jobs
    from sisyphus.job_path import AbstractPath

    from speech_llm.full_duplex.sis_recipe.davydn import finished_jobs as fj
    from speech_llm.full_duplex.sis_recipe.davydn import wl_arms, wl_data
    from speech_llm.full_duplex.sis_recipe.doriank import arm_policy, run_names

    if mutant == "no_reown":
        fj.owned = lambda value: value
    elif mutant == "outputs_unowned":  # as tk.load_job leaves them: absolute, no creator
        load = fj.finished_job.__wrapped__

        def _load(job_id: str):
            job = load(job_id)
            for out in job._sis_outputs.values():
                out.path, out.creator = out.get_path(), None
            return job

        fj.finished_job = _load
    elif mutant == "stage_late":
        task = wl_arms._task

        def _task(run, data, **silence):
            late = {k: v + wl_arms.WINDOWS if k == "silence_from" else v for k, v in silence.items()}
            return task(run, data, **late)

        wl_arms._task = _task
    elif mutant == "voices_by_path":  # the pool's directories without the job that made them
        pool = fj.finished_job(wl_data.VOICE_POOL)
        for out in (pool.out_train, pool.out_heldout):
            out.path, out.creator = out.get_path(), None
    elif mutant == "stays_registered":  # a loaded job takes the place of the one its own recipe declares
        fj._registered = lambda job_id, job=None: contextlib.nullcontext()

    # [1]
    for job_id, _label, _step in wl_arms.STARTS.values():
        try:
            fj.check_owned(fj.finished_job(job_id))
        except RuntimeError as e:
            raise AssertionError(f"start run {job_id} does not hash to its own id: {e}") from e
    loaded = {wl_data.VOICE_POOL, *(job_id for job_id, _label, _step in wl_arms.STARTS.values())}
    fj.finished_job(wl_data.VOICE_POOL)
    assert not loaded & set(created_jobs), f"loaded jobs shadow their recipes' own: {loaded & set(created_jobs)}"
    print(f"[1] {len(wl_arms.STARTS)} start runs load and hash to their own ids ok")

    # [2]
    wl_arms.py()
    jobs: dict = {}

    def walk(job) -> None:
        if job._sis_id() not in jobs:
            jobs[job._sis_id()] = job
            for p in job._sis_inputs:
                if p.creator is not None:
                    walk(p.creator)

    for target in tk.sis_graph.targets:
        for p in target.required:
            if p.creator is not None:
                walk(p.creator)
    todo = sorted(i.rsplit("/", 1)[-1] for i, j in jobs.items() if not j._sis_finished())
    foreign = [i for i in todo if i.split(".")[0] not in OWN]
    assert not foreign, f"jobs of other recipes would be built anew: {foreign}"
    arms = {r.short: run_names._JOBS[jid] for jid, r in run_names._RUNS.items()}
    assert len(arms) == 2, sorted(arms)
    for short, job in arms.items():
        init = job.model.init_lora
        assert isinstance(init, AbstractPath) and init.creator._sis_finished(), f"{short}: start checkpoint not built"
    (cast,) = [j for i, j in jobs.items() if "/WlCastUtterances." in i]
    for out in (cast.train_voices, cast.dev_voices):
        assert out.creator is not None, f"{out}: the interjections' voices do not depend on the voice pool's job"
        assert out.creator._sis_id() == wl_data.VOICE_POOL, out.creator._sis_id()
    print(f"[2] graph: {len(jobs)} jobs, {len(todo)} to run, all the arms' own ok")

    # [3]
    from speech_llm.full_duplex.common.rl_spec.components import AnchorMix, InterjectionEvents, WindowLikelihood
    from speech_llm.full_duplex.common.training.train_data_common import TEXT_EPAD_ID, TEXT_PADDING_ID

    a = next(j for s, j in arms.items() if s.startswith("WL A"))
    b = next(j for s, j in arms.items() if s.startswith("WL B"))
    assert a.model.text_rows == (TEXT_PADDING_ID, TEXT_EPAD_ID), a.model.text_rows
    assert a.train.sft_anchor is None and (a.train.lr, a.train.lr_stage) == (3e-5, 1e-4), a.train
    src = a.tasks_[0].source
    assert isinstance(src, InterjectionEvents) and src.silence_every == 0, src
    assert src.silence_from == (a.train.lr_stage_step - 1) * a.train.grad_accum, "silence rows and stage rate apart"
    assert a.train.max_steps == 2 * (a.train.lr_stage_step - 1) and a.train.grad_accum == 16, a.train
    assert b.model.text_rows == () and isinstance(b.train.sft_anchor, AnchorMix), b.train.sft_anchor
    assert b.tasks_[0].source.silence_every == 4 and b.tasks_[0].source.silence_from is None, b.tasks_[0].source
    for short, job in arms.items():
        (task,) = job.tasks_
        assert isinstance(task.teacher, WindowLikelihood) and task.num_samples == 1, task
        assert job.model.stack_init_lora and job.model.stable_softmax and job.train.max_staleness == 0, short
        assert not arm_policy.arm_errors(short, job), arm_policy.arm_errors(short, job)
        assert job.card["inherits"]["voices"] == arm_policy.CURRENT["voices"] and arm_policy.observed(job)["voices"]
    print("[3] arms A and B are what their cards say ok")
    print("check_wl_arms: all ok")


if __name__ == "__main__":
    main()
