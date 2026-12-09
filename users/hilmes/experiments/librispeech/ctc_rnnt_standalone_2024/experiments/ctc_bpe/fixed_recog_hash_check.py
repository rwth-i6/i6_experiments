"""
Read-only hash check of fixed_recog.py without the sisyphus manager (no job is run, nothing is written).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/fixed_recog_hash_check.py [--full]

Default: builds the 22 trainings + the 12 new noise_ft finetunes (check_only=True), prints sis id vs. expected hash\nand finished.run.1 (old rows) / pinned hash + no job dir yet (noise_ft rows).
--full [--dump-ids FILE]: builds the whole subgraph, walks it from the report inputs down to the trainings and counts, per job
class, how many jobs already exist (finished marker) -> what the manager would still run. One stat per job, no walk.
"""
import os
import sys
import time
from collections import defaultdict

_FINISHED_MARKERS = ("finished", "finished.tar.gz")


def _is_finished(job):
    path = job._sis_path()
    return any(os.path.isfile(os.path.join(path, m)) for m in _FINISHED_MARKERS)


def _collect_jobs(paths):
    """all jobs reachable from paths, not descending below ReturnnTrainingJob"""
    seen, stack = {}, [p.creator for p in paths if getattr(p, "creator", None) is not None]
    while stack:
        job = stack.pop()
        if job is None or job._sis_id() in seen:
            continue
        seen[job._sis_id()] = job
        if type(job).__name__ == "ReturnnTrainingJob":
            continue
        for inp in job._sis_inputs:
            if getattr(inp, "creator", None) is not None:
                stack.append(inp.creator)
    return seen


def main():
    full = "--full" in sys.argv
    t0 = time.time()
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe import (
        fixed_recog,
    )

    train_jobs = fixed_recog.bpe_ls960_1015_fixed_recog(check_only=not full)
    print(f"graph built in {time.time() - t0:.1f} s")
    n_ok = 0
    existing = {k: j for k, j in train_jobs.items() if k in fixed_recog.EXPECTED_TRAIN_HASHES}
    for key, job in existing.items():
        got = job._sis_id().split(".")[-1]
        exp = fixed_recog.EXPECTED_TRAIN_HASHES[key]
        fin = os.path.isfile(os.path.join(job._sis_path(), "finished.run.1"))
        n_ok += got == exp and fin
        print(f"{key:<32} {got:<14} expected {exp:<14} {'MATCH' if got == exp else 'MISMATCH'} "
              f"finished.run.1={'yes' if fin else 'NO'}")
    print(f"{n_ok}/{len(existing)} trainings match and are finished")
    # noise_ft: new trainings, must not collide with any existing row and should have no job dir yet
    new = {k: j for k, j in train_jobs.items() if k not in fixed_recog.EXPECTED_TRAIN_HASHES}
    old_hashes = set(fixed_recog.EXPECTED_TRAIN_HASHES.values())
    n_new = 0
    for key, job in new.items():
        got = job._sis_id().split(".")[-1]
        exp = fixed_recog.NOISE_FT_TRAIN_HASHES.get(key, "-")
        exists = os.path.isdir(job._sis_path())
        is_new = got not in old_hashes and not exists
        n_new += is_new
        print(f"{key:<48} {got:<14} pinned {exp:<14} {'pin MATCH' if got == exp else 'pin MISMATCH'} "
              f"{'NEW (no job dir)' if is_new else ('job dir exists' if exists else 'COLLIDES with existing row')}")
    print(f"{n_new}/{len(new)} noise_ft trainings are new")
    if not full:
        return

    from sisyphus import tk
    reports = [t for t in tk.sis_graph.targets if "memristor_bpe_fixed_recog" in str(getattr(t, "name", ""))]
    assert len(reports) == 1, reports
    jobs = _collect_jobs(reports[0].required_full_list)
    if "--dump-ids" in sys.argv:
        # job ids of the subgraph, one per line (diff before/after an edit: existing hashes must stay)
        with open(sys.argv[sys.argv.index("--dump-ids") + 1], "w") as f:
            f.write("\n".join(sorted(jobs)) + "\n")
    counts = defaultdict(lambda: [0, 0])
    new_ids = defaultdict(list)
    for sis_id, job in sorted(jobs.items()):
        cls = type(job).__name__
        done = _is_finished(job)
        counts[cls][0 if done else 1] += 1
        if not done:
            new_ids[cls].append(sis_id)
    print(f"\n{len(jobs)} jobs in the subgraph (below the report, down to the trainings):")
    print(f"{'job class':<40} {'finished':>8} {'to run':>8}")
    for cls, (done, todo) in sorted(counts.items()):
        print(f"{cls:<40} {done:>8} {todo:>8}")
    # forward jobs by role (alias): prior / conversion / digital search / device search
    roles = defaultdict(lambda: [0, 0])
    for sis_id, job in jobs.items():
        if type(job).__name__ != "ReturnnForwardJobV2":
            continue
        alias = " ".join(job.get_aliases() or [])
        if "/prior" in alias:
            role = "prior"
        elif "search" not in alias:
            role = "conversion"
        else:
            role = ("device " if "/cycle_" in alias else "digital ") + ("greedy" if "lm0.0_prior0.0" in alias else "lm")
        roles[role][0 if _is_finished(job) else 1] += 1
    print(f"\nReturnnForwardJobV2 by role: {'finished':>8} {'to run':>8}")
    for role, (done, todo) in sorted(roles.items()):
        print(f"  {role:<34} {done:>8} {todo:>8}")
    for cls, ids in sorted(new_ids.items()):
        if cls in ("ScliteJob", "SearchWordsToCTMJob", "WriteRasrConfigJob", "CorpusToStmJob"):
            continue
        print(f"\nto run, {cls}:")
        for sis_id in ids:
            aliases = jobs[sis_id].get_aliases() or []
            print(f"  {sis_id}  {sorted(aliases)[:1]}")
    print(f"\ntotal {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
