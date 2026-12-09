"""
Read-only check of the greedy_arms graph without the sisyphus manager (nothing is run or written).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/greedy_arms_check.py

Prints which base searches dedup with finished jobs, and counts the unfinished jobs behind the new
searches by type (search / conversion / prior / other).
"""
import os
import sys
from collections import Counter

_FINISHED_MARKERS = ("finished", "finished.tar.gz", "finished.run.1")


def _is_finished(job):
    path = job._sis_path()
    return any(os.path.isfile(os.path.join(path, m)) for m in _FINISHED_MARKERS)


def _input_jobs(job):
    return {p.creator for p in job._sis_inputs if getattr(p, "creator", None) is not None}


def main():
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe import (
        greedy_arms, greedy_breakdown,
    )

    greedy_arms.bpe_ls960_1201_greedy_arms()
    # the collector also holds the prior paths (".../prior")
    searches = {k: j for k, j in greedy_arms.NEW_SEARCH_JOBS.items() if "/search_" in k}
    prefix = greedy_arms.PREFIX_NAME + "/"
    new_trainings = set(greedy_arms.NEW_TRAIN_JOBS.values())
    for row_key, job in greedy_arms.NEW_TRAIN_JOBS.items():
        print(f"new training {row_key}: {job._sis_id().split('/')[-1]} finished={_is_finished(job)} "
              f"hpc={getattr(job, 'move_to_hpc', False)} time={job.rqmt.get('time')}h")

    per_arm = {}
    for key, job in searches.items():
        model, arm = key[len(prefix):].split("/")[:2]
        kind = "lexonly" if "search_lexonly" in key else ("greedy" if "search_lm0.0_prior0.0" in key else "lm")
        entry = per_arm.setdefault((model, arm, kind), [0, 0])
        entry[0] += _is_finished(job)
        entry[1] += 1
    print(f"{'model':<26} {'arm':<40} {'pass':<8} finished/total searches")
    for (model, arm, kind), (done, total) in sorted(per_arm.items()):
        print(f"{model:<26} {arm:<40} {kind:<8} {done}/{total}")

    # unfinished jobs behind the searches, walked through unfinished inputs only
    seen, todo, counts = set(), [j for j in searches.values() if not _is_finished(j)], Counter()
    while todo:
        job = todo.pop()
        if job in seen:
            continue
        seen.add(job)
        aliases = " ".join(sorted(job._sis_aliases or []))
        if job in searches.values():
            kind = "search"
        elif job in new_trainings:
            kind = "new training (adc_train)"
        elif "prepare_mem_job" in aliases:
            kind = "conversion"
        elif "prior_job" in aliases:
            kind = "prior"
        else:
            kind = type(job).__name__
        counts[kind] += 1
        # if kind not in ("search", "conversion", "prior") and "Training" in type(job).__name__:  # pre adc_train
        if kind == type(job).__name__ and "Training" in kind:
            print("UNFINISHED TRAINING (hash mismatch?):", job._sis_id())
        todo += [j for j in _input_jobs(job) if not _is_finished(j)]
    print("\nunfinished jobs the manager would run:")
    for kind, n in counts.most_common():
        print(f"  {n:>4}  {kind}")
    print(f"\nbreakdown jobs wired: {len(greedy_breakdown.BREAKDOWN_JOBS)}")


if __name__ == "__main__":
    __package__ = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe"
    main()
