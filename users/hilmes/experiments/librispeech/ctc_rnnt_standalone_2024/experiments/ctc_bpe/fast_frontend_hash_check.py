"""
Read-only hash check of fast_frontend.py without the sisyphus manager (no job is run, nothing is written).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/fast_frontend_hash_check.py [--full]

Default: the 4 trainings (check_only=True) vs native_compile's training jobs and the expected hashes.
--full: both full subgraphs; every job below the fast_frontend report that native_compile does not have is listed
by class / alias (rows 1-2 digital evals must not appear there).
"""
import os
import sys
import time
from collections import defaultdict

_FINISHED_MARKERS = ("finished", "finished.tar.gz")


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


def _report_jobs(name_part):
    from sisyphus import tk

    reports = [t for t in tk.sis_graph.targets if name_part in str(getattr(t, "name", ""))]
    assert len(reports) == 1, (name_part, reports)
    return _collect_jobs(reports[0].required_full_list)


def main():
    full = "--full" in sys.argv
    t0 = time.time()
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe import (
        fast_frontend,
        native_compile,
    )

    ff_jobs, ff_args = fast_frontend.bpe_ls960_1016_fast_frontend(check_only=not full)
    nc_jobs, _ = native_compile.bpe_ls960_1007_native_compile()
    nc_ids = {j._sis_id() for j in nc_jobs.values()}
    print(f"graphs built in {time.time() - t0:.1f} s")
    for key, job in ff_jobs.items():
        sis_id = job._sis_id()
        got = sis_id.split(".")[-1]
        exp = fast_frontend.EXPECTED_TRAIN_HASHES.get(key, "(new)")
        fin = os.path.isfile(os.path.join(job._sis_path(), "finished.run.1"))
        same = "in native_compile" if sis_id in nc_ids else "new"
        print(f"{key:<16} {got:<14} expected {exp:<14} {same:<18} finished.run.1={'yes' if fin else 'no'}  "
              f"{ff_args[key]['network_module']}")
    if not full:
        return
    ff = _report_jobs("memristor_bpe_fast_frontend")
    nc = _report_jobs("memristor_bpe_native_compile")
    new = {i: j for i, j in ff.items() if i not in nc}
    print(f"\nfast_frontend subgraph: {len(ff)} jobs, {len(ff) - len(new)} shared with native_compile, {len(new)} new")
    by_class = defaultdict(list)
    for sis_id, job in sorted(new.items()):
        aliases = sorted(job.get_aliases() or [])
        by_class[type(job).__name__].append((sis_id, aliases[0] if aliases else ""))
    leaks = []
    for cls, items in sorted(by_class.items()):
        print(f"\n{cls}: {len(items)} new")
        for sis_id, alias in items[:6]:
            print(f"  {sis_id}  {alias}")
        # a new non-device job under the native_compile names = a rows 1-2 digital eval that did not dedup
        leaks += [a for _, a in items if "/native_compile/" in a and "fast_frontend" not in a]
    print(f"\nnew jobs aliased under native_compile/ (must be 0): {len(leaks)}")
    for a in leaks[:10]:
        print("  ", a)
    print(f"\ntotal {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
