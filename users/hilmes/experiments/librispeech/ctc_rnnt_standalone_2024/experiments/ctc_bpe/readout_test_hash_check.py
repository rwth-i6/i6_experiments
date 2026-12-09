"""
Read-only hash check of the readout_test lineariv arms without the sisyphus manager (nothing is run or written).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/readout_test_hash_check.py

Builds the readout_test graph and checks, per v6 row and its v8_lineariv twin, that the conversion and prior
jobs are the same sis ids (shared cells), that the v6 searches are finished and the lineariv searches have no
job dir yet, and that every lineariv search carries {"linear_iv": True} in its decoder args.
"""
import os
import sys
import time
from collections import defaultdict

_FINISHED_MARKERS = ("finished", "finished.tar.gz", "finished.run.1")


def _is_finished(job):
    path = job._sis_path()
    return any(os.path.isfile(os.path.join(path, m)) for m in _FINISHED_MARKERS)


def _collect_jobs(paths):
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


def _decoder_args_and_pins(job):
    """hashed forward_init_hook arguments and SynaptogenML clone commits of a forward job, read from the serializer
    objects (no .get(): that would copy the package into output/)"""
    args, pins = {}, []
    for coll in job.returnn_config.python_epilog:
        for obj in getattr(coll, "serializer_objects", []):
            if getattr(obj, "import_as", None) == "forward_init_hook":
                args = dict(getattr(obj, "hashed_arguments", {}) or {})
            path = getattr(obj, "import_path", None)
            creator = getattr(path, "creator", None)
            if creator is not None and "SynaptogenML" in str(getattr(creator, "url", "")):
                pins.append(str(creator.commit)[:7])
    return args, pins


def main():
    t0 = time.time()
    from sisyphus import tk
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe import (
        memristor,
    )

    memristor.bpe_ls960_1225_memristor_readout_test()
    reports = [t for t in tk.sis_graph.targets if "memristor_bpe_readout_test" in str(getattr(t, "name", ""))]
    assert reports, "readout_test report target not found"
    jobs = _collect_jobs([p for r in reports for p in r.required_full_list])
    print(f"graph built in {time.time() - t0:.1f} s, {len(jobs)} jobs reachable from the report")

    # row key = alias with the arm marker removed, so a v6 row and its lineariv twin share one key
    rows = defaultdict(lambda: defaultdict(dict))
    for sis_id, job in jobs.items():
        for alias in job.get_aliases() or []:
            if "/readout_test/" not in alias:
                continue
            arm = "lineariv" if "_v8_lineariv_" in alias else "v6"
            key = alias.replace("_v8_lineariv_", "_v6_")
            if "/prior" in alias:
                role = "prior"
            elif "/prepare_mem_job" in alias:
                role = "conversion"
            elif "search" in alias:
                role = "search"
            else:
                continue
            rows[key][role][arm] = job
    n_shared, n_split, n_v6_fin, n_new_ok, n_new_bad, n_args_ok = 0, 0, 0, 0, 0, 0
    for key in sorted(rows):
        roles = rows[key]
        for role in ("conversion", "prior"):
            pair = roles.get(role, {})
            if "v6" in pair and "lineariv" in pair:
                same = pair["v6"]._sis_id() == pair["lineariv"]._sis_id()
                n_shared += same
                n_split += not same
                if not same:
                    print(f"NOT SHARED {role}: {key}")
        pair = roles.get("search", {})
        if "v6" in pair:
            n_v6_fin += _is_finished(pair["v6"])
        if "lineariv" in pair:
            job = pair["lineariv"]
            exists = os.path.isdir(job._sis_path())
            n_new_ok += not exists
            n_new_bad += exists
            args, pins = _decoder_args_and_pins(job)
            ok = args.get("linear_iv") is True
            n_args_ok += ok
            print(f"{'new' if not exists else 'EXISTS'} {'linear_iv' if ok else 'NO linear_iv'} "
                  f"noise={args.get('readout_noise_model', 'legacy'):<8} pin={','.join(pins) or '-'}  "
                  f"{key.split('/readout_test/')[-1].replace('/1000/search_lm0.8_prior0.5/dev-other/search_job', '')}")
    # 2026-11-16: ideal-programming rows (_ideal_seeded_): their conversion/prior must be the finished jobs of the
    # bpe_ls960_1225_memristor _ideal_seed_0 rows (shown by the second alias on the same job)
    for sis_id, job in sorted(jobs.items()):
        aliases = job.get_aliases() or []
        # 2026-11-23: also the _adc12r4_ rows (ladder 3) and every greedy search (search_lm0.0) of the step table
        if not any("/readout_test/" in a and ("_ideal_" in a or "_verify" in a or "_adc12r4_" in a or "search_lm0.0" in a or "_digital_no_outq_" in a)
                   and "search" in a for a in aliases):
            continue
        deps = _collect_jobs([inp for inp in job._sis_inputs])
        shared = []
        for dep in deps.values():
            for a in dep.get_aliases() or []:
                if a.endswith("/prepare_mem_job") or a.endswith("/prior_job"):
                    shared.append(f"{a.rsplit('/', 1)[-1]}:{'FIN' if _is_finished(dep) else 'NEW'}"
                                  f"{'' if '/readout_test/' in a else '(dedup)'}:{dep._sis_id().rsplit('.', 1)[-1]}")
        args, pins = _decoder_args_and_pins(job)
        name = [a for a in aliases if "/readout_test/" in a][0].split("/readout_test/")[-1]
        print(f"{'EXISTS' if os.path.isdir(job._sis_path()) else 'new'} noise={args.get('readout_noise_model', 'legacy'):<8} "
              f"pin={','.join(pins) or '-'} {sorted(set(shared))}  "
              f"{name.replace('/1000/search_lm0.8_prior0.5/dev-other/search_job', '').replace('/1000/search_lm0.0_prior0.0/dev-other/search_job', ' [greedy]')}")
    print(f"conversion/prior shared with the v6 row: {n_shared}, not shared: {n_split}")
    print(f"v6 searches finished: {n_v6_fin}; lineariv searches without job dir: {n_new_ok}, already existing: {n_new_bad}; "
          f"with linear_iv decoder arg: {n_args_ok}")


if __name__ == "__main__":
    main()
