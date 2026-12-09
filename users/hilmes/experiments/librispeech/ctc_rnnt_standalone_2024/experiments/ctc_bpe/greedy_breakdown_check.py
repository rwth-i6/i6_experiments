"""
Read-only check of the greedy breakdown wiring without the sisyphus manager (nothing is run or written).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/greedy_breakdown_check.py [study ...]

Builds fixed_recog / long_noise / readout_test (default: all) and prints, per breakdown job, whether every
search job it reads is finished (else the manager would start a new recognition).
"""
import os
import sys
import time

_FINISHED_MARKERS = ("finished", "finished.tar.gz", "finished.run.1")


def _is_finished(job):
    path = job._sis_path()
    return any(os.path.isfile(os.path.join(path, m)) for m in _FINISHED_MARKERS)


def main():
    studies = sys.argv[1:] or ["fixed_recog", "long_noise", "readout_test"]
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe import (
        greedy_breakdown,
    )

    for study in studies:
        t0 = time.time()
        if study == "fixed_recog":
            from .fixed_recog import bpe_ls960_1015_fixed_recog as build
        elif study == "long_noise":
            from .long_noise import bpe_ls960_1105_long_noise as build
        elif study == "readout_test":
            from .memristor import bpe_ls960_1225_memristor_readout_test as build
        else:
            raise ValueError(study)
        before = set(greedy_breakdown.BREAKDOWN_JOBS)
        build()
        new = [k for k in greedy_breakdown.BREAKDOWN_JOBS if k not in before]
        print(f"== {study}: graph built in {time.time() - t0:.1f} s, {len(new)} breakdown jobs")
        for name in new:
            job = greedy_breakdown.BREAKDOWN_JOBS[name]
            hyps = [job.digital_greedy_hyp, job.digital_lm_hyp, *job.device_greedy_hyps.values(),
                    *job.device_lm_hyps.values()]
            missing = [p.creator._sis_id() for p in hyps if not _is_finished(p.creator)]
            short = "/".join(name.split("/")[-3:])
            print(f"{'OK     ' if not missing else 'MISSING'} {len(hyps):>2} hyps  {short}")
            for m in missing:
                print("        not finished:", m)


if __name__ == "__main__":
    __package__ = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe"
    main()
