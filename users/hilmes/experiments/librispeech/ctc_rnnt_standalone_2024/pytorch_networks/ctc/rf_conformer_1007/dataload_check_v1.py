"""
Rough CPU-side data-loading throughput check (M2, optional): can the train dataset of the batch study
(OggZip train-960, laplace:.1000, legacy_speed_perturbation pre_process, BPE) feed ~120 ms/step at ~318 s of real
audio per step (= ~2650 s audio per wall second)? Mainline RETURNN; 1 process vs MultiProcDataset(num_workers=N).
No cache manager (reads the zip over NFS), so this is a lower bound.

  python3 dataload_check_v1.py [--workers 1,8] [--seconds 120]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_THIS = os.path.abspath(__file__)
_RECIPE = _THIS.split("/recipe/")[0] + "/recipe"
RETURNN_MAIN = os.environ.get("RETURNN_MAIN", "/work/asr4/hilmes/dev/returnn_main_5f17c326")
sys.path = [p for p in sys.path if "MiniReturnn" not in p]
sys.path[:0] = [RETURNN_MAIN, _RECIPE]

WORK = "/u/hilmes/experiments/asr_2023/work/i6_core"
TRAIN_ZIP = WORK + "/returnn/oggzip/BlissToOggZipJob.mNyFEqof29Q5/output/out.ogg.zip"
BPE = WORK + "/text/label/subword_nmt/train/ReturnnTrainBpeJob.rare7WnsaN1m/output/bpe"


def zip_dataset_dict(path, speed_pert=True):
    """= the zip_dataset of the batch-study train config (ReturnnTrainingJob.B2o0k6av8oiQ), no cache manager"""
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.extra_code.speed_perturbation import (
        legacy_speed_perturbation,
    )

    d = {
        "class": "OggZipDataset",
        "audio": {
            "features": "raw",
            "peak_normalization": True,
            "pre_process": legacy_speed_perturbation,
            "preemphasis": 0.97,
        },
        "partition_epoch": 10,
        "path": path,
        "segment_file": None,
        "seq_ordering": "laplace:.1000",
        "targets": {
            "class": "BytePairEncoding",
            "bpe_file": BPE + ".codes",
            "vocab_file": BPE + ".vocab",
            "unknown_label": None,
        },
        "use_cache_manager": False,
    }
    if not speed_pert:
        del d["audio"]["pre_process"]
    return d


def measure(workers: int, seconds: float, path: str, skip: int = 20, speed_pert: bool = True):
    from returnn.datasets.basic import init_dataset

    d = zip_dataset_dict(path, speed_pert=speed_pert)
    if workers > 1:
        d = {"class": "MultiProcDataset", "dataset": d, "num_workers": workers, "buffer_size": 40}
    t0 = time.perf_counter()
    ds = init_dataset(d)
    ds.init_seq_order(epoch=1)
    setup = time.perf_counter() - t0
    i, audio, t_start = 0, 0, None
    while ds.is_less_than_num_seqs(i):
        if i == skip:
            t_start, audio = time.perf_counter(), 0
        ds.load_seqs(i, i + 1)
        audio += ds.get_data(i, "data").shape[0]
        i += 1
        if t_start is not None and time.perf_counter() - t_start > seconds:
            break
    el = time.perf_counter() - t_start
    n = i - skip
    rate = audio / 16000 / el
    print(
        f"workers {workers}{'' if speed_pert else ' (no speed pert.)'}: setup {setup:.0f} s; {n} seqs in {el:.0f} s = {n / el:.1f} seqs/s,"
        f" {rate:.0f} s audio/s -> {318 / rate * 1000:.0f} ms per 318 s-audio step"
        f" (need <= ~120 ms, i.e. >= 2650 s audio/s)",
        flush=True,
    )
    if hasattr(ds, "finish_epoch"):
        ds.finish_epoch(free_resources=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="1,8")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--path", default=TRAIN_ZIP)
    ap.add_argument("--no-sp", action="store_true", help="without the speed-perturbation pre_process")
    args = ap.parse_args()
    from returnn.util import better_exchook  # noqa: F401
    from returnn.log import log as returnn_log

    returnn_log.initialize(verbosity=[2])
    print(f"cpus {os.cpu_count()}, affinity {len(os.sched_getaffinity(0))}, zip {args.path}", flush=True)
    for w in args.workers.split(","):
        measure(int(w), args.seconds, args.path, speed_pert=not args.no_sp)


if __name__ == "__main__":
    main()
