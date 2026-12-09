"""
CTC feasibility of 6x vs 4x time subsampling on the real LBS-960 train corpus with the BPE128 labels of the
batch-study config: an utterance is infeasible if its encoder frames < labels + repeated neighbours.
Also writes (duration, num labels) pairs for the speed benchmark (bench_fastest_v1.py --dur-lab).
  PYTHONPATH=/u/hilmes/src/MiniReturnn python3 ctc_6x_feasibility_v1.py --out-dir /work/asr4/hilmes/dev/fastest_bench
"""

import argparse
import ast
import json
import zipfile

import numpy as np

W = "/u/hilmes/experiments/asr_2023/work/i6_core"
ap = argparse.ArgumentParser()
ap.add_argument("--zip", default=W + "/returnn/oggzip/BlissToOggZipJob.mNyFEqof29Q5/output/out.ogg.zip")
ap.add_argument("--bpe", default=W + "/text/label/subword_nmt/train/ReturnnTrainBpeJob.rare7WnsaN1m/output")
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()

from returnn.datasets.util.vocabulary import BytePairEncoding  # noqa: E402

bpe = BytePairEncoding(vocab_file=args.bpe + "/bpe.vocab", bpe_file=args.bpe + "/bpe.codes", unknown_label=None)
entries = ast.literal_eval(zipfile.ZipFile(args.zip).open("out.ogg.txt").read().decode("utf8"))
dur = np.zeros(len(entries))
nlab = np.zeros(len(entries), dtype=np.int64)
nrep = np.zeros(len(entries), dtype=np.int64)
for n, e in enumerate(entries):
    seq = bpe.get_seq(e["text"])
    dur[n] = e["duration"]
    nlab[n] = len(seq)
    nrep[n] = sum(1 for a, b in zip(seq, seq[1:]) if a == b)
need = nlab + nrep


def frames(d, factor, sub1):
    """encoder frames: log-mel (n_fft 400, hop 160, no centering), pool1 /sub1, pool2 /2 (floor = longest seq)"""
    t = (np.round(d * 16000 * factor).astype(np.int64) - 400) // 160 + 1
    return t // sub1 // 2


res = {"num_utts": len(entries), "labels_per_s_median": float(np.median(nlab / dur)),
       "labels_per_s_p99": float(np.percentile(nlab / dur, 99)), "repeat_frac": float(nrep.sum() / nlab.sum())}
for name, sub1 in [("4x", 2), ("6x", 3)]:
    for f in [0.9, 1.0, 1.1]:  # legacy speed perturbation: 0.9 = shorter (faster) audio
        fr = frames(dur, f, sub1)
        res[f"{name}_speed{f}_infeasible_frac"] = float(np.mean(fr < need))
        res[f"{name}_speed{f}_need_over_frames_p99"] = float(np.percentile(need / fr, 99))
        res[f"{name}_speed{f}_tight_frac(need>0.8*frames)"] = float(np.mean(need > 0.8 * fr))
    res[f"{name}_infeasible_frac_avg_over_speed_pert"] = float(
        np.mean([res[f"{name}_speed{f}_infeasible_frac"] for f in [0.9, 1.0, 1.1]])
    )
for k, v in res.items():
    print(f"{k}: {v}")
json.dump(res, open(args.out_dir + "/ctc_6x_feasibility.json", "w"), indent=1)
np.save(args.out_dir + "/dur_lab.npy", np.stack([dur, nlab.astype(np.float64)], 1))
print("wrote", args.out_dir)
