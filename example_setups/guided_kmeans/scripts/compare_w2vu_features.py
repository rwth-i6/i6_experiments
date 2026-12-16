"""
Compare the pipeline's wav2vec-U outputs (``setup/w2vu_features.py``) with the
fairseq-produced files they replace. Utterances are matched by id (the last
tag component), so ``train-other-960/x/x`` and ``train-clean-100/x/x`` meet.

    # VAD: our intervals vs fairseq .vads lines (dirs holding *.tsv + *.vads,
    # searched recursively, e.g. a Wav2VecUDeleteSilencesInAudioJob output)
    app-py compare_w2vu_features.py vads OUR/vad_intervals.txt.gz FAIRSEQ_OUTPUT_DIR

    # features vs a reference HDF (e.g. wav2vec2_ls100h.hdf, ls-cv.hdf)
    app-py compare_w2vu_features.py features OUR/features.*.hdf --ref-hdf REF.hdf [REF2.hdf ...]

    # features vs fairseq raw features (<split>.tsv/.lengths/.npy in a dir)
    # projected with a PCA dir - for splits only raw features exist for
    app-py compare_w2vu_features.py features OUR/features.000.hdf --ref-npy-dir RAW_DIR --ref-pca PCA_DIR

    # two PCAs: how far apart their subspaces are
    app-py compare_w2vu_features.py pca PCA_DIR_A PCA_DIR_B

Exit status is 1 if anything compared differs beyond tolerance (``--rtol`` on
the per-frame relative L2 difference, default 1e-3: float32 noise between GPUs
reaches ~4e-4 on isolated frames, 1e-6 at the median).
"""

import argparse
import glob
import gzip
import os
import sys

import numpy as np


def utt(tag: str) -> str:
    """``corpus/rec/seg`` -> ``seg`` (= the LibriSpeech utterance id)."""
    return tag.split("/")[-1]


def fairseq_vads(dirs):
    """{utt: vads line} from every (x.tsv, x.vads) pair under ``dirs``."""
    out = {}
    for d in dirs:
        for tsv in glob.glob(os.path.join(d, "**", "*.tsv"), recursive=True):
            vads = tsv[:-4] + ".vads"
            if not os.path.exists(vads):
                continue
            with open(tsv) as f:
                f.readline()
                names = [os.path.basename(l.split("\t")[0]).rsplit(".", 1)[0] for l in f if l.strip()]
            with open(vads) as f:
                lines = f.read().split("\n")
            for i, name in enumerate(names):
                out[name] = lines[i].strip()
    return out


def cmd_vads(args):
    ours = {}
    with gzip.open(args.ours, "rt") as f:
        for line in f:
            tag, _, v = line.rstrip("\n").partition("\t")
            ours[tag.split("/")[-1]] = v.strip()
    ref = fairseq_vads(args.fairseq_dirs)
    common = sorted(set(ours) & set(ref))
    diff = [u for u in common if ours[u] != ref[u]]
    print(f"ours {len(ours)}, fairseq {len(ref)}, common {len(common)}, identical {len(common) - len(diff)}, "
          f"different {len(diff)}")
    for u in diff[:10]:
        print(f"  {u}\n    ours: {ours[u][:120]}\n    ref:  {ref[u][:120]}")
    if not common:
        print("nothing in common")
        return 1
    return 1 if diff else 0


class HDFReader:
    def __init__(self, paths):
        import h5py

        self.index = {}
        self.files = [h5py.File(p, "r") for p in paths]
        for fi, f in enumerate(self.files):
            tags = [t.decode() if isinstance(t, bytes) else str(t) for t in f["seqTags"][:]]
            lens = np.asarray(f["seqLengths"][:]).reshape(len(tags), -1)[:, 0]
            offs = np.concatenate([[0], np.cumsum(lens)])
            for i, t in enumerate(tags):
                self.index[utt(t)] = (fi, int(offs[i]), int(lens[i]))

    def __getitem__(self, u):
        fi, o, n = self.index[u]
        return np.asarray(self.files[fi]["inputs"][o : o + n])


class NpyReader:
    """fairseq features: <split>.tsv (header + rel path per line), .lengths, .npy; projected by a PCA
    if one is given (raw layer features), used as they are if not (``precompute_pca512``)."""

    def __init__(self, d, pca_dir, dim):
        self.A = self.b = None
        if pca_dir:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "guided_kmeans"))
            from featurization import load_pca  # noqa: E402

            self.A, self.b = (x.astype(np.float64) for x in load_pca(pca_dir, dim))
        self.index = {}
        self.arrays = {}
        for tsv in glob.glob(os.path.join(d, "*.tsv")):
            split = os.path.basename(tsv)[:-4]
            if not os.path.exists(os.path.join(d, f"{split}.npy")):
                continue
            with open(tsv) as f:
                f.readline()
                names = [os.path.basename(l.split("\t")[0]).rsplit(".", 1)[0] for l in f if l.strip()]
            lens = np.loadtxt(os.path.join(d, f"{split}.lengths"), dtype=np.int64, ndmin=1)
            offs = np.concatenate([[0], np.cumsum(lens)])
            self.arrays[split] = np.load(os.path.join(d, f"{split}.npy"), mmap_mode="r")
            for i, name in enumerate(names):
                self.index[name] = (split, int(offs[i]), int(lens[i]))

    def __getitem__(self, u):
        split, o, n = self.index[u]
        x = np.asarray(self.arrays[split][o : o + n], dtype=np.float64)
        return x if self.A is None else x @ self.A + self.b


def cmd_features(args):
    ours = HDFReader(args.ours)
    if args.ref_hdf:
        ref = HDFReader(args.ref_hdf)
    elif args.ref_npy_dir:
        ref = NpyReader(args.ref_npy_dir, args.ref_pca, args.dim)
    else:
        raise SystemExit("give --ref-hdf or --ref-npy-dir [--ref-pca]")
    common = sorted(set(ours.index) & set(ref.index))
    if args.max_seqs and len(common) > args.max_seqs:
        common = sorted(np.random.RandomState(0).choice(common, args.max_seqs, replace=False))
    print(f"ours {len(ours.index)}, ref {len(ref.index)}, compared {len(common)}")
    if not common:
        return 1
    worst, len_mismatch, medians, frames = [], [], [], 0
    for u in common:
        a, b = ours[u].astype(np.float64), ref[u].astype(np.float64)
        if a.shape != b.shape:
            len_mismatch.append((u, a.shape, b.shape))
            continue
        rel = np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-12)
        worst.append((float(rel.max()), u))
        medians.append(float(np.median(rel)))
        frames += len(a)
    worst.sort(reverse=True)
    print(f"length mismatches: {len(len_mismatch)}", *[f"  {m}" for m in len_mismatch[:5]], sep="\n")
    if worst:
        print(f"{frames} frames; per-frame relative L2 difference: median of utterance medians "
              f"{np.median(medians):.2e}, worst utterance max {worst[0][0]:.2e} ({worst[0][1]})")
        print(f"utterances with max > {args.rtol:g}: {sum(w > args.rtol for w, _ in worst)}")
    bad = len_mismatch or (worst and worst[0][0] > args.rtol)
    return 1 if bad else 0


def cmd_pca(args):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "guided_kmeans"))
    from featurization import load_pca  # noqa: E402

    A1, b1 = (x.astype(np.float64) for x in load_pca(args.a, args.dim))
    A2, b2 = (x.astype(np.float64) for x in load_pca(args.b, args.dim))
    q1, q2 = np.linalg.qr(A1)[0], np.linalg.qr(A2)[0]
    cos = np.linalg.svd(q1.T @ q2, compute_uv=False)
    print(f"principal angles between the {args.dim}-dim subspaces: cos min {cos.min():.6f}, "
          f"median {np.median(cos):.6f}; dims with cos < 0.99: {int((cos < 0.99).sum())}")
    # Column by column: same eigenvector up to sign? (only meaningful for distinct eigenvalues)
    col = np.abs(np.sum(A1 * A2, axis=0)) / (np.linalg.norm(A1, axis=0) * np.linalg.norm(A2, axis=0))
    print(f"per-component |cos|: first 10 {np.round(col[:10], 4).tolist()}; "
          f"components with |cos| > 0.99: {int((col > 0.99).sum())}/{args.dim}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vads")
    v.add_argument("ours")
    v.add_argument("fairseq_dirs", nargs="+")
    f = sub.add_parser("features")
    f.add_argument("ours", nargs="+")
    f.add_argument("--ref-hdf", nargs="+")
    f.add_argument("--ref-npy-dir")
    f.add_argument("--ref-pca")
    f.add_argument("--dim", type=int, default=512)
    f.add_argument("--max-seqs", type=int, default=0, help="compare a random subset of this size")
    f.add_argument("--rtol", type=float, default=1e-3)
    c = sub.add_parser("pca")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--dim", type=int, default=512)
    args = p.parse_args()
    return {"vads": cmd_vads, "features": cmd_features, "pca": cmd_pca}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
