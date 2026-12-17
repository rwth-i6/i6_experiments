#!/usr/bin/env python3
"""Silence rates for the phoneme LM, estimated from the VAD cuts without labels.

* sentence begin / end: share of utterances with a leading / trailing cut
* between words: internal cuts / estimated number of word boundaries, where
      phonemes ~ peaks of the frame difference |x_t - x_{t-1}|_1, minus the silence segments
      words    ~ phonemes / (phonemes per word in the LM text)

    vad_silence_rates.py --vads DIR --features HDF --lm-text TXT --lexicon XML --g2p-lexicon G2P

The LM text and both lexica are inputs of the ``TextToPhonemeJob`` in
``config/lm/phoneme_lm_vad_silence_text_only.py``.
"""
import argparse
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from i6_experiments.example_setups.guided_kmeans.setup.phoneme_lm import (  # noqa: E402
    _load_g2p_lexicon, _load_lexicon_word_to_phon)

#: For comparison only: rates fitted to the GMM alignment.
ALIGNMENT_FIT = {"sentence_begin": 0.952, "sentence_end": 0.646, "between_word": 0.158}


def read_vads(vad_dir):
    segs = {}
    for d in sorted(glob.glob(vad_dir + "/manifest_and_vads_*")):
        if not os.path.exists(d + "/train.vads"):
            continue
        rows = open(d + "/train.tsv").read().splitlines()[1:]
        vads = open(d + "/train.vads").read().splitlines()
        assert len(rows) == len(vads), d
        for r, v in zip(rows, vads):
            path, samples = r.split("\t")
            name = os.path.basename(path).rsplit(".", 1)[0]
            segs[name] = ([tuple(map(int, w.split(":"))) for w in v.split()], int(samples))
    return segs


def phonemes_per_word(lm_text, lexicon, g2p_lexicon, every):
    """Over every ``every``-th line of the LM text (it is sorted, so no prefix sample)."""
    word_to_phon = _load_lexicon_word_to_phon(lexicon)
    for word, phon in _load_g2p_lexicon(g2p_lexicon).items():
        word_to_phon.setdefault(word, phon)
    words = phonemes = lines = 0
    with gzip.open(lm_text, "rt") as f:
        for i, line in enumerate(f):
            if i % every:
                continue
            ws = line.split()
            phons = [word_to_phon.get(w) for w in ws]
            if not ws or any(p is None for p in phons):
                continue  # TextToPhonemeJob drops such lines, too
            lines += 1
            words += len(ws)
            phonemes += sum(len(p.split()) for p in phons)
    return phonemes / words, lines, words


def peaks(v):
    p = np.zeros(len(v), bool)
    p[1:-1] = (v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vads", required=True, help="output of Wav2VecUDeleteSilencesInAudioJob")
    ap.add_argument("--features", required=True, help="HDF, features of the cut audio")
    ap.add_argument("--lm-text", required=True)
    ap.add_argument("--lexicon", required=True, help="Bliss lexicon")
    ap.add_argument("--g2p-lexicon", required=True)
    ap.add_argument("--utts", type=int, default=3000)
    ap.add_argument("--lm-every", type=int, default=20)
    ap.add_argument("--out", default="plots/vad_silence_rates.json")
    a = ap.parse_args()

    segs = read_vads(a.vads)
    with h5py.File(a.features, "r") as f:
        tags = [t.decode() if isinstance(t, bytes) else t for t in f["seqTags"][()]]
        lens = f["seqLengths"][()]
        lens = lens[:, 0] if lens.ndim == 2 else lens
        offs = np.concatenate([[0], np.cumsum(lens)])
        names = [t.split("/")[-1] for t in tags]
        assert all(n in segs for n in names), "utterance without VAD output"

        # begin / end over all utterances
        begin = np.mean([segs[n][0][0][0] > 0 for n in names if segs[n][0]])
        end = np.mean([segs[n][0][-1][1] < segs[n][1] for n in names if segs[n][0]])

        # between words over a random sample
        ppw, lm_lines, lm_words = phonemes_per_word(
            a.lm_text, a.lexicon, a.g2p_lexicon, a.lm_every)
        rng = np.random.default_rng(0)
        cuts = boundaries = peaks_total = frames_total = 0
        for i in sorted(rng.choice(len(tags), a.utts, replace=False)):
            v, samples = segs[names[i]]
            x = np.asarray(f["inputs"][offs[i]:offs[i + 1]], dtype=np.float64)
            n_peaks = int(peaks(np.abs(np.diff(x, axis=0)).sum(1)).sum())
            n_cuts = max(len(v) - 1, 0)
            silence_segments = n_cuts + int(v[0][0] > 0) + int(v[-1][1] < samples)
            n_phon = max(n_peaks + 1 - silence_segments, 1)
            cuts += n_cuts
            boundaries += max(n_phon / ppw - 1.0, 0.0)
            peaks_total += n_peaks
            frames_total += len(x)
    between = cuts / boundaries
    result = {
        "sentence_begin": float(begin), "sentence_end": float(end), "between_word": float(between),
        "phonemes_per_word_lm_text": ppw, "lm_lines_used": lm_lines, "lm_words_used": lm_words,
        "sampled_utts": a.utts, "internal_cuts_per_utt": cuts / a.utts,
        "estimated_word_boundaries_per_utt": boundaries / a.utts,
        "peaks_per_s": peaks_total / (frames_total * 0.02),
        "for_comparison_alignment_fit": ALIGNMENT_FIT,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
