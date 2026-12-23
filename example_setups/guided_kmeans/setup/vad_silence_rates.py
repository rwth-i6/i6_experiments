"""
Silence rates of the phoneme text from the rVAD cuts, without labels (``scripts/vad_silence_rates.py``
as a job):

* sentence begin / end: share of utterances with a leading / trailing cut;
* between words: internal cuts / estimated word boundaries, where
  phonemes ~ peaks of the frame difference |x_t - x_{t-1}|_1, minus the silence segments, and
  words ~ phonemes / (phonemes per word of the LM text).
"""

import gzip
import json
from typing import List

from sisyphus import Job, Task, tk

from i6_experiments.example_setups.guided_kmeans.setup.phoneme_lm import (
    _load_g2p_lexicon,
    _load_lexicon_word_to_phon,
)

#: The rates are rounded to this many decimals (as the hard-coded ones were).
DECIMALS = 3


def _peaks(v):
    import numpy as np

    p = np.zeros(len(v), bool)
    p[1:-1] = (v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:])
    return p


class VadSilenceRatesJob(Job):
    """
    ``out_rates``: ``{"between_word", "sentence_begin", "sentence_end"}`` (rounded) plus the raw
    values and counts, for :class:`TextToPhonemeJob`'s ``silence_rates``.

    :param bliss_corpus: the corpus of the features (audio lengths, for the trailing cuts)
    :param vad_intervals: :class:`RVadSegmentsJob` ``out_intervals`` of that corpus
    :param features: HDFs of the cut audio; their utterances are the data
    :param lm_text: text whose phonemes per word give the number of words
    :param bliss_lexicon: lexicon of the phonemization (first pronunciation per word)
    :param g2p_lexicon: G2P pronunciations of the text's other words
    :param num_utterances: utterances sampled for the between-word rate
    :param lm_every: every n-th line of the text is used for the phonemes per word
    """

    def __init__(self, bliss_corpus: tk.Path, vad_intervals: tk.Path, features: List[tk.Path],
                 lm_text: tk.Path, bliss_lexicon: tk.Path, g2p_lexicon: tk.Path,
                 num_utterances: int = 3000, lm_every: int = 20, seed: int = 0):
        self.bliss_corpus = bliss_corpus
        self.vad_intervals = vad_intervals
        self.features = features
        self.lm_text = lm_text
        self.bliss_lexicon = bliss_lexicon
        self.g2p_lexicon = g2p_lexicon
        self.num_utterances = num_utterances
        self.lm_every = lm_every
        self.seed = seed
        self.out_rates = self.output_path("rates.json")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 8, "time": 4})

    def _phonemes_per_word(self):
        word_to_phon = _load_lexicon_word_to_phon(self.bliss_lexicon.get_path())
        for word, phon in _load_g2p_lexicon(self.g2p_lexicon.get_path()).items():
            word_to_phon.setdefault(word, phon)
        words = phonemes = lines = 0
        with gzip.open(self.lm_text.get_path(), "rt") as f:
            for i, line in enumerate(f):
                if i % self.lm_every:
                    continue
                ws = line.split()
                phons = [word_to_phon.get(w) for w in ws]
                if not ws or any(p is None for p in phons):
                    continue  # TextToPhonemeJob drops such lines, too
                lines += 1
                words += len(ws)
                phonemes += sum(len(p.split()) for p in phons)
        return phonemes / words, lines, words

    def run(self):
        import h5py
        import numpy as np
        import soundfile as sf

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            read_intervals_file,
        )
        from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import corpus_audio_entries

        utterances = []  # (file index, offset, length, tag)
        for file_index, path in enumerate(self.features):
            with h5py.File(path.get_path(), "r") as f:
                tags = [t.decode() if isinstance(t, bytes) else t for t in f["seqTags"][()]]
                lens = f["seqLengths"][()]
                lens = lens[:, 0] if lens.ndim == 2 else lens
            offsets = np.concatenate([[0], np.cumsum(lens)])
            utterances += [(file_index, int(offsets[i]), int(lens[i]), tag) for i, tag in enumerate(tags)]
        wanted = {u[3] for u in utterances}
        vads = read_intervals_file(self.vad_intervals.get_path(), wanted)
        missing = wanted - set(vads)
        if missing:
            raise ValueError(f"{len(missing)} utterances without rVAD intervals, e.g. {sorted(missing)[:3]}")
        audio = dict(corpus_audio_entries(self.bliss_corpus.get_path(), sorted(wanted)))

        # begin / end over all utterances with speech
        speech = [u for u in utterances if vads[u[3]]]
        begin = float(np.mean([vads[u[3]][0][0] > 0 for u in speech]))
        end = float(np.mean([vads[u[3]][-1][1] < sf.info(audio[u[3]]).frames for u in speech]))
        print(f"begin {begin:.4f} end {end:.4f} over {len(speech)} utterances", flush=True)

        # between words over a random sample
        ppw, lm_lines, lm_words = self._phonemes_per_word()
        rng = np.random.default_rng(self.seed)
        sample = sorted(rng.choice(len(speech), self.num_utterances, replace=False))
        cuts = boundaries = peaks_total = frames_total = 0
        files = [h5py.File(p.get_path(), "r") for p in self.features]
        try:
            for i in sample:
                file_index, offset, length, tag = speech[i]
                v = vads[tag]
                x = np.asarray(files[file_index]["inputs"][offset:offset + length], dtype=np.float64)
                samples = sf.info(audio[tag]).frames
                n_peaks = int(_peaks(np.abs(np.diff(x, axis=0)).sum(1)).sum())
                n_cuts = len(v) - 1
                silence_segments = n_cuts + int(v[0][0] > 0) + int(v[-1][1] < samples)
                n_phon = max(n_peaks + 1 - silence_segments, 1)
                cuts += n_cuts
                boundaries += max(n_phon / ppw - 1.0, 0.0)
                peaks_total += n_peaks
                frames_total += len(x)
        finally:
            for f in files:
                f.close()
        between = cuts / boundaries
        result = {
            "between_word": round(between, DECIMALS), "sentence_begin": round(begin, DECIMALS),
            "sentence_end": round(end, DECIMALS),
            "raw": {"between_word": between, "sentence_begin": begin, "sentence_end": end},
            "phonemes_per_word_lm_text": ppw, "lm_lines_used": lm_lines, "lm_words_used": lm_words,
            "utterances": len(utterances), "utterances_with_speech": len(speech),
            "sampled_utterances": self.num_utterances, "internal_cuts_per_utterance": cuts / self.num_utterances,
            "estimated_word_boundaries_per_utterance": boundaries / self.num_utterances,
            "peaks_per_s": peaks_total / (frames_total * 0.02),
        }
        with open(self.out_rates.get_path(), "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result, indent=1), flush=True)
