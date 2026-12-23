"""Phoneme count LMs (3- to 6-gram) with two changes to ``config/lm/vad_silence``:

* trained on an LM text only, without the training transcriptions (``setup/lm_text.py``):
  ``"no-librivox"``, Meta's text without the LibriVox books (wav2vec-U), or ``"librispeech"``, the
  official LibriSpeech LM text (contains the books of the training transcriptions);
* silence rates from the rVAD cuts instead of the GMM alignment, so without labels, computed in
  the graph from the 960 h training audio and the text (``setup/vad_silence_rates.py``).

Use ``text_only_vad_silence_lm(order, lm_text)`` in other configs, and ``lm_phoneme_cost(order,
lm_text)`` for the LM cost of one phoneme (read from the finished cost job, so run this config
first).

Also builds the word 4-gram of the ``"no-librivox"`` text (``setup/word_lm.py``).
"""

import os

from sisyphus import tk

from i6_core.lm.kenlm import KenLMplzJob

from i6_experiments.common.datasets.librispeech import get_bliss_lexicon
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.features.w2vu import TRAIN_SHARDS
from i6_experiments.example_setups.guided_kmeans.setup.constants import W2VU_PCA_COLLEAGUE
from i6_experiments.example_setups.guided_kmeans.setup.emission_balance import PhonemeLMCostJob
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import create_fb_lexicon
from i6_experiments.example_setups.guided_kmeans.setup.lm_text import (
    LM_TEXTS,
    g2p_lexicon,
    kenlm_binaries,
    lm_text as lm_text_file,
    no_librivox_text_job,
)
from i6_experiments.example_setups.guided_kmeans.setup.phoneme_lm import (
    SilenceModel,
    TextToPhonemeJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.vad_silence_rates import VadSilenceRatesJob
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import (
    LS960_CV_SEGMENTS,
    librispeech_flac_corpus,
    vad_intervals,
    w2vu_features,
)
from i6_experiments.example_setups.guided_kmeans.setup.word_lm import word_lexicon, word_lm

#: Alias and output folders per LM text.
EXP_DIRS = {"librispeech": "phoneme_lm_vad_silence_text_only",
            "no-librivox": "phoneme_lm_vad_silence_no_librivox"}
OUTPUT_DIRS = {"librispeech": "phon_lm/vad_silence_text_only",
               "no-librivox": "phon_lm/vad_silence_no_librivox"}

#: Token and seed of the silence insertion; the rates come from :func:`silence_rates`.
SILENCE = SilenceModel(silence_token="<SIL>", random_seed=1307)
LM_ORDERS = [3, 4, 5, 6]


def text_g2p_lexicon(lm_text: str) -> tk.Path:
    """G2P pronunciations of the words of ``lm_text`` that the LibriSpeech lexicon lacks."""
    return g2p_lexicon(lm_text_file(lm_text), get_bliss_lexicon(use_stress_marker=False, add_silence=False),
                       EXP_DIRS[lm_text])


def silence_rates(lm_text: str) -> VadSilenceRatesJob:
    """The rVAD silence rates of the 960 h training audio (cv excluded), words counted with
    ``lm_text``'s phonemes per word."""
    features = w2vu_features("train-other-960", W2VU_PCA_COLLEAGUE, exclude_segments=LS960_CV_SEGMENTS,
                             num_shards=TRAIN_SHARDS)
    job = VadSilenceRatesJob(
        librispeech_flac_corpus("train-other-960"), vad_intervals("train-other-960").out_intervals,
        features.out_hdf_files, lm_text_file(lm_text),
        get_bliss_lexicon(use_stress_marker=False, add_silence=False), text_g2p_lexicon(lm_text))
    job.add_alias(f"{EXP_DIRS[lm_text]}/silence_rates")
    return job


def phonemized_text(lm_text: str = "librispeech") -> TextToPhonemeJob:
    job = TextToPhonemeJob(
        text_file=lm_text_file(lm_text),
        bliss_lexicon=get_bliss_lexicon(use_stress_marker=False, add_silence=False),
        g2p_lexicon=text_g2p_lexicon(lm_text),
        gzip_output=True,
        silence_model=SILENCE,
        silence_rates=silence_rates(lm_text).out_rates,
    )
    job.add_alias(f"{EXP_DIRS[lm_text]}/phonemize_lm_text")
    return job


def text_only_vad_silence_lm(order: int, lm_text: str = "librispeech") -> tk.Path:
    """The count LM of ``order`` on ``lm_text`` (ARPA, gzipped)."""
    lm = KenLMplzJob(
        text=[phonemized_text(lm_text).out_text],
        order=order,
        interpolate_unigrams=True,
        pruning=None,
        vocabulary=None,
        discount_fallback=[0.5, 1.0, 1.5],
        kenlm_binary_folder=kenlm_binaries(),
        mem=32 if order <= 5 else 64,
        time=8 if order <= 5 else 16,
    )
    lm.add_alias(f"{EXP_DIRS[lm_text]}/kenlm_lmplz_o{order}")
    return lm.out_lm


def lm_cost(order: int, lm_text: str) -> PhonemeLMCostJob:
    job = PhonemeLMCostJob(arpa_path=text_only_vad_silence_lm(order, lm_text),
                           lexicon=create_fb_lexicon(use_eow_phonemes=False), backoff_fb_root=tools.BACKOFF_FB)
    # The default 4 GB are not enough for the 6-gram.
    job.rqmt = {"cpu": 1, "mem": 16 if order <= 5 else 48, "time": 4}
    return job


def lm_phoneme_cost(order: int, lm_text: str) -> float:
    """The LM cost of one phoneme in nats, rounded to 3 decimals (it sets hashed loop
    probabilities); raises if the cost job has not run yet."""
    cost = lm_cost(order, lm_text).out_cost
    if not os.path.isfile(cost.get_path()):
        raise ValueError(f"no LM cost of the {lm_text!r} {order}-gram yet: run "
                         "config/lm/vad_silence_text_only.py first")
    return round(float(cost.get()), 3)


def run(lm_texts=LM_TEXTS):
    for lm_text in lm_texts:
        run_text(lm_text)
    if "no-librivox" in lm_texts:
        tk.register_output("lm_text/no_librivox/statistics.json", no_librivox_text_job().out_statistics)
        tk.register_output("word_lm/no_librivox_4gram.arpa", word_lm("4gram", "no-librivox"))
        tk.register_output("word_lm/no_librivox_lexicon.xml.gz", word_lexicon("no-librivox"))


def run_text(lm_text: str):
    output_dir = OUTPUT_DIRS[lm_text]
    phon = phonemized_text(lm_text)
    tk.register_output(f"{output_dir}/silence_rates.json", silence_rates(lm_text).out_rates)
    tk.register_output(f"{output_dir}/silence_statistics.json", phon.out_silence_statistics)
    tk.register_output(f"{output_dir}/unresolved_words.txt", phon.out_unresolved)
    for order in LM_ORDERS:
        arpa = text_only_vad_silence_lm(order, lm_text)
        tk.register_output(f"{output_dir}/phon_count_{order}gram.arpa.gz", arpa)
        tk.register_output(f"{output_dir}/lm_cost_{order}gram.json", lm_cost(order, lm_text).out_summary)


def py():
    run()
