"""Phoneme count LMs (3- to 6-gram) with two changes to ``config/lm/vad_silence``:

* trained on the LibriSpeech LM text only, without the training transcriptions;
* silence rates from the VAD cuts instead of the GMM alignment, so without labels
  (``scripts/vad_silence_rates.py``).

Use ``text_only_vad_silence_lm(order)`` in other configs. LM cost per phoneme (5-gram):
1.863 nats.
"""

from sisyphus import tk

from i6_core.corpus.stats import ExtractOovWordsFromTextJob
from i6_core.g2p.apply import ApplyG2PModelJob
from i6_core.g2p.convert import BlissLexiconToG2PLexiconJob
from i6_core.g2p.train import TrainG2PModelJob
from i6_core.lm.kenlm import CompileKenLMJob, KenLMplzJob
from i6_core.tools import CloneGitRepositoryJob

from i6_experiments.common.datasets.librispeech import get_bliss_lexicon
from i6_experiments.common.datasets.librispeech.language_model import (
    get_librispeech_normalized_lm_data,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.emission_balance import PhonemeLMCostJob
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import create_fb_lexicon
from i6_experiments.example_setups.guided_kmeans.setup.phoneme_lm import (
    SilenceModel,
    TextToPhonemeJob,
)

exp_dir = "phoneme_lm_vad_silence_text_only"
output_dir = "phon_lm/vad_silence_text_only"

#: Output of scripts/vad_silence_rates.py.
TEXT_ONLY_VAD_SILENCE = SilenceModel(
    silence_token="<SIL>",
    between_word=0.097,
    sentence_begin=0.967,
    sentence_end=1.0,
    random_seed=1307,
)
LM_ORDERS = [3, 4, 5, 6]


def g2p_lexicon(text: tk.Path, bliss_lexicon: tk.Path) -> tk.Path:
    """Pronunciations of the words in ``text`` that are not in ``bliss_lexicon``."""
    train_lexicon = BlissLexiconToG2PLexiconJob(bliss_lexicon=bliss_lexicon).out_g2p_lexicon
    train_job = TrainG2PModelJob(g2p_lexicon=train_lexicon)
    train_job.add_alias(f"{exp_dir}/train_g2p")
    oov_job = ExtractOovWordsFromTextJob(text, bliss_lexicon=bliss_lexicon)
    apply_job = ApplyG2PModelJob(
        g2p_model=train_job.out_best_model,
        word_list_file=oov_job.out_oov_words,
        filter_empty_words=True,
        concurrent=30,
    )
    apply_job.add_alias(f"{exp_dir}/apply_g2p")
    return apply_job.out_g2p_lexicon


def phonemized_text() -> TextToPhonemeJob:
    # LibriSpeech LM corpus, no training transcriptions
    text = get_librispeech_normalized_lm_data()
    bliss_lexicon = get_bliss_lexicon(use_stress_marker=False, add_silence=False)
    job = TextToPhonemeJob(
        text_file=text,
        bliss_lexicon=bliss_lexicon,
        g2p_lexicon=g2p_lexicon(text, bliss_lexicon),
        gzip_output=True,
        silence_model=TEXT_ONLY_VAD_SILENCE,
    )
    job.add_alias(f"{exp_dir}/phonemize_lm_text")
    return job


def text_only_vad_silence_lm(order: int) -> tk.Path:
    """The count LM of ``order`` (ARPA, gzipped)."""
    kenlm = CompileKenLMJob(
        repository=CloneGitRepositoryJob(
            "https://github.com/kpu/kenlm", commit="4cb443e60b7bf2c0ddf3c745378f76cb59e254e5"
        ).out_repository
    ).out_binaries
    lm = KenLMplzJob(
        text=[phonemized_text().out_text],
        order=order,
        interpolate_unigrams=True,
        pruning=None,
        vocabulary=None,
        discount_fallback=[0.5, 1.0, 1.5],
        kenlm_binary_folder=kenlm,
        mem=32 if order <= 5 else 64,
        time=8 if order <= 5 else 16,
    )
    lm.add_alias(f"{exp_dir}/kenlm_lmplz_o{order}")
    return lm.out_lm


def run():
    phon = phonemized_text()
    tk.register_output(f"{output_dir}/silence_statistics.json", phon.out_silence_statistics)
    tk.register_output(f"{output_dir}/unresolved_words.txt", phon.out_unresolved)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    for order in LM_ORDERS:
        arpa = text_only_vad_silence_lm(order)
        tk.register_output(f"{output_dir}/phon_count_{order}gram.arpa.gz", arpa)
        cost = PhonemeLMCostJob(arpa_path=arpa, lexicon=fb_lexicon,
                                backoff_fb_root=tools.BACKOFF_FB)
        # The default 4 GB are not enough for the 6-gram.
        cost.rqmt = {"cpu": 1, "mem": 16 if order <= 5 else 48, "time": 4}
        tk.register_output(f"{output_dir}/lm_cost_{order}gram.json", cost.out_summary)


def py():
    run()
