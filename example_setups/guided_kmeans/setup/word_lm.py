"""
Word LMs for the word decode, per LM text (``setup/lm_text.py``):

* ``"librispeech"``: the official LibriSpeech 4-gram (as a RASR LM image) or the pruned trigram
  "tgsmall" of ``gmm/scratch_960h``, with the official 200k lexicon;
* ``"no-librivox"``: Meta's 4-gram of the text without the LibriVox books (wav2letter
  ``recipes/sota/2019/lm_corpus_and_PL_generation``: ``lmplz -o 4 --discount_fallback
  --limit_vocab_file <200k vocabulary>``, no pruning), with a lexicon of its 200k words.
"""

import json
from typing import Optional

from sisyphus import Job, Task, tk

from i6_core import rasr
from i6_core.lib import lexicon
from i6_core.lm.kenlm import KenLMplzJob
from i6_core.lm.lm_image import CreateLmImageJob
from i6_core.text.processing import PipelineJob
from i6_core.tools.download import DownloadJob
from i6_core.util import write_xml

from i6_experiments.common.datasets.librispeech import get_bliss_lexicon
from i6_experiments.common.datasets.librispeech.language_model import get_arpa_lm_dict

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    WordLexiconOnPhonemeInventoryJob,
    create_lexicon,
    create_word_lexicon,
)
from i6_experiments.example_setups.guided_kmeans.setup.lm_text import (
    g2p_lexicon,
    kenlm_binaries,
    lm_text,
    no_librivox_text_job,
)
from i6_experiments.example_setups.guided_kmeans.setup.phoneme_lm import _load_g2p_lexicon

WORD_LMS = ("4gram", "tgsmall")
TGSMALL_URL = "https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz"
#: lm-util of the decoding build, for the LM image.
LM_UTIL = tk.Path(tools.RASR_PATH_HMM_STATES.get_path() + "/lm-util.linux-x86_64-standard",
                  hash_overwrite="RASR_PATH_HMM_STATES/lm-util")


class VocabularyLexiconJob(Job):
    """
    A Bliss lexicon of exactly the words of ``vocabulary`` (one per line): the lemmas of
    ``bliss_lexicon`` whose orth is in it, the others with their first G2P pronunciation
    (``g2p_lexicon``, an ``ApplyG2PModelJob`` output). Special lemmas are not copied
    (:class:`WordLexiconOnPhonemeInventoryJob` writes its own); words without any pronunciation are
    left out and counted in ``out_report``.
    """

    def __init__(self, bliss_lexicon: tk.Path, g2p_lexicon: tk.Path, vocabulary: tk.Path):
        self.bliss_lexicon = bliss_lexicon
        self.g2p_lexicon = g2p_lexicon
        self.vocabulary = vocabulary
        self.out_bliss_lexicon = self.output_path("lexicon.xml.gz")
        self.out_report = self.output_path("report.json")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 4, "time": 1})

    def run(self):
        with open(self.vocabulary.get_path()) as f:
            vocabulary = [w for w in f.read().split()]
        wanted = set(vocabulary)
        source = lexicon.Lexicon()
        source.load(self.bliss_lexicon.get_path())
        out = lexicon.Lexicon()
        for symbol, variation in source.phonemes.items():
            out.add_phoneme(symbol, variation)
        covered = set()
        for lemma in source.lemmata:
            if lemma.special is not None or not lemma.orth or lemma.orth[0] not in wanted:
                continue
            out.add_lemma(lexicon.Lemma(orth=list(lemma.orth), phon=list(lemma.phon), synt=lemma.synt,
                                        eval=lemma.eval))
            covered.add(lemma.orth[0])
        g2p = _load_g2p_lexicon(self.g2p_lexicon.get_path())
        from_g2p = missing = 0
        for word in vocabulary:
            if word in covered:
                continue
            if word in g2p:
                out.add_lemma(lexicon.Lemma(orth=[word], phon=[g2p[word]]))
                from_g2p += 1
            else:
                missing += 1
        write_xml(self.out_bliss_lexicon.get_path(), out.to_xml())
        report = {"vocabulary": len(vocabulary), "from_lexicon": len(covered), "from_g2p": from_g2p,
                  "without_pronunciation": missing}
        with open(self.out_report.get_path(), "w") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report), flush=True)


def _check(kind: str, text: str):
    if kind not in WORD_LMS:
        raise ValueError(f"word_lm={kind!r}, one of {WORD_LMS}")
    if text == "no-librivox" and kind != "4gram":
        raise ValueError("the no-librivox text has the 4-gram only")


def word_lexicon(text: str = "librispeech") -> tk.Path:
    """The decoding lexicon of the word LM of ``text``, on this setup's phoneme inventory."""
    if text == "librispeech":
        return create_word_lexicon()
    words = VocabularyLexiconJob(
        get_bliss_lexicon(use_stress_marker=False),
        # the G2P of the phoneme LM's text (the vocabulary is a part of the text)
        g2p_lexicon(lm_text(text), get_bliss_lexicon(use_stress_marker=False, add_silence=False),
                    "phoneme_lm_vad_silence_no_librivox"),
        no_librivox_text_job().out_vocabulary,
    )
    words.add_alias("guided_kmeans/word_lm/no_librivox_vocabulary_lexicon")
    job = WordLexiconOnPhonemeInventoryJob(words.out_bliss_lexicon,
                                           create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False))
    return job.out_bliss_lexicon


def word_lm(kind: str = "tgsmall", text: str = "librispeech") -> tk.Path:
    """The word LM (ARPA); the 4-grams unpacked, since RASR's gzip reader stops at 4 GiB."""
    _check(kind, text)
    if text == "no-librivox":
        meta = no_librivox_text_job()
        job = KenLMplzJob(text=[meta.out_text], order=4, interpolate_unigrams=True, pruning=None,
                          vocabulary=meta.out_vocabulary, discount_fallback=[0.5, 1.0, 1.5],
                          kenlm_binary_folder=kenlm_binaries(), mem=64, time=24)
        job.add_alias("guided_kmeans/word_lm/no_librivox_4gram")
        return PipelineJob(job.out_lm, [], zip_output=False).out
    if kind == "4gram":
        return PipelineJob(get_arpa_lm_dict()["4gram"], [], zip_output=False).out
    job = DownloadJob(TGSMALL_URL, target_filename="3-gram.pruned.1e-7.arpa.gz")
    job.add_alias("datasets/LibriSpeech/lm/3-gram.pruned.1e-7")
    return job.out_file


def word_lm_image(kind: str, text: str = "librispeech") -> Optional[tk.Path]:
    """RASR image of the word LM, shared by the decode's workers; None for tgsmall."""
    _check(kind, text)
    if kind == "tgsmall":
        return None
    crp = rasr.CommonRasrParameters()
    crp.lexicon_config = rasr.RasrConfig()
    crp.lexicon_config.file = word_lexicon(text)
    crp.lexicon_config.normalize_pronunciation = False
    crp.language_model_config = rasr.RasrConfig()
    crp.language_model_config.type = "ARPA"
    crp.language_model_config.file = word_lm(kind, text)
    crp.language_model_config.scale = 1.0
    crp.lm_util_exe = LM_UTIL
    # unhashed; the official 4-gram needed 6.1 GB, Meta's has 3.9 times its n-grams
    job = CreateLmImageJob(crp, mem=12 if text == "librispeech" else 48)
    job.add_alias(f"guided_kmeans/word_lm/{kind}_image" if text == "librispeech"
                  else f"guided_kmeans/word_lm/{kind}_no_librivox_image")
    return job.out_image
