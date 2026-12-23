"""
The LM text of the phoneme and word LMs:

* ``"no-librivox"``: Meta's LibriSpeech LM text without the LibriVox books (Synnaeve et al. 2020,
  used by wav2vec-U). LibriSpeech's audio is LibriVox, so this also removes the books of the
  training transcriptions. Built from their raw corpus with their own normalization
  (:class:`Wav2letterLmTextJob`).
* ``"librispeech"``: the official normalized LibriSpeech LM text, which contains the books of the
  training transcriptions (40% of their distinct 10-word sequences).
"""

import gzip
import json
import os
import shlex
import shutil
import subprocess as sp
import sys
from functools import cache
from typing import List

from sisyphus import Job, Task, tk

from i6_core.corpus.stats import ExtractOovWordsFromTextJob
from i6_core.g2p.apply import ApplyG2PModelJob
from i6_core.g2p.convert import BlissLexiconToG2PLexiconJob
from i6_core.g2p.train import TrainG2PModelJob
from i6_core.lm.kenlm import CompileKenLMJob
from i6_core.tools import CloneGitRepositoryJob
from i6_core.tools.download import DownloadJob

from i6_experiments.common.datasets.librispeech.language_model import get_librispeech_normalized_lm_data

LM_TEXTS = ("no-librivox", "librispeech")

#: Meta's raw corpus: the LibriSpeech LM books minus the LibriVox ones (by Gutenberg id, title
#: match and a manual list), wav2letter ``recipes/sota/2019/raw_lm_corpus``.
NO_LIBRIVOX_RAW_URL = ("https://dl.fbaipublicfiles.com/wav2letter/sota/2019/lm_corpus/"
                       "librispeech_lm_corpus.minus_librivox.metadata_and_manual_and_missing.corpus.txt")
NO_LIBRIVOX_RAW_SHA256 = "c6d659a0eb02b1f9b4d4cfda7d2feee20f230bb3fc5b35a6ace1eb26afe6726c"
WAV2LETTER_COMMIT = "b1e19bad8bdb64eeaadd6fc1b929b94740c42d7d"
WAV2LETTER_SCRIPTS = "recipes/sota/2019/lm_corpus_and_PL_generation"
#: The Moses commit of Meta's README.
MOSES_COMMIT = "fd06cdf026dd9e0396db56a7d93c2f6b446a1e02"
#: Meta's README: ``pip install num2words roman`` (no versions); the releases of 2019.
PYTHON_PACKAGES = {
    "num2words-0.5.10-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/eb/a2/ea800689730732e27711c41beed4b2a129b34974435bdc450377ec407738/"
        "num2words-0.5.10-py3-none-any.whl",
        "0b6e5f53f11d3005787e206d9c03382f459ef048a43c544e3db3b1e05a961548"),
    "roman-3.2-py2.py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/8d/f2/29d1d069555855ed49c74b627e6af73cec7a5f4de27c200ea0d760939da4/"
        "roman-3.2-py2.py3-none-any.whl",
        "e55ef65e7960089a89a4c7efe1006bd31b7c826240b6d17659ad1b34bbcfbad5"),
}
#: Meta's word vocabulary: the most frequent words of the text.
VOCABULARY_SIZE = 200_000


class Wav2letterLmTextJob(Job):
    """
    Meta's normalization of their raw LM corpus, with their own scripts (wav2letter
    ``recipes/sota/2019/lm_corpus_and_PL_generation``) in their order:

    1. ``normalize.sh``: ``dump.py`` (paragraphs to lines), ``preprocessing.py`` (abbreviations,
       times), Moses ``normalize-punctuation.perl``, ``split-sentences.perl``, ``skip_paragraph.py``,
       ``tokenizer.perl -no-escape``, ``postprocessing.py`` (ASCII, numbers and Roman numerals to
       words, lowercase, only words of a-z and ');
    2. ``generate_uniq.py``: each line once;
    3. ``generate_frequencies.py``, ``generate_kenlm_vocab.py``: the ``vocabulary_size`` most frequent
       words, the word LM's vocabulary.

    Two differences, neither changes the content: ``generate_uniq.py`` writes a Python set, whose
    order was random in Meta's run and is fixed here (``PYTHONHASHSEED=0``; it also fixes the order
    of equally frequent words at the vocabulary's end); the outputs are uppercased, as the
    LibriSpeech lexicon and references.
    """

    NORM = "librispeech_lm_corpus_raw_without_librivox.txt.norm"

    def __init__(self, raw_corpus: tk.Path, wav2letter_repository: tk.Path, moses_repository: tk.Path,
                 python_packages: List[tk.Path], vocabulary_size: int = VOCABULARY_SIZE):
        self.raw_corpus = raw_corpus
        self.wav2letter_repository = wav2letter_repository
        self.moses_repository = moses_repository
        self.python_packages = python_packages
        self.vocabulary_size = vocabulary_size

        self.out_text = self.output_path("text.txt.gz")
        #: one word per line, most frequent first
        self.out_vocabulary = self.output_path("vocabulary.txt")
        #: ``<word> <count>`` over the unique lines, most frequent first
        self.out_word_counts = self.output_path("word_counts.txt.gz")
        self.out_statistics = self.output_path("statistics.json")

    def tasks(self):
        # the pipeline's seven processes run at once; 50 MB took 49 s
        yield Task("normalize", rqmt={"cpu": 4, "mem": 4, "time": 6})
        yield Task("unique", rqmt={"cpu": 1, "mem": 32, "time": 4})
        yield Task("finalize", rqmt={"cpu": 1, "mem": 8, "time": 4})

    def _vocabulary_tag(self) -> str:
        """Meta's name of the vocabulary file: ``200k``."""
        size = self.vocabulary_size
        return f"{size // 1000}k" if size % 1000 == 0 else str(size)

    def _script(self, name: str) -> str:
        return os.path.join(self.wav2letter_repository.get_path(), WAV2LETTER_SCRIPTS, name)

    def _env(self, **extra: str) -> dict:
        """Meta's Python packages on the path."""
        return dict(os.environ, PYTHONPATH=":".join(p.get_path() for p in self.python_packages),
                    PYTHONNOUSERSITE="1", **extra)

    def _python(self, *args: str, **env: str):
        sp.run([sys.executable, *args], check=True, env=self._env(**env))

    def normalize(self):
        python = shlex.quote(sys.executable)
        moses = os.path.join(self.moses_repository.get_path(), "scripts")

        def py(name):
            return f"{python} {shlex.quote(self._script(name))}"

        def perl(script):
            return f"perl {shlex.quote(os.path.join(moses, script))}"

        command = (f"cat {shlex.quote(self.raw_corpus.get_path())} | {py('dump.py')} | {py('preprocessing.py')}"
                   f" | {perl('tokenizer/normalize-punctuation.perl')}"
                   f" | {perl('ems/support/split-sentences.perl')}"
                   f" | {py('skip_paragraph.py')}"
                   f" | {perl('tokenizer/tokenizer.perl')} -no-escape"
                   f" | {py('postprocessing.py')} > {self.NORM}.tmp")
        sp.run(["bash", "-o", "pipefail", "-c", command], check=True, env=self._env())
        os.rename(f"{self.NORM}.tmp", self.NORM)

    def unique(self):
        lines = words = 0
        with open(self.NORM) as f:
            for line in f:
                lines += 1
                words += len(line.split())
        with open("normalized_counts.json", "w") as f:
            json.dump({"lines": lines, "words": words}, f)
        self._python(self._script("generate_uniq.py"), self.NORM, PYTHONHASHSEED="0")
        self._python(self._script("generate_frequencies.py"), f"{self.NORM}.unique")
        # writes <freq>.kenlm.<tag>vocab
        self._python(self._script("generate_kenlm_vocab.py"), f"{self.NORM}.unique.freq",
                     str(self.vocabulary_size), self._vocabulary_tag())
        os.remove(self.NORM)

    def finalize(self):
        unique = f"{self.NORM}.unique"
        lines = words = in_vocabulary = 0
        with open(f"{unique}.freq.kenlm.{self._vocabulary_tag()}vocab") as f:
            vocabulary = [w.upper() for w in f.read().split()]
        vocabulary_set = set(vocabulary)
        tmp = self.out_text.get_path() + ".tmp"
        with open(unique) as f, gzip.open(tmp, "wt", compresslevel=6) as out:
            for line in f:
                line = line.upper()
                out.write(line)
                tokens = line.split()
                lines += 1
                words += len(tokens)
                in_vocabulary += sum(t in vocabulary_set for t in tokens)
        shutil.move(tmp, self.out_text.get_path())
        with open(self.out_vocabulary.get_path(), "w") as f:
            f.write("".join(w + "\n" for w in vocabulary))
        distinct = 0
        with open(f"{unique}.freq") as f, gzip.open(self.out_word_counts.get_path(), "wt") as out:
            for line in f:
                out.write(line.upper())
                distinct += 1
        with open("normalized_counts.json") as f:
            normalized = json.load(f)
        statistics = {
            "normalized": normalized,
            "unique": {"lines": lines, "words": words, "distinct_words": distinct},
            "vocabulary": {"size": len(vocabulary), "token_coverage": in_vocabulary / max(words, 1)},
        }
        with open(self.out_statistics.get_path(), "w") as f:
            json.dump(statistics, f, indent=2)
        print(json.dumps(statistics), flush=True)
        os.remove(unique)


@cache
def no_librivox_text_job() -> Wav2letterLmTextJob:
    raw = DownloadJob(NO_LIBRIVOX_RAW_URL, checksum=NO_LIBRIVOX_RAW_SHA256)
    raw.add_alias("lm_text/no_librivox/download_raw")
    wav2letter = CloneGitRepositoryJob("https://github.com/flashlight/wav2letter", commit=WAV2LETTER_COMMIT,
                                       files_to_checkout=[WAV2LETTER_SCRIPTS]).out_repository
    moses = CloneGitRepositoryJob(
        "https://github.com/moses-smt/mosesdecoder", commit=MOSES_COMMIT,
        files_to_checkout=["scripts/tokenizer", "scripts/ems/support", "scripts/share/nonbreaking_prefixes"],
    ).out_repository
    packages = [DownloadJob(url, target_filename=name, checksum=sha).out_file
                for name, (url, sha) in PYTHON_PACKAGES.items()]
    job = Wav2letterLmTextJob(raw.out_file, wav2letter, moses, packages)
    job.add_alias("lm_text/no_librivox/normalize")
    return job


def lm_text(kind: str) -> tk.Path:
    """The LM text (gzipped, one sentence per line, uppercase)."""
    if kind == "librispeech":
        return get_librispeech_normalized_lm_data()
    if kind == "no-librivox":
        return no_librivox_text_job().out_text
    raise ValueError(f"lm_text={kind!r}, one of {LM_TEXTS}")


def kenlm_binaries() -> tk.Path:
    return CompileKenLMJob(
        repository=CloneGitRepositoryJob(
            "https://github.com/kpu/kenlm", commit="4cb443e60b7bf2c0ddf3c745378f76cb59e254e5"
        ).out_repository
    ).out_binaries


def g2p_lexicon(text: tk.Path, bliss_lexicon: tk.Path, alias_dir: str) -> tk.Path:
    """Pronunciations of the words in ``text`` that are not in ``bliss_lexicon``."""
    train_lexicon = BlissLexiconToG2PLexiconJob(bliss_lexicon=bliss_lexicon).out_g2p_lexicon
    train_job = TrainG2PModelJob(g2p_lexicon=train_lexicon)
    train_job.add_alias(f"{alias_dir}/train_g2p")
    oov_job = ExtractOovWordsFromTextJob(text, bliss_lexicon=bliss_lexicon)
    apply_job = ApplyG2PModelJob(
        g2p_model=train_job.out_best_model,
        word_list_file=oov_job.out_oov_words,
        filter_empty_words=True,
        concurrent=30,
    )
    apply_job.add_alias(f"{alias_dir}/apply_g2p")
    return apply_job.out_g2p_lexicon
