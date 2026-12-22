from sisyphus import tk, Job, Task

import math
from dataclasses import dataclass
from typing import Tuple

from i6_core.am.config import TdpValues, acoustic_model_config
from i6_core.rasr import RasrConfig
from i6_core.rasr.config import WriteRasrConfigJob, build_config_from_mapping
from i6_core.rasr.crp import CommonRasrParameters
from i6_core.util import uopen, write_xml
from i6_core.text import PipelineJob
from i6_core.lib import lexicon

phonetic_vocabulary_path = tk.Path("/work/smt4/zeineldeen/enrique.leon.lozano/setups-data/ubuntu_22_setups"
                                   "/fairseq_2025_06_02/work/i6_experiments/users/enrique/jobs/fairseq/wav2vec"
                                   "/wav2vec_data_utils/PrepareWav2VecTextDataJob.RZfllsI3R2Pd/output/text/phones/dict.txt")

# order -> path
phonetic_lm_dict = {
    2: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_2gram.arpa.gz"),
    3: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_3gram.arpa.gz"),
    4: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_4gram.arpa.gz"),
    5: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_5gram.arpa.gz"),
    6: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_6gram.arpa.gz"),
    7: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_7gram.arpa.gz"),
    8: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_8gram.arpa.gz"),
    9: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm/phon_count_9gram.arpa.gz"),
}

# LMs including EOW phonemes
phonetic_eow_lm_dict = {
    2: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_2gram_eow.arpa.gz"),
    3: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_3gram_eow.arpa.gz"),
    4: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_4gram_eow.arpa.gz"),
    5: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_5gram_eow.arpa.gz"),
    6: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_6gram_eow.arpa.gz"),
    7: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_7gram_eow.arpa.gz"),
    8: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_8gram_eow.arpa.gz"),
    9: tk.Path("/u/lkleppel/experiments/20260520_unsupervised_asr/output/phon_lm_eow/phon_count_9gram_eow.arpa.gz"),
}

def neg_log(x):
    return -math.log(x) if x > 0.0 else float("inf")

class PhoneticLexiconFromPhonemeListJob(Job):
    # phonemes_before_special only reorders lemmata for the forward-backward lexicon; at its
    # default the produced lexicon is byte-identical to the pre-FB one, so keep it out of the
    # hash and let every existing (non-FB) lexicon job stay on its old hash.
    # silence_special likewise: only a lexicon that does not mark silence as blank gets a new hash.
    __sis_hash_exclude__ = {"phonemes_before_special": False, "silence_special": "blank"}

    def __init__(self, phoneme_list_file, add_unknown=True, add_unknown_phoneme=True, add_noise=False, silence_orth="[SILENCE]", add_empty_silence=False, phonemes_before_special=False, silence_special="blank"):
        """
        :param silence_special: the ``special`` attribute of the silence lemma. ``"blank"`` (the
            default) makes the searches treat silence as their blank label; ``None`` makes it an
            ordinary label, which the HMM-state searches then give every HMM state as well.
        """
        self.add_unknown = add_unknown
        self.add_unknown_phoneme = add_unknown_phoneme
        self.add_noise = add_noise
        self.phoneme_list_file = phoneme_list_file
        self.silence_orth = silence_orth
        self.add_empty_silence = add_empty_silence
        self.phonemes_before_special = phonemes_before_special
        self.silence_special = silence_special

        self.out_bliss_lexicon = self.output_path("phoneme.lex.xml.gz", cached=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        #with uopen(tk.uncached_path(self.phoneme_list_file), "rt") as f:
        #    phonemes = [str(lem.strip()) for lem in f]

        # First write normal phonemes in alphabetical order, then EOW-phonemes
        with uopen(tk.uncached_path(self.phoneme_list_file), "rt") as f:
            phonemes = [str(lem.strip()) for lem in f if lem.strip()]

        phonemes_ordered = sorted(
            phonemes,
            key=lambda p: (p.endswith("#"), p[:-1] if p.endswith("#") else p),
        )

        # phonemes = set()
        # for w in phonemes:
        #     phonemes.update(w)
        # phonemes.discard(" ")  # just in case

        lex = lexicon.Lexicon()
        lex.add_phoneme("[SILENCE]", variation="none")
        for p in phonemes_ordered: #sorted(phonemes):
            lex.add_phoneme(p, "none")
        if self.add_unknown and self.add_unknown_phoneme:
            lex.add_phoneme("[UNKNOWN]", "none")
        if self.add_noise:
            lex.add_phoneme("noise", "none")

        # silence lemma first (always lemma id=0 = blank)
        lex.add_lemma(
            lexicon.Lemma(
                orth=[self.silence_orth, ""],
                phon=["[SILENCE]"],
                synt=["<SIL>"],
                special=self.silence_special,
                eval=[[]],
            )
        )
        if self.add_empty_silence:
            lex.add_lemma(
                lexicon.Lemma(
                    orth=[""],
                    phon=["[SILENCE]"],
                    synt=[],
                    special="silence",
                    eval=[[]],
                )
            )

        if self.phonemes_before_special:
            # Phoneme lemmas before sentence markers so their lemma IDs immediately
            # follow silence (ids 1..N). The FB search accesses scores by lemma ID,
            # so this keeps the IDs in the range [0, N] matching the score matrix.
            for phoneme in phonemes_ordered:
                lex.add_lemma(lexicon.Lemma([phoneme], [phoneme]))
            if self.add_unknown:
                if self.add_unknown_phoneme:
                    lex.add_lemma(lexicon.Lemma(orth=["[UNKNOWN]"], phon=["[UNKNOWN]"], synt=["<unk>"], special="unknown"))
                else:
                    lex.add_lemma(lexicon.Lemma(orth=["[UNKNOWN]"], synt=["<unk>"], special="unknown"))
            lex.add_lemma(lexicon.Lemma(orth=["[SENTENCE_BEGIN]"], synt=["<s>"], special="sentence-begin"))
            lex.add_lemma(lexicon.Lemma(orth=["[SENTENCE_END]"], synt=["</s>"], special="sentence-end"))
        else:
            # Original order: sentence markers before phoneme lemmas
            lex.add_lemma(lexicon.Lemma(orth=["[SENTENCE_BEGIN]"], synt=["<s>"], special="sentence-begin"))
            lex.add_lemma(lexicon.Lemma(orth=["[SENTENCE_END]"], synt=["</s>"], special="sentence-end"))
            if self.add_unknown:
                if self.add_unknown_phoneme:
                    lex.add_lemma(lexicon.Lemma(orth=["[UNKNOWN]"], phon=["[UNKNOWN]"], synt=["<unk>"], special="unknown"))
                else:
                    lex.add_lemma(lexicon.Lemma(orth=["[UNKNOWN]"], synt=["<unk>"], special="unknown"))
            if self.add_noise:
                lex.add_lemma(
                    lexicon.Lemma(
                        orth=["[NOISE]"],
                        phon=["noise"],
                        synt=[],
                        special="unknown",
                    )
                )
            for phoneme in phonemes_ordered:
                lex.add_lemma(lexicon.Lemma([phoneme], [phoneme]))
        
        write_xml(self.out_bliss_lexicon.get_path(), lex.to_xml())

class WordLexiconOnPhonemeInventoryJob(Job):
    """
    A word lexicon moved onto this setup's phoneme inventory, for a word-level
    decode with the tree search.

    The searches read a label's score column as its phoneme's emission index,
    i.e. its position in the lexicon's phoneme inventory - ``[SILENCE]`` (the
    blank) at 0, then the phonemes in :class:`PhoneticLexiconFromPhonemeListJob`'s
    order, which is the order the models' score columns follow. The LibriSpeech
    lexicons list ``[SILENCE]`` and ``[UNKNOWN]`` *after* the phonemes, so used
    as they are every label would be read one column off. This writes
    ``phoneme_lexicon``'s inventory and special lemmas with ``word_lexicon``'s
    words and pronunciations:

    - the silence lemma is the search's blank and carries *no* LM token: a word
      LM has no ``<SIL>``, and RASR would otherwise score it as a word;
    - ``[UNKNOWN]`` keeps its LM token but gets no pronunciation, so the search
      can never produce it - an OOV word is an error, as in every
      closed-vocabulary WER;
    - a pronunciation using a phoneme outside the inventory is dropped (none is
      expected; counted in ``out_report``).
    """

    def __init__(self, word_lexicon: tk.Path, phoneme_lexicon: tk.Path):
        self.word_lexicon = word_lexicon
        self.phoneme_lexicon = phoneme_lexicon
        self.out_bliss_lexicon = self.output_path("word.lex.xml.gz", cached=True)
        self.out_report = self.output_path("report.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import json

        phonemes = lexicon.Lexicon()
        phonemes.load(self.phoneme_lexicon.get_path())
        inventory = list(phonemes.phonemes)
        if not inventory or inventory[0] != "[SILENCE]":
            raise ValueError(f"expected [SILENCE] first in the phoneme inventory, got {inventory[:3]}")
        allowed = set(inventory) - {"[SILENCE]"}

        words = lexicon.Lexicon()
        words.load(self.word_lexicon.get_path())

        out = lexicon.Lexicon()
        for symbol, variation in phonemes.phonemes.items():
            out.add_phoneme(symbol, variation)
        out.add_lemma(lexicon.Lemma(orth=["[SILENCE]", ""], phon=["[SILENCE]"], synt=[],
                                    special="blank", eval=[[]]))
        out.add_lemma(lexicon.Lemma(orth=["[SENTENCE_BEGIN]"], synt=["<s>"], special="sentence-begin"))
        out.add_lemma(lexicon.Lemma(orth=["[SENTENCE_END]"], synt=["</s>"], special="sentence-end"))
        out.add_lemma(lexicon.Lemma(orth=["[UNKNOWN]"], synt=["<unk>"], special="unknown"))

        report = {"words": 0, "pronunciations": 0, "pronunciations_dropped": 0,
                  "words_without_pronunciation": 0, "special_lemmas_replaced": 0}
        for lemma in words.lemmata:
            if lemma.special is not None:
                report["special_lemmas_replaced"] += 1
                continue
            prons = [p for p in lemma.phon if set(p.split()) <= allowed]
            report["pronunciations_dropped"] += len(lemma.phon) - len(prons)
            if not prons:
                report["words_without_pronunciation"] += 1
                continue
            out.add_lemma(lexicon.Lemma(orth=list(lemma.orth), phon=prons, synt=lemma.synt, eval=lemma.eval))
            report["words"] += 1
            report["pronunciations"] += len(prons)
        write_xml(self.out_bliss_lexicon.get_path(), out.to_xml())
        with open(self.out_report.get_path(), "wt") as fp:
            json.dump(report, fp, indent=2)
        print(json.dumps(report), flush=True)


def create_word_lexicon(use_eow_phonemes: bool = False) -> tk.Path:
    """The official LibriSpeech lexicon on the phoneme inventory of
    :func:`create_lexicon`, for the tree search's word decode.

    Official, not the G2P-augmented one the phoneme references use: a decoding
    vocabulary has to be the word LM's. The official lexicon's 200k words are
    exactly the vocabulary of the openslr LibriSpeech LMs; the augmented
    train-other-960 lexicon adds 14,291 training-set words the LMs lack, which
    RASR would all score with the LM's ``<UNK>`` (log10 -2.75 in tgsmall - more
    likely than most real words), offering the search 14k rare names almost for
    free."""
    from i6_experiments.common.datasets.librispeech.lexicon import get_bliss_lexicon

    if use_eow_phonemes:
        raise NotImplementedError("word lexicons with end-of-word phonemes")
    job = WordLexiconOnPhonemeInventoryJob(
        get_bliss_lexicon(use_stress_marker=False),
        create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False),
    )
    tk.register_output("lexicon/word_on_phoneme_inventory.lex.xml.gz", job.out_bliss_lexicon)
    return job.out_bliss_lexicon


# Take list of phonemes and append EOW-augmented phonemes
class AddEOWPhonemesToVocabListJob(Job):
    def __init__(self, phoneme_list_file):
        self.phoneme_list_file = phoneme_list_file
        self.out_phoneme_list = self.output_path("phonemes.txt")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        with open(self.phoneme_list_file, "r") as infile:
            lines = [line.rstrip("\n") for line in infile]

        with open(self.out_phoneme_list, "w") as outfile:
            # Write original lines
            for line in lines:
                outfile.write(line + "\n")

            # Write copied lines with # appended
            for line in lines:
                outfile.write(line + "#\n")


def create_lexicon(use_eow_phonemes: bool = False, add_unknown_phoneme: bool = True) -> tk.Path:
    phoneme_list = PipelineJob(phonetic_vocabulary_path, ["cut -f1 -d ' '", "grep -vE \"'|<SIL>\""], mini_task=True).out
    if use_eow_phonemes:
        phoneme_list = AddEOWPhonemesToVocabListJob(phoneme_list).out_phoneme_list
    lexicon_job = PhoneticLexiconFromPhonemeListJob(phoneme_list, add_unknown_phoneme=add_unknown_phoneme)
    output_name = "lexicon/phoneme.lex.xml.gz"
    if use_eow_phonemes:
        output_name = "lexicon/eow_phoneme.lex.xml.gz"
    tk.register_output(output_name, lexicon_job.out_bliss_lexicon)
    return lexicon_job.out_bliss_lexicon

def create_fb_lexicon(use_eow_phonemes: bool = False, silence_as_label: bool = False) -> tk.Path:
    # Lexicon for forward-backward search: phoneme lemmas immediately after silence
    # so their lemma IDs (1..N) match the score matrix column indices.
    # silence_as_label: silence is not marked as blank, so the search treats it as an
    # ordinary label (with num_hmm_states > 1: with all its states, like a phoneme).
    phoneme_list = PipelineJob(phonetic_vocabulary_path, ["cut -f1 -d ' '", "grep -vE \"'|<SIL>\""], mini_task=True).out
    if use_eow_phonemes:
        phoneme_list = AddEOWPhonemesToVocabListJob(phoneme_list).out_phoneme_list
    lexicon_job = PhoneticLexiconFromPhonemeListJob(
        phoneme_list, add_unknown_phoneme=False, phonemes_before_special=True,
        silence_special=None if silence_as_label else "blank",
    )
    output_name = "lexicon/fb_phoneme.lex.xml.gz"
    if use_eow_phonemes:
        output_name = "lexicon/fb_eow_phoneme.lex.xml.gz"
    if silence_as_label:
        output_name = output_name.replace(".lex.xml.gz", ".silence-as-label.lex.xml.gz")
    tk.register_output(output_name, lexicon_job.out_bliss_lexicon)
    return lexicon_job.out_bliss_lexicon

def get_lm_config(lm_path, scale=3.0, image=None) -> RasrConfig:
    """:param image: a binary image of the ARPA LM (``CreateLmImageJob``), memory-mapped and so
        shared by all processes of a decode; None leaves the config as it was."""
    config = RasrConfig()
    config.scale = scale
    if scale > 0.0:
        config.type = "ARPA"
        config.file = lm_path
        if image is not None:
            config.image = image

    return config


#: The transition scores the linear search reads (NgramLinearSearch::inferTransitionType;
#: a phoneme's inner state steps are label-to-label too), as RasrConfig attributes.
#: ``blank_to_blank_score`` (added 2026-12-18): RASR's transition scorer defaults every score it
#: is not given to 0, and the HMM tree (``hmm_tree``) scores the step between two silence states
#: as blank-to-blank - free unless set. The linear search does not read it.
TRANSITION_SCORE_KEYS = (
    "label_to_label_score", "label_loop_score", "label_to_blank_score",
    "blank_to_label_score", "blank_loop_score", "initial_label_score", "initial_blank_score",
    "blank_to_blank_score",
)

def topology_transition_scores(speech_bonus, transition_scale, silence_loop_probability,
                               silence_entry_offset=0.0, silence_start_offset=0.0):
    """RASR transition costs that decode with a 2-state training topology of the
    ``backoff_fb`` op (2026-11-17): phonemes with S = 2 tied states looping 0.5 and an
    exit bonus ``speech_bonus`` (nats after the scale), silence as the blank with 2 states
    looping ``silence_loop_probability``, entered from a phoneme's exit at
    ``silence_entry_offset`` extra nats and started with ``silence_start_offset``.

    RASR has no exit offsets, and LABEL_TO_LABEL scores both the step inside a phoneme and
    the step to the next one. So, as Daniel's training-topology decodes do, the bonus goes
    into the speech loop: ``p = sigmoid(-B / (2 ts))``, half of B on each of a phoneme's two
    leaving transitions, which shifts every frame by ``c = ts ln(2p)``. A constant per frame
    cancels only if every transition carries it, so the silence transitions get ``c`` too
    and stop being a normalized pair. A phoneme segment of L frames then scores
    ``L (ts ln 0.5 + c) + B`` and a silence segment ``(L-2)(ts ln q + c) + 2 (ts ln(1-q) + c)``
    plus its entry offset - the training weights up to ``L c``. What it cannot carry: the
    LM's own price of a ``<SIL>`` token when silence was an LM symbol in training (the blank
    is LM-free), so for those runs the entry offset stays 0.

    Returns ``{score name: cost}`` for a transition scorer at scale 1 (costs = -weights).
    """
    ts = transition_scale
    p = 1.0 / (1.0 + math.exp(speech_bonus / (2.0 * ts)))
    c = ts * math.log(2.0 * p)
    q = silence_loop_probability
    weights = {
        "label_loop_score": ts * math.log(p),
        "label_to_label_score": ts * math.log1p(-p),
        "label_to_blank_score": ts * math.log1p(-p) + silence_entry_offset,
        "blank_loop_score": ts * math.log(q) + c,
        "blank_to_blank_score": ts * math.log1p(-q) + c,
        "blank_to_label_score": ts * math.log1p(-q) + c,
        "initial_label_score": 0.0,
        "initial_blank_score": silence_start_offset,
    }
    return {name: -w + 0.0 for name, w in weights.items()}  # + 0.0: no -0.0 in the config


@dataclass(frozen=True)
class HmmTopology:
    """Left-to-right HMM of a label for the linear search of ``tools.RASR_PATH_TOPOLOGY``.

    Costs are negative log weights, ``math.inf`` = arc absent:
    ``entry[j]`` entering the label in state j, ``exit[j]`` leaving it from state j,
    ``transitions[j][k]`` state j -> state k of the same label (only k >= j; the diagonal
    holds the loops). Leaving a label and entering the next one is one transition costing
    exit + LM + entry. The costs come on top of the label scorer, so use them without a
    transition scorer."""

    entry: Tuple[float, ...]
    exit: Tuple[float, ...]
    transitions: Tuple[Tuple[float, ...], ...]

    @classmethod
    def linear(cls, num_states: int, loop: float, forward: float, exit: float) -> "HmmTopology":
        """Enter the first state, loop or move on, leave from the last state."""
        S = num_states
        return cls(
            entry=tuple(0.0 if j == 0 else math.inf for j in range(S)),
            exit=tuple(exit if j == S - 1 else math.inf for j in range(S)),
            transitions=tuple(
                tuple(loop if k == j else forward if k == j + 1 else math.inf for k in range(S)) for j in range(S)
            ),
        )

    def to_rasr(self) -> RasrConfig:
        S = len(self.entry)
        assert len(self.exit) == S and len(self.transitions) == S and all(len(r) == S for r in self.transitions)
        fmt = lambda v: " ".join("inf" if c == math.inf else repr(float(c) + 0.0) for c in v)
        config = RasrConfig()
        config.entry_scores = fmt(self.entry)
        config.exit_scores = fmt(self.exit)
        config.transition_scores = fmt(c for row in self.transitions for c in row)
        return config


def _write_search_config(search_type, lexicon_file, label_scorer_config, lm_config,
                         rasr_binary_path=None, corpus_config=None, **search) -> tk.Path:
    """The lib-rasr config of one search (after Simon Berger's setup): logging, lexicon, LM,
    a one-state acoustic model without transition costs, the label scorer and
    ``search_algorithm`` with ``search`` as its settings; None values are not written.
    The order of the settings is part of the config's hash, so keep it."""
    crp = CommonRasrParameters()
    # LibRASR has no channel manager, so crp_add_default_output's settings do not work
    logfile_name = "rasr.recog.log"
    log_config = RasrConfig()
    for channel in ("log", "warning", "error", "statistics"):
        log_config[f"*.{channel}.channel"] = logfile_name
    log_config["*.unbuffered"] = False
    log_post_config = RasrConfig()
    log_post_config["*.encoding"] = "UTF-8"
    crp.log_config = log_config  # type: ignore
    crp.log_post_config = log_post_config  # type: ignore
    crp.default_log_channel = logfile_name
    if rasr_binary_path:
        crp.set_executables(rasr_binary_path=rasr_binary_path)
    rasr_config, rasr_post_config = build_config_from_mapping(crp=crp, mapping={}, include_log_config=True)

    rasr_config.lib_rasr = RasrConfig()
    lib_rasr = rasr_config.lib_rasr  # assigning a RasrConfig copies it, so work on the stored one
    lib_rasr.lexicon = RasrConfig()
    lib_rasr.search_algorithm = RasrConfig()
    lib_rasr.search_algorithm.type = search_type
    lib_rasr.lexicon.file = lexicon_file
    lib_rasr.lm = lm_config
    lib_rasr.acoustic_model = acoustic_model_config(
        states_per_phone=1,
        tdp_transition=TdpValues(loop=0.0, forward=0.0, skip="infinity", exit=0.0),
        tdp_silence=TdpValues(loop=0.0, forward=0.0, skip="infinity", exit=0.0),
        phon_history_length=0,
        phon_future_length=0,
    )
    if corpus_config is not None:
        lib_rasr.corpus = corpus_config
    lib_rasr.label_scorer = label_scorer_config
    for name, value in search.items():
        if value is not None:
            setattr(lib_rasr.search_algorithm, name, value)
    return WriteRasrConfigJob(rasr_config, rasr_post_config).out_config


def get_label_scorer_config(emission_scale = 1.0, transition_scale = 0.5, loop_probability = 0.5, silence_loop_probability = 0.75, forbid_blank = False, label_to_blank_probability = None, score_overrides = None, transition_scores = None) -> RasrConfig:
    """:param score_overrides: ``{key: score}`` over the scores derived from the
        probabilities, keys from ``TRANSITION_SCORE_KEYS``: negative log, before the
        transition scale, and free - they need not come from one distribution. For a
        topology the probabilities cannot express, e.g. an S-state silence on RASR's
        one-state blank. None leaves the config, and every existing hash, as it was.
    :param transition_scores: ``{score name: cost}`` (e.g. from
        :func:`topology_transition_scores`) for a transition scorer at scale 1;
        replaces the loop-probability parameterization, so it excludes
        ``score_overrides``. None leaves the config unchanged."""
    if transition_scores is not None and score_overrides:
        raise ValueError("transition_scores and score_overrides are exclusive")
    config = RasrConfig()
    config.type = "combine"
    config.num_scorers = 2

    config.scorer_1 = RasrConfig()
    config.scorer_1.scale = emission_scale
    config.scorer_1.type = "no-op"

    transition_config = RasrConfig()
    transition_config.type = "transition"
    if transition_scores is not None:
        transition_config.scale = 1.0
        for name, cost in sorted(transition_scores.items()):
            setattr(transition_config, name, cost)
        config.scorer_2 = transition_config
        return config
    transition_config.scale = transition_scale

    _label_to_blank_prob = (1.0 - loop_probability) if label_to_blank_probability is None else label_to_blank_probability
    transition_config.label_to_label_score = neg_log(1.0 - loop_probability)
    transition_config.label_to_blank_score = neg_log(0.0) if forbid_blank else neg_log(_label_to_blank_prob)
    transition_config.label_loop_score = neg_log(loop_probability)

    transition_config.blank_to_label_score = neg_log(1.0 - silence_loop_probability)
    transition_config.blank_loop_score = neg_log(silence_loop_probability)

    if forbid_blank:
        # Prevent the search from consuming the very first input frame as
        # silence/blank.  Without this, the initial-blank and initial-silence
        # transitions default to 0.0 (free), so the decoder occasionally opens
        # with a [SILENCE] frame that is then silently filtered by
        # exclude_lemmata — producing a hypothesis one token shorter than the
        # reference for ~5% of utterances.
        transition_config.initial_silence_score = float("inf")
        transition_config.initial_blank_score = float("inf")

    for key, score in (score_overrides or {}).items():
        if key not in TRANSITION_SCORE_KEYS:
            raise ValueError(f"unknown transition score {key!r}; the linear search reads {TRANSITION_SCORE_KEYS}")
        setattr(transition_config, key, score)

    config.scorer_2 = transition_config

    return config

def _emission_only_scorer_config(emission_scale) -> RasrConfig:
    """Label scorer for a search whose topology carries the transition costs."""
    config = RasrConfig()
    config.type = "no-op"
    config.scale = emission_scale
    return config


def create_recog_rasr_config(
    lm_scale=3.0,
    emission_scale=1.0,
    transition_scale=None,
    loop_probability=0.1,
    silence_loop_probability=0.1,
    max_beam_size=100_000,
    score_threshold=None,
    lm_order=2,
    use_eow_phonemes=False,
    use_tree_search=False,
    use_forward_backward_search=False,
    rasr_binary_path=None,
    corpus=None,
    cheating=False,
    lm_path=None,
    forbid_blank=False,
    label_to_blank_probability=None,
    apply_sentence_end_score=False,
    num_hmm_states=1,
    tie_hmm_states=True,
    transition_score_overrides=None,
    silence_as_label=False,
    lexicon_path=None,
    num_silence_hmm_states=1,
    transition_scores=None,
    phoneme_topology=None,
    silence_topology=None,
    hmm_tree=False,
    lm_image=None,
):
    """:param hmm_tree: tree search with the HMM search tree (``num_hmm_states`` tied states per
        phoneme, ``num_silence_hmm_states`` for silence, silence only between words) instead of
        the CTC tree; needs ``tools.RASR_PATH_HMM_STATES`` (build of 2026-12-18). False keeps
        every existing config and hash.
    :param phoneme_topology: general left-to-right topology of every phoneme
        (:class:`HmmTopology`, costs already scaled), linear search with silence as
        the blank only; needs ``tools.RASR_PATH_TOPOLOGY``. The label scorer then only scores
        emissions (no transition scorer), the topology carries all transition costs.
    :param silence_topology: the same for silence; both must be given together.
    :param num_hmm_states: left-to-right HMM states per phoneme, each looping with
        ``loop_probability``. Linear and forward-backward search; needs
        ``tools.RASR_PATH_HMM_STATES`` (decoding) or
        ``tools.RASR_PATH_FORWARD_BACKWARD_HMM_STATES`` (training) as the RASR path.
    :param tie_hmm_states: False for a model with one score column per state
        (``label * num_hmm_states + state``) instead of one per label.
    :param transition_score_overrides: raw transition scores over the derived ones,
        :func:`get_label_scorer_config`'s ``score_overrides``.
    :param silence_as_label: forward-backward search only. Silence is not the search's blank
        but an ordinary label, with its loop probability, the label transition scores and
        (with ``num_hmm_states``) all states, as the ``backoff_fb`` op models it.
        ``silence_loop_probability`` then has no effect.
    :param lexicon_path: tree search only: the lexicon to search with instead of
        :func:`create_lexicon`'s phonemes - a word lexicon from
        :func:`create_word_lexicon` for a word-level decode (with a word LM as
        ``lm_path``). None keeps every existing config and hash.
    :param lm_image: a binary image of the LM at ``lm_path`` (:func:`get_lm_config`), for an LM too
        big to be loaded by every worker. None keeps every existing config and hash."""
    if apply_sentence_end_score and use_tree_search:
        raise ValueError("the tree search always applies the sentence-end score")
    if hmm_tree and not use_tree_search:
        raise ValueError("hmm_tree is a tree search option")
    if not tie_hmm_states and use_tree_search:
        raise ValueError("tie_hmm_states=False is not implemented in the tree search")
    if num_hmm_states != 1 and use_tree_search and not hmm_tree:
        raise ValueError("num_hmm_states in the tree search needs hmm_tree")
    if silence_as_label and not use_forward_backward_search:
        raise ValueError("silence_as_label is a forward-backward search option")
    # num_silence_hmm_states: states of silence as the blank label, linear search and HMM
    # tree only (RASR_PATH_HMM_STATES).
    if num_silence_hmm_states != 1 and ((use_tree_search and not hmm_tree) or use_forward_backward_search):
        raise ValueError("num_silence_hmm_states is implemented for the linear search with "
                         "silence as blank only")
    if transition_scores is not None and use_forward_backward_search:
        raise ValueError("transition_scores is wired up for the linear and tree searches only")
    use_topology = phoneme_topology is not None or silence_topology is not None
    if use_topology and (phoneme_topology is None or silence_topology is None):
        raise ValueError("phoneme_topology and silence_topology go together")
    if use_topology and (use_tree_search or use_forward_backward_search
                         or transition_scores is not None or transition_score_overrides
                         or num_hmm_states != 1 or num_silence_hmm_states != 1):
        raise ValueError("topologies: linear search with silence as blank, without "
                         "transition_scores, transition_score_overrides and "
                         "num_(silence_)hmm_states")
    if lexicon_path is not None and not use_tree_search:
        raise ValueError("lexicon_path is a tree search option (the word-level decode)")
    if transition_scale is None:
        transition_scale = lm_scale

    if lm_path is None:
        # The default is this setup's own count LM, picked by order. An explicit
        # path overrides it wholesale - which is how a differently *trained* LM
        # (a neural one distilled to ARPA, say) gets used without pretending it
        # has an "order" in the same sense. lm_order still names the file when
        # no override is given, so every existing call is unaffected.
        if use_eow_phonemes:
            lm_path = phonetic_eow_lm_dict[lm_order]
        else:
            lm_path = phonetic_lm_dict[lm_order]

    lm_config=get_lm_config(lm_path, lm_scale, **({} if lm_image is None else {"image": lm_image}))
    if cheating:
        assert corpus is not None
        lm_config = RasrConfig()
        lm_config.type = "cheating-segment"

    corpus_config = None
    if corpus is not None:
        corpus_config = RasrConfig()
        corpus_config.file = corpus

    if use_topology:
        label_scorer_config = _emission_only_scorer_config(emission_scale)
    else:
        label_scorer_config = get_label_scorer_config(
            emission_scale=emission_scale,
            transition_scale=transition_scale,
            loop_probability=loop_probability,
            silence_loop_probability=silence_loop_probability,
            forbid_blank=forbid_blank,
            label_to_blank_probability=label_to_blank_probability,
            score_overrides=transition_score_overrides,
            transition_scores=transition_scores,
        )
    # A setting only written when it differs from RASR's default is passed as None
    # otherwise, so existing configs keep their hashes (as does the order).
    if use_tree_search:
        # score_threshold is not used by the tree search
        if hmm_tree:
            tree = dict(tree_builder_type="hmm", num_hmm_states=num_hmm_states,
                        num_silence_hmm_states=num_silence_hmm_states, hmm_transitions=True)
        else:
            tree = dict(tree_builder_type="ctc")
        return _write_search_config(
            "tree-timesync-beam-search",
            lexicon_path if lexicon_path is not None else create_lexicon(use_eow_phonemes, add_unknown_phoneme=False),
            label_scorer_config, lm_config, rasr_binary_path,
            **tree, max_beam_size=max_beam_size, intermediate_score_threshold=18.0,
            blank_label_index=0, collapse_repeated_labels=True,
            force_blank_between_repeated_labels=False, sentence_end_fall_back=False,
            log_stepwise_statistics=False,
        )
    if use_forward_backward_search:
        # the cheating-segment LM and the LM image are only wired up for the
        # linear/tree searches, so forward-backward always uses the plain n-gram LM
        return _write_search_config(
            "forward-backward",
            create_fb_lexicon(use_eow_phonemes, silence_as_label=silence_as_label),
            label_scorer_config, get_lm_config(lm_path, lm_scale), rasr_binary_path,
            apply_sentence_end_score=True if apply_sentence_end_score else None,
            num_hmm_states=num_hmm_states if num_hmm_states != 1 else None,
            tie_hmm_states=False if not tie_hmm_states else None,
            max_beam_size=max_beam_size, score_threshold=score_threshold,
            collapse_repeated_labels=True, log_statistics=False, log_stepwise_statistics=False,
            blank_label_index=None if silence_as_label else 0,
        )
    return _write_search_config(
        "ngram-linear-search",
        create_lexicon(use_eow_phonemes, add_unknown_phoneme=False),
        label_scorer_config, lm_config, rasr_binary_path, corpus_config,
        max_beam_size=max_beam_size, score_threshold=score_threshold, blank_label_index=0,
        num_hmm_states=num_hmm_states if num_hmm_states != 1 else None,
        tie_hmm_states=False if not tie_hmm_states else None,
        num_silence_hmm_states=num_silence_hmm_states if num_silence_hmm_states != 1 else None,
        phoneme_topology=phoneme_topology.to_rasr() if phoneme_topology is not None else None,
        silence_topology=silence_topology.to_rasr() if silence_topology is not None else None,
        apply_sentence_end_score=True if apply_sentence_end_score else None,
        collapse_repeated_labels=True, log_statistics=False, log_stepwise_statistics=False,
    )
