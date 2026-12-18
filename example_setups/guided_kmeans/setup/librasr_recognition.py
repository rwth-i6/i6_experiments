from sisyphus import tk, Job, Task

from dataclasses import dataclass, asdict
import math

from i6_core.rasr import RasrConfig, WriteRasrConfigJob
from i6_core.am.config import acoustic_model_config
from i6_core.util import uopen, write_xml
from i6_core.text import PipelineJob
from i6_core.lib import lexicon

from .external.recog_rasr_config import get_tree_timesync_recog_config, get_linear_search_recog_config, get_forward_backward_recog_config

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


def get_acoustic_model_config() -> RasrConfig:
    return acoustic_model_config(
        states_per_phone=1,
    )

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

def get_lm_config(lm_path, scale=3.0) -> RasrConfig:
    config = RasrConfig()
    config.scale = scale
    if scale > 0.0:
        config.type = "ARPA"
        config.file = lm_path

    return config


def get_cheating_lm_config() -> RasrConfig:
    config = RasrConfig()
    # config.scale = scale
    config.type = "cheating-segment"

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


def get_lexicon_config() -> RasrConfig:
    return RasrConfig()

@dataclass
class RecogConfig:
    lm_scale: float = 3.0
    emission_scale: float = 1.0
    transition_scale: float | None = None
    loop_probability: float = 0.1
    silence_loop_probability: float = 0.1
    max_beam_size: int = 100_000
    lm_path: str | tk.Path | None = None
    # Alternative duration parameterisation: set loop_log_odds = β to use
    # transition_scale=1 with loop_probability = sigmoid(β).  Mutually
    # exclusive with setting transition_scale / loop_probability explicitly.
    loop_log_odds: float | None = None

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
    loop_log_odds=None,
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
):
    """:param hmm_tree: tree search with the HMM search tree (``num_hmm_states`` tied states per
        phoneme, ``num_silence_hmm_states`` for silence, silence only between words) instead of
        the CTC tree; needs ``tools.RASR_PATH_HMM_STATES`` (build of 2026-12-18). False keeps
        every existing config and hash.
    :param phoneme_topology: general left-to-right topology of every phoneme
        (``recog_rasr_config.HmmTopology``, costs already scaled), linear search with silence as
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
    :param silence_as_label: forward-backward and linear search. Silence is not the search's
        blank but an ordinary label, with its loop probability, the label transition scores,
        its LM token ``<SIL>`` and (with ``num_hmm_states``) all states, as the ``backoff_fb``
        op models it. ``silence_loop_probability`` then has no effect. In the linear search it
        needs ``tools.RASR_PATH_HMM_STATES``, which runs without a blank.
    :param lexicon_path: tree search only: the lexicon to search with instead of
        :func:`create_lexicon`'s phonemes - a word lexicon from
        :func:`create_word_lexicon` for a word-level decode (with a word LM as
        ``lm_path``). None keeps every existing config and hash."""
    if apply_sentence_end_score and use_tree_search:
        raise ValueError("the tree search always applies the sentence-end score")
    if hmm_tree and not use_tree_search:
        raise ValueError("hmm_tree is a tree search option")
    if not tie_hmm_states and use_tree_search:
        raise ValueError("tie_hmm_states=False is not implemented in the tree search")
    if num_hmm_states != 1 and use_tree_search and not hmm_tree:
        raise ValueError("num_hmm_states in the tree search needs hmm_tree")
    if silence_as_label and use_tree_search:
        raise ValueError("silence_as_label is not implemented in the tree search")
    # num_silence_hmm_states: states of silence as the blank label, linear search only so
    # far (RASR_PATH_HMM_STATES built 2026-11-17); with silence as a label it would be
    # ignored, silence then having num_hmm_states like every phoneme.
    if num_silence_hmm_states != 1 and ((use_tree_search and not hmm_tree) or use_forward_backward_search
                                        or silence_as_label):
        raise ValueError("num_silence_hmm_states is implemented for the linear search with "
                         "silence as blank only")
    if transition_scores is not None and (use_tree_search or use_forward_backward_search):
        raise ValueError("transition_scores is wired up for the linear search only")
    use_topology = phoneme_topology is not None or silence_topology is not None
    if use_topology and (phoneme_topology is None or silence_topology is None):
        raise ValueError("phoneme_topology and silence_topology go together")
    if use_topology and (use_tree_search or use_forward_backward_search or silence_as_label
                         or transition_scores is not None or transition_score_overrides
                         or num_hmm_states != 1 or num_silence_hmm_states != 1):
        raise ValueError("topologies: linear search with silence as blank, without "
                         "transition_scores, transition_score_overrides and "
                         "num_(silence_)hmm_states")
    if lexicon_path is not None and not use_tree_search:
        raise ValueError("lexicon_path is a tree search option (the word-level decode)")
    if loop_log_odds is not None:
        if transition_scale is not None:
            raise ValueError(
                "loop_log_odds and transition_scale are mutually exclusive: "
                "loop_log_odds fixes transition_scale=1 and derives loop_probability "
                "from the log-odds. Remove one of the two."
            )
        p = 1.0 / (1.0 + math.exp(-loop_log_odds))
        loop_probability = p
        silence_loop_probability = p
        transition_scale = 1.0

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

    lm_config=get_lm_config(lm_path, lm_scale)
    if cheating:
        assert corpus is not None
        lm_config = RasrConfig()
        lm_config.type = "cheating-segment"

    corpus_config = None
    if corpus is not None:
        corpus_config = RasrConfig()
        corpus_config.file = corpus

    if use_tree_search:
        recog_config = get_tree_timesync_recog_config(
            lexicon_file=(lexicon_path if lexicon_path is not None
                          else create_lexicon(use_eow_phonemes, add_unknown_phoneme=False)),
            collapse_repeated_labels=True,
            label_scorer_config=get_label_scorer_config(
                emission_scale=emission_scale,
                transition_scale=transition_scale,
                loop_probability=loop_probability,
                silence_loop_probability=silence_loop_probability,
                forbid_blank=forbid_blank,
                label_to_blank_probability=label_to_blank_probability,
                score_overrides=transition_score_overrides,
            ),
            lm_config=lm_config,
            blank_index=0,
            max_beam_size=max_beam_size,
            intermediate_max_beam_size=None,
            score_threshold=None,
            word_end_score_threshold=None,
            max_word_end_beam_size=None,
            sentence_end_fallback=False,
            log_stepwise_statistics=False,
            rasr_binary_path=rasr_binary_path,
            **({} if not hmm_tree else {"num_hmm_states": num_hmm_states,
                                        "num_silence_hmm_states": num_silence_hmm_states}),
        )
    elif use_forward_backward_search:
        recog_config = get_forward_backward_recog_config(
            lexicon_file=create_fb_lexicon(use_eow_phonemes, silence_as_label=silence_as_label),
            collapse_repeated_labels=True,
            label_scorer_config=get_label_scorer_config(
                emission_scale=emission_scale,
                transition_scale=transition_scale,
                loop_probability=loop_probability,
                silence_loop_probability=silence_loop_probability,
                forbid_blank=forbid_blank,
                label_to_blank_probability=label_to_blank_probability,
                score_overrides=transition_score_overrides,
            ),
            # the cheating-segment LM is only wired up for the linear/tree
            # searches, so forward-backward always uses the n-gram LM
            lm_config=get_lm_config(lm_path, lm_scale),
            blank_index=None if silence_as_label else 0,
            max_beam_size=max_beam_size,
            score_threshold=score_threshold,
            log_statistics=False,
            log_stepwise_statistics=False,
            rasr_binary_path=rasr_binary_path,
            apply_sentence_end_score=apply_sentence_end_score,
            num_hmm_states=num_hmm_states,
            tie_hmm_states=tie_hmm_states,
        )
    else:
        recog_config = get_linear_search_recog_config(
            # Silence as a label: the training search's lexicon, so decoding sees the topology
            # it trained with. The linear search takes its labels from the phonemes' state
            # tying, not the lemma order, so the two lexicons label alike.
            lexicon_file=(create_fb_lexicon(use_eow_phonemes, silence_as_label=True) if silence_as_label
                          else create_lexicon(use_eow_phonemes, add_unknown_phoneme=False)),
            collapse_repeated_labels=True,
            label_scorer_config=_emission_only_scorer_config(emission_scale) if use_topology else get_label_scorer_config(
                emission_scale=emission_scale,
                transition_scale=transition_scale,
                loop_probability=loop_probability,
                silence_loop_probability=silence_loop_probability,
                forbid_blank=forbid_blank,
                label_to_blank_probability=label_to_blank_probability,
                score_overrides=transition_score_overrides,
                **({} if transition_scores is None else {"transition_scores": transition_scores}),
            ),
            lm_config=lm_config,
            blank_index=None if silence_as_label else 0,
            max_beam_size=max_beam_size,
            score_threshold=score_threshold,
            log_statistics=False,
            log_stepwise_statistics=False,
            rasr_binary_path=rasr_binary_path,
            corpus_config=corpus_config,
            num_hmm_states=num_hmm_states,
            tie_hmm_states=tie_hmm_states,
            num_silence_hmm_states=num_silence_hmm_states,
            **({} if not use_topology else {"phoneme_topology": phoneme_topology,
                                            "silence_topology": silence_topology}),
            **({} if not apply_sentence_end_score else {"apply_sentence_end_score": True}),
        )
    return recog_config

def create_rasr_config(recog_config: RecogConfig):
    return create_recog_rasr_config(
        **asdict(recog_config)
    )

def create_recog_rasr_file(
    lm_scale=3.0,
    emission_scale=1.0,
    transition_scale=None,
    loop_probability=0.1,
):
    recog_config = create_recog_rasr_config(
        lm_scale=lm_scale,
        emission_scale=emission_scale,
        transition_scale=transition_scale,
        loop_probability=loop_probability,
    )
    write_job = WriteRasrConfigJob(recog_config, post_config=RasrConfig())
    return write_job.out_config

def py():
    config = create_recog_rasr_config()
    tk.register_output("config/librasr_recognition.config", config)
