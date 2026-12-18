"""
This python module is fully copied from Simon Berger's setup.
"""
__all__ = [
    "get_no_op_label_scorer_config",
    "get_combine_label_scorer_config",
    "get_tree_timesync_recog_config",
    "get_forward_backward_recog_config",
]

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from i6_core.am.config import TdpValues, acoustic_model_config
from i6_core.rasr.config import RasrConfig, WriteRasrConfigJob, build_config_from_mapping
from i6_core.rasr.crp import CommonRasrParameters
from sisyphus import tk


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


def get_no_op_label_scorer_config() -> RasrConfig:
    config = RasrConfig()
    config.type = "no-op"

    return config


def get_combine_label_scorer_config(sub_scorers: List[Tuple[RasrConfig, float]]) -> RasrConfig:
    rasr_config = RasrConfig()
    rasr_config.type = "combine"
    rasr_config.num_scorers = len(sub_scorers)

    for i, (sub_scorer, scale) in enumerate(sub_scorers, start=1):
        rasr_config[f"scorer-{i}"] = sub_scorer
        rasr_config[f"scorer-{i}.scale"] = scale

    return rasr_config

def _get_base_lib_rasr_config(
    lexicon_file: tk.Path,
    search_algorithm_type: str,
    label_scorer_config: Optional[RasrConfig],
    am_config: Optional[RasrConfig],
    lm_config: Optional[RasrConfig],
    logfile_suffix: str,
    rasr_binary_path: tk.Path | None,
    corpus_config: Optional[RasrConfig] = None,
) -> Tuple[RasrConfig, RasrConfig]:
    crp = CommonRasrParameters()

    # LibRASR does not have a channel manager so the settings from `crp_add_default_output` don't work
    logfile_name = f"rasr.{logfile_suffix}.log"

    log_config = RasrConfig()
    log_config["*.log.channel"] = logfile_name
    log_config["*.warning.channel"] = logfile_name
    log_config["*.error.channel"] = logfile_name
    log_config["*.statistics.channel"] = logfile_name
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

    rasr_config.lib_rasr.lexicon = RasrConfig()

    rasr_config.lib_rasr.search_algorithm = RasrConfig()
    rasr_config.lib_rasr.search_algorithm.type = search_algorithm_type

    rasr_config.lib_rasr.lexicon.file = lexicon_file

    if lm_config is not None:
        rasr_config.lib_rasr.lm = lm_config
    else:
        rasr_config.lib_rasr.lm = RasrConfig()
        rasr_config.lib_rasr.lm.scale = 0.0

    if am_config is None:
        am_config = acoustic_model_config(
            states_per_phone=1,
            tdp_transition=TdpValues(loop=0.0, forward=0.0, skip="infinity", exit=0.0),
            tdp_silence=TdpValues(loop=0.0, forward=0.0, skip="infinity", exit=0.0),
            phon_history_length=0,
            phon_future_length=0,
        )
    rasr_config.lib_rasr.acoustic_model = am_config

    if corpus_config is not None:
        rasr_config.lib_rasr.corpus = corpus_config

    if label_scorer_config is not None:
        rasr_config.lib_rasr.label_scorer = label_scorer_config
    else:
        rasr_config.lib_rasr.label_scorer = get_no_op_label_scorer_config()

    return rasr_config, rasr_post_config


def get_tree_timesync_recog_config(
    lexicon_file: tk.Path,
    collapse_repeated_labels: bool,
    force_black_between_repeated_labels: bool = False,
    label_scorer_config: Optional[RasrConfig] = None,
    am_config: Optional[RasrConfig] = None,
    lm_config: Optional[RasrConfig] = None,
    corpus_config: Optional[RasrConfig] = None,
    blank_index: Optional[int] = None,
    max_beam_size: int = 1024,
    max_word_end_beam_size: Optional[int] = None,
    intermediate_max_beam_size: Optional[int] = 1024,
    score_threshold: Optional[float] = 18.0,
    word_end_score_threshold: Optional[float] = None,
    intermediate_score_threshold: Optional[float] = 18.0,
    sentence_end_fallback: bool = True,
    maximum_stable_delay: Optional[int] = None,
    log_stepwise_statistics: bool = True,
    logfile_suffix: str = "recog",
    rasr_binary_path: tk.Path | None = None,
    num_hmm_states: Optional[int] = None,
    num_silence_hmm_states: Optional[int] = None,
) -> tk.Path:
    """:param num_hmm_states: HMM search tree instead of the CTC one: left-to-right tied states per
        phoneme, each looping (label-loop score) or moving on (label-to-label score), silence (the
        blank lemma) only between words. Needs ``tools.RASR_PATH_HMM_STATES`` (build of 2026-12-18).
    :param num_silence_hmm_states: the same for silence (blank-loop / blank-to-blank scores).
    Both go together; None writes nothing, so every existing config keeps its hash."""
    if (num_hmm_states is None) != (num_silence_hmm_states is None):
        raise ValueError("num_hmm_states and num_silence_hmm_states go together")
    rasr_config, rasr_post_config = _get_base_lib_rasr_config(
        lexicon_file=lexicon_file,
        search_algorithm_type="tree-timesync-beam-search",
        label_scorer_config=label_scorer_config,
        am_config=am_config,
        lm_config=lm_config,
        logfile_suffix=logfile_suffix,
        rasr_binary_path=rasr_binary_path,
        corpus_config=corpus_config
    )

    if num_hmm_states is not None:
        if not collapse_repeated_labels:
            raise ValueError("the HMM tree needs collapse_repeated_labels for its loops")
        rasr_config.lib_rasr.search_algorithm.tree_builder_type = "hmm"
        rasr_config.lib_rasr.search_algorithm.num_hmm_states = num_hmm_states
        rasr_config.lib_rasr.search_algorithm.num_silence_hmm_states = num_silence_hmm_states
        rasr_config.lib_rasr.search_algorithm.hmm_transitions = True
    elif collapse_repeated_labels:
        rasr_config.lib_rasr.search_algorithm.tree_builder_type = "ctc"
    else:
        rasr_config.lib_rasr.search_algorithm.tree_builder_type = "rna"

    rasr_config.lib_rasr.search_algorithm.max_beam_size = max_beam_size
    if max_word_end_beam_size is not None:
        rasr_config.lib_rasr.search_algorithm.max_word_end_beam_size = max_word_end_beam_size
    if intermediate_max_beam_size is not None:
        rasr_config.lib_rasr.search_algorithm.intermediate_max_beam_size = intermediate_max_beam_size
    if score_threshold is not None:
        rasr_config.lib_rasr.search_algorithm.score_threshold = score_threshold
    if word_end_score_threshold is not None:
        rasr_config.lib_rasr.search_algorithm.word_end_score_threshold = word_end_score_threshold
    if intermediate_score_threshold is not None:
        rasr_config.lib_rasr.search_algorithm.intermediate_score_threshold = intermediate_score_threshold
    if blank_index is not None:
        rasr_config.lib_rasr.search_algorithm.blank_label_index = blank_index
    rasr_config.lib_rasr.search_algorithm.collapse_repeated_labels = collapse_repeated_labels
    rasr_config.lib_rasr.search_algorithm.force_blank_between_repeated_labels = force_black_between_repeated_labels
    rasr_config.lib_rasr.search_algorithm.sentence_end_fall_back = sentence_end_fallback
    rasr_config.lib_rasr.search_algorithm.log_stepwise_statistics = log_stepwise_statistics
    if maximum_stable_delay is not None:
        rasr_config.lib_rasr.search_algorithm.maximum_stable_delay = maximum_stable_delay

    recog_rasr_config_path = WriteRasrConfigJob(rasr_config, rasr_post_config).out_config
    return recog_rasr_config_path


def get_linear_search_recog_config(
    lexicon_file: tk.Path,
    collapse_repeated_labels: bool,
    label_scorer_config: Optional[RasrConfig] = None,
    am_config: Optional[RasrConfig] = None,
    lm_config: Optional[RasrConfig] = None,
    blank_index: Optional[int] = None,
    max_beam_size: int = 100_000,
    score_threshold: Optional[float] = None,
    log_statistics: bool = True,
    log_stepwise_statistics: bool = True,
    logfile_suffix: str = "recog",
    rasr_binary_path: tk.Path | None = None,
    corpus_config: Optional[RasrConfig] = None,
    num_hmm_states: int = 1,
    tie_hmm_states: bool = True,
    num_silence_hmm_states: int = 1,
    phoneme_topology: Optional[HmmTopology] = None,
    silence_topology: Optional[HmmTopology] = None,
    apply_sentence_end_score: bool = False,
) -> tk.Path:
    """:param apply_sentence_end_score: add the LM sentence-end score to every final
    hypothesis, as the tree search always does; needs ``tools.RASR_PATH_HMM_STATES``
    (build of 2026-12-18). Only written when True.
    :param phoneme_topology: general left-to-right topology of every phoneme, see
    :class:`HmmTopology`; needs ``tools.RASR_PATH_TOPOLOGY``. Replaces ``num_hmm_states``.
    :param silence_topology: the same for silence (the blank label); replaces
    ``num_silence_hmm_states``. Each is only written to the config when given.
    :param num_hmm_states: left-to-right HMM states per phoneme. Needs the
    HMM-states build (tools.RASR_PATH_HMM_STATES); only written to the config
    when above 1, so configs without it are unchanged.
    :param tie_hmm_states: False gives every state its own score column,
    ``label * num_hmm_states + state``; only written when False.
    :param num_silence_hmm_states: left-to-right states of silence (the blank label),
    independent of ``num_hmm_states``; the build of 2026-11-17 (``num-silence-hmm-states``).
    Only written when above 1."""
    rasr_config, rasr_post_config = _get_base_lib_rasr_config(
        lexicon_file=lexicon_file,
        search_algorithm_type="ngram-linear-search",
        label_scorer_config=label_scorer_config,
        am_config=am_config,
        lm_config=lm_config,
        logfile_suffix=logfile_suffix,
        rasr_binary_path=rasr_binary_path,
        corpus_config=corpus_config
    )

    if max_beam_size is not None:
        rasr_config.lib_rasr.search_algorithm.max_beam_size = max_beam_size
    if score_threshold is not None:
        rasr_config.lib_rasr.search_algorithm.score_threshold = score_threshold
    if blank_index is not None:
        rasr_config.lib_rasr.search_algorithm.blank_label_index = blank_index
    if num_hmm_states != 1:
        rasr_config.lib_rasr.search_algorithm.num_hmm_states = num_hmm_states
    if not tie_hmm_states:
        rasr_config.lib_rasr.search_algorithm.tie_hmm_states = False
    if num_silence_hmm_states != 1:
        rasr_config.lib_rasr.search_algorithm.num_silence_hmm_states = num_silence_hmm_states
    if phoneme_topology is not None:
        rasr_config.lib_rasr.search_algorithm.phoneme_topology = phoneme_topology.to_rasr()
    if silence_topology is not None:
        rasr_config.lib_rasr.search_algorithm.silence_topology = silence_topology.to_rasr()
    if apply_sentence_end_score:
        rasr_config.lib_rasr.search_algorithm.apply_sentence_end_score = True

    rasr_config.lib_rasr.search_algorithm.collapse_repeated_labels = collapse_repeated_labels
    rasr_config.lib_rasr.search_algorithm.log_statistics = log_statistics
    rasr_config.lib_rasr.search_algorithm.log_stepwise_statistics = log_stepwise_statistics

    recog_rasr_config_path = WriteRasrConfigJob(rasr_config, rasr_post_config).out_config
    return recog_rasr_config_path


def get_forward_backward_recog_config(
    lexicon_file: tk.Path,
    collapse_repeated_labels: bool,
    label_scorer_config: Optional[RasrConfig] = None,
    am_config: Optional[RasrConfig] = None,
    lm_config: Optional[RasrConfig] = None,
    blank_index: Optional[int] = None,
    max_beam_size: int = 100_000,
    score_threshold: Optional[float] = None,
    log_statistics: bool = False,
    log_stepwise_statistics: bool = False,
    logfile_suffix: str = "recog",
    rasr_binary_path: tk.Path | None = None,
    apply_sentence_end_score: bool = False,
    num_hmm_states: int = 1,
    tie_hmm_states: bool = True,
) -> tk.Path:
    """:param apply_sentence_end_score: add the LM sentence-end score to every final
    state. Needs the memory-efficient forward-backward build; only written to the
    config when set, so configs without it are unchanged.
    :param num_hmm_states: left-to-right HMM states per phoneme. Needs the
    HMM-states forward-backward build (tools.RASR_PATH_FORWARD_BACKWARD_HMM_STATES);
    only written to the config when above 1.
    :param tie_hmm_states: False gives every state its own score column,
    ``label * num_hmm_states + state``, and the gammas one column per state as
    well; only written when False."""
    crp = CommonRasrParameters()
    logfile_name = f"rasr.{logfile_suffix}.log"

    log_config = RasrConfig()
    log_config["*.log.channel"] = logfile_name
    log_config["*.warning.channel"] = logfile_name
    log_config["*.error.channel"] = logfile_name
    log_config["*.statistics.channel"] = logfile_name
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
    rasr_config.lib_rasr.lexicon = RasrConfig()
    rasr_config.lib_rasr.search_algorithm = RasrConfig()
    rasr_config.lib_rasr.search_algorithm.type = "forward-backward"
    if apply_sentence_end_score:
        rasr_config.lib_rasr.search_algorithm.apply_sentence_end_score = True
    if num_hmm_states != 1:
        rasr_config.lib_rasr.search_algorithm.num_hmm_states = num_hmm_states
    if not tie_hmm_states:
        rasr_config.lib_rasr.search_algorithm.tie_hmm_states = False

    rasr_config.lib_rasr.lexicon.file = lexicon_file

    if lm_config is not None:
        rasr_config.lib_rasr.lm = lm_config
    else:
        rasr_config.lib_rasr.lm = RasrConfig()
        rasr_config.lib_rasr.lm.scale = 0.0

    if am_config is None:
        am_config = acoustic_model_config(
            states_per_phone=1,
            tdp_transition=TdpValues(loop=0.0, forward=0.0, skip="infinity", exit=0.0),
            tdp_silence=TdpValues(loop=0.0, forward=0.0, skip="infinity", exit=0.0),
            phon_history_length=0,
            phon_future_length=0,
        )
    rasr_config.lib_rasr.acoustic_model = am_config

    if max_beam_size is not None:
        rasr_config.lib_rasr.search_algorithm.max_beam_size = max_beam_size
    if score_threshold is not None:
        rasr_config.lib_rasr.search_algorithm.score_threshold = score_threshold

    rasr_config.lib_rasr.search_algorithm.collapse_repeated_labels = collapse_repeated_labels
    rasr_config.lib_rasr.search_algorithm.log_statistics = log_statistics
    rasr_config.lib_rasr.search_algorithm.log_stepwise_statistics = log_stepwise_statistics

    if blank_index is not None:
        rasr_config.lib_rasr.search_algorithm.blank_label_index = blank_index

    if label_scorer_config is not None:
        rasr_config.lib_rasr.label_scorer = label_scorer_config
    else:
        rasr_config.lib_rasr.label_scorer = get_no_op_label_scorer_config()

    recog_rasr_config_path = WriteRasrConfigJob(rasr_config, rasr_post_config).out_config
    return recog_rasr_config_path