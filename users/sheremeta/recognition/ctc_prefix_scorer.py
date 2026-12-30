from dataclasses import dataclass
from typing import Sequence

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.graph_step import assign
from i6_experiments.users.sheremeta.recognition.search import log_cumsum_exp


@dataclass(frozen=True)
class CtcState:
    """
    The tensors from which :class:`CtcPrefixScorer` computes the CTC scores of every hypothesis.

    The dim ``num_frames`` goes over the numbers of encoder frames from 0 to the length of the longest utterance. The
    entry for n is computed from the first n frames.

    :param ends_in_label: [..., hyps, num_frames] the log of the summed probabilities of all CTC alignments that have
        the output labels of the hypothesis and end in an output label
    :param ends_in_blank: [..., hyps, num_frames] the same for the CTC alignments that end in the blank
    :param scores: [..., hyps, num_frames] the CTC prefix score
    :param last_label: [..., hyps] the last output label. It is the blank of the CTC head if there is none.
    """

    ends_in_label: Tensor
    ends_in_blank: Tensor
    scores: Tensor
    last_label: Tensor

    def select(self, slots: Tensor) -> "CtcState":
        """
        :param slots: [..., new hyps] the slot that every new hypothesis comes from with the slots as sparse dim
        :return: the state of the new hypotheses
        """
        return CtcState(**{name: rf.gather(tensor, indices=slots) for name, tensor in vars(self).items()})

    def assign(self, source: "CtcState", *, slots: Tensor) -> None:
        """
        Updates some slots in place.

        :param source: the state of the hypotheses that go into these slots
        :param slots: [hyps] the slot of every hypothesis of the source with the slots as sparse dim. The slots are the
            same for all utterances and no slot comes twice.
        """
        for name, tensor in vars(self).items():
            assign(tensor, getattr(source, name), indices=slots)


class CtcPrefixScorer:
    """
    Computes the CTC scores of the hypotheses in a search.

    The CTC prefix score of an output label sequence is the logarithm of the summed probabilities of all CTC alignments
    whose output labels begin with this sequence. The scorer computes it over the first n encoder frames for every n.
    The CTC posterior counts only the CTC alignments of all frames that have exactly these output labels.

    The scores of an extension need only the state of its parent. The state of the extension itself is computed for the
    extensions that the search keeps.
    """

    def __init__(self, log_probs: Tensor, *, time_dim: Dim, blank_id: int):
        """
        :param log_probs: [batch..., time, vocab] the log probabilities of the CTC head in float32. The feature dim is
            its vocabulary. An output label has the same id there as in the search. The frames can be packed.
        :param time_dim: the encoder frames
        :param blank_id: the blank of the CTC head. No output label has this id.
        """
        vocab_dim = log_probs.feature_dim
        assert vocab_dim is not None, f"{log_probs} has no feature dim"

        device = log_probs.device
        self.blank_id = blank_id
        self.vocab_dim = vocab_dim
        self.lengths = time_dim.get_size_tensor(device=device)
        self.num_frames_dim = Dim(int(time_dim.get_dim_value()) + 1, name="num_frames")

        # entry n of the log probabilities is for the n-th frame
        # entry 0 and the entries after the last frame of an utterance allow only the blank and give it probability 1
        counts = rf.range_over_dim(self.num_frames_dim, device=device)
        frames = rf.clip_by_value(counts - 1, clip_value_min=0)
        frames = rf.expand_dims(frames, log_probs.remaining_dims([time_dim, vocab_dim]))
        of_frames = rf.gather(log_probs, indices=frames, axis=time_dim, clip_to_valid=True)
        is_frame = rf.logical_and(rf.compare_bc(self.lengths, ">=", counts), rf.compare(counts, ">", 0))
        is_blank = rf.compare(rf.range_over_dim(vocab_dim, device=device), "==", blank_id)
        self.log_probs = rf.where(is_frame, of_frames, rf.where(is_blank, 0.0, float("-inf")))
        self.blank_log_probs = rf.gather(self.log_probs, indices=blank_id, axis=vocab_dim)

    def start(self, hyps_dims: Sequence[Dim]) -> CtcState:
        """
        :param hyps_dims: the dims of the utterances and the hypotheses
        :return: the state of hypotheses without output labels with tensors that the search can update in place
        """
        dims, device = [*hyps_dims, self.num_frames_dim], self.log_probs.device
        ends_in_blank = rf.zeros(dims, dtype="float32", device=device)
        assign(ends_in_blank, rf.cumsum(self.blank_log_probs, spatial_dim=self.num_frames_dim))

        return CtcState(
            ends_in_label=rf.full(dims=dims, fill_value=float("-inf"), dtype="float32", device=device),
            ends_in_blank=ends_in_blank,
            scores=rf.zeros(dims, dtype="float32", device=device),
            last_label=rf.full(dims=hyps_dims, fill_value=self.blank_id, dtype="int32", device=device),
        )

    def scores(self, state: CtcState, num_frames: Tensor) -> Tensor:
        """
        :param state: the state of the hypotheses
        :param num_frames: [batch...] the number n of frames
        :return: [..., hyps] the CTC prefix scores over the first n frames
        """
        return rf.gather(state.scores, indices=num_frames, axis=self.num_frames_dim)

    def log_posteriors(self, state: CtcState) -> Tensor:
        """
        :param state: the state of the hypotheses
        :return: [..., hyps] the logarithms of the CTC posteriors
        """
        assert self.num_frames_dim.dimension is not None

        last = self.num_frames_dim.dimension - 1
        ends_in_label, ends_in_blank = [
            rf.gather(table, indices=last, axis=self.num_frames_dim)
            for table in (state.ends_in_label, state.ends_in_blank)
        ]

        return rf.log_add_exp(ends_in_label, ends_in_blank)

    def fits(self, state: CtcState, num_frames: Tensor, *, vocab_dim: Dim) -> Tensor:
        """
        Finds the output labels with which a hypothesis still has a CTC alignment. Every output label needs a frame and
        two equal ones in a row need a blank between them.

        :param state: the state of the hypotheses
        :param num_frames: [batch...] the number n of frames
        :param vocab_dim: the alignment labels of the search
        :return: [..., hyps, vocab] whether the first n frames have a CTC alignment with the output labels of the
            hypothesis and this one after them. It has no meaning for an alignment label that is no output label.
        """
        before = rf.clip_by_value(num_frames - 1, clip_value_min=0)
        ends_in_label, ends_in_blank = [
            rf.is_finite(rf.gather(table, indices=before, axis=self.num_frames_dim))
            for table in (state.ends_in_label, state.ends_in_blank)
        ]
        repeats = rf.compare_bc(state.last_label, "==", rf.range_over_dim(vocab_dim, device=num_frames.device))
        follows = rf.where(repeats, ends_in_blank, rf.logical_or(ends_in_label, ends_in_blank))

        return rf.logical_and(follows, rf.compare(num_frames, ">", 0))

    def extension_scores(self, state: CtcState, label: Tensor, num_frames: Tensor, *, extends: Tensor) -> Tensor:
        """
        :param state: the state of the hypotheses
        :param label: [..., hyps] the next alignment label of every hypothesis
        :param num_frames: [batch...] the number n of frames
        :param extends: [..., hyps] whether this alignment label is an output label
        :return: [..., hyps] the CTC prefix scores over the first n frames with this label. Without an output label they
            stay the same.
        """
        begins = self._begins(state, label, self._label_log_probs(label, extends))
        counts = rf.range_over_dim(self.num_frames_dim, device=num_frames.device)
        begins = rf.where(rf.compare_bc(num_frames, ">=", counts), begins, float("-inf"))

        return rf.where(extends, rf.reduce_logsumexp(begins, axis=self.num_frames_dim), self.scores(state, num_frames))

    def extend(self, state: CtcState, label: Tensor, *, extends: Tensor) -> CtcState:
        """
        :param state: the state of the hypotheses
        :param label: [..., hyps] the next alignment label of every hypothesis
        :param extends: [..., hyps] whether this alignment label is an output label. The other hypotheses keep their
            state.
        :return: the state after these labels
        """
        dim, label_log_probs = self.num_frames_dim, self._label_log_probs(label, extends)
        begins = self._begins(state, label, label_log_probs)
        ends_in_label = log_cumsum_exp(begins, spatial_dim=dim, log_factor=label_log_probs)
        first_blank = rf.shift_right(ends_in_label, axis=dim, pad_value=float("-inf")) + self.blank_log_probs
        ends_in_blank = log_cumsum_exp(first_blank, spatial_dim=dim, log_factor=self.blank_log_probs)

        return CtcState(
            ends_in_label=rf.where(extends, ends_in_label, state.ends_in_label),
            ends_in_blank=rf.where(extends, ends_in_blank, state.ends_in_blank),
            scores=rf.where(extends, log_cumsum_exp(begins, spatial_dim=dim), state.scores),
            last_label=rf.where(extends, label, state.last_label),
        )

    def _label_log_probs(self, label: Tensor, extends: Tensor) -> Tensor:
        """
        :param label: [..., hyps] an alignment label per hypothesis
        :param extends: [..., hyps] whether it is an output label
        :return: [..., hyps, num_frames] the log probabilities of the output labels in the n-th frame. The values of the
            other hypotheses have no meaning.
        """
        # an alignment label that is no output label may have no entry in the vocabulary of the CTC head
        return rf.gather(self.log_probs, indices=rf.where(extends, label, 0), axis=self.vocab_dim)

    def _begins(self, state: CtcState, label: Tensor, label_log_probs: Tensor) -> Tensor:
        """
        :param state: the state of the hypotheses
        :param label: [..., hyps] a new output label per hypothesis
        :param label_log_probs: [..., hyps, num_frames] its log probability in the n-th frame
        :return: [..., hyps, num_frames] the log of the summed probabilities of all CTC alignments of the first n frames
            in which the n-th frame is the first one with the new output label
        """
        # after an equal output label the new one needs a blank before it
        repeats = rf.compare(label, "==", state.last_label)
        any_end = rf.log_add_exp(state.ends_in_label, state.ends_in_blank)
        before = rf.where(repeats, state.ends_in_blank, any_end)

        return rf.shift_right(before, axis=self.num_frames_dim, pad_value=float("-inf")) + label_log_probs
