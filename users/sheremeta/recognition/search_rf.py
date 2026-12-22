"""Building blocks shared by the beam searches that run on rf tensors."""

from typing import List, Optional, Sequence, Tuple, Union

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor


def initial_scores(batch_dims: Sequence[Dim], beam_dim: Dim, *, device: Optional[str]) -> Tensor:
    """
    Beam scores before the first step, only beam 0 is alive so the first expansion yields distinct continuations.

    :param batch_dims: the sequences
    :param beam_dim: the beams
    :param device: device of the output
    :return: [batch..., beam] with 0 at beam 0 and -inf elsewhere
    """
    first = rf.compare(rf.range_over_dim(beam_dim, device=device), "==", 0)
    return rf.expand_dims(rf.where(first, 0.0, float("-inf")), list(batch_dims))


def any_true(mask: Tensor) -> bool:
    """
    :param mask: a bool tensor
    :return: whether it holds anywhere, read on the host
    """
    found = rf.reduce_any(mask, axis=mask.dims).raw_tensor
    assert found is not None
    return bool(found)


def write_at(buffer: Tensor, *, axis: Dim, pos: Tensor, value: Union[Tensor, int, float], mask: Tensor) -> Tensor:
    """
    Writes one value per row into a buffer at a position of its own, only where the mask holds.

    :param buffer: [..., axis] the buffer
    :param axis: the axis written along
    :param pos: [...] the position of every row
    :param value: [...] the value of every row, or one value for all rows
    :param mask: [...] the rows to write, the others keep their buffer
    :return: the written buffer
    """
    at = rf.compare(rf.range_over_dim(axis, device=buffer.device), "==", pos)
    return rf.where(rf.logical_and(at, mask), value, buffer)


def _reduced(scores: Tensor, *, axis: Dim, mode: str) -> Tensor:
    """
    :param scores: [..., axis] log scores
    :param axis: the axis they are recombined over
    :param mode: "max" or "sum"
    :return: [...] their maximum or their log-sum-exp
    """
    return rf.reduce_max(scores, axis=axis) if mode == "max" else rf.reduce_logsumexp(scores, axis=axis)


def recombine_candidates(
    scores: Tensor, keys: Sequence[Tensor], *, axis: Dim, mode: str, rank_by: Optional[Tensor] = None
) -> Tensor:
    """
    Recombines the candidates whose keys all agree, so one of them survives and the others drop to -inf.

    Within a group the best member survives, ties go to the lowest index. Its score is the group's maximum or its
    log-sum-exp depending on ``mode``.

    :param scores: [..., axis] candidate scores
    :param keys: the keys of every candidate [..., axis, ...], two candidates agree on a key where it is equal over
        every dim it has beyond those of the scores
    :param axis: the candidates
    :param mode: "max" keeps the best score, "sum" adds the group's probabilities
    :param rank_by: [..., axis] what the best member is picked by, -inf for a dead candidate, the scores when None
    :return: [..., axis] the scores with every candidate that does not survive at -inf
    """
    assert mode in ("max", "sum"), mode
    assert axis.dimension is not None, f"the candidates {axis} have no static size"
    other = Dim(axis.dimension, name=f"{axis.name}_other")

    # which candidate shares every key with which other candidate
    same: Optional[Tensor] = None
    for key in keys:
        key_other, _ = rf.replace_dim(key, in_dim=axis, out_dim=other)
        equal = rf.compare(key, "==", key_other)
        spanned = [d for d in key.dims if d not in scores.dims]
        if spanned:
            equal = rf.reduce_all(equal, axis=spanned)
        same = equal if same is None else rf.logical_and(same, equal)
    assert same is not None, "the candidates need a key"

    # every candidate sees the scores of its group, the best member survives with the group's score
    scores_other, _ = rf.replace_dim(scores, in_dim=axis, out_dim=other)
    grouped = rf.where(same, scores_other, float("-inf"))
    total = _reduced(grouped, axis=other, mode=mode)
    if rank_by is not None:
        ranks_other, _ = rf.replace_dim(rank_by, in_dim=axis, out_dim=other)
        grouped = rf.where(same, ranks_other, float("-inf"))
    survivor = rf.reduce_argmax(grouped, axis=other)
    keep = rf.compare(survivor, "==", rf.range_over_dim(axis, device=scores.device))
    return rf.where(keep, total, float("-inf"))


def length_normalized(raw: Tensor, length: Tensor, exponent: float) -> Tensor:
    """
    Divides summed log probabilities by the length raised to the exponent, exponent 0 gives them unchanged.

    :param raw: [...] summed log probabilities
    :param length: [...] number of emitted symbols, clamped to at least one
    :param exponent: the exponent of the length
    :return: [...] the normalized scores
    """
    if exponent == 0.0:
        return raw
    return raw / rf.cast(rf.clip_by_value(length, clip_value_min=1), raw.dtype) ** exponent


def freeze_ended(log_prob: Tensor, ended: Tensor, symbol: int, *, vocab_dim: Dim) -> Tensor:
    """
    Gives the ended entries one continuation at log probability 0, so they keep their score and emit the symbol.

    :param log_prob: [..., vocab] log probabilities of the next symbol
    :param ended: [...] the entries that ended
    :param symbol: the symbol the ended entries emit
    :param vocab_dim: the symbols
    :return: [..., vocab]
    """
    only = rf.where(rf.compare(rf.range_over_dim(vocab_dim, device=log_prob.device), "==", symbol), 0.0, float("-inf"))
    return rf.where(ended, only, log_prob)


def log_cumsum_exp(source: Tensor, *, spatial_dim: Dim) -> Tensor:
    """
    The log of the cumulative sum of the exponentials along an axis, a scan in log space that doubles its reach every
    step, so no term underflows however far apart the values lie.

    :param source: [..., spatial_dim] log values
    :param spatial_dim: the axis, of static size
    :return: [..., spatial_dim] at every position the log-sum-exp of the values up to it
    """
    size = spatial_dim.dimension
    assert size is not None, f"{spatial_dim} has no static size"
    out = source
    reach = 1
    while reach < size:
        out = rf.log_add_exp(out, rf.shift_right(out, axis=spatial_dim, pad_value=float("-inf"), amount=reach))
        reach *= 2
    return out


class BeamHistory:
    """Symbols and parent entries recorded at every step, followed back into the full hypotheses."""

    def __init__(self):
        self.symbols: List[Tensor] = []
        self.parents: List[Tensor] = []

    def record(self, symbol: Tensor, parent: Tensor) -> None:
        """
        :param symbol: [batch..., beam] the symbol every entry emitted at this step
        :param parent: [batch..., beam] the entry of the step before that every entry continues, its beam as sparse dim
        """
        self.symbols.append(symbol)
        self.parents.append(parent)

    def hyps(self) -> Tuple[Tensor, Dim]:
        """
        Follows every entry of the last step back through its parents, so the result lists the symbols it emitted.

        :return: [batch..., beam, steps] the symbols of every entry of the last step, and the steps dim
        """
        assert self.symbols, "no step recorded"
        steps = [self.symbols[-1]]
        cur = self.parents[-1]
        for symbol, parent in zip(reversed(self.symbols[:-1]), reversed(self.parents[:-1])):
            axis = cur.sparse_dim
            assert axis is not None
            steps.append(rf.gather(symbol, indices=cur, axis=axis))
            cur = rf.gather(parent, indices=cur, axis=axis)
        hyps, steps_dim = rf.stack(steps[::-1])
        return hyps, steps_dim


class LabelSyncBeam:
    """
    Running state of a label-synchronous beam, every entry emits one symbol per step.

    Holds the summed log probability, the number of emitted symbols for the length normalization, the ended flag and
    the history of every entry. Ended entries keep emitting ``end_symbol`` at log probability 0. The caller decides
    after every :meth:`expand` which entries have ended and writes ``ended``.
    """

    def __init__(
        self,
        batch_dims: Sequence[Dim],
        beam_dim: Dim,
        *,
        end_symbol: int,
        length_norm_exponent: float,
        device: Optional[str],
    ):
        """
        :param batch_dims: the sequences
        :param beam_dim: the entries of every sequence
        :param end_symbol: the symbol the ended entries emit
        :param length_norm_exponent: exponent of the length normalization, 0 for none
        :param device: device of the search
        """
        self.beam_dim = beam_dim
        self.end_symbol = end_symbol
        self.exponent = float(length_norm_exponent)
        self.raw = initial_scores(batch_dims, beam_dim, device=device)
        self.length = rf.zeros(list(batch_dims) + [beam_dim], dtype="int64", device=device)
        self.ended = rf.zeros(list(batch_dims) + [beam_dim], dtype="bool", device=device)
        self.history = BeamHistory()

    def expand(self, log_prob: Tensor, *, vocab_dim: Dim) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Keeps the best continuations over all entries and symbols, ranked by the length-normalized score.

        :param log_prob: [batch..., beam, vocab] log probabilities of the next symbol per entry
        :param vocab_dim: the symbols
        :return: the parent of every new entry with the old beam as sparse dim, its symbol and whether its parent had
            ended, [batch..., new beam] each, the new beam is the beam dim from then on
        """
        k = self.beam_dim.dimension
        assert k is not None
        log_prob = freeze_ended(log_prob, self.ended, self.end_symbol, vocab_dim=vocab_dim)
        cand_raw = self.raw + log_prob
        cand_length = self.length + rf.cast(rf.logical_not(self.ended), self.length.dtype)
        normed = length_normalized(cand_raw, cand_length, self.exponent)
        _, (parent, symbol), next_dim = top_k_nd(normed, axes=[self.beam_dim, vocab_dim], k=k)
        self.raw = rf.gather(rf.gather(cand_raw, indices=parent, axis=self.beam_dim), indices=symbol, axis=vocab_dim)
        self.length = rf.gather(cand_length, indices=parent, axis=self.beam_dim)
        parent_ended = rf.gather(self.ended, indices=parent, axis=self.beam_dim)
        self.history.record(symbol, parent)
        self.beam_dim = next_dim
        return parent, symbol, parent_ended

    def scores(self) -> Tensor:
        """
        :return: [batch..., beam] the length-normalized score of every entry
        """
        return length_normalized(self.raw, self.length, self.exponent)


def top_k_nd(source: Tensor, *, axes: Sequence[Dim], k: int) -> Tuple[Tensor, List[Tensor], Dim]:
    """
    Takes the top k over several axes at once, as if they were flattened into one in the given order.

    :param source: the scores
    :param axes: the axes searched jointly
    :param k: the entries kept
    :return: the top k values, one index per axis with that axis as sparse dim, and the dim of the kept entries
    """
    values, indices, k_dim = rf.top_k(source, axis=list(axes), k=k)
    assert isinstance(indices, (list, tuple)), "top_k over several axes gives an index per axis"
    return values, list(indices), k_dim


def order_beams(
    scores: Tensor, tensors: Sequence[Tensor], *, axis: Dim, k: Optional[int] = None
) -> Tuple[Tensor, List[Tensor], Dim]:
    """
    Sorts the beams of every sequence by score, best first, and reorders tensors over the beams alike.

    :param scores: [..., axis]
    :param tensors: tensors over the beams [..., axis, ...]
    :param axis: the beams
    :param k: the number of beams to keep, all when None
    :return: the scores, the tensors and the dim of the kept beams
    """
    keep = axis.dimension if k is None else k
    assert keep is not None, f"the beams {axis} have no static size"
    values, order, kept_dim = rf.top_k(scores, axis=axis, k=keep)
    assert isinstance(order, Tensor), "top_k over one axis gives one index"
    return values, [rf.gather(tensor, indices=order, axis=axis) for tensor in tensors], kept_dim
