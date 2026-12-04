"""Batched CTC prefix scoring on rf tensors, the scoring of :mod:`ctc_prefix` frame by frame alike.

The forward table of a prefix keeps two states per frame on ``state_dim``, ending in a label (0) or in blank (1).
"""

from typing import Tuple

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.recognition.ctc_prefix import LOG0


def prepare_ctc_log_probs(log_probs: Tensor, *, time_dim: Dim, vocab_dim: Dim, blank_id: int) -> Tuple[Tensor, Dim]:
    """
    Masks the frames past the end of every sequence so they can emit only blank, on frames of a static size.

    :param log_probs: [batch, time_dim, vocab_dim] CTC log probabilities
    :param time_dim: the frames of the sequences
    :param vocab_dim: the CTC vocabulary, blank included
    :param blank_id: the CTC blank
    :return: the log probabilities over every frame of the batch, blank at zero and every label at :data:`LOG0` past
        the end of a sequence, and that frames dim
    """
    frames = Dim(int(time_dim.get_dim_value()), name="ctc_frames")
    x, _ = rf.replace_dim(log_probs, in_dim=time_dim, out_dim=frames)
    past_end = rf.compare(
        rf.range_over_dim(frames, device=x.device), ">=", time_dim.get_size_tensor(device=x.device)
    )
    is_blank = rf.compare(rf.range_over_dim(vocab_dim, device=x.device), "==", blank_id)
    return rf.where(past_end, rf.where(is_blank, 0.0, LOG0), x), frames


def initial_r(x: Tensor, *, frames: Dim, vocab_dim: Dim, state_dim: Dim, blank_id: int) -> Tensor:
    """
    The forward table of the empty prefix, nothing ends in a label and blank sums up.

    :param x: from :func:`prepare_ctc_log_probs`
    :param frames: its frames
    :param vocab_dim: the CTC vocabulary
    :param state_dim: the two states of the table
    :param blank_id: the CTC blank
    :return: [batch, frames, state_dim]
    """
    blanks = rf.cumsum(rf.gather(x, indices=blank_id, axis=vocab_dim), spatial_dim=frames)
    table, _ = rf.stack([rf.full(dims=blanks.dims, fill_value=LOG0, device=x.device), blanks], out_dim=state_dim)
    return table


def extend(
    x: Tensor,
    r_parent: Tensor,
    s_parent: Tensor,
    last_parent: Tensor,
    length_parent: Tensor,
    min_frames_parent: Tensor,
    cand: Tensor,
    *,
    frames: Dim,
    vocab_dim: Dim,
    state_dim: Dim,
    blank_id: int,
    pad_id: int,
    word_token_id: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    Extends every parent prefix by its candidate.

    PAD and WORD keep the parent's CTC state. ``min_frames_child`` counts the frames of the shortest CTC path.
    ``psi_cum`` over the frames is the prefix probability up to every frame, meaningful for real labels only.

    :param x: from :func:`prepare_ctc_log_probs` [batch, frames, vocab_dim]
    :param r_parent: the forward tables of the parents [batch, cands..., frames, state_dim]
    :param s_parent: the prefix probabilities of the parents [batch, cands...]
    :param last_parent: their last labels [batch, cands...]
    :param length_parent: their numbers of labels [batch, cands...]
    :param min_frames_parent: the frames of their shortest CTC paths [batch, cands...]
    :param cand: the candidates [batch, cands...]
    :param frames: the frames
    :param vocab_dim: the CTC vocabulary
    :param state_dim: the two states of the tables
    :param blank_id: the CTC blank
    :param pad_id: the candidate that keeps the parent's state, PAD
    :param word_token_id: the other candidate that keeps it, WORD
    :return: the increments of the prefix probabilities, the forward tables, prefix probabilities, last labels,
        numbers of labels and shortest path frames of the children, and the prefix probabilities up to every frame
    """
    num_frames = frames.dimension
    assert num_frames is not None
    is_real = rf.logical_and(rf.compare(cand, "!=", pad_id), rf.compare(cand, "!=", word_token_id))

    # frame scores of every candidate and of blank
    x_c = rf.gather(x, indices=cand, axis=vocab_dim)
    x_bl = rf.gather(x, indices=blank_id, axis=vocab_dim)

    r_parent_label = rf.gather(r_parent, indices=0, axis=state_dim)
    r_parent_blank = rf.gather(r_parent, indices=1, axis=state_dim)
    # adjacent equal labels need a blank between them
    repeat = rf.logical_and(rf.compare(cand, "==", last_parent), rf.compare(length_parent, ">", 0))
    log_phi = rf.where(repeat, r_parent_blank, rf.log_add_exp(r_parent_label, r_parent_blank))

    # only the first label can end at frame zero
    empty = rf.compare(length_parent, "==", 0)
    label = rf.where(empty, rf.gather(x_c, indices=0, axis=frames), LOG0)
    blank = rf.full(dims=label.dims, fill_value=LOG0, device=x.device)
    log_psi = label
    labels, blanks, psi = [label], [blank], [log_psi]
    for t in range(1, num_frames):
        phi_before = rf.gather(log_phi, indices=t - 1, axis=frames)
        x_c_t = rf.gather(x_c, indices=t, axis=frames)
        label, blank = (
            rf.log_add_exp(label, phi_before) + x_c_t,
            rf.log_add_exp(label, blank) + rf.gather(x_bl, indices=t, axis=frames),
        )
        log_psi = rf.log_add_exp(log_psi, phi_before + x_c_t)
        labels.append(label)
        blanks.append(blank)
        psi.append(log_psi)
    labels_table, _ = rf.stack(labels, out_dim=frames)
    blanks_table, _ = rf.stack(blanks, out_dim=frames)
    r_child, _ = rf.stack([labels_table, blanks_table], out_dim=state_dim)
    psi_cum, _ = rf.stack(psi, out_dim=frames)

    # the clamp keeps the prefix probability from growing under roundoff and the finite LOG0
    incr = rf.where(is_real, rf.clip_by_value(log_psi - s_parent, clip_value_max=0.0), 0.0)
    r_child = rf.where(is_real, r_child, r_parent)
    s_child = rf.where(is_real, log_psi, s_parent)
    last_child = rf.where(is_real, cand, last_parent)
    length_child = rf.where(is_real, length_parent + 1, length_parent)
    min_frames_child = rf.where(
        is_real, min_frames_parent + 1 + rf.cast(repeat, min_frames_parent.dtype), min_frames_parent
    )
    return incr, r_child, s_child, last_child, length_child, min_frames_child, psi_cum


def close_sequence(r_final: Tensor, s_final: Tensor, end_frames: Tensor, *, frames: Dim, state_dim: Dim) -> Tensor:
    """
    :param r_final: the forward tables of the prefixes [batch, hyps..., frames, state_dim]
    :param s_final: their prefix probabilities [batch, hyps...]
    :param end_frames: the last frame of every sequence [batch]
    :param frames: the frames
    :param state_dim: the two states of the tables
    :return: the step from the prefix probability to the probability of the exact sequence [batch, hyps...]
    """
    num_frames = frames.dimension
    assert num_frames is not None
    ending = rf.log_add_exp(rf.gather(r_final, indices=0, axis=state_dim), rf.gather(r_final, indices=1, axis=state_dim))
    end = rf.clip_by_value(end_frames, 0, num_frames - 1)
    # the paths of the exact sequence are a part of the prefix paths
    return rf.clip_by_value(rf.gather(ending, indices=end, axis=frames) - s_final, clip_value_max=0.0)
