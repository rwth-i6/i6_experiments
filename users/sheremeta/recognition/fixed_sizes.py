from typing import Tuple

import torch

from returnn.tensor import Dim, Tensor

# the fewest frames of a padded batch
_MIN_FRAMES = 128


def _next_batch_size(size: int) -> int:
    """
    :param size: the sequences of a batch
    :return: the next power of two or three quarters of one. It is at most one and a half times the given size.
    """
    power = 1
    while power < size:
        power *= 2

    return power * 3 // 4 if power >= 4 and size <= power * 3 // 4 else power


def next_num_frames(size: int) -> int:
    """
    :param size: the frames of the longest sequence
    :return: the next power of two
    """
    power = _MIN_FRAMES
    while power < size:
        power *= 2

    return power


def pad_to_fixed_sizes(frames: Tensor, *, batch_dim: Dim, spatial_dim: Dim) -> Tuple[Tensor, Dim, Dim]:
    """
    Pads a batch to one of a few sizes so that a compiled search gets the same sizes again. The added sequences have no
    frames.

    :param frames: the encoder output [batch, frames, ...] with its dims in any order
    :param batch_dim: the sequences
    :param spatial_dim: the frames
    :return: the padded encoder output [batch, frames, ...] with its batch and frame dims
    """
    other_dims = frames.remaining_dims((batch_dim, spatial_dim))
    raw = frames.copy_compatible_to_dims_raw([batch_dim, spatial_dim, *other_dims])
    sizes = spatial_dim.get_size_tensor().copy_compatible_to_dims_raw([batch_dim])
    assert isinstance(raw, torch.Tensor) and isinstance(sizes, torch.Tensor)

    num_seqs, num_frames = raw.shape[:2]
    padded_raw = raw.new_zeros(_next_batch_size(num_seqs), next_num_frames(num_frames), *raw.shape[2:])
    padded_raw[:num_seqs, :num_frames] = raw
    padded_sizes = sizes.new_zeros(padded_raw.size(0))
    padded_sizes[:num_seqs] = sizes

    padded_batch_dim = Dim(padded_raw.size(0), name="padded_batch")
    sizes_ext = Tensor("sizes", dims=[padded_batch_dim], dtype="int32", raw_tensor=padded_sizes.int())
    padded_spatial_dim = Dim(None, name="padded_frames", dyn_size_ext=sizes_ext, capacity=padded_raw.size(1))
    padded = Tensor(
        "padded",
        dims=[padded_batch_dim, padded_spatial_dim, *other_dims],
        dtype=frames.dtype,
        feature_dim=frames.feature_dim,
        raw_tensor=padded_raw,
    )

    return padded, padded_batch_dim, padded_spatial_dim
