"""Reusable embeddings shared across the DSM-ASR model variants."""

import math
from typing import Optional

import returnn.frontend as rf
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor


def sinusoidal_embedding(
    values: ReturnnTensor,
    *,
    feat_dim: ReturnnDim,
    base: float = 10_000.0,
    frequencies: Optional[ReturnnTensor] = None,
    sines_first: bool = False,
) -> ReturnnTensor:
    """
    Computes the sinusoidal embedding of every value. The cosines fill one half and the sines the other half.

    :param values: the numbers to embed [...]
    :param feat_dim: the dim of the embedding. Its size must be even.
    :param base: entry i of a half of n entries has the frequency base ** (-i / n)
    :param frequencies: the angular frequency of every entry of a half [half dim]. With None the base gives them.
    :param sines_first: whether the sines fill the first half
    :return: the embedding [..., feat_dim] in float32
    """
    width = feat_dim.dimension
    assert width is not None and width % 2 == 0, feat_dim

    if frequencies is None:
        half_dim = ReturnnDim(width // 2, name="sinusoidal_embedding_half")
        frequencies = rf.exp(
            rf.range_over_dim(half_dim, dtype="float32", device=values.device) * (-math.log(base) / (width // 2))
        )
    else:
        (half_dim,) = frequencies.dims
        assert half_dim.dimension == width // 2, (frequencies, feat_dim)

    angles = rf.cast(values, "float32") * frequencies
    first, second = (rf.sin(angles), rf.cos(angles)) if sines_first else (rf.cos(angles), rf.sin(angles))
    embedding, _ = rf.concat((first, half_dim), (second, half_dim), out_dim=feat_dim)

    return embedding
