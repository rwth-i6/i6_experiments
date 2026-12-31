from typing import Optional, Type, Union

import returnn.frontend as rf
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor

from i6_experiments.users.zeyer.nn_rf.decoder.streaming.cross_attn import ChunkMaskedCrossAttention


class ChunkCrossAttention(rf.CrossAttention):
    """
    RETURNN's cross-attention under a chunk mask. At a position the model attends over the encoder frames of the chunk
    of this position or of all chunks up to it.

    The parameters and their initialization are those of RETURNN's cross-attention. The chunks go to
    :func:`rf.dot_attention`. This function reads only the frames that the model attends over.
    """

    def __init__(
        self,
        encoder_dim: ReturnnDim,
        query_in_dim: ReturnnDim,
        proj_dim: Optional[ReturnnDim],
        *,
        key_dim_total: ReturnnDim,
        value_dim_total: ReturnnDim,
        num_heads: Union[int, ReturnnDim],
        with_bias: bool = True,
        att_dropout: float = 0.1,
        att_dropout_broadcast: Optional[bool] = None,
        chunk_size: Optional[int] = None,
        current_chunk_only: bool = False,
    ):
        """
        :param encoder_dim: the encoder dimension
        :param query_in_dim: the decoder dimension
        :param proj_dim: the dim of the output projection. With None the cross-attention has no output projection.
        :param key_dim_total: the dim of the keys of all heads
        :param value_dim_total: the dim of the values of all heads
        :param num_heads: the number of attention heads
        :param with_bias: whether the projections have a bias
        :param att_dropout: the dropout rate on the attention weights
        :param att_dropout_broadcast: whether the dropout mask is the same for all dims except the frames. With None it
            is the default of the behavior version.
        :param chunk_size: the number of encoder frames per chunk. The decoder computes the chunk of every frame from it
            unless it gets the chunk of every frame. In that case it is the largest number of frames in a chunk or None
            for no limit.
        :param current_chunk_only: whether the model attends at a position only over the frames of the chunk of this
            position. Otherwise it attends over the frames of all chunks up to this one.
        """
        super().__init__(
            encoder_dim,
            query_in_dim,
            proj_dim,
            key_dim_total=key_dim_total,
            value_dim_total=value_dim_total,
            num_heads=num_heads,
            with_bias=with_bias,
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
        )

        self.chunk_size = chunk_size
        self.current_chunk_only = current_chunk_only

    def __call__(self, q: ReturnnTensor, encoder: rf.State) -> ReturnnTensor:
        """
        :param q: the input of the cross-attention [..., decoder dimension]
        :param encoder: the keys and values of the encoder frames from :meth:`transform_encoder` with the chunk of every
            position as ``chunk_idx`` and the chunk of every frame as ``frame_chunk_idx``
        :return: the output of the cross-attention [..., out dim]
        """
        att = rf.dot_attention(
            self.forward_query(q),
            encoder.k,
            encoder.v,
            key_dim=self.key_dim_per_head,
            axis=encoder.kv_axis,
            att_dropout=self.att_dropout,
            att_dropout_broadcast=self.att_dropout_broadcast,
            query_group=encoder.chunk_idx,
            key_group=encoder.frame_chunk_idx,
            group_mode="equal" if self.current_chunk_only else "less_equal",
            max_group_size=self.chunk_size if self.current_chunk_only else None,
        )
        output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)

        return output if self.proj is None else self.proj(output)


class _GroupCrossAttention(ChunkMaskedCrossAttention):
    """
    The cross-attention under a chunk mask with the parameters and the call of :class:`ChunkMaskedCrossAttention`. That
    class computes the energies of every frame and masks the frames outside the chunks. This class hands the chunk of
    every position and of every frame to :func:`rf.dot_attention`. This function reads only the frames that the model
    attends over. The numbers are the same.
    """

    # the decoder sets the mask on every instance
    group_mode = "less_equal"
    max_group_size: Optional[int] = None

    def __call__(
        self,
        query: ReturnnTensor,
        *,
        keys: ReturnnTensor,
        values: ReturnnTensor,
        enc_spatial_dim: ReturnnDim,
        query_chunk_idx: ReturnnTensor,
        key_chunk_idx: ReturnnTensor,
    ) -> ReturnnTensor:
        """
        :param query: the input of the cross-attention [..., decoder dimension]
        :param keys: the keys of the encoder frames from :meth:`transform_encoder`
        :param values: the values of the encoder frames from :meth:`transform_encoder`
        :param enc_spatial_dim: the dim of the frames
        :param query_chunk_idx: the chunk of every position
        :param key_chunk_idx: the chunk of every frame
        :return: the output of the cross-attention [..., decoder dimension]
        """
        assert isinstance(self.num_heads, ReturnnDim), "the attention heads are a dim"

        q = self.q_proj(query)
        q = rf.split_dims(q, axis=self.key_dim_total, dims=[self.num_heads, self.key_dim_per_head])
        att = rf.dot_attention(
            q,
            keys,
            values,
            key_dim=self.key_dim_per_head,
            axis=enc_spatial_dim,
            att_dropout=self.att_dropout,
            att_dropout_broadcast=False,
            query_group=query_chunk_idx,
            key_group=key_chunk_idx,
            group_mode=self.group_mode,
            max_group_size=self.max_group_size,
        )
        att, _ = rf.merge_dims(att, dims=[self.num_heads, self.value_dim_per_head], out_dim=self.value_dim_total)

        return self.proj(att)


def group_cross_attention_class() -> Type[_GroupCrossAttention]:
    """
    :return: the cross-attention under a chunk mask for the decoders that build :class:`ChunkMaskedCrossAttention` or
        give its instances this class. They set ``group_mode`` and ``max_group_size`` on every instance.
    """
    return _GroupCrossAttention
