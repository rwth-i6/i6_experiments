from typing import Optional, Tuple, Union, overload

import returnn.frontend as rf
from returnn.frontend.attention import _apply_rope, _causal_self_att_step
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor
from returnn.tensor import single_step_dim

from i6_experiments.users.sheremeta.nn_rf.decoder import step_cache


class CachedCausalSelfAttention(rf.CausalSelfAttention):
    """Causal self-attention that steps over :mod:`.step_cache` when its state is one, the upstream call otherwise."""

    @overload
    def __call__(
        self, source: ReturnnTensor, axis: ReturnnDim, *, state: step_cache.LayerHistory
    ) -> Tuple[ReturnnTensor, step_cache.LayerHistory]: ...

    @overload
    def __call__(
        self, source: ReturnnTensor, axis: ReturnnDim, *, state: Optional[rf.CausalSelfAttentionState] = None
    ) -> Tuple[ReturnnTensor, rf.CausalSelfAttentionState]: ...

    def __call__(
        self,
        source: ReturnnTensor,
        axis: ReturnnDim,
        *,
        state: Union[None, rf.CausalSelfAttentionState, step_cache.LayerHistory] = None,
    ) -> Tuple[ReturnnTensor, Union[rf.CausalSelfAttentionState, step_cache.LayerHistory]]:
        """
        :param source: the layer input
        :param axis: the spatial dim, ``single_step_dim`` while decoding
        :param state: the cached keys and values
        :return: (the attention output, the new state)
        """
        if isinstance(state, step_cache.LayerHistory):
            assert axis == single_step_dim, "the step cache serves single steps"

            return step_cache.attend(self, source, state)

        return super().__call__(source, axis, state=state)


class ScaledRotaryPosCausalSelfAttention(rf.RotaryPosCausalSelfAttention):
    """Rotary causal self-attention whose base can be rescaled after training, one means the upstream behaviour."""

    rope_base_scale: float = 1.0

    @overload
    def __call__(
        self, source: ReturnnTensor, axis: ReturnnDim, *, state: step_cache.LayerHistory
    ) -> Tuple[ReturnnTensor, step_cache.LayerHistory]: ...

    @overload
    def __call__(
        self, source: ReturnnTensor, axis: ReturnnDim, *, state: Optional[rf.CausalSelfAttentionState] = None
    ) -> Tuple[ReturnnTensor, rf.CausalSelfAttentionState]: ...

    def __call__(
        self,
        source: ReturnnTensor,
        axis: ReturnnDim,
        *,
        state: Union[None, rf.CausalSelfAttentionState, step_cache.LayerHistory] = None,
    ) -> Tuple[ReturnnTensor, Union[rf.CausalSelfAttentionState, step_cache.LayerHistory]]:
        """
        Attends over the cached history, rebuilding the rotary encoding at the rescaled base.

        A step over :mod:`.step_cache` encodes at the rescaled base itself. Otherwise the upstream call bakes the base
        into its encoding, so a rescaled base needs the step spelled out. Only step decoding is rescaled, a
        full-sequence pass keeps the base the model trained with.

        :param source: the stream at this step [batch, model dim]
        :param axis: the spatial dim, ``single_step_dim`` while decoding
        :param state: the cached keys and values
        :return: (the attention output, the new state)
        """
        if isinstance(state, step_cache.LayerHistory):
            assert axis == single_step_dim, "the step cache serves single steps"

            return step_cache.attend(self, source, state)

        if axis != single_step_dim or self.rope_base_scale == 1.0:
            return super().__call__(source, axis, state=state)

        q, k, v = self.forward_qkv(source)
        k, v, hist_dim, new_state = _causal_self_att_step(k, v, axis=axis, state=state, self=self)

        head_dim = self.key_dim_per_head.dimension
        assert head_dim is not None

        pos_enc = rf.sinusoidal_positional_encoding(
            spatial_dim=hist_dim,
            feat_dim=self.key_dim_per_head,
            base=self.rope_base_scale * 10_000 ** (1 - 2 / head_dim),
        )
        q_pos_enc = rf.gather(pos_enc, axis=hist_dim, indices=rf.last_frame_position_of_dim(hist_dim))

        q = _apply_rope(q, q_pos_enc, self.key_dim_per_head)
        k = _apply_rope(k, pos_enc, self.key_dim_per_head)

        return self.attention(q, k, v, kv_axis=hist_dim), new_state
