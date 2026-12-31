from typing import Optional, Tuple

import returnn.frontend as rf
from returnn.frontend.attention import _apply_rope, _causal_self_att_step
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor
from returnn.tensor import single_step_dim

from i6_experiments.users.sheremeta.nn_rf.decoder import step_cache
from i6_experiments.users.sheremeta.nn_rf.decoder.attention_zoneout import CausalAttentionTimeZoneoutMixin


class CachedCausalSelfAttention(rf.CausalSelfAttention):
    """
    Causal self-attention that steps over :mod:`.step_cache` when it gets a state of this cache. Otherwise it makes the
    upstream call.

    A class with a rotary encoding derives from this one and from RETURNN's rotary class and gives the base of its
    encoding in :attr:`sinusoid_base`.
    """

    @property
    def sinusoid_base(self) -> Optional[float]:
        """
        :return: the base of the rotary encoding or None without one (see :func:`.step_cache.attend`)
        """
        return None

    def __call__(
        self, source: ReturnnTensor, axis: ReturnnDim, *, state: Optional[rf.CausalSelfAttentionState] = None
    ) -> Tuple[ReturnnTensor, rf.CausalSelfAttentionState]:
        """
        :param source: the layer input
        :param axis: the spatial dim. It is ``single_step_dim`` while decoding.
        :param state: the cached keys and values as RETURNN's own state or as a :class:`.step_cache.LayerHistory`
        :return: (the attention output, the new state)
        """
        if not isinstance(state, step_cache.LayerHistory):
            return super().__call__(source, axis, state=state)

        assert axis == single_step_dim, "the step cache serves single steps"

        q, k, v = self.forward_qkv(source)
        att = step_cache.attend(
            q,
            k,
            v,
            state,
            num_heads=self.num_heads,
            key_dim=self.key_dim_per_head,
            value_dim=self.value_dim_per_head,
            rope_base=self.sinusoid_base,
        )
        output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
        if self.proj:
            output = self.proj(output)

        return output, state


class CachedRotaryPosCausalSelfAttention(CachedCausalSelfAttention, rf.RotaryPosCausalSelfAttention):
    """Rotary causal self-attention that steps over :mod:`.step_cache` when it gets a state of this cache."""

    @property
    def sinusoid_base(self) -> float:
        """
        :return: ``rope_base`` as :func:`rf.sinusoidal_positional_encoding` takes it (see :func:`.step_cache.attend`)
        """
        dim = self.key_dim_per_head.dimension
        assert dim is not None, "the key dim per head is static"

        return self.rope_base ** (1 - 2 / dim)


class TimeZoneoutCachedCausalSelfAttention(CausalAttentionTimeZoneoutMixin, CachedCausalSelfAttention):
    """:class:`CachedCausalSelfAttention` with time zoneout (see :class:`CausalAttentionTimeZoneoutMixin`)."""


class TimeZoneoutCachedRotaryPosCausalSelfAttention(
    CausalAttentionTimeZoneoutMixin, CachedRotaryPosCausalSelfAttention
):
    """:class:`CachedRotaryPosCausalSelfAttention` with time zoneout (see :class:`CausalAttentionTimeZoneoutMixin`)."""


class ScaledRotaryPosCausalSelfAttention(CachedCausalSelfAttention, rf.RotaryPosCausalSelfAttention):
    """Rotary causal self-attention whose base can be rescaled after training. Scale one is the upstream behaviour."""

    rope_base_scale: float = 1.0

    @property
    def sinusoid_base(self) -> float:
        """
        :return: the rescaled base of the rotary encoding
        """
        dim = self.key_dim_per_head.dimension
        assert dim is not None, "the key dim per head is static"

        return self.rope_base_scale * 10_000 ** (1 - 2 / dim)

    def __call__(
        self, source: ReturnnTensor, axis: ReturnnDim, *, state: Optional[rf.CausalSelfAttentionState] = None
    ) -> Tuple[ReturnnTensor, rf.CausalSelfAttentionState]:
        """
        Attends over the cached history with the rotary encoding at the rescaled base.

        A step over :mod:`.step_cache` encodes at the rescaled base itself. The upstream call has a fixed base in its
        encoding. A rescaled base therefore needs the step spelled out. Only step decoding is rescaled. A full-sequence
        pass keeps the base the model trained with.

        :param source: the stream at this step [batch, model dim]
        :param axis: the spatial dim. It is ``single_step_dim`` while decoding.
        :param state: the cached keys and values as RETURNN's own state or as a :class:`.step_cache.LayerHistory`
        :return: (the attention output, the new state)
        """
        if isinstance(state, step_cache.LayerHistory) or axis != single_step_dim or self.rope_base_scale == 1.0:
            return super().__call__(source, axis, state=state)

        q, k, v = self.forward_qkv(source)
        k, v, hist_dim, new_state = _causal_self_att_step(k, v, axis=axis, state=state, self=self)

        pos_enc = rf.sinusoidal_positional_encoding(
            spatial_dim=hist_dim, feat_dim=self.key_dim_per_head, base=self.sinusoid_base
        )
        q_pos_enc = rf.gather(pos_enc, axis=hist_dim, indices=rf.last_frame_position_of_dim(hist_dim))

        q = _apply_rope(q, q_pos_enc, self.key_dim_per_head)
        k = _apply_rope(k, pos_enc, self.key_dim_per_head)

        return self.attention(q, k, v, kv_axis=hist_dim), new_state
