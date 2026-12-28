from typing import Optional, Tuple

import returnn.frontend as rf
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor
from returnn.tensor import single_step_dim

from i6_experiments.users.sheremeta.nn_rf.encoder.attention_zoneout import _last_updated_frame


class CausalAttentionTimeZoneoutMixin(rf.CausalSelfAttention):
    """
    Attention time zoneout for a causal self-attention class whose call gives the attention output and its state. In
    training a frame gets the attention output of the frame before it with the keep probability. A run of kept frames
    repeats the output of the last frame before the run.

    In evaluation the attention output is unchanged. The keeps are drawn over the dims of the source besides the
    features. The first frame of a call is never kept. A single step is the only frame of its call and is never kept
    either. The class is mixed in before the attention class and passes further arguments of its calls on to it.
    """

    def __init__(self, *args, zoneout_prob: float, **kwargs):
        """
        :param zoneout_prob: probability to keep a frame's previous output
        """
        super().__init__(*args, **kwargs)
        assert 0.0 <= zoneout_prob < 1.0, f"invalid zoneout_prob {zoneout_prob}"
        self.zoneout_prob = zoneout_prob

    def draw_keep(self, dims, *, device: Optional[str]) -> ReturnnTensor:
        """
        :param dims: the dims to draw over
        :return: a bool tensor that is True with the keep probability
        """
        return rf.random_uniform(dims, device=device) < self.zoneout_prob

    def __call__(
        self, source: ReturnnTensor, axis: ReturnnDim, **kwargs
    ) -> Tuple[ReturnnTensor, rf.CausalSelfAttentionState]:
        """
        :param source: the layer input
        :param axis: the spatial dim. It is ``single_step_dim`` for one step.
        :return: the attention output and the state of the attention class
        """
        out, state = super().__call__(source, axis, **kwargs)
        if not self.zoneout_prob or axis == single_step_dim:
            return out, state
        train = rf.get_run_ctx().is_train_flag_enabled(func=rf.dropout)
        assert isinstance(train, bool), f"{self}: attention zoneout needs a static train flag, got {train!r}"
        if not train:
            return out, state
        keep = self.draw_keep(source.remaining_dims((axis, self.in_dim)) + [axis], device=source.device)
        return rf.gather(out, indices=_last_updated_frame(keep, axis=axis), axis=axis), state
