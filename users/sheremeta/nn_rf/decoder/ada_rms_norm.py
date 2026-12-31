import returnn.frontend as rf
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor


class AdaRmsNorm(rf.Module):
    """
    Adaptive RMS normalization. It scales a normalized input by one plus the output of a small network that reads a
    conditioning vector. The output layer of this network starts at zero, so a new module scales by one.
    """

    def __init__(self, cond_dim: ReturnnDim, out_dim: ReturnnDim, *, hidden_dim: ReturnnDim):
        """
        :param cond_dim: the dim of the conditioning vector
        :param out_dim: the dim of the normalized input
        :param hidden_dim: the hidden dim of the network
        """
        super().__init__()
        self.in_proj = rf.Linear(cond_dim, hidden_dim, with_bias=False)
        self.out_proj = rf.Linear(hidden_dim, out_dim, with_bias=False)
        self.out_proj.weight.initial = 0.0

    def __call__(self, x: ReturnnTensor, cond: ReturnnTensor) -> ReturnnTensor:
        """
        :param x: the normalized input [..., out_dim]
        :param cond: the conditioning vector [..., cond_dim]
        :return: the scaled input [..., out_dim]
        """
        return x * (1.0 + self.out_proj(rf.gelu(self.in_proj(cond))))
