"""Structural type for the decoder objects the search loops drive."""

from typing import Any, Protocol, Sequence, Tuple, TypeVar

from returnn.tensor import Dim, Tensor

StateT = TypeVar("StateT")


class LabelSyncDecoder(Protocol[StateT]):
    """
    Decoder the label-synchronous search steps on rf tensors, conditioned on everything it reads when its state is
    built. A step gives the logits with the vocabulary as feature dim, a reorder takes the parent of every hypothesis.
    """

    def initial_state(self, enc: Tensor, *, enc_spatial_dim: Dim, hyp_dims: Sequence[Dim]) -> StateT:
        ...

    def step(self, label: Tensor, state: StateT) -> Tuple[Tensor, StateT]:
        ...

    def reorder_state(self, state: StateT, parent: Tensor) -> StateT:
        ...


class LabelSyncSearchModel(Protocol):
    """What the label-synchronous search reads of a model, its start and end ids and its stepping decoder."""

    @property
    def bos_id(self) -> int:
        ...

    @property
    def eos_id(self) -> int:
        ...

    @property
    def decoder(self) -> LabelSyncDecoder[Any]:
        ...
