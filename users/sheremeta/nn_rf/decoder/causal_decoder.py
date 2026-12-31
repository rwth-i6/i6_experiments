from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import tree

import returnn.frontend as rf
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor

from i6_experiments.users.sheremeta.nn_rf.graph_step import assign


class CausalDecoderV1(rf.Module, ABC):
    """
    A causal decoder that reads a decoder input which the caller builds from the embedded labels (see
    :meth:`embed_labels`).
    """

    def __init__(
        self,
        *,
        model_dim: int,
        target_dim: Union[int, ReturnnDim],
        dec_aux_layers: Sequence[int],
        dim_name: str,
        out_dim: Optional[int] = None,
        with_label_embedding: bool = True,
    ):
        """
        Builds the dims of the decoder and the embedding matrix of the labels.

        :param model_dim: the decoder dimension
        :param target_dim: the dim of the labels of the embedding matrix or the number of these labels
        :param dec_aux_layers: the layers that get an auxiliary decoder head. The first layer has the number 1.
        :param dim_name: the name of the dim of the decoder dimension
        :param out_dim: the size of the logits. With None the logits have ``target_dim``.
        :param with_label_embedding: whether the decoder builds an embedding matrix of its own
        """
        super().__init__()
        self.dec_aux_layers = tuple(dec_aux_layers)

        self._model_dim = ReturnnDim(model_dim, name=dim_name)
        self._target_dim = self._dim(target_dim, name="target_dim")
        self._out_dim = self._target_dim if out_dim is None else ReturnnDim(out_dim, name="out_dim")

        self.text_embedding: Optional[rf.Embedding] = None
        if with_label_embedding:
            self.text_embedding = rf.Embedding(self._target_dim, self._model_dim)

    @staticmethod
    def _dim(size: Union[int, ReturnnDim], *, name: str) -> ReturnnDim:
        """
        :param size: a dim or the number of its entries
        :param name: the name of a new dim
        :return: the given dim or a new dim with this name and this number of entries
        """
        return size if isinstance(size, ReturnnDim) else ReturnnDim(size, name=name)

    @property
    def model_dim(self) -> ReturnnDim:
        """
        :return: the dim of the decoder dimension
        """
        return self._model_dim

    @property
    def target_dim(self) -> ReturnnDim:
        """
        :return: the dim of the labels of the embedding matrix
        """
        return self._target_dim

    @property
    def out_dim(self) -> ReturnnDim:
        """
        :return: the dim of the logits
        """
        return self._out_dim

    def _embedding_matrix(self) -> ReturnnTensor:
        """
        :return: the embedding matrix [labels, decoder dimension]
        """
        assert self.text_embedding is not None, "this decoder was built without an embedding matrix"

        return self.text_embedding.weight

    def embed_labels(self, labels: ReturnnTensor) -> ReturnnTensor:
        """
        Embeds labels with the embedding matrix.

        :param labels: the labels [...] with the dim of the labels as sparse dim
        :return: the embedded labels [..., decoder dimension]
        """
        return rf.gather(self._embedding_matrix(), indices=labels, axis=self._target_dim)

    @abstractmethod
    def __call__(
        self,
        decoder_input: ReturnnTensor,
        *,
        spatial_dim: ReturnnDim,
        with_hidden: bool = False,
        with_aux: bool = False,
    ) -> Tuple[ReturnnTensor, Optional[ReturnnTensor], Dict[int, Tuple[ReturnnTensor, ReturnnTensor]]]:
        """
        Runs the layers over the whole decoder input of every utterance.

        :param decoder_input: the decoder input [batch, positions, decoder dimension]
        :param spatial_dim: the dim of the positions
        :param with_hidden: whether the output of the last layer after the final normalization is returned too
        :param with_aux: whether the auxiliary decoder heads are computed too
        :return: the logits, the output of the last layer after the final normalization or None and for every auxiliary
            decoder head its logits and the output of its layer after its normalization
        """

    @abstractmethod
    def initial_state(self, *, hyp_dims: Sequence[ReturnnDim]) -> Any:
        """
        Builds the empty decoder state of a search.

        :param hyp_dims: the dims of the hypotheses including the beam
        :return: the decoder state over the dims of the hypotheses
        """

    @abstractmethod
    def step_with_hidden(
        self, decoder_input: ReturnnTensor, state: Any, *, active: Optional[ReturnnTensor] = None
    ) -> Tuple[ReturnnTensor, ReturnnTensor, Any]:
        """
        Advances every hypothesis by one position and also returns the output of the last layer.

        :param decoder_input: the decoder input at this position [hyps..., decoder dimension]
        :param state: the decoder state from :meth:`initial_state`, from a step or from a reorder
        :param active: the hypotheses that advance as a mask over some or all of their dims. The other hypotheses keep
            their history and their outputs must not be used. With None all hypotheses advance.
        :return: the logits [hyps..., out dim], the output of the last layer after the final normalization
            [hyps..., decoder dimension] and the new decoder state
        """

    def step(
        self, decoder_input: ReturnnTensor, state: Any, *, active: Optional[ReturnnTensor] = None
    ) -> Tuple[ReturnnTensor, Any]:
        """
        Advances every hypothesis by one position.

        :param decoder_input: the decoder input at this position [hyps..., decoder dimension]
        :param state: the decoder state from :meth:`initial_state`, from a step or from a reorder
        :param active: the hypotheses that advance as a mask over some or all of their dims. The other hypotheses keep
            their history and their outputs must not be used. With None all hypotheses advance.
        :return: the logits [hyps..., out dim] and the new decoder state
        """
        logits, _hidden, new_state = self.step_with_hidden(decoder_input, state, active=active)

        return logits, new_state

    @staticmethod
    def _where_active(new_state: Any, state: Any, active: Optional[ReturnnTensor]) -> Any:
        """
        :param new_state: the decoder state after a step of every hypothesis
        :param state: the decoder state before this step
        :param active: the hypotheses that advance. With None all hypotheses advance.
        :return: the new decoder state for the hypotheses that advance and the earlier one for the others
        """
        if active is None:
            return new_state

        # the condition stays on its device
        return rf.nested.where_nested(new_state, state, condition=active, condition_cpu=active)

    @abstractmethod
    def reorder_state(self, state: Any, parent: ReturnnTensor) -> Any:
        """
        Gives every hypothesis the decoder state of its parent.

        :param state: the decoder state
        :param parent: the parent of every hypothesis [utterance dims..., new beam] with the beam of the state as sparse
            dim. The new beam may be the beam of the state. A parent over [new beam] alone is the same for all
            utterances.
        :return: the decoder state over the utterances and the new beam
        """

    def kept_state(self, *, hyp_dims: Sequence[ReturnnDim], num_steps: Optional[int] = None) -> Any:
        """
        Builds the empty decoder state of a search that keeps one state in place.

        The steps of such a search can be recorded into a graph. The search makes room before its steps (see
        :meth:`with_room`) and then writes the new state into the kept one (see :meth:`assign_state`).

        :param hyp_dims: the dims of the hypotheses including the beam
        :param num_steps: the number of steps to reserve room for. With None the state grows. It has no effect on a
            state of constant size.
        :return: the decoder state over the dims of the hypotheses
        """
        del num_steps

        return self.initial_state(hyp_dims=hyp_dims)

    def with_room(self, state: Any, *, num_steps: int = 1) -> Any:
        """
        Makes room for the next steps. All steps that an earlier call made room for must have been taken.

        :param state: the decoder state from :meth:`kept_state` or from this method
        :param num_steps: the number of steps. It has no effect on a state of constant size.
        :return: the same state or its replacement in larger storage
        """
        del num_steps

        return state

    @staticmethod
    def assign_state(target: Any, source: Any, *, slots: Optional[ReturnnTensor] = None) -> None:
        """
        Writes a decoder state into the storage of another one.

        :param target: the decoder state from :meth:`kept_state` or :meth:`with_room`
        :param source: a decoder state made from it by steps and reorders
        :param slots: [beam of the source] the target slot of every source hypothesis with the beam of the target as
            sparse dim. No slot comes twice. With None the source has the beam of the target.
        """
        # read all values before the first one is written
        values = [rf.copy(value) for value in tree.flatten(source)]
        for kept, value in zip(tree.flatten(target), values):
            assign(kept, value, indices=slots)

    def state_tensors(self, state: Any) -> List[ReturnnTensor]:
        """
        Lists the tensors of a decoder state so that a compiled search step can take them as inputs.

        :param state: the decoder state from :meth:`kept_state` or :meth:`with_room`
        :return: all tensors of the state in a fixed order
        """
        return list(tree.flatten(state))
