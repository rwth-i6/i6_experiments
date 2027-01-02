import math
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Hashable, List, Optional, Sequence, Tuple

import torch

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.graph_step import assign
from i6_experiments.users.sheremeta.recognition.decoder_protocol import KeptStateDecoder
from i6_experiments.users.sheremeta.recognition.search import freeze_ended


@dataclass(frozen=True)
class DecoderViewState:
    """
    The decoder state of every hypothesis together with the last decoder output.

    :param decoder: the state from the decoder itself
    :param output: [batch..., hyps, ...] the output of the last decoder step of every hypothesis
    """

    decoder: Any
    output: Tensor


class DecoderSearchView(ABC):
    """
    The label scorer of a model with a decoder (see ``SearchView`` in ``decoder_protocol``). The decoder reads an
    alignment label when the search appends it to a hypothesis. A subclass gives the decoder step and computes the log
    probabilities from its output.

    A decoder step gets an alignment label together with the chunk in which the model emits the next one. After the
    blank or the EOC label this is the next chunk. After any other label it is the same chunk. With the strictly
    monotonic topology it is always the next chunk. After the last chunk of an utterance the step gets this chunk again
    and its output is not used. Before the first chunk the decoder reads the BOS label with chunk 0. A subclass whose
    decoder needs several steps there or at the end of a chunk replaces :meth:`_start` or :meth:`close` and gives the
    number of these steps.
    """

    def __init__(
        self,
        decoder: KeptStateDecoder,
        *,
        batch_dims: Sequence[Dim],
        vocab_dim: Dim,
        close_id: int,
        extends: Tensor,
        num_chunks: Tensor,
        num_frames: int,
        start_id: Optional[int],
        modules: Sequence[torch.nn.Module],
        strictly_monotonic: bool = False,
        reads_every_symbol: bool = False,
        chunk_size: int = 1,
        start_steps: int = 1,
        close_steps: int = 1,
    ):
        """
        :param decoder: the decoder
        :param batch_dims: the dims of the utterances
        :param vocab_dim: all alignment labels that the model scores
        :param close_id: the blank or the EOC label
        :param extends: [vocab] whether an alignment label is an output label
        :param num_chunks: [batch...] the number of chunks of every utterance
        :param num_frames: the number of encoder frames that the utterances are padded to
        :param start_id: the BOS label that the decoder reads before the first chunk. It is None if the decoder reads no
            BOS label there.
        :param modules: the modules that run in :meth:`_step` and :meth:`_scores`. Their options must be the same in
            every search.
        :param strictly_monotonic: whether the model has the strictly monotonic topology
        :param reads_every_symbol: whether the decoder reads every alignment label. Otherwise it reads only the output
            labels.
        :param chunk_size: the number of encoder frames per chunk
        :param start_steps: the number of decoder steps in :meth:`_start`
        :param close_steps: the number of decoder steps in :meth:`close`. It has no effect on a decoder that reads only
            the output labels.
        """
        self._decoder = decoder
        self._start_id = start_id
        self._start_steps = start_steps
        self._close_steps = close_steps
        self.batch_dims = list(batch_dims)
        self.vocab_dim = vocab_dim
        self.close_id = close_id
        self.extends = extends
        self.num_chunks = num_chunks
        self.num_frames = num_frames
        self.chunk_size = chunk_size
        self.strictly_monotonic = strictly_monotonic
        self.reads_every_symbol = reads_every_symbol
        self._modules = list(modules)
        self._last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)

    @abstractmethod
    def _step(self, decoder_state: Any, symbol: Tensor, chunk: Tensor, active: Optional[Tensor]) -> Tuple[Tensor, Any]:
        """
        Runs one decoder step for the last alignment label of every hypothesis.

        :param decoder_state: the state from the decoder itself
        :param symbol: [batch..., hyps] the int32 alignment label of every hypothesis with the vocab as sparse dim
        :param chunk: [batch...] or [batch..., hyps] the chunk of every utterance or of every hypothesis
        :param active: [batch..., hyps] the hypotheses whose alignment label the decoder reads. The others keep their
            state. With None the decoder reads the alignment labels of all hypotheses.
        :return: the decoder output and the decoder state after the alignment label
        """

    @abstractmethod
    def _scores(self, output: Tensor, chunk: Tensor) -> Tensor:
        """
        :param output: [batch..., hyps, ...] the decoder output
        :param chunk: [batch...] or [batch..., hyps] the chunk of every utterance or of every hypothesis. With
            [batch..., chunks] these are several chunks for all hypotheses.
        :return: [batch..., hyps, vocab] the log probabilities of the next alignment label in float32. They also have
            the dim of several chunks.
        """

    def _kept_state(self, hyp_dims: Sequence[Dim], num_steps: Optional[int]) -> Any:
        """
        Builds the decoder state before the first step. A subclass replaces this method if the state also holds encoder
        frames.

        :param hyp_dims: the batch dims and the slots
        :param num_steps: the capacity of the state in decoder steps. With None it starts small and grows.
        :return: the state with tensors that the search can update in place
        """
        return self._decoder.kept_state_rf(hyp_dims=hyp_dims, num_steps=num_steps)

    def _start(self, decoder_state: Any, hyp_dims: Sequence[Dim]) -> Tuple[Tensor, Any]:
        """
        Runs the decoder steps before the first alignment label of the search. This class runs one step with the BOS
        label.

        :param decoder_state: the state from :meth:`_kept_state` with enough capacity for these steps
        :param hyp_dims: the batch dims and the slots
        :return: the decoder output and the decoder state after these steps
        """
        assert self._start_id is not None, "a view without a start symbol has its own start"

        device = self.num_chunks.device
        start = rf.full(
            dims=hyp_dims, fill_value=self._start_id, dtype="int32", device=device, sparse_dim=self.vocab_dim
        )
        first = rf.zeros(self.batch_dims, dtype=self.num_chunks.dtype, device=device)

        return self._step(decoder_state, start, first, None)

    def _read_tensors(self) -> List[Tensor]:
        """
        Lists what a subclass reads besides the decoder state, the alignment labels and the parameters.

        :return: tensors such as the encoder output and its lengths on the device
        """
        return []

    @property
    def program(self) -> Hashable:
        """
        :return: the classes, weak references to the modules, the vocab size with the label ids and the options
        """
        modules = tuple(weakref.ref(module) for module in self._modules)
        symbols = self.vocab_dim.dimension, self.close_id, self._start_id

        return type(self), type(self._decoder), modules, symbols, self.strictly_monotonic, self.reads_every_symbol

    def tensors(self, state: DecoderViewState) -> List[torch.Tensor]:
        """
        :param state: the decoder state of the search
        :return: every tensor that the methods read or write and do not make themselves
        """
        found: List[torch.Tensor] = []
        for tensor in (state.output, self.extends, self.num_chunks, self._last_chunk, *self._read_tensors()):
            assert isinstance(tensor.raw_tensor, torch.Tensor)
            found.append(tensor.raw_tensor)

        found += self._decoder.state_tensors_rf(state.decoder)
        for module in self._modules:
            found += [*module.parameters(), *module.buffers()]

        return found

    def start(self, slots_dim: Dim, *, num_symbols: Optional[int] = None) -> DecoderViewState:
        """
        :param slots_dim: the slots of an utterance
        :param num_symbols: the number of alignment labels per hypothesis that the state has capacity for. With the
            monotonic topology the blank or the EOC label does not count. With None the capacity starts small and grows.
        :return: the decoder state before the first alignment label of the search
        """
        hyp_dims = [*self.batch_dims, slots_dim]
        num_steps = None
        if num_symbols is not None:
            num_steps = num_symbols + self._start_steps
            if self.reads_every_symbol and not self.strictly_monotonic:
                # the decoder also reads the blank or the EOC label of every chunk
                num_steps += self._close_steps * math.ceil(self.num_frames / self.chunk_size)

        kept = self._decoder.with_room_rf(self._kept_state(hyp_dims, num_steps), num_steps=self._start_steps)
        output, state = self._start(kept, hyp_dims)
        self._decoder.assign_state_rf(kept, state)

        return DecoderViewState(decoder=kept, output=output)

    def assign(self, target: DecoderViewState, source: DecoderViewState, *, slots: Tensor) -> None:
        """
        Updates some slots of the decoder state of the search in place.

        :param target: the decoder state of the search
        :param source: a state made from it
        :param slots: [hyps] the slot of every hypothesis of the source
        """
        self._decoder.assign_state_rf(target.decoder, source.decoder, slots=slots)
        assign(target.output, source.output, indices=slots)

    def with_room(self, state: DecoderViewState, *, closes: bool) -> DecoderViewState:
        """
        :param state: the decoder state of the search
        :param closes: whether :meth:`close` comes next. Before :meth:`advance_or_close` it is
            :attr:`reads_every_symbol`.
        :return: the same state or its replacement with a larger capacity
        """
        if closes and not self.reads_every_symbol:
            return state

        decoder = self._decoder.with_room_rf(state.decoder, num_steps=self._close_steps if closes else 1)

        return state if decoder is state.decoder else replace(state, decoder=decoder)

    def select(self, state: DecoderViewState, slots: Tensor) -> DecoderViewState:
        """
        :param state: the decoder state of the search
        :param slots: [batch..., hyps] or [hyps] the slot that every hypothesis comes from. Without batch dims the slots
            are the same for all utterances.
        :return: the decoder state of these hypotheses
        """
        assert slots.sparse_dim is not None

        return DecoderViewState(
            decoder=self._decoder.reorder_state_rf(state.decoder, slots),
            output=rf.gather(state.output, indices=slots, axis=slots.sparse_dim),
        )

    def enter_chunk(self, state: DecoderViewState, chunk: Tensor, active: Tensor) -> DecoderViewState:
        """
        :param state: the decoder state
        :param chunk: [batch...] the chunk of every utterance
        :param active: [batch...] the utterances that are not finished
        :return: the same state
        """
        return state

    def log_probs(self, state: DecoderViewState, chunk: Tensor) -> Tensor:
        """
        :param state: the decoder state
        :param chunk: [batch...] or [batch..., hyps] the chunk of every utterance or of every hypothesis
        :return: [batch..., hyps, vocab] the log probabilities of the next alignment label
        """
        return self._scores(state.output, chunk)

    def log_probs_in_chunks(self, state: DecoderViewState, chunks: Tensor) -> Tensor:
        """
        :param state: the decoder state
        :param chunks: [chunks] the int32 indices of the chunks. They are the same for all utterances.
        :return: [batch..., hyps, chunks, vocab] the log probabilities of the next alignment label. After the last chunk
            of an utterance they are 0 for the blank or the EOC label and -inf for the others.
        """
        is_past = rf.compare_bc(chunks, ">=", self.num_chunks)
        chunk = rf.clip_by_value(chunks, 0, self._last_chunk, allow_broadcast_all_sources=True)

        return freeze_ended(self._scores(state.output, chunk), is_past, self.close_id, vocab_dim=self.vocab_dim)

    def advance(self, state: DecoderViewState, label: Tensor, active: Tensor, chunk: Tensor) -> DecoderViewState:
        """
        :param state: the decoder state
        :param label: [batch..., hyps] the new alignment label of every active hypothesis. With the monotonic topology
            it is never the blank or the EOC label (see :meth:`close`).
        :param active: [batch..., hyps] the hypotheses that get an alignment label
        :param chunk: [batch...] the chunk of every utterance
        :return: the decoder state after the alignment labels that the decoder reads. The other hypotheses keep their
            state.
        """
        # a decoder that reads only the output labels gets 0 in place of the other alignment labels
        if not self.reads_every_symbol:
            active = rf.logical_and(active, rf.gather(self.extends, indices=label, axis=self.vocab_dim))
            label = rf.where(active, label, 0)

        if self.strictly_monotonic:
            chunk = self._next_chunk(chunk)

        return self._stepped(state, label, chunk, active)

    def close(self, state: DecoderViewState, active: Tensor, chunk: Tensor) -> DecoderViewState:
        """
        :param state: the decoder state
        :param active: [batch..., hyps] the hypotheses that close their chunk
        :param chunk: [batch...] the chunk of every utterance
        :return: the decoder state after the blank or the EOC label. It is the given state if the decoder reads only the
            output labels.
        """
        if not self.reads_every_symbol:
            return state

        close = rf.full(
            dims=active.dims, fill_value=self.close_id, dtype="int32", device=active.device, sparse_dim=self.vocab_dim
        )

        return self._stepped(state, close, self._next_chunk(chunk), active)

    def advance_or_close(
        self, state: DecoderViewState, label: Tensor, active: Tensor, chunk: Tensor
    ) -> DecoderViewState:
        """
        :param state: the decoder state
        :param label: [batch..., hyps] the new alignment label of every active hypothesis. The blank or the EOC label
            closes the chunk of the hypothesis.
        :param active: [batch..., hyps] the hypotheses that get an alignment label
        :param chunk: [batch..., hyps] the chunk of every hypothesis before its new alignment label
        :return: the decoder state after the alignment labels that the decoder reads. The other hypotheses keep their
            state.
        """
        if self.strictly_monotonic or not self.reads_every_symbol:
            # advance also takes labels that the decoder does not read
            return self.advance(state, label, active, chunk)

        closes = rf.compare(label, "==", self.close_id)

        return self._stepped(state, label, rf.where(closes, self._next_chunk(chunk), chunk), active)

    def _next_chunk(self, chunk: Tensor) -> Tensor:
        """
        :param chunk: [batch...] or [batch..., hyps] the chunk of every utterance or of every hypothesis
        :return: the next chunk or the last one again at the end of an utterance. It has the dims of the given chunk.
        """
        return rf.clip_by_value(chunk + 1, clip_value_max=self._last_chunk)

    def _stepped(self, state: DecoderViewState, symbol: Tensor, chunk: Tensor, active: Tensor) -> DecoderViewState:
        """
        :param state: the decoder state
        :param symbol: [batch..., hyps] the alignment label of every hypothesis
        :param chunk: [batch...] or [batch..., hyps] the chunk in which the model emits the next alignment label
        :param active: [batch..., hyps] the hypotheses whose alignment label the decoder reads
        :return: the decoder state after the alignment labels. The other hypotheses keep their state.
        """
        output, decoder = self._step(state.decoder, symbol, chunk, active)

        return DecoderViewState(decoder=decoder, output=rf.where(active, output, state.output))
