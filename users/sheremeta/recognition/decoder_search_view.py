import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Hashable, List, Optional, Sequence, Tuple

import torch

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.graph_step import assign
from i6_experiments.users.sheremeta.recognition.decoder_protocol import KeptStateDecoder


@dataclass(frozen=True)
class DecoderViewState:
    """
    The decoder after the symbols of every hypothesis.

    :param decoder: the state of the decoder
    :param output: [batch..., hyps, ...] what the decoder gave for the last symbol it read
    """

    decoder: Any
    output: Tensor


class DecoderSearchView(ABC):
    """
    A model with a decoder as the chunk-synchronous search uses it (see ``SearchView`` in ``decoder_protocol``). The
    decoder reads a symbol when a hypothesis takes it. A subclass gives the step of the decoder and the scores of its
    output.

    The decoder reads every symbol in the chunk where the hypothesis goes on. After a label this is the same chunk.
    After the close symbol it is the next one. It is also the next one after every symbol of a strictly monotonic model.
    After the last chunk of a sequence the decoder reads that chunk again and its output is never scored. Before the
    first chunk the decoder reads the start symbol in chunk 0. A subclass whose decoder takes several steps at the start
    or at a close replaces :meth:`_start` or :meth:`close` and gives the number of these steps.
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
        :param batch_dims: the sequences
        :param vocab_dim: all symbols the model scores including the close symbol
        :param close_id: the close symbol
        :param extends: [vocab] the symbols that are labels
        :param num_chunks: [batch...] the chunks of every sequence
        :param num_frames: the encoder frames that the sequences are padded to
        :param start_id: the symbol of the vocab that the decoder reads first. It is None for a decoder without a start
            symbol.
        :param modules: the modules that run in a step and its scores. Their options must be the same in every search.
        :param strictly_monotonic: whether the model takes one symbol in every chunk
        :param reads_every_symbol: whether the decoder reads every symbol. Otherwise it reads only the labels.
        :param chunk_size: the encoder frames of a chunk
        :param start_steps: the decoder steps before the first symbol of the search
        :param close_steps: the decoder steps that a close symbol takes. It has no effect on a decoder that reads only
            the labels.
        """
        self._decoder = decoder
        self._start_id = start_id
        self._chunk_size = chunk_size
        self._start_steps = start_steps
        self._close_steps = close_steps
        self.batch_dims = list(batch_dims)
        self.vocab_dim = vocab_dim
        self.close_id = close_id
        self.extends = extends
        self.num_chunks = num_chunks
        self.num_frames = num_frames
        self.strictly_monotonic = strictly_monotonic
        self.reads_every_symbol = reads_every_symbol
        self._modules = list(modules)
        self._last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)

    @abstractmethod
    def _step(self, decoder_state: Any, symbol: Tensor, chunk: Tensor, active: Optional[Tensor]) -> Tuple[Tensor, Any]:
        """
        The decoder reads a symbol in a chunk.

        :param decoder_state: the state of the decoder
        :param symbol: [batch..., hyps] the int32 symbol of every hypothesis with the vocab as sparse dim
        :param chunk: [batch...] the chunk of every sequence
        :param active: [batch..., hyps] the hypotheses that read their symbol. The others keep their state. With None
            all hypotheses read their symbol.
        :return: the output of the decoder and its state after the symbol
        """

    @abstractmethod
    def _scores(self, output: Tensor, chunk: Tensor) -> Tensor:
        """
        :param output: [batch..., hyps, ...] what the decoder gave
        :param chunk: [batch...] the chunk of every sequence
        :return: [batch..., hyps, vocab] the log probs of the next symbol in float32
        """

    def _kept_state(self, hyp_dims: Sequence[Dim], num_steps: Optional[int]) -> Any:
        """
        Builds the state of the decoder before its first step. A subclass replaces this if the state also holds encoder
        frames.

        :param hyp_dims: the sequences and the slots
        :param num_steps: the number of decoder steps that the state is allocated for. With None it starts small.
        :return: the state in storage of its own
        """
        return self._decoder.kept_state_rf(hyp_dims=hyp_dims, num_steps=num_steps)

    def _start(self, decoder_state: Any, hyp_dims: Sequence[Dim]) -> Tuple[Tensor, Any]:
        """
        Runs the decoder steps before the first symbol of the search. This class runs one step with the start symbol.

        :param decoder_state: the state from :meth:`_kept_state` with room for these steps
        :param hyp_dims: the sequences and the slots
        :return: the output of the decoder and its state after these steps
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
        Lists what a subclass reads besides the state, the symbols and the parameters.

        :return: tensors such as the encoder output and its lengths on the device
        """
        return []

    @property
    def program(self) -> Hashable:
        """
        :return: the classes, weak references to the modules, the symbols and the options
        """
        modules = tuple(weakref.ref(module) for module in self._modules)
        symbols = self.vocab_dim.dimension, self.close_id, self._start_id

        return type(self), type(self._decoder), modules, symbols, self.strictly_monotonic, self.reads_every_symbol

    def tensors(self, state: DecoderViewState) -> List[torch.Tensor]:
        """
        :param state: the state the search keeps
        :return: every tensor the methods read or write and do not make themselves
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
        :param slots_dim: the slots
        :param num_symbols: the number of symbols per hypothesis that the state is allocated for. These are the labels
            unless the model is strictly monotonic. With None the state starts small.
        :return: the state before the first symbol of the search
        """
        hyp_dims = [*self.batch_dims, slots_dim]
        num_steps = None
        if num_symbols is not None:
            num_steps = num_symbols + self._start_steps
            if self.reads_every_symbol and not self.strictly_monotonic:
                # the decoder also reads a close symbol in every chunk
                num_steps += self._close_steps * -(-self.num_frames // self._chunk_size)

        kept = self._decoder.with_room_rf(self._kept_state(hyp_dims, num_steps), num_steps=self._start_steps)
        output, state = self._start(kept, hyp_dims)
        self._decoder.assign_state_rf(kept, state)

        return DecoderViewState(decoder=kept, output=output)

    def assign(self, target: DecoderViewState, source: DecoderViewState, *, slots: Tensor) -> None:
        """
        Writes a state into some slots of the kept state.

        :param target: the state the search keeps
        :param source: a state made from it
        :param slots: [hyps] the target slot of every source hypothesis
        """
        self._decoder.assign_state_rf(target.decoder, source.decoder, slots=slots)
        assign(target.output, source.output, indices=slots)

    def with_room(self, state: DecoderViewState, *, closes: bool) -> DecoderViewState:
        """
        :param state: the state the search keeps
        :param closes: whether the next symbol is the close symbol
        :return: the same state or its replacement in larger storage
        """
        if closes and not self.reads_every_symbol:
            return state

        decoder = self._decoder.with_room_rf(state.decoder, num_steps=self._close_steps if closes else 1)

        return state if decoder is state.decoder else replace(state, decoder=decoder)

    def select(self, state: DecoderViewState, slots: Tensor) -> DecoderViewState:
        """
        :param state: the state the search keeps
        :param slots: [batch..., hyps] or [hyps] the slot that every hypothesis comes from. Without batch dims all
            sequences take the same slots.
        :return: the state of these hypotheses
        """
        assert slots.sparse_dim is not None

        return DecoderViewState(
            decoder=self._decoder.reorder_state_rf(state.decoder, slots),
            output=rf.gather(state.output, indices=slots, axis=slots.sparse_dim),
        )

    def enter_chunk(self, state: DecoderViewState, chunk: Tensor, active: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param chunk: [batch...] the chunk of every sequence
        :param active: [batch...] the sequences that are not finished
        :return: the same state
        """
        return state

    def log_probs(self, state: DecoderViewState, chunk: Tensor) -> Tensor:
        """
        :param state: a state
        :param chunk: [batch...] the chunk of every sequence
        :return: [batch..., hyps, vocab] the log probs of the next symbol
        """
        return self._scores(state.output, chunk)

    def advance(self, state: DecoderViewState, label: Tensor, active: Tensor, chunk: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param label: [batch..., hyps] the symbol of every active hypothesis. It is a label unless the model is strictly
            monotonic.
        :param active: [batch..., hyps] the hypotheses that take their symbol
        :param chunk: [batch...] the chunk of every sequence
        :return: the state after the symbols that the decoder reads. The other hypotheses keep their state.
        """
        if self.strictly_monotonic:
            # a decoder of the labels reads only the labels and gets 0 in place of the other symbols
            if not self.reads_every_symbol:
                active = rf.logical_and(active, rf.gather(self.extends, indices=label, axis=self.vocab_dim))
                label = rf.where(active, label, 0)

            chunk = self._next_chunk(chunk)

        return self._stepped(state, label, chunk, active)

    def close(self, state: DecoderViewState, active: Tensor, chunk: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param active: [batch..., hyps] the hypotheses that close their chunk
        :param chunk: [batch...] the chunk of every sequence
        :return: the state after the close symbol. It is the given state if the decoder reads only the labels.
        """
        if not self.reads_every_symbol:
            return state

        close = rf.full(
            dims=active.dims, fill_value=self.close_id, dtype="int32", device=active.device, sparse_dim=self.vocab_dim
        )

        return self._stepped(state, close, self._next_chunk(chunk), active)

    def _next_chunk(self, chunk: Tensor) -> Tensor:
        """
        :param chunk: [batch...] the chunk of every sequence
        :return: [batch...] the next chunk or the last one again at the end of a sequence
        """
        return rf.clip_by_value(chunk + 1, clip_value_max=self._last_chunk)

    def _stepped(self, state: DecoderViewState, symbol: Tensor, chunk: Tensor, active: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param symbol: [batch..., hyps] the symbol of every hypothesis
        :param chunk: [batch...] the chunk the decoder reads it in
        :param active: [batch..., hyps] the hypotheses that read their symbol
        :return: the state after the symbols. The other hypotheses keep their state.
        """
        output, decoder = self._step(state.decoder, symbol, chunk, active)

        return DecoderViewState(decoder=decoder, output=rf.where(active, output, state.output))
