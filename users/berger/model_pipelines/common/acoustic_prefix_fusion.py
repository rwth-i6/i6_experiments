"""Audio-conditioned alignment costs for wordwise fusion into Qwen search."""

import math
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import torch

from .bidirectional_rescoring import fixed_tokens
from .labelsync_fusion import decode_piece_word


class CtcPrefixCosts:
    """CTC prefix mass during search and exact transcript mass at EOS."""

    def __init__(self, log_probs, blank):
        self.log_probs = np.asarray(log_probs, dtype=np.float64)
        if not len(self.log_probs) or not np.isfinite(self.log_probs).all():
            raise ValueError("CTC prefix scoring requires nonempty, finite log probabilities")
        self.blank = blank
        self.cumulative = np.pad(np.cumsum(self.log_probs, axis=0), ((1, 0), (0, 0)))
        self.state = lru_cache(maxsize=2048)(self._state)

    def _state(self, prefix):
        blank_sum = self.cumulative[:, self.blank]
        if not prefix:
            return blank_sum, np.full_like(blank_sum, -np.inf), 0.0
        label = prefix[-1]
        parent_blank, parent_label, _ = self.state(prefix[:-1])
        source = parent_blank[:-1]
        if prefix[-2:-1] != prefix[-1:]:
            source = np.logaddexp(source, parent_label[:-1])
        # Each first arrival at this prefix defines a disjoint event. Summing
        # unrestricted suffixes gives one, so only the first-arrival cost remains.
        hits = source + self.log_probs[:, label]
        label_sum = self.cumulative[:, label]
        emitted = label_sum[1:] + np.logaddexp.accumulate(source - label_sum[:-1])
        label_state = np.pad(emitted, (1, 0), constant_values=-np.inf)
        blank_state = blank_sum[1:] + np.logaddexp.accumulate(label_state[:-1] - blank_sum[:-1])
        blank_state = np.pad(blank_state, (1, 0), constant_values=-np.inf)
        return blank_state, label_state, float(-np.logaddexp.reduce(hits))

    def cost(self, prefix, *, end):
        earliest = len(prefix) + sum(left == right for left, right in zip(prefix, prefix[1:]))
        if earliest > len(self.log_probs):
            return math.inf
        blank, emission, prefix_cost = self.state(prefix)
        return float(-np.logaddexp(blank[-1], emission[-1])) if end else prefix_cost


def blank_closure(arrival, blank, duration_costs):
    """Advance along blanks from every arrival frame under the Viterbi objective."""
    if duration_costs is None:
        cumulative = np.r_[0.0, np.cumsum(blank, dtype=np.float64)]
        return cumulative + np.minimum.accumulate(arrival - cumulative)
    frontier = arrival.copy()
    frames = len(blank)
    for t in range(frames):
        n = min(len(duration_costs[t]) - 1, frames - t)
        next_frames = frontier[t + 1 : t + n + 1]
        np.minimum(next_frames, frontier[t] + blank[t] + duration_costs[t, 1 : n + 1], out=next_frames)
        # The reference scorer clips positive advances to the end of the audio.
        if n < len(duration_costs[t]) - 1:
            frontier[-1] = min(frontier[-1], frontier[t] + blank[t] + np.min(duration_costs[t, n + 1 :]))
    return frontier


def label_arrival(frontier, label, duration_costs):
    costs = frontier[:-1] + label
    result = np.full_like(frontier, np.inf)
    if duration_costs is None:
        result[:-1] = costs
    else:
        frames = len(costs)
        for d in range(duration_costs.shape[1]):
            dest = np.minimum(np.arange(frames) + d, frames)
            np.minimum.at(result, dest, costs + duration_costs[:, d])
    return result


class TransducerPrefixCosts:
    """Viterbi prefix arrival and complete alignment for RNN-T and TDT."""

    def __init__(self, frames, score_context, blank, eos=None):
        self.frames, self.blank, self.eos = frames, blank, eos
        self.arrival = lru_cache(maxsize=1024)(self._arrival)
        self.frontier = lru_cache(maxsize=1024)(self._frontier)
        self.scores = lru_cache(maxsize=128)(score_context)

    def _arrival(self, prefix):
        if prefix:
            parent = prefix[:-1]
            labels, durations = self.scores(parent)
            return label_arrival(self.frontier(parent), labels[:, prefix[-1]], durations)
        arrival = np.full(self.frames + 1, np.inf)
        arrival[0] = 0.0
        return arrival

    def _frontier(self, prefix):
        costs, durations = self.scores(prefix)
        return blank_closure(self.arrival(prefix), costs[:, self.blank], durations)

    def cost(self, prefix, *, end):
        if end and self.eos is not None:
            prefix = (*prefix, self.eos)
        return float(self.frontier(prefix)[-1]) if end else float(np.min(self.arrival(prefix)))


class AcousticWordScorer:
    """Retokenize the complete prefix and charge changes in alignment cost."""

    START, END = 0, 1
    REJECTION_COST = 10000.0

    def __init__(self, repo, family):
        from .hf_benchmark import HfBenchmarkAdapter
        from .parakeet_tdt import load_model

        if family not in ("ctc", "rnnt", "tdt"):
            raise ValueError(f"Unsupported alignment scorer: {family}")
        self.family = family
        self.backend = load_model(repo, "cuda") if family == "tdt" else HfBenchmarkAdapter(repo, family)
        self.tokenizer = self.backend[1].tokenizer if family == "tdt" else self.backend.tokenizer
        # RASR reuses its word tokenizations between segments. These IDs must
        # retain their meanings even when the audio-dependent caches are cleared.
        self.word_ids = {}
        self.words = ["", ""]
        self.alignment = None

    def set_audio(self, waveform):
        from .parakeet_tdt import encoder_frames, waveform_inputs

        if isinstance(self.alignment, CtcPrefixCosts):
            self.alignment.state.cache_clear()
        elif self.alignment is not None:
            for cache in (self.alignment.arrival, self.alignment.frontier, self.alignment.scores):
                cache.cache_clear()
        if self.family == "ctc":
            logits = self.backend.ctc_logits(self.backend.inputs(waveform))
            self.alignment = CtcPrefixCosts(logits.float().log_softmax(-1).cpu().numpy(), self.backend.blank)
        else:
            if self.family == "tdt":
                self.model, processor = self.backend
                self.frames = encoder_frames(self.model, waveform_inputs(processor, waveform, "cuda"))
                self.blank = self.model.config.blank_token_id
                eos = self.model.generation_config.eos_token_id
            else:
                self.backend.encode(waveform)
                self.model = self.backend.model
                self.frames = self.backend.encoder[0, : self.backend.num_frames]
                self.blank, eos = self.backend.blank, None
            self.alignment = TransducerPrefixCosts(len(self.frames), self._joint_row, self.blank, eos)

    def _joint_row(self, prefix):
        device = self.frames.device
        history = torch.tensor([[self.blank, *prefix]], device=device)
        prediction = self.model.decoder(history, cache=None)[:, -1:, :]
        logits = self.model.joint(decoder_hidden_states=prediction, encoder_hidden_states=self.frames[:, None, :])
        vocab = self.model.config.vocab_size
        logits = logits[:, 0].float()
        costs = -logits[:, :vocab].log_softmax(-1).cpu().numpy()
        durations = (-logits[:, vocab:].log_softmax(-1).cpu().numpy()) if self.family == "tdt" else None
        return costs, durations

    def reset(self):
        self.requests = self.completed = self.rejected = 0
        self.prefix_costs = OrderedDict({(): 0.0})

    def initial_tokens(self):
        return [self.START]

    def sentence_end_tokens(self):
        return [self.END]

    def spelling_variants(self, words):
        return [[decode_piece_word(word, "qwen")] for word in words]

    def tokenize(self, texts):
        result = []
        for text in texts:
            if text not in self.word_ids:
                self.word_ids[text] = len(self.words)
                self.words.append(text)
            result.append([self.word_ids[text]])
        return result

    def cost(self, text, *, end):
        ids = fixed_tokens(self.tokenizer, text, self.family)
        return math.inf if ids is None else self.alignment.cost(tuple(ids), end=end)

    def _prefix_cost(self, history, *, end):
        if not end and history in self.prefix_costs:
            self.prefix_costs.move_to_end(history)
            return self.prefix_costs[history]
        cost = self.cost("".join(self.words[i] for i in history), end=end)
        if not math.isfinite(cost):
            self.rejected += 1
            cost = self.REJECTION_COST
        if not end:
            self.prefix_costs[history] = cost
            if len(self.prefix_costs) > 1024:
                self.prefix_costs.popitem(last=False)
        return cost

    def score(self, requests):
        result = []
        for request in requests:
            if not request.prefix or request.prefix[0] != self.START or self.END in request.prefix:
                raise ValueError("Invalid alignment scorer history")
            self.requests += 1
            history = tuple(request.prefix[1:])
            previous = self._prefix_cost(history, end=False)
            costs = []
            for token in request.tokens:
                end = token == self.END
                if end:
                    self.completed += 1
                else:
                    history += (token,)
                total = self._prefix_cost(history, end=end)
                costs.append(total - previous)
                previous = total
            result.append(costs)
        return result
