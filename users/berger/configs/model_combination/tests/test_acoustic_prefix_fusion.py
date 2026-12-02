from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from i6_experiments.users.berger.model_pipelines.common import acoustic_prefix_fusion as fusion
from i6_experiments.users.berger.model_pipelines.common.bidirectional_rescoring import transducer_viterbi


def test_ctc_prefix_and_end_cost_match_enumeration_with_repeats():
    probabilities = np.array([[0.4, 0.4, 0.2], [0.4, 0.3, 0.3], [0.2, 0.4, 0.4], [0.2, 0.3, 0.5]])
    scored = fusion.CtcPrefixCosts(np.log(probabilities), blank=0)
    exact = {}
    for path in product(range(3), repeat=len(probabilities)):
        text = tuple(token for i, token in enumerate(path) if token and (not i or path[i - 1] != token))
        exact[text] = exact.get(text, 0) + np.prod(probabilities[np.arange(len(path)), path])
    for text, probability in exact.items():
        prefix_mass = sum(v for target, v in exact.items() if target[: len(text)] == text)
        assert scored.cost(text, end=False) == pytest.approx(-np.log(prefix_mass))
        assert scored.cost(text, end=True) == pytest.approx(-np.log(probability))
    assert np.isinf(scored.cost((1, 1, 1), end=True))


@pytest.mark.parametrize("duration_count,eos", [(None, None), (5, None), (5, 2)])
def test_transducer_end_matches_complete_alignment(duration_count, eos):
    rng = np.random.default_rng(16)
    targets = (1, 1, 2, 1)
    complete = targets if eos is None else (*targets, eos)
    frames = 4
    labels = rng.uniform(0.1, 10, size=(frames, len(complete) + 1, 3))
    durations = (
        None if duration_count is None else rng.uniform(0.1, 10, size=(frames, len(complete) + 1, duration_count))
    )
    contexts = {
        complete[:i]: (labels[:, i], durations[:, i] if durations is not None else None)
        for i in range(len(complete) + 1)
    }
    scorer = fusion.TransducerPrefixCosts(frames, contexts.__getitem__, blank=0, eos=eos)
    complete_cost = transducer_viterbi(labels[..., 0], labels[:, np.arange(len(complete)), complete], durations)
    running = [scorer.cost(targets[:i], end=False) for i in range(len(targets) + 1)]
    assert running == sorted(running)
    assert running[-1] <= complete_cost
    assert scorer.cost(targets, end=True) == pytest.approx(complete_cost)


def test_word_deltas_recover_exact_end_cost_even_when_retokenization_revises_prefix():
    scorer = object.__new__(fusion.AcousticWordScorer)
    scorer.words, scorer.word_ids = ["", ""], {}
    scorer.reset()
    scorer.cost = lambda text, end: {("one", False): 4, ("one two", False): 3, ("one two", True): 9}[text, end]
    one, two = (x[0] for x in scorer.tokenize(["one", " two"]))
    (costs,) = scorer.score([SimpleNamespace(prefix=[scorer.START], tokens=[one, two, scorer.END])])
    assert costs == [4, -1, 6]
    assert sum(costs) == 9
