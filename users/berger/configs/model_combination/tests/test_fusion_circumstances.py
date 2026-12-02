import random

import numpy as np

from i6_experiments.users.berger.model_pipelines.common.fusion_circumstances import (
    calibration_mask,
    ranks,
    select,
    shuffled,
    spearman,
)


def test_ranks_average_ties_and_spearman_sign():
    assert ranks([3, 1, 3, 2]).tolist() == [2.5, 0, 2.5, 1]
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1


def test_calibration_draws_whole_clusters_until_budget():
    words = np.array([100, 300, 50, 400, 150])
    mask = calibration_mask(words, 350, np.random.default_rng(0))
    assert words[mask].sum() >= 350
    # Removing the last drawn cluster must fall below the budget.
    assert any(words[mask].sum() - w < 350 for w in words[mask])
    assert not mask.all()


def test_selection_keeps_default_within_margin():
    wer = {0: 5.00, 1: 4.95, 2: 4.80}
    assert select(wer, [0, 1], 0, 0.10) == 0
    assert select(wer, [0, 1, 2], 0, 0.10) == 2
    assert select(wer, [0, 1], 0, 0.0) == 1


def test_shuffle_keeps_unscorable_positions_and_multiset():
    costs = [1.0, None, 3.0, 2.0]
    out = shuffled(costs, random.Random(1))
    assert out[1] is None and sorted(c for c in out if c is not None) == [1.0, 2.0, 3.0]


def test_strength_controls_cover_both_directions_for_every_auxiliary():
    from i6_experiments.users.berger.model_pipelines.common.bidirectional_experiments import MODELS
    from i6_experiments.users.berger.model_pipelines.common.strength_controls import Q06, conditions

    pairs = {(c["generator"], c["rescorer"]) for c in conditions()}
    for _, model, _ in MODELS:
        assert (Q06, model) in pairs and (model, Q06) in pairs
    assert len({c["slug"] for c in conditions()}) == len(conditions())
