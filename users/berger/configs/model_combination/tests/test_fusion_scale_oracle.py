from i6_experiments.users.berger.model_pipelines.common.fusion_scale_oracle import positive_weight_winners


def test_scale_oracle_checks_all_positive_intervals_and_keeps_stable_ties():
    # Candidate 2 wins between two crossovers. Candidate 3 lies above the lower
    # envelope, candidates 4 and 5 are a tie and a missing auxiliary cost.
    candidates = [
        {"first_pass_cost": a, "auxiliary_cost": b} for a, b in [(1, 7), (10, 0), (3, 3), (6, 4), (3, 3), (2, None)]
    ]
    assert positive_weight_winners(candidates) == [0, 2, 1]


def test_scale_oracle_discards_negative_only_and_point_only_winners():
    candidates = [{"first_pass_cost": a, "auxiliary_cost": b} for a, b in [(0, 4), (2, 2), (4, 0), (1, 5)]]
    assert positive_weight_winners(candidates) == [0, 2]
