import pytest

from i6_experiments.users.berger.model_pipelines.common import bidirectional_evaluation as evaluation


def dev_rows():
    rows = []
    qwen = evaluation.SPEECH_QWEN
    for _, model, _ in evaluation.MODELS:
        for generator, rescorer, trials in (
            (model, qwen, ((0.5, 1, 7), (0.75, 3, 4), (1.0, 4, 3))),
            (qwen, model, ((0.5, 3, 3), (0.75, 2, 5), (1.0, 4, 3))),
        ):
            for scale, a_wer, b_wer in trials:
                for dataset, wer in (("a", a_wer), ("b", b_wer)):
                    rows.append(
                        dict(
                            generator=generator,
                            rescorer=rescorer,
                            condition=scale,
                            dataset=dataset,
                            score=dict(wer_percent=wer),
                        )
                    )
    return rows


def test_select_scales_uses_both_development_sets_and_directions():
    selected = evaluation.select_scales(dev_rows(), ("a", "b"))
    assert len(selected) == 2 * len(evaluation.MODELS)
    for row in selected:
        # Forward prefers the equally weighted 3.5 over 4.0 and breaks the
        # 0.75 vs 1.0 tie by scale; reverse has a different winner.
        assert row["scale"] == (0.5 if row["generator"] == evaluation.SPEECH_QWEN else 0.75)


def test_select_scales_rejects_result_missing_a_dev_set():
    with pytest.raises(ValueError, match="Incomplete development coverage"):
        evaluation.select_scales(dev_rows()[:-1], ("a", "b"))
