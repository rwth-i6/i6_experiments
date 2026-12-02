"""GPU controls: Speech-Qwen 0.6B size ladder, same-family second opinion and a wide-beam compute control."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.strength_controls import run

    return run(gs.OUTPUT_DIR)
