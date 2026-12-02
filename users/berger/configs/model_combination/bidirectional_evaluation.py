"""Both Speech Qwen rescoring directions on the public English short-form test suite."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.bidirectional_evaluation import run

    return run(gs.OUTPUT_DIR)
