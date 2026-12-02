"""Compare development-selected fusion policies on cached candidate scores."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.adaptive_rescoring import run

    return run(gs.OUTPUT_DIR)
