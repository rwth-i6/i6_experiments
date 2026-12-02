"""Evaluate the development-tuned one-pass fusion on the full held-out suite."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.labelsync_fusion_evaluation import run

    return run(gs.OUTPUT_DIR)
