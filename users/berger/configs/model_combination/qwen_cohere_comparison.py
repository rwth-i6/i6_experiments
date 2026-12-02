"""Consolidate the finished public Qwen–Cohere recognition results."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.qwen_cohere_comparison import run

    return run(gs.OUTPUT_DIR)
