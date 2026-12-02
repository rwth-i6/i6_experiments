"""Merge Qwen and Cohere n-best lists and score all candidates under both models."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.union_rescoring import run

    return run(gs.OUTPUT_DIR)
