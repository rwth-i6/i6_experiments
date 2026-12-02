"""Run cross-tokenizer Qwen and Cohere one-pass recognition development sweeps."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.labelsync_fusion_experiments import run

    return run(gs.OUTPUT_DIR)
