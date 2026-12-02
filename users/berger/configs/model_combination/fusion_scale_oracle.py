"""Analyze reference-selected weights on finished one-pass and two-pass outputs."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.fusion_scale_oracle import run

    return run(gs.OUTPUT_DIR)
