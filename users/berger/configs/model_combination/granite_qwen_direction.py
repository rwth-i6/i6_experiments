"""Run the Granite–Qwen pruning comparison and candidate checks."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.granite_qwen_direction import run

    return run(gs.OUTPUT_DIR)
