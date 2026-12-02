"""Run Qwen-first alignment fusion development pilots."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.acoustic_prefix_experiments import run

    return run(gs.OUTPUT_DIR)
