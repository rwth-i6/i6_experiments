"""When fusion beats the strongest standalone: gain cells, per-domain calibration and null oracle (CPU only)."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.fusion_circumstances import run

    return run(gs.OUTPUT_DIR)
