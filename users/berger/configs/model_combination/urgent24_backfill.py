"""Extend the frozen public evaluations to Urgent24 and publish the overall WER table."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.urgent24_backfill import run

    return run(gs.OUTPUT_DIR)
