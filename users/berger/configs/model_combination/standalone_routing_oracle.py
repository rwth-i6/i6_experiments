"""Evaluate reference-based routing from completed Open ASR standalones."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.standalone_routing_oracle import run

    return run(gs.OUTPUT_DIR)
