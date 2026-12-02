"""Audit scale-oracle edits and evaluate minimum Bayes risk rescoring."""


def py():
    from sisyphus import gs

    from i6_experiments.users.berger.model_pipelines.common.consensus_rescoring import run

    return run(gs.OUTPUT_DIR)
