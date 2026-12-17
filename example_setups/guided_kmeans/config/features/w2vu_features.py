"""
wav2vec-U features from the LibriSpeech FLAC, end to end in this setup's graph:
rVAD -> wav2vec2-large-lv60 hidden state 15 -> PCA-512 -> RETURNN HDF
(``setup/w2vu_features.py``). Until now these features came from a colleague's
fairseq run; this config makes them, plus the dev/test sets that run never
covered.

**Two PCAs, in this order.**

``compat``
    The colleague's PCA matrix (``constants.W2VU_PCA_COLLEAGUE``). With it the
    pipeline reproduces the features every run so far trained on - to ~2e-6
    relative, checked per utterance with ``scripts/compare_w2vu_features.py`` -
    so 960h results stay comparable to the ls-100h ones and existing models
    decode the new dev/test sets as they are.
``pipeline``
    A PCA fitted here, on train-other-960 minus cv (``w2vu_pca``), so nothing
    comes from outside the graph. Same subspace up to sampling, different
    basis: existing codebooks and models do *not* carry over, so switching is a
    retrain, not a re-decode.

**Data.**

- dev-clean, dev-other, test-clean, test-other: one file each.
- cv: the 2,786 utterances every cv number so far uses (``LS960_CV_SEGMENTS``).
- train: train-other-960 *minus cv*, in ``TRAIN_SHARDS`` random shards. cv lies
  inside LibriSpeech's training audio (287 of its utterances are even in
  train-clean-100), so without the exclusion a 960h run would train on it.

**Running.** ``validation`` is the cheap first step - dev-other only, about
1 CPU-h of VAD and one GPU task - and ``py`` everything::

    app-sis m config/features/w2vu_features.validation
    app-sis m config/features/w2vu_features.py

Cost of ``py``: VAD ~160 CPU-h for train-other-960 (200 tasks) plus ~2 CPU-h
per eval set; two GPU passes over the training audio of ~6-9 GPU-h each (compat
features, pipeline moments); 293 GB of compat train shards. The pipeline-PCA
train shards are another 293 GB and wait behind ``PIPELINE_TRAIN_SHARDS``.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import W2VU_PCA_COLLEAGUE
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import (
    LS960_CV_SEGMENTS,
    Wav2Vec2FeaturesJob,
    w2vu_features,
    w2vu_pca,
)

PREFIX = "guided_kmeans/w2vu_features"
EVAL_SETS = ("dev-clean", "dev-other", "test-clean", "test-other")

#: Random shards of the 960h training set, ~2,300 utterances / 2.4 GB each. 120
#: divides into 40, 20, 10 and 4 - the batch counts per pass a training run
#: would pick - so a batch is always a whole number of shards.
TRAIN_SHARDS = 120

#: The pipeline-PCA training shards: off until the switch-over, for the disk.
PIPELINE_TRAIN_SHARDS = False


def _register(job: Wav2Vec2FeaturesJob, name: str) -> Wav2Vec2FeaturesJob:
    for i, path in job.out_shards.items():
        tk.register_output(f"{PREFIX}/{name}/features.{i:03d}.hdf", path)
    tk.register_output(f"{PREFIX}/{name}/segments.txt", job.out_segments)
    return job


def eval_features(pca: tk.Path, pca_name: str, keys=EVAL_SETS):
    return {
        key: _register(w2vu_features(key, pca, alias=f"{PREFIX}/{pca_name}/{key}"), f"{pca_name}/{key}")
        for key in keys
    }


def cv_features(pca: tk.Path, pca_name: str) -> Wav2Vec2FeaturesJob:
    job = w2vu_features(
        "train-other-960", pca, segments=LS960_CV_SEGMENTS, alias=f"{PREFIX}/{pca_name}/cv"
    )
    return _register(job, f"{pca_name}/cv")


def train_features(pca: tk.Path, pca_name: str) -> Wav2Vec2FeaturesJob:
    job = w2vu_features(
        "train-other-960",
        pca,
        exclude_segments=LS960_CV_SEGMENTS,
        num_shards=TRAIN_SHARDS,
        alias=f"{PREFIX}/{pca_name}/train-other-960",
    )
    return _register(job, f"{pca_name}/train-other-960")


def pipeline_pca():
    job = w2vu_pca(alias=f"{PREFIX}/pipeline_pca")
    tk.register_output(f"{PREFIX}/pipeline_pca/pca", job.out_pca)
    tk.register_output(f"{PREFIX}/pipeline_pca/report.json", job.out_report)
    return job


def validation():
    """dev-other with the colleague's PCA - compare against their raw dev-other features."""
    eval_features(W2VU_PCA_COLLEAGUE, "compat", keys=("dev-other",))


def py():
    eval_features(W2VU_PCA_COLLEAGUE, "compat")
    cv_features(W2VU_PCA_COLLEAGUE, "compat")
    train_features(W2VU_PCA_COLLEAGUE, "compat")

    pca = pipeline_pca().out_pca
    eval_features(pca, "pipeline")
    cv_features(pca, "pipeline")
    if PIPELINE_TRAIN_SHARDS:
        train_features(pca, "pipeline")
