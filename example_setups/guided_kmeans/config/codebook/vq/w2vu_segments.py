"""Unsupervised VQ training on wav2vec-U-style k-means segments.

Uses precomputed mean-pooled features from schmitt's pipeline, which mirrors the
wav2vec-U paper: silence removed from the audio, layer-14 features of wav2vec2-large
(60kh, no fine-tuning), boundaries from a k=128 k-means, 512-dim PCA features mean-pooled
over those boundaries. Train is his ls-960h HDF filtered to ls-100h (28,234 sequences), cv
the same HDF filtered to the cv subset of ``vq/segments``, so results compare directly.

``run_scratch`` (output folder ``vq_unsupervised_wav2vecUseg``)
    100 epochs from the sigma = 0.02 draw with loop and silence probabilities 0.3.

``run_finetune`` (``vq_finetune_wav2vecUseg``)
    30 epochs from the epoch-100 table of ``vq/segments``'s sigma = 0.02, seed 42, 5-gram
    run, over the label-loop and label-to-silence probabilities: which transition
    settings keep the quality of the converged model on these segments?
"""

from sisyphus import tk

from i6_core.text import PipelineJob

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    phonetic_lm_dict,
)
from i6_experiments.example_setups.guided_kmeans.setup.statistics_jobs import (
    MixtureDiagnosticsJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    decode_and_score,
    DecodeConfig,
)
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import (
    DatasetConfig,
    SegmentFile,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    LatexTableReport,
    clustering_statistics_per_epoch,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_segmentation import (
    FilterHdfByTagsJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    build_decode_config,
    build_vq_training,
    silence_free_cv_features,
    silence_free_ls100_features,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.vq import segments

SCRATCH_EXP_DIR = "vq_unsupervised_wav2vecUseg"
FINETUNE_EXP_DIR = "vq_finetune_wav2vecUseg"
version = 1

# ls-960h train shards (tagged train-other-960/UTT/UTT)
WAV2VECUSEG_TRAIN_SHARDS = [
    tk.Path(
        "/u/schmitt/experiments/2026_04_09_unsupervised_asr/work"
        "/i6_experiments/users/schmitt/experiments/exp2025_10_02_shared_enc"
        f"/librispeech/data/wav2vec/DumpNumpyFeaturesToHdfJobV2.1U3cnBFDVhdm/output/data_{i}.hdf"
    )
    for i in range(10)
]

# Static filter file: ls-100h tags in schmitt's train-other-960/UTT/UTT format.
# Generated once from ls100h-segments.txt cross-referenced with the HDF tags.
LS100H_WAV2VECUSEG_HDF_TAGS = tk.Path(
    "/u/lkleppel/experiments/20260520_unsupervised_asr/output"
    "/guided_kmeans/w2vu_segmentation/ls100h_wav2vecUseg_hdf_tags.txt"
)

LM_PATH = phonetic_lm_dict[5]
SIGMA = 0.02
SEED = 42
BEAM_SIZE = 1000
NUM_CHUNKS = 30
NUM_WORKERS = 12
DECODE_LM_SCALE = 1.0

#: ``run_finetune``: (loop probability, label-to-silence probability). Silence loops with the
#: same probability as the labels.
FINETUNE_PROBS = [
    (0.0, 0.0),  # no loops, silence forbidden
    (0.3, 0.3),  # loops and silence entry equally penalized
    (0.3, 0.5),  # moderate loops, silence less penalized than loops
    (0.5, 0.3),  # strong loops, silence more penalized than loops
    (0.5, 0.5),  # strong loops, silence and loops equally penalized
]


class _Runs:
    """The trainings and decodes of one output folder."""

    def __init__(self, exp_dir, caption, param_columns):
        self.exp_dir = exp_dir
        self.lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
        self.train_features = FilterHdfByTagsJob(
            feature_hdfs=WAV2VECUSEG_TRAIN_SHARDS,
            keep_tags=LS100H_WAV2VECUSEG_HDF_TAGS,
            rqmt={"cpu": 2, "mem": 16, "time": 4},
        )
        self.train_features.add_alias(f"guided_kmeans/{exp_dir}/filter_train_to_ls100h")

        # The cv segment list has standard corpus/speaker/utt tags; schmitt's HDF uses
        # corpus/utt/utt.
        cv = silence_free_cv_features()
        cv.add_alias(f"guided_kmeans/{exp_dir}/features_cv_nosil_ref")
        cv_tags = PipelineJob(
            cv.out_segments,
            ["sed 's|^\\([^/]*\\)/[^/]*/\\(.*\\)$|\\1/\\2/\\2|'"],
            zip_output=False,
            mini_task=True,
        )
        cv_features = FilterHdfByTagsJob(
            feature_hdfs=WAV2VECUSEG_TRAIN_SHARDS,
            keep_tags=cv_tags.out,
            rqmt={"cpu": 2, "mem": 16, "time": 2},
        )
        cv_features.add_alias(f"guided_kmeans/{exp_dir}/filter_cv")
        self.cv_dataset = DatasetConfig(
            audio_hdf_path=cv_features.out_features,
            # SegmentFile filters the bliss corpus for ref generation; the HDF is
            # already filtered, so apply_whitelist=False keeps it from being
            # filtered a second time (with mismatched tags).
            sampling_method=SegmentFile(cv.out_segments),
            precomputed=True,
            apply_whitelist=False,
        )
        self.results = []
        self.latex_report = LatexTableReport(
            columns=param_columns + [
                "epoch", "mi", "per", "del", "ins", "sub",
                "log_likelihood", "posterior_entropy", "dead_clusters",
            ],
            sort_by=param_columns,
            epochs=None,
            drop_empty_rows=True,
            caption=caption,
        )

    def train(self, name, *, loop_prob, blank_prob, num_epochs, decode_epochs, params, table=None,
              write_frame_labels):
        """One training from ``table``, or from the ``SIGMA`` / ``SEED`` draw without one,
        decoded with the transitions it trained with."""
        exp_dir = self.exp_dir
        _, result = build_vq_training(
            features=self.train_features.out_features,
            lm_path=LM_PATH,
            sigma=SIGMA,
            seed=SEED,
            table=table,
            num_epochs=num_epochs,
            num_chunks=NUM_CHUNKS,
            lexicon=self.lexicon,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            num_workers=NUM_WORKERS,
            rqmt={"mem": 24},
            max_beam_size=BEAM_SIZE,
            loop_prob=loop_prob,
            silence_loop_prob=loop_prob,
            # 0.0 forbids silence (a score of inf); None would make it free.
            label_to_blank_probability=blank_prob,
        )
        tk.register_output(
            f"guided_kmeans/{exp_dir}/statistics/{name}.json",
            result.out_statistics,
        )
        statistics = clustering_statistics_per_epoch(
            result.out_epoch_statistics, name=name, epoch_offset=1, lexicon=self.lexicon,
        )
        diagnostics = {
            epoch: MixtureDiagnosticsJob(result.out_artifacts["table"][epoch])
            for epoch in range(0, num_epochs + 1)
        }
        for epoch, job in diagnostics.items():
            tk.register_output(
                f"guided_kmeans/{exp_dir}/table_diagnostics/{name}_ep-{epoch}.json",
                job.out_diagnostics,
            )
        decode_rasr_config = build_decode_config(
            LM_PATH, DECODE_LM_SCALE, loop_prob,
            max_beam_size=BEAM_SIZE,
            forbid_blank=blank_prob == 0.0,
            decode_silence_loop_prob=loop_prob,
            label_to_blank_probability=blank_prob if blank_prob > 0.0 else None,
        )
        for epoch in decode_epochs:
            decode_name = f"{name}_ep-{epoch}"
            res = decode_and_score(
                decode_name,
                "cv",
                DecodeConfig(
                    centroids=COLLEAGUE_CENTROIDS_K512,
                    model_dir=result.out_models[epoch],
                    recog_rasr_config=decode_rasr_config,
                    distance_scale=1.0,
                    write_frame_labels=write_frame_labels,
                ),
                self.cv_dataset,
                rasr_path=tools.RASR_PATH,
                device="cpu",
                corpus_key="train-other-960",
            )
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
            self.results.append(res)
            self.latex_report.add_row(
                result=res, params=params, epoch=epoch, statistics=statistics,
                values={"mi": diagnostics[epoch].out_mi},
            )

    def register(self):
        tk.register_report(
            f"guided_kmeans/{self.exp_dir}/recognition/report_{version}.txt",
            values=create_report(self.results),
            required=True,
        )
        self.latex_report.register(f"guided_kmeans/{self.exp_dir}/tex/report_{version}.tex")


def run_scratch():
    runs = _Runs(SCRATCH_EXP_DIR, param_columns=["sigma", "lm", "seed"], caption=(
        f"Unsupervised discrete-HMM training on wav2vec-U k=128 segmented "
        f"ls-100h features (schmitt pipeline: silence-removed, layer-14, "
        f"512-dim PCA mean-pooled over k-means boundaries), decoded on the "
        f"same held-out train-other-960 CV subset as vq\\_unsupervised\\_long "
        f"at LM scale {DECODE_LM_SCALE}. "
        f"Compare against vq\\_unsupervised\\_long to isolate the effect of the "
        f"boundary detector."
    ))
    tk.register_output(
        f"guided_kmeans/{SCRATCH_EXP_DIR}/train_features_ls100h.hdf",
        runs.train_features.out_features,
    )
    runs.train(
        f"ls100-wav2vecUseg_ours-5gram_sigma-{SIGMA}_seed-{SEED}",
        loop_prob=0.3, blank_prob=0.3,
        num_epochs=100, decode_epochs=[0, 10, 25, 50, 75, 100],
        params={"lm": "ours-5gram", "sigma": SIGMA, "seed": SEED},
        write_frame_labels=True,
    )
    runs.register()


def run_finetune():
    num_epochs = 30
    source_epochs = segments.LONG_EPOCHS["num_epochs"]
    runs = _Runs(FINETUNE_EXP_DIR, param_columns=["loop_prob", "blank_prob"], caption=(
        f"Transition-probability sweep: warm-started from epoch {source_epochs} "
        f"of vq\\_unsupervised\\_long (sigma={SIGMA}, seed={SEED}, "
        f"5-gram, silence-free ls-100h), finetuned for {num_epochs} epochs on "
        f"wav2vecUseg (k=128) segmented ls-100h. silence\\_loop = loop\\_prob always. "
        f"Decode LM scale {DECODE_LM_SCALE}."
    ))
    # The source run, argument for argument, so its finished jobs are reused.
    _, source = build_vq_training(
        features=silence_free_ls100_features().out_features,
        lm_path=LM_PATH,
        sigma=SIGMA,
        seed=SEED,
        num_epochs=source_epochs,
        num_chunks=segments.NUM_CHUNKS,
        lexicon=runs.lexicon,
        alias_prefix=f"guided_kmeans/{segments.LONG_EXP_DIR}/ls100-nosil_ours-5gram_sigma-{SIGMA}_seed-{SEED}",
        num_workers=segments.NUM_WORKERS,
        rqmt={"mem": 24},
        max_beam_size=segments.PRUNED_BEAM_SIZE,
    )
    for loop_prob, blank_prob in FINETUNE_PROBS:
        # 0.3 -> '03' in the run names
        loop_tag, blank_tag = (f"{p:.1f}".replace(".", "") for p in (loop_prob, blank_prob))
        runs.train(
            f"ls100-wav2vecUseg_finetune-from-5gram-s{SEED}_loop{loop_tag}_blank{blank_tag}",
            loop_prob=loop_prob, blank_prob=blank_prob,
            num_epochs=num_epochs, decode_epochs=[0, 2, 5, 10, 20, 30],
            table=source.out_artifacts["table"][source_epochs],
            params={"loop_prob": loop_prob, "blank_prob": blank_prob},
            write_frame_labels=False,
        )
    runs.register()


def py():
    run_scratch()
    run_finetune()
