"""Unsupervised training of a discrete HMM over a frozen codebook, on phoneme segments.

The unsupervised counterpart of ``vq/supervised``: the codebook is fixed, quantization is
plain L2, and an epoch recognizes, counts ``p(codeword | label)`` and normalizes. Trained
on ls-100h, segmented on the 960h frame alignment with silence dropped (~3.4M segments),
decoded on the silence-free cv segments. Counting the table from the alignment instead
gives 82.4% held-out segment accuracy and 14.4% PER, the ceiling for these runs.

With the codebook frozen the table is the whole model, so its initialization is the
experiment: each entry is drawn from a normal and each row renormalized
(``NormalTableJob``), and ``sigma`` is the coefficient of variation that survives.

``run_short`` (output folder ``vq_unsupervised``)
    10 epochs with two trigram LMs, ours and a colleague's convolutional LM distilled to
    ARPA. Every sigma = 0.1 run gains 5-7 PER points, no sigma = 1.0 run moves at all: at
    C = 512 sigma 1.0 is the *wide* initialization (about a Dirichlet(1.0) draw), too wide
    for the first search to find coherent structure to sharpen.

``run_3gram`` (``vq_unsupervised_longer``)
    sigma = 0.1 with our trigram to 150 epochs.

``run_higher_order`` (``vq_unsupervised_long``)
    The 5- and 6-gram LM to 100 epochs, over sigma, next to a supervised table (zyang's
    GMM counts for the same codebook) decoded the same way.

``run_cheat_init`` (``vq_unsupervised_long_cheat_init``)
    The same from a supervised table counted on ls-100h: does EM keep or lose it?

``run_viterbi`` (``vq_unsupervised_viterbi``)
    The same with Viterbi instead of forward-backward in the E-step.

``num_epochs`` is not part of an epoch job's hash, so raising it continues a run and
reuses its finished epochs.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    COLLEAGUE_CENTROIDS_K512,
    PHONEME_LM_ZIJIAN_3GRAM,
    GMM_SEGMENT_PHONEMES_LS960,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    ExternalLogPtTableJob,
    FrameClusterAccuracyJob,
    SupervisedVQTableJob,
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
from i6_experiments.example_setups.guided_kmeans.setup.score import (
    FrameErrorRateJob,
    GmmSegmentPhonemesReferenceJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    TABLE_FLOOR,
    build_decode_config,
    build_vq_training,
    silence_free_cv_features,
    silence_free_ls100_features,
)

version = 1

#: ``{name: (path, GB per training task)}``; None is our trigram. RASR loads the LM once
#: per worker: a task needs ~5.6 GB plus NUM_WORKERS times the LM (5-gram 231 MB, 6-gram
#: 1.5 GB, 7-gram 6.3 GB).
LMS = {
    "ours-3gram": (None, 8),
    "zijian-3gram": (PHONEME_LM_ZIJIAN_3GRAM, 16),
    "ours-5gram": (phonetic_lm_dict[5], 24),
    "ours-6gram": (phonetic_lm_dict[6], 30),
}

#: The 5-gram's state space is 40^4 = 2.56M against 1600 for the trigram, which runs at
#: the unpruned default beam.
PRUNED_BEAM_SIZE = 1000

#: Unhashed. Slurm rounds an allocation up to an even core count, so 9 workers + 1 CPU
#: use what 8 + 1 would be given anyway.
NUM_CHUNKS = 30
NUM_WORKERS = 9

DECODE_LM_SCALE = 1.0
DECODE_LOOP_PROB = 0.0

LONG_EXP_DIR = "vq_unsupervised_long"


class _Runs:
    """The trainings and decodes of one output folder.

    :param beam_size: None for the default
    :param forbid_blank: ``<SIL>`` off in the decodes; the segments contain none
    :param error_dir: output folder of the table's segment error on cv
        (``FrameClusterAccuracyJob``), None to leave it out
    :param gmm_reference: also score against the GMM alignment's phoneme sequence
    :param frame_error_rate: also score the decodes' frame labels
    """

    def __init__(self, exp_dir, caption, *, beam_size=None, forbid_blank=True, error_dir="frame_acc",
                 gmm_reference=True, frame_error_rate=False):
        self.exp_dir = exp_dir
        self.beam_size = beam_size
        self.forbid_blank = forbid_blank
        self.error_dir = error_dir
        self.frame_error_rate = frame_error_rate
        self.lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
        self.ls100 = silence_free_ls100_features()
        self.ls100.add_alias(f"guided_kmeans/{exp_dir}/features_ls100_nosil")
        self.cv = silence_free_cv_features()
        self.cv.add_alias(f"guided_kmeans/{exp_dir}/features_cv_nosil")
        self.cv_dataset = DatasetConfig(
            audio_hdf_path=self.cv.out_features,
            sampling_method=SegmentFile(self.cv.out_segments),
            precomputed=True,
        )
        self.gmm_ref = None
        if gmm_reference:
            self.gmm_ref = GmmSegmentPhonemesReferenceJob(
                gmm_hdf_files=GMM_SEGMENT_PHONEMES_LS960,
                features_hdf=self.cv.out_features,
                lexicon=self.lexicon,
            ).out_ref
        self.results = []
        self.segment_errors = []
        self.latex_report = LatexTableReport(
            columns=["lm", "sigma", "seed", "epoch", "mi"]
            + (["frame_err"] if error_dir else [])
            + ["per", "del", "ins", "sub"]
            + (["per_gmm", "del_gmm", "ins_gmm", "sub_gmm"] if gmm_reference else [])
            + (["fer"] if frame_error_rate else [])
            + ["log_likelihood", "posterior_entropy", "dead_clusters"],
            sort_by=["sigma", "lm", "seed"],
            epochs=None,
            drop_empty_rows=True,
            caption=caption,
        )

    def train(self, lm, init, *, num_epochs, decode_epochs, sigma=None, seed=None, table=None,
              use_forward_backward=True):
        """One training from ``table``, or from the ``sigma`` / ``seed`` draw without one.
        ``init`` is the initialization's part of the run name."""
        exp_dir = self.exp_dir
        lm_path, mem = LMS[lm]
        name = f"ls100-nosil_{lm}_{init}"
        _, result = build_vq_training(
            features=self.ls100.out_features,
            lm_path=lm_path,
            sigma=sigma,
            seed=seed,
            table=table,
            num_epochs=num_epochs,
            num_chunks=NUM_CHUNKS,
            lexicon=self.lexicon,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            num_workers=NUM_WORKERS,
            rqmt={"mem": mem},
            max_beam_size=self.beam_size,
            use_forward_backward=use_forward_backward,
        )
        tk.register_output(
            f"guided_kmeans/{exp_dir}/statistics/{name}.json",
            result.out_statistics,
        )
        statistics = clustering_statistics_per_epoch(
            result.out_epoch_statistics, name=name, epoch_offset=1, lexicon=self.lexicon,
        )
        # The table is shaped like a mixture weight matrix, so the mixture diagnostics
        # apply. Every epoch: a flat I(label; codeword) tells a run that has converged
        # from one that never started.
        mi = {
            epoch: self.mutual_information(f"{name}_ep-{epoch}", result.out_artifacts["table"][epoch])
            for epoch in range(0, num_epochs + 1)
        }
        for epoch in decode_epochs:
            self.decode(
                f"{name}_ep-{epoch}", lm_path, result.out_models[epoch],
                result.out_artifacts["table"][epoch], mi[epoch],
                params={
                    "lm": lm,
                    "sigma": init if table is not None else sigma,
                    "seed": "-" if table is not None else seed,
                },
                epoch=epoch, statistics=statistics,
            )

    def mutual_information(self, name, table):
        job = MixtureDiagnosticsJob(table)
        tk.register_output(
            f"guided_kmeans/{self.exp_dir}/table_diagnostics/{name}.json", job.out_diagnostics
        )
        return job.out_mi

    def decode(self, name, lm_path, model_dir, table, mi, *, error_name=None, **row):
        exp_dir = self.exp_dir
        values = {"mi": mi}
        if self.error_dir:
            error_job = FrameClusterAccuracyJob(
                features_hdf=self.cv.out_features,
                alignment=self.cv.out_labels,
                centroids=COLLEAGUE_CENTROIDS_K512,
                table=table,
            )
            tk.register_output(
                f"guided_kmeans/{exp_dir}/{self.error_dir}/{error_name or name}.json",
                error_job.out_diagnostics,
            )
            values["frame_err"] = error_job.out_error_rate
            self.segment_errors.append(error_job.out_error_rate)
        res = decode_and_score(
            name,
            "cv",
            DecodeConfig(
                centroids=COLLEAGUE_CENTROIDS_K512,
                model_dir=model_dir,
                recog_rasr_config=build_decode_config(
                    lm_path, DECODE_LM_SCALE, DECODE_LOOP_PROB,
                    max_beam_size=self.beam_size, forbid_blank=self.forbid_blank,
                ),
                distance_scale=1.0,
                write_frame_labels=True,
            ),
            self.cv_dataset,
            rasr_path=tools.RASR_PATH,
            device="cpu",
            corpus_key="train-other-960",
            gmm_segment_ref=self.gmm_ref,
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{name}_per", res.per)
        if res.per_gmm is not None:
            tk.register_output(f"guided_kmeans/{exp_dir}/per_gmm/{name}_per", res.per_gmm)
        if self.frame_error_rate:
            res.fer = FrameErrorRateJob(res.frame_labels, GMM_ALIGNMENT_CV, self.lexicon).out_fer
            tk.register_output(f"guided_kmeans/{exp_dir}/eval/{name}_fer", res.fer)
            values["fer"] = res.fer
        self.results.append(res)
        self.latex_report.add_row(result=res, values=values, **row)

    def register(self, reduced=False):
        """``reduced``: also the table with the main columns only."""
        plain_report = create_report(self.results)
        for idx, (res, error) in enumerate(zip(self.results, self.segment_errors), start=1):
            plain_report.add_entry(col="6 Frame err.", row=f"{idx}_{res.descriptor}", var=error)
        tk.register_report(
            f"guided_kmeans/{self.exp_dir}/recognition/report_{version}.txt",
            values=plain_report,
            required=True,
        )
        self.latex_report.register(f"guided_kmeans/{self.exp_dir}/tex/report_{version}.tex")
        if reduced:
            self.latex_report.view(columns=[
                "lm", "sigma", "seed", "epoch",
                "per", "del", "ins", "sub",
                "log_likelihood", "l1"
            ]).register(f"guided_kmeans/{self.exp_dir}/tex/report_{version}.reduced.tex")


_CEILING = (
    "The supervised table over the same codebook reaches 82.4\\% held-out segment accuracy "
    "and 14.4\\% PER, which is the ceiling these runs are read against. "
    "'mi' is I(label; codeword) under the model's own table, reference-free "
    "and 0 for the degenerate all-labels-alike solution."
)


def _long_caption(num_epochs):
    return (
        f"Unsupervised discrete-HMM training over a frozen 512-entry codebook, "
        f"continued to {num_epochs} epochs on silence-free ls-100h and decoded on "
        f"silence-free cv at LM scale {DECODE_LM_SCALE}. {_CEILING}"
    )


def run_short():
    exp_dir = "vq_unsupervised"
    runs = _Runs(exp_dir, error_dir=None, caption=(
        f"Unsupervised discrete-HMM training over a frozen 512-entry codebook: "
        f"10 epochs of counting p(codeword|label) under a forward-backward search, "
        f"decoded on silence-free cv at LM scale {DECODE_LM_SCALE}. {_CEILING}"
    ))
    tk.register_output(
        f"guided_kmeans/{exp_dir}/features/ls100_nosil_statistics.json",
        runs.ls100.out_statistics,
    )
    for lm in ("ours-3gram", "zijian-3gram"):
        for sigma in (0.1, 1.0):
            for seed in (42, 43):
                runs.train(lm, f"sigma-{sigma}_seed-{seed}", sigma=sigma, seed=seed,
                           num_epochs=10, decode_epochs=[0, 5, 10])
    runs.register()


def run_3gram():
    runs = _Runs("vq_unsupervised_longer", _long_caption(150), forbid_blank=False,
                 error_dir=None, gmm_reference=False, frame_error_rate=True)
    for seed in (42, 43, 44):
        runs.train("ours-3gram", f"sigma-0.1_seed-{seed}", sigma=0.1, seed=seed,
                   num_epochs=150, decode_epochs=[0, 10, 25, 50, 75, 100, 125, 150])
    runs.register(reduced=True)


#: Sparse on purpose: the per-epoch statistics already say whether a run still moves.
LONG_EPOCHS = dict(num_epochs=100, decode_epochs=[0, 10, 25, 50, 75, 100])


def run_higher_order():
    runs = _Runs(LONG_EXP_DIR, _long_caption(100), beam_size=PRUNED_BEAM_SIZE)
    for lm, sigma, seed in [
        ("ours-5gram", 0.1, 42),
        ("ours-5gram", 0.1, 43),
        ("ours-5gram", 0.02, 42),
        ("ours-5gram", 0.02, 43),
        ("ours-6gram", 0.02, 42),
        ("ours-6gram", 0.02, 43),
        ("ours-5gram", 0.0, 42),
    ]:
        runs.train(lm, f"sigma-{sigma}_seed-{seed}", sigma=sigma, seed=seed, **LONG_EPOCHS)

    # zyang's GMM-counted table: log p(cluster | phoneme), shape [512, 40], which the job
    # turns into the [40, 512] p(codeword | label) of the model here.
    supervised = ExternalLogPtTableJob(
        pt_table=tk.Path(
            "/work/asr4/zyang/mini/work/i6_experiments/users/yang/experiments/"
            "generative_ctc/example_setups/librispeech/phmm/"
            "gmm_alignment_vad_filter_jobs/"
            "BuildAmInitFromCountsJob.ctdAwDvFREto/output/"
            "am_init_log_p_cluster_given_phoneme.pt"
        ),
        centroids=COLLEAGUE_CENTROIDS_K512,
    )
    supervised.add_alias(f"guided_kmeans/{LONG_EXP_DIR}/supervised_table/zyang_k512")
    runs.decode(
        "supervised_zyang-5gram", LMS["ours-5gram"][0], supervised.out_model, supervised.out_table,
        runs.mutual_information("supervised_zyang", supervised.out_table),
        error_name="supervised_zyang",
        params={"lm": "ours-5gram", "sigma": "supervised", "seed": "-"}, epoch=None,
    )
    runs.register(reduced=True)


def run_cheat_init():
    exp_dir = "vq_unsupervised_long_cheat_init"
    runs = _Runs(exp_dir, beam_size=PRUNED_BEAM_SIZE, error_dir="frame_err", caption=(
        f"Unsupervised VQ training with cheating initialisation from the GMM "
        f"alignment over ls-100h, continued to 100 epochs, decoded on "
        f"silence-free cv at LM scale {DECODE_LM_SCALE}. The initial table "
        f"(epoch 0) is p(codeword|phoneme) counted from all training segments; "
        f"subsequent epochs follow the same EM as vq\\_unsupervised\\_long."
    ))
    # heldout_fraction=0: this is initialisation, not evaluation.
    cheat_init_job = SupervisedVQTableJob(
        features_hdf=runs.ls100.out_features,
        labels=runs.ls100.out_labels,
        centroids=COLLEAGUE_CENTROIDS_K512,
        table_floor=TABLE_FLOOR,
        heldout_fraction=0.0,
    )
    cheat_init_job.add_alias(f"guided_kmeans/{exp_dir}/cheat_init_table")
    tk.register_output(
        f"guided_kmeans/{exp_dir}/cheat_init_table/diagnostics.json",
        cheat_init_job.out_diagnostics,
    )
    # The same table from Daniel's pipeline.
    daniel_table = tk.Path(
        "/work/asr3/michel/mann/experiments/2025-05-30--marten-unsupervised/"
        "i6_experiments/example_setups/guided_kmeans/setup/vq_baseline/"
        "SupervisedVQTableJob.3MrPwzkjlHLl/output/table.npy"
    )
    runs.train("ours-5gram", "cheat-init", table=cheat_init_job.out_table, **LONG_EPOCHS)
    runs.train("ours-5gram", "cheat-init-daniel", table=daniel_table, **LONG_EPOCHS)
    runs.register()


def run_viterbi():
    runs = _Runs("vq_unsupervised_viterbi", beam_size=PRUNED_BEAM_SIZE, caption=(
        f"Unsupervised discrete-HMM training with Viterbi (max-approximation) "
        f"search over a frozen 512-entry codebook, 100 epochs on "
        f"silence-free ls-100h, decoded on silence-free cv at LM scale "
        f"{DECODE_LM_SCALE}. Compare against the forward-backward runs in "
        f"vq\\_unsupervised\\_long."
    ))
    for seed in (42, 43):
        runs.train("ours-5gram", f"sigma-0.02_seed-{seed}", sigma=0.02, seed=seed,
                   use_forward_backward=False, **LONG_EPOCHS)
    runs.register()


def py():
    run_short()
    run_3gram()
    run_higher_order()
    run_cheat_init()
    run_viterbi()
