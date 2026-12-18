"""The successful 2-states HMM run, continued from epoch 100 with the RASR forward-backward search.

The reference is ``gmm_weights/boundary_bonus``'s bonus-0.5 arm with the segment codebook: a
Gaussian mixture over the frozen k512 codebook (weights only, tau=4), trained on the
silence-free ls-100h frames with free segmentation, S=2 tied states, loop 0.2061 at
transition scale 0.35, LM 5-gram at scale 1.0 with the sentence-end score, AM scale
0.35, from an exactly uniform table, by the ``backoff_fb`` CUDA op. Its free-segmentation
PER sits on a plateau for long (69.0% at 100, 58.6% at 150) and drops to 21.0% by 200.

Here the same model is trained on from his epoch-100 checkpoint, with only the training
search swapped: RASR's forward-backward search with ``num_hmm_states=2``
(``tools.RASR_PATH_FORWARD_BACKWARD_HMM_STATES``) instead of the CUDA op. Epoch k of this
run produces the model of update 100 + k, and it is decoded exactly as his run is, every
5 updates from 105 to 200, so the two PER curves can be laid on top of each other.

A from-scratch control (``SCRATCH_BEAM_SIZES``) runs his model from its start, the exactly
uniform table, with the RASR search: whether the beam lets training get off the ground at
all, separated from the silence and codebook of ``vq_gmm_rasr_fb_raw``.

**Equivalence with the CUDA op**, checked on his epoch-100 model for 5 cv sequences
against the op's exact float64 reference: with silence as an ordinary label
(``silence_as_label``: 2 states, label transitions, LM token ``<SIL>``, as the op models
it), the only difference left is RASR's beam. At beam 100000 log Z agrees to 0.05 nats
and the per-frame label posteriors to 0.0008 (total variation); at beam 10000 to 0.9 nats
and 0.015, at beam 1000 to 5 nats and 0.064. As the blank RASR uses by default, silence
has one state and gets half the op's posterior mass, which leaves a 0.024 difference at
any beam.
"""

import math
import re

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
    GMM_ALIGNMENT_CV,
    GMM_ALIGNMENT_LS960_FRAME,
    INPUT_DATA as input_data,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    NormalTableJob,
    SelectCovJob,
    chunked_clustering,
    mixture_flavor,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.flavors import (
    label_covariance_flavor,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    create_recog_rasr_config,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    decode_and_score,
    DecodeConfig,
)
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import (
    DatasetConfig,
    SegmentFile,
)
from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    Column,
    LatexTableReport,
    TextTableReport,
    param,
    relabel,
)
from i6_experiments.example_setups.guided_kmeans.setup.score import FrameErrorRateJob
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    silence_free_cv_features,
)

exp_dir = "vq_gmm_rasr_fb_warmstart"
version = 1

#: His epoch-100 model (GuidedClusteringEpochJob alias epoch_100 of the bonus-0.5
#: segment-codebook arm): centroids.npy (the frozen k512 codebook), covs.npy (tau * the
#: global covariance) and mixtures.npy (the trained weights). In his work directory.
BRANCH_EPOCH = 100
BRANCH_MODEL = (
    "/work/asr4/mann/experiments/2026-06-09--guided-k-means/work/i6_experiments/example_setups/"
    "guided_kmeans/setup/chunked_clustering/GuidedClusteringEpochJob.FQnnugTx2gAG/output/model"
)

# -- the reference arm, as in gmm_weights/boundary_bonus --------------------------------------
NUM_LABELS = 40
LM_ORDER = 5
LM_SCALE = 1.0
AM_SCALE = 0.35
NUM_STATES = 2
TRANSITION_SCALE = 0.35
#: The LM's measured cost of one more phoneme, and the share the topology pays back.
LM_PHONEME_COST = 1.888
BONUS_FRACTION = 0.5
MIXTURE_FLOOR = 1e-2


def bonus_lambda(fraction: float) -> float:
    """Per-state lambda for a per-phoneme bonus of ``fraction`` of the LM cost,
    rounded exactly as in gmm_weights/boundary_bonus so the loop probability is the same to the bit."""
    return round(-fraction * LM_PHONEME_COST / NUM_STATES, 3) + 0.0


def loop_for_lambda(lam: float, transition_scale: float) -> float:
    """``p = sigmoid(lambda / ts)``."""
    return 1.0 / (1.0 + math.exp(-lam / transition_scale))


LOOP_PROB = loop_for_lambda(bonus_lambda(BONUS_FRACTION), TRANSITION_SCALE)  # 0.2061...

# -- the RASR training search ---------------------------------------------------------
#: States kept per frame, one arm each. The CUDA op is exact; see the module docstring
#: for what the beam costs in accuracy. 1000 is the practical setting, 10000 close to
#: the op's exact sum and ~11x slower per sequence: if the 1000 arm leaves his curve,
#: the 10000 arm says whether the beam is why. The 1000 arm turned out to train faster
#: than his exact run, with sharper posteriors than the exact ones (entropy -18% on his
#: epoch-100 model); 100 takes that further (entropy -41%, argmax agreement 84%, and the
#: label counts start to move: count TV 0.07 vs 0.023), to see whether sharpening keeps
#: helping or the distortion takes over.
BEAM_SIZES = [100, 1000, 10000]
#: Warm-start epochs per arm: 100 reaches update 200, his 21% model. The beam-10000 arm
#: stops at update 105, a single comparison point against beam 1000: at ~5.5 h per epoch
#: (beam 1000: ~30 min since the parent fix) a full run is not worth it, and a cheaper
#: pruning setting is better found offline (score-threshold sweep on the equivalence check).
NUM_EPOCHS = {100: 100, 1000: 100, 10000: 5}

# -- evaluation, as in gmm_weights/boundary_bonus -----------------------------------------------
#: Updates decoded, as his LONG_DECODE_EPOCHS from the branch on. The branch point
#: itself is decoded too: it is his model, so it must reproduce his 69.0% exactly.
DECODE_UPDATES = list(range(BRANCH_EPOCH, BRANCH_EPOCH + max(NUM_EPOCHS.values()) + 1, 5))

# -- the from-scratch control ---------------------------------------------------------
#: His run from its start, an exactly uniform table (as his, NormalTableJob at sigma=0),
#: with the RASR search. The raw-feature run (vq_gmm_rasr_fb_raw) did not learn from
#: scratch at beam 1000; this separates the beam from the silence and the codebook. At a
#: uniform start beam 1000's posteriors are far from exact (TV 0.33 against beam 100000 on
#: a 200-frame sequence, vs 0.064 on his epoch-100 model). Decoded every 5 epochs, as his.
SCRATCH_BEAM_SIZES = [1000]
#: Stopped on 2026-11-04 after epoch 88 (planned: 200): flat at oracle PER 83.5-83.7 since
#: epoch 15, where his exact run goes 84.6 (10) -> 78.0 (20) -> 63.0 (85). The early
#: branches below take over the question of when the beam can take over.
SCRATCH_EPOCHS = 88
SCRATCH_DECODE_EPOCHS = list(range(5, SCRATCH_EPOCHS + 1, 5))

# -- the early branches ---------------------------------------------------------------
#: From which update of his run on can beam 1000 take over? From update 100 it trains
#: faster than his exact run, from his uniform start it stalls (the scratch control, which
#: leaves his curve between updates 10 and 20). His epoch-10/20/50 checkpoints of the same
#: arm (GuidedClusteringEpochJob outputs in his work directory) bracket that: offline,
#: beam 1000's posteriors against the exact op's have TV 0.41 / 0.20 / 0.095 there
#: (count TV 0.16 / 0.075 / 0.036; 0.080 / 0.030 at update 100), score-threshold sweep in
#: /work/asr4/lkleppel/score_threshold_sweep.
EARLY_BRANCH_MODELS = {
    epoch: ("/work/asr4/mann/experiments/2026-06-09--guided-k-means/work/i6_experiments/"
            f"example_setups/guided_kmeans/setup/chunked_clustering/GuidedClusteringEpochJob.{job}/output/model")
    for epoch, job in ((10, "rQ3Xgp4vhCPe"), (20, "0hpxk2Z1lbHu"), (50, "gTSZpPKrMDQd"),
                       # Added 2026-11-05: 10/20/50 all keep up with his exact run
                       # (from 20 and 50 faster), so the boundary lies before 10.
                       (5, "bnG6neAO04TZ"), (2, "Dg2VHdTERM42"))
}
EARLY_BRANCH_BEAM = 1000
#: Epochs per branch (default 30). Extended 2026-11-05 for the early branches: the one from
#: 10 fell behind his run at update 25 after leading at 15 (the scratch control's pattern,
#: later), and the early leads of 5 and 2 only mean something if they last.
#: 20 extended to 80 epochs (update 100) on 2026-11-06: finished update 50 3.3 points ahead
#: of him; run to his epoch-100 model (BRANCH_MODEL) to see whether "20 exact + beam" also
#: reaches the converged level sooner.
EARLY_BRANCH_EPOCHS = {2: 50, 5: 50, 10: 50, 20: 80}
def early_branch_num_epochs(branch_epoch: int):
    return EARLY_BRANCH_EPOCHS.get(branch_epoch, 30)
#: Epochs since the branch that are decoded: 0 (his model), 2 (the scratch control's stall
#: shows within a few epochs), and every update on his decode grid (multiples of 5) up to
#: the branch's last epoch, so his columns are filled. For branches at multiples of 5 this
#: is [0, 2, 5, 10, ..., num_epochs].
def early_branch_decode_epochs(branch_epoch: int):
    grid = range(5 * (branch_epoch // 5 + 1),
                 branch_epoch + early_branch_num_epochs(branch_epoch) + 1, 5)
    return sorted({0, 2} | {update - branch_epoch for update in grid})
#: Unhashed. 3 x 14 chunks x 14 CPUs (588) next to the silence branch (420) leaves ~90
#: CPUs for decodes under the 1100 limit; with the silence branch done, 5 x 14 x 14 (980). ~1 h per epoch (the silence branch: 1.4 h with 12
#: chunks on 1.1x the frames, peak 11.4 GB, so the default 16 GB holds).
EARLY_BRANCH_CHUNKS = 14
NUM_CODEWORDS = 512
SEED = 42

# -- the silence branch ---------------------------------------------------------------
#: The beam-1000 arm's converged model (update 200) trained on with the same search on the
#: raw ls-100 frames, silence included (as ``vq_gmm_rasr_fb_raw``). From scratch silence
#: stalls training in his exact runs too (gmm_weights/silence: PER 80-83), while his
#: converged model continued on data with silence stays at 11-12%: whether that curriculum
#: holds in this setup, with silence an ordinary label at the speech loop (his silence
#: loop is 0.71). The codebook and covariance stay the segment ones. Its rows count epochs
#: from the branch, decoded early as well: his branch runs level off within a few updates.
SILENCE_BRANCH_BEAM = 1000
SILENCE_BRANCH_FROM = 100  # epoch of the beam-1000 arm, i.e. update 200
SILENCE_BRANCH_EPOCHS = 50  # 20 first, extended by 30 after the raw run was stopped
SILENCE_BRANCH_DECODE_EPOCHS = [1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
#: Unhashed. Epochs 1-20 ran with 12 chunks (24 GB) next to the raw run; with the raw run
#: stopped (vq_gmm_rasr_fb_raw, epoch 157) its 30 x 14 CPUs are free, so the branch uses 30
#: chunks of 9 workers + 4 parent threads, like the raw run on the same frames (peak 11.2 GB).
SILENCE_BRANCH_CHUNKS = 30
SILENCE_BRANCH_RQMT = {"mem": 20}

# -- means + tied covariance on the silence branch (added 2026-11-06) -------------------
#: Daniel's best density arm, gmm_weights/finetune_densities' "cov-tied+means" (on his oracle
#: segments 10.7 -> 9.1 from his converged weights model): weights, codebook means and one
#: tied full covariance re-estimated each epoch (LabelCovarianceMixtureModel with
#: covariance_relevance=inf, ECM: means under the old covariance, then the covariance
#: about the new means). Here on frames with silence, branched from the silence branch's
#: epoch 50 (oracle 10.8), same search and data. The start covariance is the matrix the
#: silence branch scores with (his covs.npy, tau=4 times a global covariance, the same in
#: all 512 slots), once per label, so the first E-step is the silence branch's own. (His
#: densities config rebuilds it from GlobalCovarianceJob on the segment features; that
#: chain gives a different matrix than this arm's covs.npy, md5 8360c5cb vs 08a85a45.)
#: AM scale stays 0.35: his one-M-step measurement put the tied covariance's label
#: contrast at 0.96x the frozen tau=4 one, and he trains this arm at his reference scale.
COV_TIED_FROM = 50
COV_TIED_EPOCHS = 30
COV_TIED_DECODE_EPOCHS = [1, 2, 3, 5, 10, 15, 20, 25, 30]
#: Unhashed. 14 x 14 CPUs next to the 3 early branches (588) and the extended branch 20.
#: More memory than the silence branch: the E-step holds [T, L, K] joints and the model
#: whitens per label (L x the scoring of the shared-covariance model).
COV_TIED_CHUNKS = 14
COV_TIED_RQMT = {"mem": 24}

DECODE_BEAM_SIZE = 1000
MATCHED_DECODE_LM = 1.0
FREE_SEG_LOOP = 0.5
FREE_SEG_FRACTION = 0.1
BASE_DECODE_SCALE = 1.0
#: AM scale of the recognition reported in the LaTeX tables: the training topology and its
#: other hyperparameters (_decode_rasr_config_s2), but AM 1.0 instead of the training 0.35;
#: Daniel's decode sweep (gmm_weights/am_scale) has the converged model best around 1.0.
RECOG_AM_SCALE = 1.0
DECODE_WORKERS = 8
#: His exact run's checkpoints every 5 updates (update: GuidedClusteringEpochJob id, from his
#: aliases epoch_XXX). Decoded with the training topology only, at AM_SCALE and
#: RECOG_AM_SCALE: his report has no such decode, and these give the plots and the LaTeX
#: tables their baseline. Updates we branched from share the branches' decode jobs.
EXACT_RUN_JOBS = {
    5: "bnG6neAO04TZ", 10: "rQ3Xgp4vhCPe", 15: "T2QqxLVvsJzT", 20: "0hpxk2Z1lbHu",
    25: "Xg4qc5QB52A6", 30: "yUvFiwvvFcr1", 35: "0cxvgJNum9wn", 40: "wVtLiy2K0N3V",
    45: "iZUTToU1VbkY", 50: "gTSZpPKrMDQd", 55: "W7Oj7ZZVGXfj", 60: "UnDNrX7fX0BB",
    65: "cVTC1vyztzIj", 70: "mXxEEwlfRVjE", 75: "EGKEg2AWoSPH", 80: "V6sHQCk31zaW",
    85: "YIEtdloBdQ67", 90: "S95vhQxPmZ0b", 95: "eEaYb2kWS5BC", 100: "FQnnugTx2gAG",
    105: "nIYq2oCocbrV", 110: "zx6klZi7Y5gw", 115: "lnc13P71gx1q", 120: "wTSK84jyF9JU",
    125: "BrugytXy6nUp", 130: "Zmn8vuL43tiM", 135: "8ajKqI19FrAN", 140: "FCAb4nkEpCDa",
    145: "JRPi2ZlZvMLi", 150: "YtB7YYyjrAi6", 155: "OjAk1xYIf1HR", 160: "8ZXXOZj1QqoS",
    165: "kLm3q1uNsYqC", 170: "zrmBF51BYZMB", 175: "1FbftAHn6OrH", 180: "Tq4QLFNBWF20",
    185: "iGSl5165YAk7", 190: "1FPVcHC1jZcf", 195: "TykGoajUj7H5", 200: "Kgbrdei8HIuC",
}

# -- resources, as the RASR FB frame-level runs (vq/frames_subsampling) ----------------
NUM_CHUNKS = 30
#: RASR search processes per chunk, per beam size (unhashed). At beam 100 the search is
#: ~9x cheaper than at 1000 (4 s vs 35 s on the equivalence check's sequences), so 2
#: workers keep up with the parent's ~700 s of scoring per chunk, and the arm fits next to
#: the other runs under cpu_modern's per-user limit of 1100 CPUs.
NUM_WORKERS = {100: 2, 1000: 9, 10000: 9}
#: Per beam size (unhashed). Beam 1000 peaked at ~10.3 GB in its first epoch, so 16 GB
#: (the VQ frame-level runs got by with 12, but the GMM scoring here is heavier). Beam 10000
#: keeps ~2 MB more per frame and worker (beam test: ~200 B per kept state and frame), so
#: 9 workers on the longest sequences (p99 692 frames, max 1094) need roughly 17-28 GB.
EPOCH_RQMT = {100: {"mem": 12}, 1000: {"mem": 16}, 10000: {"mem": 32}}
#: Threads of the task's own process (unhashed; cpu = NUM_WORKERS + this). It scores the
#: features against the 512 full-covariance densities, which at 1 thread kept the 9 beam-1000
#: workers at ~1.2x concurrency (parent at 1.0 cores, ~2 h per chunk). The Mahalanobis pass
#: scales to ~3.5x at 4 threads (cpu_modern) and little beyond. Beam 10000's workers are
#: busy on their own (8.95x), so its parent stays at 1.
PARENT_THREADS = {100: 4, 1000: 4, 10000: 1}


def _decode_rasr_config(lm_scale, loop_prob, transition_scale):
    """gmm_weights/boundary_bonus' decode configs: 1-state linear search."""
    return create_recog_rasr_config(
        lm_scale=lm_scale,
        emission_scale=1.0,
        transition_scale=transition_scale,
        loop_probability=loop_prob,
        silence_loop_probability=loop_prob,
        lm_order=LM_ORDER,
        use_eow_phonemes=False,
        max_beam_size=DECODE_BEAM_SIZE,
    )


#: His results table, which the reference columns of the result tables are read from.
DANIEL_REPORT = (
    "/u/mann/experiments/2026-06-09--guided-k-means/output/guided_kmeans/vq_gmm_tau_bonus/report_1.txt"
)


def daniel_reference(path: str = DANIEL_REPORT) -> dict:
    """``{epoch: (oracle-segment PER, free-segmentation PER)}`` of his bonus-0.5
    segment-codebook run, read off his text report. Display only: empty when the file
    cannot be read, which leaves the reference columns blank."""
    try:
        with open(path) as f:
            lines = f.read().split("\n")
    except OSError:
        return {}
    reference, inside = {}, False
    for line in lines:
        if re.match(r"^\s+segments\s+0\.5\s", line):
            inside = True
        elif inside and not line.strip():
            break
        if inside:
            # After the arm's leading cells: epoch, PER, Del, Ins, Sub, free-seg. PER, ...
            fields = re.sub(r"^\s*segments\s+0\.5\s+\S+\s+\S+", "", line).split()
            if len(fields) > 5 and fields[0].isdigit():
                reference[int(fields[0])] = (float(fields[1]), float(fields[5]))
    return reference


def value_column(key: str, header, fmt: str = "{:.1f}", block: str = "score",
                 scale: float | None = None) -> Column:
    """A result-table column reading ``values[key]`` of a row, e.g. one decode's PER."""
    # A named function, not a lambda: sisyphus hashes the registered report and
    # refuses lambdas.
    def source(row):
        return row.values.get(key)

    return Column(key, header, source, fmt=fmt, block=block, scale=scale)


def _decode_rasr_config_s2():
    """The free-segmentation decode with the training topology: S=2 tied states looping
    with the training loop probability at its transition scale, silence an ordinary label
    with LM token <SIL> (no blank). His decodes above use one state and silence as blank,
    so they compare with his run; this one shows what the model does under the topology it
    was trained with. Needs tools.RASR_PATH_HMM_STATES."""
    return create_recog_rasr_config(
        lm_scale=MATCHED_DECODE_LM,
        emission_scale=1.0,
        transition_scale=TRANSITION_SCALE,
        loop_probability=LOOP_PROB,
        silence_loop_probability=LOOP_PROB,
        lm_order=LM_ORDER,
        use_eow_phonemes=False,
        max_beam_size=DECODE_BEAM_SIZE,
        num_hmm_states=NUM_STATES,
        silence_as_label=True,
    )


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    # The training frames and cv sets of gmm_weights/boundary_bonus, job for job.
    ls100 = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["ls-100"]["features"],
        alignment=GMM_ALIGNMENT_LS960_FRAME,
        exclude_labels=(0,),
        pooling="none",
        rqmt={"cpu": 2, "mem": 16, "time": 12},
    )
    cv = silence_free_cv_features()
    cv_frames = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"],
        alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(0,),
        pooling="none",
    ).out_features
    free_seg_segments = ShuffleAndSplitSegmentsJob(
        cv.out_segments,
        split={"decode": FREE_SEG_FRACTION, "rest": 1.0 - FREE_SEG_FRACTION},
    ).out_segments["decode"]
    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    cv_frames_dataset = DatasetConfig(
        audio_hdf_path=cv_frames,
        sampling_method=SegmentFile(free_seg_segments),
        precomputed=True,
    )
    # The same 10% of cv with silence kept (vq_gmm_rasr_fb_raw's raw cv), for the silence branch.
    cv_raw_dataset = DatasetConfig(
        audio_hdf_path=input_data["cv"]["features"],
        sampling_method=SegmentFile(free_seg_segments),
        precomputed=True,
    )

    centroids = tk.Path(f"{BRANCH_MODEL}/centroids.npy")
    decode_ds = _decode_rasr_config(1.0, 0.0, None)
    decode_freeseg = _decode_rasr_config(MATCHED_DECODE_LM, FREE_SEG_LOOP, 1.0)
    decode_freeseg_s2 = _decode_rasr_config_s2()
    recog_results = []

    def decode(name, model_dir, raw=False):
        """Both of his decodes of one model: oracle segments ("_ds-1.0", cv pooled per
        alignment segment) and free segmentation ("_freeseg-lm-1.0", 10% of the
        silence-free cv frames, where his 21% comes from); and free segmentation of the
        same frames with the training topology ("_freeseg-s2-lm-1.0"). With ``raw``, also
        both free segmentations of the same cv sequences with silence kept
        ("_freeseg-raw", "_freeseg-raw-s2"), as vq_gmm_rasr_fb_raw decodes them."""
        ds_name = f"{name}_ds-{BASE_DECODE_SCALE}"
        res = decode_and_score(
            ds_name, "cv",
            DecodeConfig(
                centroids=centroids,
                model_dir=model_dir,
                recog_rasr_config=decode_ds,
                distance_scale=BASE_DECODE_SCALE,
                write_frame_labels=True,
                num_workers=DECODE_WORKERS,
            ),
            cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
        )
        if res.frame_labels is not None:
            res.fer = FrameErrorRateJob(res.frame_labels, GMM_ALIGNMENT_CV, lexicon).out_fer
            tk.register_output(f"guided_kmeans/{exp_dir}/eval/{ds_name}_fer", res.fer)
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{ds_name}_per", res.per)
        recog_results.append(res)
        ds_result, values = res, {"fer": res.fer}

        fs_name = f"{name}_freeseg-lm-{MATCHED_DECODE_LM}"
        res = decode_and_score(
            fs_name, "cv",
            DecodeConfig(
                centroids=centroids,
                model_dir=model_dir,
                recog_rasr_config=decode_freeseg,
                distance_scale=AM_SCALE,
                num_workers=DECODE_WORKERS,
            ),
            cv_frames_dataset,
            rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{fs_name}_per", res.per)
        recog_results.append(res)
        values["fs"] = res.per

        s2_name = f"{name}_freeseg-s2-lm-{MATCHED_DECODE_LM}"
        res = decode_and_score(
            s2_name, "cv",
            DecodeConfig(
                centroids=centroids,
                model_dir=model_dir,
                recog_rasr_config=decode_freeseg_s2,
                distance_scale=AM_SCALE,
                num_workers=DECODE_WORKERS,
            ),
            cv_frames_dataset,
            rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{s2_name}_per", res.per)
        recog_results.append(res)
        values["s2"] = res.per

        # The recognition the LaTeX tables report: training topology at RECOG_AM_SCALE.
        am_datasets = [("freeseg-s2", "s2-am1", cv_frames_dataset)]
        if raw:
            am_datasets.append(("freeseg-raw-s2", "raw-s2-am1", cv_raw_dataset))
        for suffix, key, dataset in am_datasets:
            am_name = f"{name}_{suffix}-am-{RECOG_AM_SCALE}-lm-{MATCHED_DECODE_LM}"
            res = decode_and_score(
                am_name, "cv",
                DecodeConfig(
                    centroids=centroids,
                    model_dir=model_dir,
                    recog_rasr_config=decode_freeseg_s2,
                    distance_scale=RECOG_AM_SCALE,
                    num_workers=DECODE_WORKERS,
                ),
                dataset,
                rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key="train-other-960",
            )
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{am_name}_per", res.per)
            recog_results.append(res)
            values[key] = res.per
            # Error-type rates (fractions of the reference length; they sum to the PER)
            values[f"{key}-sub"] = res.substitution
            values[f"{key}-del"] = res.deletion
            values[f"{key}-ins"] = res.insertion

        if raw:
            for suffix, rasr_config, rasr_path in (
                ("freeseg-raw", decode_freeseg, tools.RASR_PATH),
                ("freeseg-raw-s2", decode_freeseg_s2, tools.RASR_PATH_HMM_STATES),
            ):
                raw_name = f"{name}_{suffix}-lm-{MATCHED_DECODE_LM}"
                res = decode_and_score(
                    raw_name, "cv",
                    DecodeConfig(
                        centroids=centroids,
                        model_dir=model_dir,
                        recog_rasr_config=rasr_config,
                        distance_scale=AM_SCALE,
                        num_workers=DECODE_WORKERS,
                    ),
                    cv_raw_dataset,
                    rasr_path=rasr_path, device="cpu", corpus_key="train-other-960",
                )
                tk.register_output(f"guided_kmeans/{exp_dir}/per/{raw_name}_per", res.per)
                recog_results.append(res)
                values[suffix] = res.per
        return ds_result, values

    # One row per arm and update, one column per decode, his run alongside.
    reference = daniel_reference()
    results = TextTableReport(
        columns=[
            param("arm", header="Arm", align="l"),
            relabel("epoch", "Update"),
            value_column("daniel_ds", ("Daniel", "oracle seg.")),
            value_column("daniel_fs", ("Daniel", "free-seg.")),
            relabel("per", ("Oracle seg.", "PER [%]")),
            value_column("fs", ("Free-seg. [%]", "1 state")),
            value_column("s2", ("Free-seg. [%]", "2 states")),
            value_column("freeseg-raw", ("Raw cv [%]", "1 state")),
            value_column("freeseg-raw-s2", ("Raw cv [%]", "2 states")),
            value_column("s2-am1", ("Free-seg. [%]", f"2 states, AM {RECOG_AM_SCALE}")),
            value_column("raw-s2-am1", ("Raw cv [%]", f"2 states, AM {RECOG_AM_SCALE}")),
        ],
        drop_empty_rows=True,
        title=(
            f"Warm start from his epoch-100 model with the RASR FB search (S={NUM_STATES}, "
            f"bonus {BONUS_FRACTION}, LM {LM_SCALE}, am {AM_SCALE}), PER in % per update; "
            f"'scratch' rows: the same from his uniform start, epoch = update. "
            f"'from his <e>' rows: the same from his epoch-e model (the first row is his model). "
            f"Daniel: his exact run at the same update. Oracle seg.: pooled cv, one frame per "
            f"alignment segment. Free-seg.: 10% of the silence-free cv frames, decoded as he "
            f"does (1 state, silence as blank) and with the training topology (2 states, "
            f"silence a label). 'silence branch' rows: the beam-1000 arm's update-{BRANCH_EPOCH + SILENCE_BRANCH_FROM} "
            f"model trained on on the raw frames (silence kept), epoch = epochs since the "
            f"branch; raw cv: the same 10% of cv with silence kept."
        ),
    )

    #: {arm: {update: {metric: PER}}}, what the LaTeX tables below are read from.
    curves = {}

    def add_result_row(arm, update, decoded, compare=True):
        """``compare=False`` leaves his columns empty (rows not on his update axis)."""
        ds_result, values = decoded
        curves.setdefault(arm, {})[update] = {
            "oracle": ds_result.per, "s2-am1": values["s2-am1"],
            "raw-s2-am1": values.get("raw-s2-am1"),
            **{f"{key}-{err}": values.get(f"{key}-{err}")
               for key in ("s2-am1", "raw-s2-am1") for err in ("sub", "del", "ins")},
        }
        daniel_ds, daniel_fs = reference.get(update, (None, None)) if compare else (None, None)
        results.add_row(
            result=ds_result, params={"arm": arm}, epoch=update,
            values={**values, "daniel_ds": daniel_ds, "daniel_fs": daniel_fs},
        )

    base_name = (f"weights_tau-4.0_s-{NUM_STATES}_bonus-{BONUS_FRACTION}_loop-{round(LOOP_PROB, 4)}"
                 f"_ts-{TRANSITION_SCALE}_lm-{LM_SCALE}_am-{AM_SCALE}_cb-segments")
    # The branch point is his model, shared by every arm: decoded once.
    add_result_row("start (his model)", BRANCH_EPOCH,
                   decode(f"{base_name}_ep-{BRANCH_EPOCH}", tk.Path(BRANCH_MODEL)))

    def train(name, beam_size, mixtures, num_epochs, features=None, num_chunks=NUM_CHUNKS,
              rqmt=None, label_covs=None):
        """One RASR-FB training run of his model from ``mixtures``; everything else his.
        ``features`` defaults to his silence-free training frames. With ``label_covs``
        ([L, D, D]), weights, means and one tied covariance are trained (his
        "cov-tied+means") instead of the weights alone."""
        train_config = create_recog_rasr_config(
            lm_scale=LM_SCALE,
            emission_scale=1.0,
            transition_scale=TRANSITION_SCALE,
            loop_probability=LOOP_PROB,
            silence_loop_probability=LOOP_PROB,
            use_forward_backward_search=True,
            lm_order=LM_ORDER,
            use_eow_phonemes=False,
            max_beam_size=beam_size,
            apply_sentence_end_score=True,
            num_hmm_states=NUM_STATES,
            silence_as_label=True,
        )
        if label_covs is None:
            flavor = mixture_flavor(
                centroids=centroids,
                covs=tk.Path(f"{BRANCH_MODEL}/covs.npy"),
                mixtures=mixtures,
                recognition_config=train_config,
                lexicon=lexicon,
                num_clusters=NUM_LABELS,
                distance_scale=AM_SCALE,
                use_forward_backward=True,
                update_densities=False,
                update_covariances=None,
                mixture_floor=MIXTURE_FLOOR,
                num_workers=NUM_WORKERS[beam_size],
            )
        else:
            flavor = label_covariance_flavor(
                centroids=centroids,
                covs=label_covs,
                mixtures=mixtures,
                recognition_config=train_config,
                lexicon=lexicon,
                num_clusters=NUM_LABELS,
                distance_scale=AM_SCALE,
                use_forward_backward=True,
                mixture_floor=MIXTURE_FLOOR,
                update_means=True,
                covariance="full",
                covariance_relevance=math.inf,
                num_workers=NUM_WORKERS[beam_size],
            )
        result = chunked_clustering(
            num_epochs=num_epochs,
            features_hdf=ls100.out_features if features is None else features,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=NUM_LABELS,
            flavor=flavor,
            distance_scale=AM_SCALE,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD_HMM_STATES,
            num_chunks=num_chunks,
            num_workers=NUM_WORKERS[beam_size],
            parent_threads=PARENT_THREADS[beam_size],
            rqmt=EPOCH_RQMT[beam_size] if rqmt is None else rqmt,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{name}.json", result.out_statistics)
        return result

    branch_results = {}
    for beam_size in BEAM_SIZES:
        name = f"{base_name}_branch-{BRANCH_EPOCH}_rasr-fb_beam-{beam_size}"
        result = train(name, beam_size, tk.Path(f"{BRANCH_MODEL}/mixtures.npy"), NUM_EPOCHS[beam_size])
        branch_results[beam_size] = result
        # Epoch e of this run produces the model of update BRANCH_EPOCH + e. Epoch 0 is
        # the initial model, i.e. his, which is decoded above already.
        for update in DECODE_UPDATES:
            epoch = update - BRANCH_EPOCH
            if epoch > 0 and epoch in result.out_models:
                add_result_row(f"beam {beam_size}", update,
                               decode(f"{name}_ep-{update}", result.out_models[epoch]))

    # The from-scratch control: his run from its start, an exactly uniform table, with only
    # the training search swapped. Its epoch e is his update e.
    init_table = NormalTableJob(NUM_LABELS, NUM_CODEWORDS, sigma=0.0, seed=SEED).out_table
    for beam_size in SCRATCH_BEAM_SIZES:
        name = f"{base_name}_scratch_rasr-fb_beam-{beam_size}"
        result = train(name, beam_size, init_table, SCRATCH_EPOCHS)
        for epoch in SCRATCH_DECODE_EPOCHS:
            if epoch in result.out_models:
                add_result_row(f"scratch, beam {beam_size}", epoch,
                               decode(f"{name}_ep-{epoch}", result.out_models[epoch]))

    # The early branches: his epoch-e model trained on with beam 1000. Epoch k of a run
    # produces the model of update e + k; epoch 0 is his checkpoint itself.
    for branch_epoch, branch_model in EARLY_BRANCH_MODELS.items():
        name = f"{base_name}_branch-{branch_epoch}_rasr-fb_beam-{EARLY_BRANCH_BEAM}"
        result = train(name, EARLY_BRANCH_BEAM, tk.Path(f"{branch_model}/mixtures.npy"),
                       early_branch_num_epochs(branch_epoch), num_chunks=EARLY_BRANCH_CHUNKS)
        for epoch in early_branch_decode_epochs(branch_epoch):
            update = branch_epoch + epoch
            model = tk.Path(branch_model) if epoch == 0 else result.out_models.get(epoch)
            if model is not None:
                add_result_row(f"from his {branch_epoch}, beam {EARLY_BRANCH_BEAM}", update,
                               decode(f"{name}_ep-{update}", model))

    # The silence branch: the converged beam-1000 model on the raw frames, silence kept. Its
    # epoch 0 is that model, decoded above as update 200 (silence-free cv only).
    start_update = BRANCH_EPOCH + SILENCE_BRANCH_FROM
    start_model = branch_results[SILENCE_BRANCH_BEAM].out_models[SILENCE_BRANCH_FROM]
    name = (f"{base_name}_branch-{BRANCH_EPOCH}_rasr-fb_beam-{SILENCE_BRANCH_BEAM}"
            f"_ep-{start_update}_raw-frames_beam-{SILENCE_BRANCH_BEAM}")
    result = train(
        name, SILENCE_BRANCH_BEAM, start_model.join_right("mixtures.npy"), SILENCE_BRANCH_EPOCHS,
        features=input_data["ls-100"]["features"], num_chunks=SILENCE_BRANCH_CHUNKS,
        rqmt=SILENCE_BRANCH_RQMT,
    )
    add_result_row("silence branch", 0,
                   decode(f"{name}_ep-0", start_model, raw=True), compare=False)
    for epoch in SILENCE_BRANCH_DECODE_EPOCHS:
        if epoch in result.out_models:
            add_result_row("silence branch", epoch,
                           decode(f"{name}_ep-{epoch}", result.out_models[epoch], raw=True),
                           compare=False)

    # Means + tied covariance from the silence branch's epoch COV_TIED_FROM, rows counted
    # from that point (epoch 0 is the silence branch row of the same epoch).
    cov_start = result.out_models[COV_TIED_FROM]
    label_covs = DuplicateCovsJob(
        SelectCovJob(tk.Path(f"{BRANCH_MODEL}/covs.npy")).out_cov, NUM_LABELS).out_covs
    cov_name = f"{name}_ep-{COV_TIED_FROM}_cov-tied+means_beam-{SILENCE_BRANCH_BEAM}"
    cov_result = train(
        cov_name, SILENCE_BRANCH_BEAM, cov_start.join_right("mixtures.npy"), COV_TIED_EPOCHS,
        features=input_data["ls-100"]["features"], num_chunks=COV_TIED_CHUNKS,
        rqmt=COV_TIED_RQMT, label_covs=label_covs,
    )
    for epoch in COV_TIED_DECODE_EPOCHS:
        if epoch in cov_result.out_models:
            add_result_row(f"means + tied cov, from sil. {COV_TIED_FROM}", epoch,
                           decode(f"{cov_name}_ep-{epoch}", cov_result.out_models[epoch],
                                  raw=True),
                           compare=False)

    # His exact run, decoded like the rest (training topology), as the baseline.
    for update, job in EXACT_RUN_JOBS.items():
        model = tk.Path(
            "/work/asr4/mann/experiments/2026-06-09--guided-k-means/work/i6_experiments/example_setups/"
            f"guided_kmeans/setup/chunked_clustering/GuidedClusteringEpochJob.{job}/output/model"
        )
        row = {}
        for key, am_scale, suffix in (
            ("s2", AM_SCALE, f"freeseg-s2-lm-{MATCHED_DECODE_LM}"),
            ("s2-am1", RECOG_AM_SCALE, f"freeseg-s2-am-{RECOG_AM_SCALE}-lm-{MATCHED_DECODE_LM}"),
        ):
            exact_name = f"{base_name}_exact_ep-{update}_{suffix}"
            res = decode_and_score(
                exact_name, "cv",
                DecodeConfig(
                    centroids=centroids,
                    model_dir=model,
                    recog_rasr_config=decode_freeseg_s2,
                    distance_scale=am_scale,
                    num_workers=DECODE_WORKERS,
                ),
                cv_frames_dataset,
                rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key="train-other-960",
            )
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{exact_name}_per", res.per)
            recog_results.append(res)
            row[key] = res.per
        curves.setdefault("exact", {})[update] = row

    # -- LaTeX tables for the talk -------------------------------------------------------
    def write_tex(table, stem):
        table.register(f"guided_kmeans/{exp_dir}/tex/{stem}_{version}.tex", required=table,
                       register_dependencies=False, update_frequency=60)

    def curve_table(stem, caption, arms, updates, metric, daniel=False, epoch_header="Update",
                    daniel_header=("Exact", "(Daniel)")):
        """One row per update, one column per run. ``arms``: (arm, column header) pairs.
        With ``daniel``, his exact run comes first, in the same metric."""
        columns = [relabel("epoch", epoch_header)]
        if daniel:
            columns.append(value_column("daniel", daniel_header))
        columns += [value_column(arm, header) for arm, header in arms]
        table = LatexTableReport(columns=columns, drop_empty_rows=True, caption=caption,
                                 label=f"tab:{stem}")
        for update in updates:
            row = {arm: curves[arm][update][metric] for arm, _ in arms if update in curves[arm]}
            if row:
                if daniel:
                    row["daniel"] = (reference.get(update, (None, None))[0] if metric == "oracle"
                                     else curves["exact"].get(update, {}).get(metric))
                table.add_row(epoch=update, values=row)
        write_tex(table, stem)

    oracle_note = ("Oracle-segmentation PER in \\% (mean-pooled cv, one vector per phoneme segment, "
                   "AM 1.0, silence-free training).")
    recog_note = (f"Free-segmentation PER in \\% on 10\\% of the silence-free cv frames: the "
                  f"training topology and hyperparameters (S={NUM_STATES}, loop "
                  f"{round(LOOP_PROB, 4)} at transition scale {TRANSITION_SCALE}, LM "
                  f"{LM_SCALE}, silence a label), AM {RECOG_AM_SCALE}, beam {DECODE_BEAM_SIZE}.")
    warmstart_arms = [(f"beam {beam}", ("With Pruning", f"(beam-size {beam}) PER [\\%]"))
                      for beam in (1000, 100)]
    warmstart_updates = list(range(110, 201, 10))
    for metric, stem, note, daniel in (
        ("oracle", "warmstart_oracle", oracle_note, True),
        ("s2-am1", "warmstart_recog", recog_note, True),
    ):
        curve_table(stem, f"Training continued from the exact run's update {BRANCH_EPOCH} with "
                    f"the pruned RASR forward-backward. {note}",
                    warmstart_arms, warmstart_updates, metric, daniel, epoch_header="Epoch",
                    daniel_header=("Exact Training", "PER [\\%]"))

    switch_arms = [("scratch, beam 1000", ("With Pruning", "from start", "PER [\\%]"))] + [
        (f"from his {epoch}, beam {EARLY_BRANCH_BEAM}",
         ("With Pruning", f"from epoch {epoch}", "PER [\\%]"))
        for epoch in sorted(EARLY_BRANCH_MODELS)
    ]
    switch_updates = [2, 5] + list(range(10, 101, 10))
    for metric, stem, note, daniel in (
        ("oracle", "switch_point_oracle", oracle_note, True),
        ("s2-am1", "switch_point_recog", recog_note, True),
    ):
        curve_table(stem, f"Switching from the exact forward-backward to RASR with beam "
                    f"{EARLY_BRANCH_BEAM} at a given update; the first value of each column "
                    f"is the exact run's model. {note}",
                    switch_arms, switch_updates, metric, daniel, epoch_header="Epoch",
                    daniel_header=("Exact Training", "PER [\\%]"))

    # The from-scratch control against his run, every 5 updates in the first 20, then sparser
    scratch_table = LatexTableReport(
        columns=[
            relabel("epoch", "Epoch"),
            value_column("oracle", ("With Pruning", "Oracle Seg. PER [\\%]")),
            value_column("s2-am1", ("With Pruning", "CV PER [\\%]")),
            value_column("s2-am1-sub", "Sub [\\%]", scale=100, block="errors"),
            value_column("s2-am1-del", "Del [\\%]", scale=100, block="errors"),
            value_column("s2-am1-ins", "Ins [\\%]", scale=100, block="errors"),
            value_column("daniel", ("Exact Training", "CV PER [\\%]"), block="exact"),
        ],
        drop_empty_rows=True,
        label="tab:scratch",
        caption=(
            f"Training from the uniform start with RASR, beam {SCRATCH_BEAM_SIZES[0]}, against "
            f"the exact forward-backward run. PER in \\%: oracle segmentation (mean-pooled cv, one vector per phoneme segment, AM 1.0) "
            f"and free segmentation on 10\\% of the silence-free cv frames with the training "
            f"topology and hyperparameters (S={NUM_STATES}, loop {round(LOOP_PROB, 4)} at "
            f"transition scale {TRANSITION_SCALE}, LM {LM_SCALE}, silence a label), AM "
            f"{RECOG_AM_SCALE}, beam {DECODE_BEAM_SIZE}; for the RASR run also split into "
            f"substitution, deletion and insertion rates (in \\% of the reference length)."
        ),
    )
    scratch_curve = curves[f"scratch, beam {SCRATCH_BEAM_SIZES[0]}"]
    for update in [5, 10, 15, 20, 30, 50, 70, 85]:
        if update in scratch_curve:
            point = scratch_curve[update]
            scratch_table.add_row(epoch=update, values={
                **{key: point[key] for key in ("oracle", "s2-am1", "s2-am1-sub", "s2-am1-del",
                                               "s2-am1-ins")},
                "daniel": curves["exact"].get(update, {}).get("s2-am1"),
            })
    write_tex(scratch_table, "scratch")

    # The two runs on the frames with silence, one table each
    density_note = (f"Free-segmentation columns: training topology, AM {RECOG_AM_SCALE}, on the "
                    f"same 10\\% of cv with and without silence; substitution, deletion and "
                    f"insertion rates of the latter in \\% of the reference length (they sum "
                    f"to its PER).")
    for arm, stem, epochs, caption in (
        ("silence branch", "silence_branch", [0, 5, 10, 20, 30, 40, 50],
         f"Training on the frames with silence, from the beam-{SILENCE_BRANCH_BEAM} model at "
         f"update {BRANCH_EPOCH + SILENCE_BRANCH_FROM}, mixture weights only; epoch 0 is that "
         f"model."),
        (f"means + tied cov, from sil. {COV_TIED_FROM}", "silence_cov_tied",
         [1, 2, 3, 5, 10, 20, 30],
         f"Training on the frames with silence, from epoch {COV_TIED_FROM} of the weights-only "
         f"run, with the means and one tied covariance trained as well."),
    ):
        density_table = LatexTableReport(
            columns=[
                relabel("epoch", "Epoch"),
                value_column("oracle", ("Oracle seg.", "PER [\\%]")),
                value_column("s2-am1", ("Silence-free cv", "PER [\\%]")),
                value_column("raw-s2-am1", ("Cv with silence", "PER [\\%]")),
                value_column("raw-s2-am1-sub", "Sub [\\%]", scale=100, block="errors"),
                value_column("raw-s2-am1-del", "Del [\\%]", scale=100, block="errors"),
                value_column("raw-s2-am1-ins", "Ins [\\%]", scale=100, block="errors"),
            ],
            drop_empty_rows=True,
            label=f"tab:{stem}",
            caption=f"{caption} {density_note}",
        )
        for epoch in epochs:
            density_table.add_row(epoch=epoch, values=curves[arm][epoch])
        write_tex(density_table, stem)

    results.register(
        f"guided_kmeans/{exp_dir}/results_{version}.txt",
        required=results, register_dependencies=False, update_frequency=60,
    )
    # Rewritten while its inputs are computed (required=the report itself); with
    # required=True it was written once per manager start, before any decode had run.
    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )


def py():
    run()
