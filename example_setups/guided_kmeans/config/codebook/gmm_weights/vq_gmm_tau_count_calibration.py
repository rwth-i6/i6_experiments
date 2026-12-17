"""How many phonemes the posterior holds, and how strongly the loop moves that count.

Set up 2026-12-08 for the unsupervised choice of the loop probabilities
(``docs/free_segmentation/findings_and_directions.md`` §6.10, and the count target from
unpaired text and audio: 0.2303 speech phonemes per VAD frame, the mean phoneme count of
train-clean-360 transcripts over the mean frame count of the ls-100h VAD audio).

**What is measured.** One E-step per (model, loop) on a fixed 2% of the training data, no
model kept, with the op's transition counts switched on
(``BackoffFBSearch(train_topology="speech_silence")``; the update the epoch then computes
is discarded). The ``topology_groups`` entry of each ``statistics.json`` holds, per group,
the expected frames and stays, so the expected number of speech phonemes is
``(frames - stay) / S`` of the ``speech`` group - the posterior count E_q[K] itself, not an
argmax run count. The loop grid around each model gives the count's response to the
loop. On the silence-free frames a loop change is an exact exponential tilt of the count
(the per-frame term ``ts ln p`` is the same on every path), so the response between two
grid points is the posterior *variance* of the count: d E_q[K] / d(nats per phoneme) =
Var_q[K]. That second moment is what the early-epoch analysis needs: how far a given
per-phoneme price (from the LM's label costs) can move the count.

**Models.** All finished; each source chain is rebuilt argument for argument and capped
at finished updates, so this config never submits a source run's jobs.

* Silence-free ls-100h, S=2, segment codebook, full-batch (``vq_gmm_tau_bonus``): the
  bonus-0.5 arm (took off, 11.8%) and the zero-bonus control (plateau, 79.8%). Epoch 0 is
  the exactly uniform table both start from: emissions are then equal for every label,
  the LM's conditionals sum to one over the next label, and the posterior count must be
  the topology's own (up to the small sentence-end length term). Those rows check that.
* The bonus-0.5 arm's models at S=3 (bonuses 1.5, 2.0, 2.5): the same models under a
  stiffer topology, to test whether a count model fitted at S=2 predicts S=3 early in
  training as it does at epoch 160 (``vq_gmm_tau_s3_calibration``'s rows).
* VAD frames with their silence, S=2 loops-only from scratch (``vq_gmm_tau_silence_am``'s
  ``SCRATCH_ARMS[0]``: speech loop 0.2061, silence loop 0.71, re-silenced LM, online B=4,
  eta 1.5; took off, 15.2%), by update. Here a speech-loop change also moves frames
  between speech and silence, so the response is the loop's leverage rather than a pure
  variance; the silence loop stays at 0.71.

Grid: per-phoneme bonus fractions of the LM's 1.888-nat phoneme cost written as a speech
loop at ts 0.35 (``calibration_lambda``): S=2 at 0, 0.25, 0.5, 0.75, 1.0 (loops 0.5, 0.3375,
0.2061, 0.1168, 0.0631), S=3 at 1.5, 2.0, 2.5. No exit offsets anywhere.

The report shows the scalar columns; the speech-only counts, the matched loop per model
and the variance are computed from the ``statistics.json`` files by
``analysis/count_calibration.py``.

Cost: ~120 E-steps of ~560 sequences, S=2 about 0.5-1 GPU-h each with startup, on
gpu_11gb at ``--nice=1600``.
"""

from sisyphus import tk

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    GlobalCovarianceJob,
    NormalTableJob,
    ScaleCovsJob,
    chunked_clustering,
    mixture_flavor,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.flavors import (
    BackoffFBSearch,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    create_fb_lexicon,
    phonetic_lm_dict,
)
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence as silence
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence_am as silence_am
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3 import S3_MAX_FRAMES
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3_calibration import (
    calibration_lambda,
)
from i6_experiments.example_setups.guided_kmeans.config.lm.vq_gmm_tau_silence_lm import (
    vad_silence_lm,
)

exp_dir = "vq_gmm_tau_count_calibration"
version = 1

#: Bonus fractions of the loop grid, by number of states (module docstring).
GRID = {2: [0.0, 0.25, 0.5, 0.75, 1.0], 3: [1.5, 2.0, 2.5]}
#: Silence-free S=2 arms of vq_gmm_tau_bonus, ``{bonus fraction: model epochs}``; 0 is
#: the shared uniform start, calibrated once under the 0.5 arm's name.
SILENCE_FREE_EPOCHS = {0.5: [0, 1, 2, 4, 8, 15, 30, 100], 0.0: [1, 2, 4, 8, 15, 30]}
#: The 0.5 arm's models also calibrated at S=3.
S3_EPOCHS = [1, 2, 4, 8, 15]
#: Updates of the VAD S=2 loops-only arm (online, 4 updates per pass); 0 is its start.
VAD_UPDATES = [0, 1, 2, 4, 8, 16, 40]
#: Its silence loop (vq_gmm_tau_silence.SILENCE_LOOP).
VAD_SILENCE_LOOP = silence.SILENCE_LOOP

#: Share of the sequences recognized: the split jobs of vq_gmm_tau_s3_calibration
#: (silence-free) and vq_gmm_tau_silence_calibration (VAD), so the same sequences.
CALIBRATION_FRACTION = 0.02
#: Unhashed.
NUM_CHUNKS = 2
MAX_FRAMES = {2: bonus.MAX_FRAMES, 3: S3_MAX_FRAMES}
EPOCH_RQMT = dict(bonus.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb", "--nice=1600"])
#: What the transition counts are grouped by: speech and <SIL> apart.
TYING = "speech_silence"


def loop(fraction: float, num_states: int) -> float:
    """The speech loop at ts 0.35 that pays ``fraction`` of the LM's phoneme cost."""
    return bonus.loop_for_lambda(calibration_lambda(fraction, num_states),
                                 bonus.TRANSITION_SCALE)


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    ts = bonus.TRANSITION_SCALE
    uniform = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table

    def search(num_states, loop_probability, silence_loop=None, arpa_path=None,
               train_topology=None, max_frames=None):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=phonetic_lm_dict[bonus.LM_ORDER] if arpa_path is None else arpa_path,
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=loop_probability,
            silence_loop_probability=silence_loop,
            transition_scale=ts,
            num_states=num_states,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=MAX_FRAMES[num_states] if max_frames is None else max_frames,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=None,
            train_topology=train_topology,
        )

    def flavor(centroids, covs, mixtures, backoff_fb, over_relaxation=1.0):
        return mixture_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=bonus.AM_SCALE,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=bonus.NUM_WORKERS,
            over_relaxation=over_relaxation,
            backoff_fb=backoff_fb,
        )

    common = dict(
        recognition_config=train_config,
        lexicon=lexicon,
        num_clusters=bonus.NUM_LABELS,
        distance_scale=bonus.AM_SCALE,
        use_forward_backward=True,
        rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
        num_workers=bonus.NUM_WORKERS,
        parent_threads=bonus.PARENT_THREADS,
    )

    report = TextTableReport(
        columns=[param("data", header=("Data",)),
                 param("arm", header=("Source", "arm")),
                 param("update", header=("Model", "update")),
                 param("states", header=("S",)),
                 param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
                 param("loop", header=("Speech", "loop"), fmt="{:.4f}"),
                 statistic("topology_frames", ("Frames",), fmt="{:.0f}"),
                 statistic("topology_occurrences", ("E[K]", "all"), fmt="{:.0f}"),
                 statistic("topology_mean_duration", ("Frames /", "E[K]"), fmt="{:.3f}"),
                 statistic("silence_share_soft", ("Sil.", "soft [%]"), fmt="{:.1f}",
                           scale=100),
                 statistic("speech_duration_argmax", ("Speech dur.", "argmax"),
                           fmt="{:.2f}"),
                 statistic("average_segment_duration_argmax", ("All dur.", "argmax"),
                           fmt="{:.2f}"),
                 "posterior_entropy", "log_likelihood"],
        sort_by=["data", "arm", "update", "states", "bonus"],
        drop_empty_rows=True,
        title=(
            f"Posterior phoneme counts by loop: one E-step with transition counts per "
            f"(model, speech loop) on a fixed {CALIBRATION_FRACTION:.0%} of the data. "
            f"E[K] all = expected tokens including <SIL>; speech-only counts, matched "
            f"loops and count variances: analysis/count_calibration.py. Count target "
            f"from unpaired text/audio: 0.2303 speech phonemes per VAD frame."
        ),
    )

    def calibrate(data_label, arm_label, update, num_states, fraction, model, features,
                  segments, name_prefix, **search_kwargs):
        p = loop(fraction, num_states)
        name = (f"{name_prefix}_model-upd{update}_s-{num_states}_bonus-{fraction}"
                f"_loop-{round(p, 4)}")
        calibration = chunked_clustering(
            num_epochs=1,
            features_hdf=features,
            flavor=flavor(model["centroids"], model["covs"], model["mixtures"],
                          search(num_states, p, train_topology=TYING, **search_kwargs)),
            segments=segments,
            num_chunks=NUM_CHUNKS,
            rqmt=EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common,
        )
        statistics = clustering_statistics_per_epoch(
            calibration.out_epoch_statistics, name=name, epoch_offset=0, lexicon=lexicon)
        report.add_row(
            params={"data": data_label, "arm": arm_label, "update": update,
                    "states": num_states, "bonus": fraction, "loop": p},
            epoch=1, statistics=statistics)

    # --- silence-free ls-100h, vq_gmm_tau_bonus's S=2 segment-codebook arms ---------
    ls100 = frame_level_ls100()
    covs = ScaleCovsJob(
        DuplicateCovsJob(GlobalCovarianceJob(ls100.out_features).out_cov,
                         bonus.NUM_CODEWORDS).out_covs, bonus.TAU).out_covs
    nosil_segments = ShuffleAndSplitSegmentsJob(
        ls100.out_segments,
        split={"calibration": CALIBRATION_FRACTION, "rest": 1.0 - CALIBRATION_FRACTION},
    ).out_segments["calibration"]
    for fraction, epochs in SILENCE_FREE_EPOCHS.items():
        p = loop(fraction, bonus.NUM_STATES)
        arm_name = (
            f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_bonus-{fraction}"
            f"_loop-{round(p, 4)}_ts-{ts}_lm-{bonus.LM_SCALE}"
            f"_am-{bonus.AM_SCALE}_init-uniform_cb-segments")
        num_chunks = bonus.LONG_ARMS.get((fraction, "segments"), (None, bonus.NUM_CHUNKS))[1]
        source = chunked_clustering(
            num_epochs=max(epochs),
            features_hdf=ls100.out_features,
            flavor=flavor(COLLEAGUE_CENTROIDS_K512, covs, uniform,
                          search(bonus.NUM_STATES, p)),
            num_chunks=num_chunks,
            rqmt=bonus.EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{arm_name}",
            **common,
        )
        arm_label = f"bonus {fraction:g}"
        for epoch in epochs:
            model = {"centroids": COLLEAGUE_CENTROIDS_K512, "covs": covs,
                     "mixtures": uniform if epoch == 0
                     else source.out_artifacts["mixtures"][epoch]}
            state_grid = {2: GRID[2]}
            if fraction == 0.5 and epoch in S3_EPOCHS:
                state_grid[3] = GRID[3]
            for num_states, fractions in state_grid.items():
                for f in fractions:
                    calibrate("silence-free", arm_label, epoch, num_states, f, model,
                              ls100.out_features, nosil_segments, arm_name)

    # --- VAD frames, vq_gmm_tau_silence_am's S=2 loops-only arm from scratch --------
    vad = silence.vad_frames()
    vad_covs = ScaleCovsJob(
        DuplicateCovsJob(GlobalCovarianceJob(vad.out_features).out_cov,
                         bonus.NUM_CODEWORDS).out_covs, bonus.TAU).out_covs
    codebook = silence_am.vad_codebook()
    vad_lm = vad_silence_lm(bonus.LM_ORDER)
    vad_segments = ShuffleAndSplitSegmentsJob(
        vad.out_segments,
        split={"calibration": CALIBRATION_FRACTION, "rest": 1.0 - CALIBRATION_FRACTION},
    ).out_segments["calibration"]
    num_states, fraction, q, _, chunks = silence_am.SCRATCH_ARMS[0]
    assert (num_states, fraction, q) == (bonus.NUM_STATES, 0.5, VAD_SILENCE_LOOP)
    p = loop(fraction, num_states)
    vad_name = (f"weights_tau-{bonus.TAU}_s-{num_states}_init-uniform_cb-frames-vad_data-vad"
                f"_loops-ts-{ts:g}_p-{round(p, 4)}_q-{q:g}"
                f"_online-b{silence.BATCHES_PER_EPOCH}_ema-{silence.EMA.alpha:g}"
                f"_relax-{silence.OVER_RELAXATION:g}_lm-vadsil")
    assert max(VAD_UPDATES) % silence.BATCHES_PER_EPOCH == 0
    # Without score_reference: the scoring jobs are separate, the epoch jobs the same.
    vad_source = chunked_clustering(
        num_epochs=max(VAD_UPDATES) // silence.BATCHES_PER_EPOCH,
        features_hdf=vad.out_features,
        segments=vad.out_segments,
        flavor=flavor(codebook, vad_covs, uniform,
                      search(num_states, p, silence_loop=q, arpa_path=vad_lm),
                      over_relaxation=silence.OVER_RELAXATION),
        batches_per_epoch=silence.BATCHES_PER_EPOCH,
        ema=silence.EMA,
        num_chunks=chunks,
        rqmt=silence.RQMT,
        alias_prefix=f"guided_kmeans/{silence_am.exp_dir}/{vad_name}",
        **common,
    )
    for update in VAD_UPDATES:
        model = {"centroids": codebook, "covs": vad_covs,
                 "mixtures": uniform if update == 0
                 else vad_source.jobs[update - 1].artifact("mixtures")}
        for f in GRID[2]:
            calibrate("VAD", "loops-only S=2, q 0.71", update, num_states, f, model,
                      vad.out_features, vad_segments, vad_name,
                      silence_loop=q, arpa_path=vad_lm)

    report.register(
        f"guided_kmeans/{exp_dir}/calibration_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run()
