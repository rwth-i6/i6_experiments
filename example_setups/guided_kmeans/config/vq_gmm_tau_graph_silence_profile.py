"""Optional silence in the graph: does the likelihood find the silence rates?

Set up 2026-12-18; backoff_fb's SPEC.md 17.8, the profile, the go/no-go before any run
trains the rates. Silence leaves the LM (the silence-free 5-gram of
``vq_gmm_tau_silence_lm.silence_free_lm``, with ``<SIL>`` at probability 0) and enters the
graph as ``OptionalSilence``: a leading block (start chain) with probability s_b, a
trailing silence state after every phoneme with s_i before another phoneme and s_e
before the end, every block one state with loop q = 0.855 (decided 2026-12-14). The
placement probabilities carry no transition scale; the speech loops do.

**What is measured.** One E-step per (model, rates) on a fixed 2% of the data, exact
mode, with ``train_silence=True`` so that the statistics hold the four counts of 17.4,
the posterior rates and the EM update at that point. The emissions and the speech loop
are the model's own and fixed, so the raw log-likelihood compares across the grid of
one model: only the placement weights move, and they are probabilities at scale 1. The
grid is three one-dimensional sweeps through the alignment's rates (``ALIGNMENT``: per
utterance begin 0.952 and end 0.646, per phoneme boundary 0.043 = 4.33 pauses per 100
phonemes), 13 points per model.

**Models.**

- VAD: ``vq_gmm_tau_silence_am``'s S=2 loops-only arm from scratch, its pruned branch
  after update 160 (converged: 15.2% training-topology PER, 16.6% standard on VAD cv),
  speech loop 0.2061 at ts 0.35, on the VAD frames with their silence (the count
  calibration's 2% sample of them). It was trained with silence in the LM (the VAD LM,
  two-state silence at q 0.71), so this profile is conditional on its emissions.
- Control: ``vq_gmm_tau_bonus``'s converged S=2 bonus-0.5 arm at epoch 200, on the
  silence-free frames (the same 2% as the loop profiles), where the data hold no
  silence. Its ``<SIL>`` label had absorbed ~3.4% of the frames under the LM's random
  silence.

**Reading (the criterion decided 2026-12-14).** Go on to training if the VAD model's
maximum in s_i lies within a factor of 2 of 0.043 and s_i does not run off toward large
values (silence as a catch-all label). Also read: the maxima in s_b and s_e against
0.952 / 0.646; the posterior rates against the rates set (the EM map, whose crossing is
the fixed point - O5's real-data check is that it equals the profile maximum); the soft
silence share against the alignment's 8.9%; and on the control whether the maximum in
s_i moves toward 0.

Cost: 26 E-steps on ~560 sequences, exact, a 3-state graph (S = 2 + the silence state)
on the silence-free 5-gram: OS5 measured it at 1.55x linear S=2 with counts (27.0 s vs
17.5 s per batch of 8 x 1000 frames on an L40S, peak 6.4 GB), so ~1-1.5 GPU-h each and
~30-40 GPU-h in all, on gpu_11gb at ``--nice=1600``. The dry run on 2026-12-18 found 452
jobs, 400 of them finished (the source models, the LM, the samples) and 52 new: the 26
E-steps and their statistics jobs.
"""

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
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.duration import (
    LinearDuration,
    OptionalSilence,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    create_fb_lexicon,
)
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_silence as silence
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_silence_am as silence_am
from i6_experiments.example_setups.guided_kmeans.config.vq_gmm_tau_s3 import S3_MAX_FRAMES
from i6_experiments.example_setups.guided_kmeans.config.vq_gmm_tau_s3_calibration import (
    calibration_lambda,
)
from i6_experiments.example_setups.guided_kmeans.config.vq_gmm_tau_silence_lm import (
    silence_free_lm,
)

exp_dir = "vq_gmm_tau_graph_silence_profile"
version = 1

#: The GMM alignment's rates on the ls-100h VAD frames (begin, inside, end):
#: per utterance at the begin and the end, per phoneme boundary inside.
ALIGNMENT = (0.952, 0.043, 0.646)
#: One-dimensional sweeps through ALIGNMENT (SPEC.md 17.8).
GRID = {
    "begin": [0.5, 0.8, 0.952, 0.99],
    "inside": [0.005, 0.01, 0.02, 0.043, 0.08, 0.15],
    "end": [0.2, 0.4, 0.646, 0.8, 0.95],
}
#: The silence block's loop, fixed (decided 2026-12-14): a mean of 6.9 frames.
SILENCE_LOOP = 0.855
#: The models: the VAD arm's pruned branch after this update, the bonus arm's epoch.
VAD_UPDATE = 160
CONTROL_FRACTION = 0.5
CONTROL_EPOCH = 200
#: As vq_gmm_tau_count_calibration, so the same sequences.
CALIBRATION_FRACTION = 0.02
#: Unhashed.
NUM_CHUNKS = 2
EPOCH_RQMT = dict(bonus.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb", "--nice=1600"])


def grid_points():
    """``[(varied part, (begin, inside, end))]``, the centre once."""
    points, seen = [], set()
    for part, values in GRID.items():
        index = ("begin", "inside", "end").index(part)
        for v in values:
            rates = list(ALIGNMENT)
            rates[index] = v
            rates = tuple(rates)
            if rates in seen:
                continue
            seen.add(rates)
            points.append(("centre" if rates == ALIGNMENT else part, rates))
    return points


def speech_loop(fraction: float) -> float:
    """The S=2 speech loop at ts 0.35 of a bonus fraction."""
    return bonus.loop_for_lambda(calibration_lambda(fraction, bonus.NUM_STATES),
                                 bonus.TRANSITION_SCALE)


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    ts = bonus.TRANSITION_SCALE
    uniform = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table
    lm = silence_free_lm(bonus.LM_ORDER)

    def search(p, rates):
        begin, inside, end = rates
        model = OptionalSilence(
            LinearDuration(num_states=bonus.NUM_STATES, loop_probability=p),
            begin=begin, inside=inside, end=end, loop=SILENCE_LOOP)
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=lm,
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            transition_scale=ts,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=S3_MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            duration_model=model,
            train_silence=True,
        )

    def flavor(centroids, covs, mixtures, backoff_fb):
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
            over_relaxation=1.0,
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
        columns=[param("model", header=("Model",)),
                 param("varied", header=("Varied",)),
                 param("begin", header=("s_b",), fmt="{:g}"),
                 param("inside", header=("s_i",), fmt="{:g}"),
                 param("end", header=("s_e",), fmt="{:g}"),
                 "log_likelihood",
                 statistic("silence_begin_posterior", ("Post.", "s_b"), fmt="{:.4f}"),
                 statistic("silence_inside_posterior", ("Post.", "s_i"), fmt="{:.4f}"),
                 statistic("silence_end_posterior", ("Post.", "s_e"), fmt="{:.4f}"),
                 statistic("silence_share_soft", ("Sil.", "soft [%]"), fmt="{:.1f}",
                           scale=100),
                 statistic("silence_per_100_phonemes", ("Sil. per", "100 ph."), fmt="{:.2f}"),
                 statistic("speech_duration_argmax", ("Speech dur.", "argmax"),
                           fmt="{:.2f}"),
                 "posterior_entropy"],
        sort_by=["model", "varied", "begin", "inside", "end"],
        drop_empty_rows=True,
        title=(
            f"Optional silence in the graph, profile likelihood: one E-step per (model, "
            f"rates) on a fixed {CALIBRATION_FRACTION:.0%} of the data, silence-free LM, "
            f"silence loop {SILENCE_LOOP:g}. LL compares within a model. Post. = the "
            f"posterior rate, i.e. the EM update from that point. Alignment: s_b "
            f"{ALIGNMENT[0]}, s_i {ALIGNMENT[1]} (per phoneme boundary), s_e "
            f"{ALIGNMENT[2]}; silence share 8.9%. Go if the VAD model's best s_i is within "
            f"a factor of 2 of {ALIGNMENT[1]} and does not run off upward."
        ),
    )

    def profile(label, name_prefix, p, model, features, segments):
        for varied, rates in grid_points():
            begin, inside, end = rates
            name = (f"{name_prefix}_graph-silence_b-{begin:g}_i-{inside:g}_e-{end:g}"
                    f"_q-{SILENCE_LOOP:g}_lm-silfree")
            estep = chunked_clustering(
                num_epochs=1,
                features_hdf=features,
                flavor=flavor(model["centroids"], model["covs"], model["mixtures"],
                              search(p, rates)),
                segments=segments,
                num_chunks=NUM_CHUNKS,
                rqmt=EPOCH_RQMT,
                alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
                **common,
            )
            statistics = clustering_statistics_per_epoch(
                estep.out_epoch_statistics, name=name, epoch_offset=0, lexicon=lexicon)
            report.add_row(
                params={"model": label, "varied": varied, "begin": begin,
                        "inside": inside, "end": end},
                epoch=1, statistics=statistics)

    # --- VAD frames: vq_gmm_tau_silence_am's S=2 loops-only arm, pruned, update 160 ----
    vad = silence.vad_frames()
    vad_covs = ScaleCovsJob(
        DuplicateCovsJob(GlobalCovarianceJob(vad.out_features).out_cov,
                         bonus.NUM_CODEWORDS).out_covs, bonus.TAU).out_covs
    codebook = silence_am.vad_codebook()
    vad_segments = ShuffleAndSplitSegmentsJob(
        vad.out_segments,
        split={"calibration": CALIBRATION_FRACTION, "rest": 1.0 - CALIBRATION_FRACTION},
    ).out_segments["calibration"]
    num_states, fraction, q, _, _ = silence_am.SCRATCH_ARMS[0]
    assert (num_states, fraction, q) == (bonus.NUM_STATES, silence.REFERENCE_FRACTION,
                                         silence.SILENCE_LOOP)
    p_vad = speech_loop(fraction)
    _, _, branches = silence_am.build()
    pruned = [b for b in branches
              if b[2].endswith(f"_branch-upd{silence_am.PRUNED_BRANCH_UPDATE}"
                               f"_pruned-beam-{silence_am.PRUNED_BEAM:g}")
              and b[4][5] == bonus.NUM_STATES]
    assert len(pruned) == 1, [b[2] for b in pruned]
    _, _, pruned_name, pruned_run, topology, start = pruned[0]
    assert abs(topology[0] - p_vad) < 1e-12 and start == silence_am.PRUNED_BRANCH_UPDATE
    vad_model = {"centroids": codebook, "covs": vad_covs,
                 "mixtures": pruned_run.jobs[VAD_UPDATE - start - 1].artifact("mixtures")}
    profile(f"VAD S=2 loops-only, upd. {VAD_UPDATE}", f"{pruned_name}_upd{VAD_UPDATE}",
            p_vad, vad_model, vad.out_features, vad_segments)

    # --- silence-free frames: vq_gmm_tau_bonus's S=2 bonus-0.5 arm, epoch 200 ---------
    ls100 = frame_level_ls100()
    covs = ScaleCovsJob(
        DuplicateCovsJob(GlobalCovarianceJob(ls100.out_features).out_cov,
                         bonus.NUM_CODEWORDS).out_covs, bonus.TAU).out_covs
    nosil_segments = ShuffleAndSplitSegmentsJob(
        ls100.out_segments,
        split={"calibration": CALIBRATION_FRACTION, "rest": 1.0 - CALIBRATION_FRACTION},
    ).out_segments["calibration"]
    p_ctrl = speech_loop(CONTROL_FRACTION)
    arm_name = (
        f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_bonus-{CONTROL_FRACTION}"
        f"_loop-{round(p_ctrl, 4)}_ts-{ts}_lm-{bonus.LM_SCALE}"
        f"_am-{bonus.AM_SCALE}_init-uniform_cb-segments")
    num_chunks = bonus.LONG_ARMS.get((CONTROL_FRACTION, "segments"), (None, bonus.NUM_CHUNKS))[1]
    from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
        phonetic_lm_dict,
    )
    control_source = chunked_clustering(
        num_epochs=CONTROL_EPOCH,
        features_hdf=ls100.out_features,
        flavor=flavor(COLLEAGUE_CENTROIDS_K512, covs, uniform, BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=p_ctrl,
            silence_loop_probability=None,
            transition_scale=ts,
            num_states=bonus.NUM_STATES,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=bonus.MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=None,
        )),
        num_chunks=num_chunks,
        rqmt=bonus.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{arm_name}",
        **common,
    )
    control_model = {"centroids": COLLEAGUE_CENTROIDS_K512, "covs": covs,
                     "mixtures": control_source.out_artifacts["mixtures"][CONTROL_EPOCH]}
    profile(f"silence-free S=2 bonus {CONTROL_FRACTION:g}, ep. {CONTROL_EPOCH}",
            f"{arm_name}_ep{CONTROL_EPOCH}", p_ctrl, control_model, ls100.out_features,
            nosil_segments)

    report.register(
        f"guided_kmeans/{exp_dir}/profile_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run()
