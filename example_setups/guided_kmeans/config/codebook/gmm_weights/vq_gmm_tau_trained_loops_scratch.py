"""Trained loop probabilities from scratch: joint ML of emissions and loop, online.

Part C of ``vq_gmm_tau_trained_loops`` (see its docstring for the likelihood comparison
and the normalization argument), set up 2026-12-10 once ``chunked_clustering`` accepted
``train_topology`` with ``batches_per_epoch > 1`` (undamped steps only).

**The loop is trained by normalized EM** (ts 1, ``loop_probability = p_eff``, one global
p, floor only), re-estimated at every update from that update's quarter. Online EM,
B=4, ``EMAConfig(alpha=0.0)``, eta 1, exact mode (pruning refuses ``train_topology``),
silence-free ls-100h, segment codebook, exactly uniform start.

**The start loop is a prior, so it is chosen without supervision.** At the uniform
start the likelihood carries almost no information about the loop: the posterior is the
prior (count calibration, epoch 0: count 1.003x the topology's own), so the EM map is
the identity to ~0.3% and every p is a fixed point. The loop starts to move only once
the classes form (updates ~8-15). Until then, the start value *is* the prior. The
earlier sweeps chose their loops by PER, which is supervision, so none of them is used
here except as a labelled positive control. The unsupervised choice is a rough guess of
the phoneme duration, ``ROUGH_DURATION`` = 4 frames (80 ms, ~12.5 phonemes/s), set as
the generative mean: ``p_eff = 1 - S / d0``. The unpaired text/audio ratio on these
frames gives 3.94 (``unsupervised-phoneme-count-target``), so the guess is good to
~1.5%. A guess in frames rather than in p keeps its meaning across S: p = 0.5 is 4
frames at S=2 but 6 at S=3.

| S | start | start p_eff | nearest fixed-loop runs |
|---|---|---|---|
| 3 | rough guess, 4 frames | 0.250 | 0.221 took off late (~200-260, 11.4%); 0.280 stuck at 73.8% |
| 2 | rough guess, 4 frames (= p 0.5) | 0.500 | 0.5 plateaued at 79.8% (full-batch control) |
| 3 | naive p = 0.5 (6 frames) | 0.500 | none; far past the stuck 0.280 |
| 3 | bonus 2.5, *supervised* (positive control) | 0.172 | took off ~70, 11.4% at 130 |

Judged by likelihood alone: do the runs reach the good basin, and does the normalized LL
at the end rank them by PER?

**Predictions.** Normalized EM moves the loop by how far the posterior duration exceeds
the generative one. That is ~4% at S=3 (epoch 15, ``vq_gmm_tau_count_calibration``) and
9% -> 22% at S=2 over epochs 15-100.

- S=2 at 0.5 should replay §6.9 from the start: drift long (p_eff -> ~0.59), plateau.
- S=3 at 4 frames sits between a run that took off and one that stuck. The weak drift
  decides which side it lands on.
- S=3 at 0.5 forms its classes at 6 frames per phoneme, deep in the stuck regime. Even
  if it stays stuck, the result is informative: Part A will say whether the good basin
  has the higher likelihood, so a run that cannot climb out is an optimization failure,
  not an objective failure.
- The positive control separates "the trained loop hurts" from "the start was bad": with
  a fixed loop that start took off by update ~70.

**Reading.** Per update: the EM loop (``topology_p_global``, the p_eff the next update
uses), the posterior frames per phoneme, argmax duration, entropy, LL (normalized, so
not comparable to fixed-loop runs' ts 0.35 LL, which carries an extra ``log c(p)``).
PER from the standard decode every ``DECODE_EVERY`` updates. The training-topology
decode (at the start loop, RASR's fixed one, AM 1.0) runs at the last update.

Cost: an exact online update with counts is ~10 GPU-h (S=2) / ~12.5 (S=3), so the first
``PASSES`` = 10 passes (40 updates, formation and early plateau) are ~400 GPU-h for the
S=2 arm and ~500 for each S=3 arm, ~1,900 in all (~1,400 without the positive control).
Passes are unhashed: raising them resumes. gpu_11gb at ``--nice=1600``. Not launched.

**Not here: a prior on the loop beyond the start value.** ``BackoffFBSearch`` already
has the MAP form (``topology_prior_weight`` pseudo-frames at ``topology_prior_mean``:
``p = (stay + m p0) / (frames + m)``). With uninformative emissions its fixed point is
``p0`` from any start. An honest prior ("4 +- 1 frames" is a Beta worth ~10-20
pseudo-frames) is invisible next to ~3.4M frames of counts per update. To matter, the
weight has to be a sizeable fraction of the data, i.e. a regularizer.
"""

import math

from sisyphus import tk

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
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.vq.vq_unsupervised import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_s3 as s3
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_trained_loops import (
    TS,
    TS_NORMALIZED,
    MAX_FRAMES,
    SIDE_RQMT,
    p_eff,
)

exp_dir = "vq_gmm_tau_trained_loops_scratch"
version = 1

#: ``(S, bonus fraction of the start loop)``; see the module docstring's table.
#: The unsupervised guess of the mean phoneme duration, in frames (80 ms).
ROUGH_DURATION = 4.0
#: ``(S, start label, start p_eff)``; see the module docstring's table.
ARMS = [
    (3, "d0-4", 1.0 - 3 / ROUGH_DURATION),
    (2, "d0-4", 1.0 - 2 / ROUGH_DURATION),
    (3, "p-0.5", 0.5),
    # Supervised start (the S=3 sweep's best), the positive control.
    (3, "bonus-2.5", p_eff(2.5, 3)),
]
TYING = "global"
MIN_FRAMES = 1_000.0
#: Passes of ``s3.BATCHES_PER_EPOCH`` updates; unhashed, raising it resumes.
PASSES = 10
#: Updates per chunked step, as vq_gmm_tau_s3's side arms; unhashed.
NUM_CHUNKS = 16
DECODE_EVERY = 10


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = frame_level_ls100()
    cv = silence_free_cv_features()
    centroids = COLLEAGUE_CENTROIDS_K512
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)
    covs = ScaleCovsJob(
        DuplicateCovsJob(GlobalCovarianceJob(ls100.out_features).out_cov,
                         bonus.NUM_CODEWORDS).out_covs, bonus.TAU).out_covs
    uniform = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table

    def search(num_states, loop_probability):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=loop_probability,
            silence_loop_probability=None,
            transition_scale=TS_NORMALIZED,
            num_states=num_states,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=MAX_FRAMES[num_states],
            checkpoint_interval=-1,
            storage_dtype="float32",
            train_topology=TYING,
            topology_min_frames=MIN_FRAMES,
        )

    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    cv_frames_dataset = bonus.free_seg_dataset()

    def decode(name, label, model_dir, states, loop, final):
        dc = DecodeConfig(
            centroids=centroids,
            model_dir=model_dir,
            recog_rasr_config=decode_config_rasr,
            distance_scale=bonus.BASE_DECODE_SCALE,
            write_frame_labels=True,
            num_workers=bonus.DECODE_WORKERS,
        )
        decode_name = f"{name}_{label}_ds-{bonus.BASE_DECODE_SCALE}"
        res = decode_and_score(
            decode_name, "cv", dc, cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu",
            corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        values = {}
        if final:
            values = bonus.states_values(f"{name}_{label}", centroids, model_dir,
                                         cv_frames_dataset, states, loop)
        return res, values

    arm_columns = [param("states", header=("S",)),
                   param("start", header=("Start",)),
                   param("p_eff", header=("Start", "p_eff"), fmt="{:.4f}")]
    topology_columns = [
        statistic("topology_p_global", ("EM p", "(p_eff)"), fmt="{:.4f}"),
        statistic("topology_mean_duration", ("Exp. dur.", "(frames)"), fmt="{:.2f}"),
    ]
    report = LatexTableReport(
        columns=arm_columns + ["epoch", "per", "del", "ins", "sub"] + bonus.STATES_COLUMNS
                + ["log_likelihood", "posterior_entropy", "segment_duration_argmax",
                   "boundary_rate"] + topology_columns,
        sort_by=["states", "start"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Joint ML of emissions and loop from the uniform start: normalized EM on "
            f"one global loop (ts 1), online B={s3.BATCHES_PER_EPOCH} undamped, exact, "
            f"silence-free ls-100h, segment codebook. Rows by update. Standard decode at "
            f"LM 1.0 on mean-pooled cv; training-topology columns at the start loop "
            f"(ts {TS:g}, RASR's fixed loop), AM {bonus.STATES_DECODE_AM:g}, last update."
        ),
    )
    progress = TextTableReport(
        columns=arm_columns + ["epoch", "log_likelihood", "posterior_entropy",
                               "segment_duration_argmax", "boundary_rate",
                               "dead_clusters"] + topology_columns,
        sort_by=["states", "start"],
        drop_empty_rows=True,
        title=(
            f"Per-update convergence of joint ML from scratch (a row is the job of that "
            f"update: recognized with the previous update's model and loop, on its "
            f"quarter). EM p is the p_eff the next update uses; Exp. dur. the posterior "
            f"frames per phoneme (alignment 3.99). LL is normalized (ts 1): the fixed-loop "
            f"references' ts {TS:g} LL is higher by log c(p)."
        ),
    )
    recog_results = []

    for states, start_label, start in ARMS:
        # The same topology at the source runs' ts, for RASR's training-topology decode.
        start_raw = bonus.loop_for_lambda(math.log(start / (1.0 - start)), TS)
        name = (f"weights_tau-{bonus.TAU}_s-{states}_start-{start_label}_peff-{round(start, 4)}"
                f"_ts-1_em-{TYING}_floor-{int(MIN_FRAMES)}_lm-{bonus.LM_SCALE}"
                f"_am-{bonus.AM_SCALE}_init-uniform_cb-segments"
                f"_online-b{s3.BATCHES_PER_EPOCH}_ema-{s3.EMA.alpha:g}")
        result = chunked_clustering(
            num_epochs=PASSES,
            features_hdf=ls100.out_features,
            segments=ls100.out_segments,
            flavor=mixture_flavor(
                centroids=centroids,
                covs=covs,
                mixtures=uniform,
                recognition_config=train_config,
                lexicon=lexicon,
                num_clusters=bonus.NUM_LABELS,
                distance_scale=bonus.AM_SCALE,
                use_forward_backward=True,
                update_densities=False,
                update_covariances=None,
                mixture_floor=1e-2,
                num_workers=bonus.NUM_WORKERS,
                backoff_fb=search(states, start),
            ),
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=bonus.AM_SCALE,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_workers=bonus.NUM_WORKERS,
            parent_threads=bonus.PARENT_THREADS,
            batches_per_epoch=s3.BATCHES_PER_EPOCH,
            ema=s3.EMA,
            num_chunks=NUM_CHUNKS,
            rqmt=SIDE_RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
        )
        # Step k recognizes with the model and loop of update k - 1 and produces update k.
        jobs = {k: job for k, job in enumerate(result.jobs, start=1)}
        params = {"states": states, "start": start_label, "p_eff": start}
        statistics = {k: job.out_statistics for k, job in jobs.items()}
        stats = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=1, lexicon=lexicon)
        progress_stats = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=0, lexicon=lexicon)
        for k, job in jobs.items():
            progress.add_row(params=dict(params), epoch=k, statistics=progress_stats)
            tk.register_output(
                f"guided_kmeans/{exp_dir}/topology/{name}/update_{k:03d}", job.out_topology)
        steps = list(range(DECODE_EVERY, len(jobs) + 1, DECODE_EVERY))
        for k in steps:
            res, values = decode(name, f"upd-{k}", jobs[k].out_model, states,
                                 start_raw, final=k == steps[-1])
            recog_results.append(res)
            report.add_row(result=res, params=dict(params), epoch=k, statistics=stats,
                           values=values)
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{name}.json",
                           result.out_statistics)

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )
    text_report = report.as_text()
    text_report.register(
        f"guided_kmeans/{exp_dir}/report_{version}.txt",
        required=text_report, register_dependencies=False, update_frequency=60,
    )
    report.register(
        f"guided_kmeans/{exp_dir}/tex/report_{version}.tex",
        required=report, update_frequency=60,
    )
    progress.register(
        f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
        required=progress, update_frequency=60,
    )


def py():
    run()
