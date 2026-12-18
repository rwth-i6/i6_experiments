"""How wrong may the boundaries be before training fails?

Two runs bracket the question. ``gmm_weights/oracle_segmentation`` (am 0.35) is given
the GMM alignment's segmentation and converges: PER 74.5, 31.1 and 10.8 at epochs 10,
20 and 30. ``gmm_weights/free_segmentation`` (S = 1, loop 0.75, am 0.35) searches for
the boundaries itself and does not: PER 83.3, 82.9 and 83.3. Everything else about the
two is the same: frozen k512 codebook, tau = 4, initial table, LM, AM scale and frames.

Both experiments here state the alignment's boundaries as per-frame transition scores
(``OracleBoundaryTransitions``; SPEC.md section 14 of the ``backoff_fb`` op).

**The check** (``run_check``, output folder ``vq_gmm_tau_oracle_trans``).
``oracle_segmentation`` sums each segment into one observation; the same oracle can be
written as an exit forced on the last frame of every segment and forbidden on every
other one, on the zero topology. At one state the two routes are the same model, so
every statistic must agree up to float32 rounding. Measured on 71 ls-100 sequences: in
float64 they agree to 6.5e-13 in Gamma, in float32 to 1.1e-4. The per-frame route costs
2.5x the search time.

**The noise arms** (``run_noise``, output folder ``vq_gmm_tau_boundary_noise``). Every
arm is the failing free run plus evidence about the boundaries, so both endpoints are
runs that already exist: hard boundaries make the loop-0.75 prior a constant per
segment (the oracle run), and as the evidence goes flat only the prior is left (the
free run). Both are checked in ``test_chunked`` and rebuilt below with the arguments
they ran with, so their jobs are reused. Three ways to degrade the oracle:

* ``boundary_error`` eps: each frame of the alignment's boundaries is wrong with
  probability eps. Each disagreement costs lambda = log((1 - eps)/eps) nats: dropping
  or adding a boundary one lambda, moving one two. eps = 0.01 and 0.1 are lambda = 4.6
  and 2.2; eps -> 0.5 is the free segmentation.
* ``jitter`` sigma: hard boundaries, each moved by round(sigma N(0, 1)) frames, one draw
  per sequence, the same in every epoch. Number and phonemes of the segments stay
  right, only the positions are wrong. Measured on every 10th ls-100 utterance:

      sigma   boundaries moved   mean |shift|   frames in the wrong segment
        0.5         31%              0.31                  7.8%
        1.0         60%              0.73                 17.9%
        2.0         78%              1.45                 33.5%

* ``blur`` sigma (postponed, no arms yet): the boundary probability widened into a
  Gaussian of width sigma frames, peaking at 1 - eps on the boundary. Per-frame scores
  cannot say "exactly one boundary near here", so frames close to a boundary favour a
  second one of their own (see ``transitions.boundary_transitions``).

More than one state is not possible with hard boundaries: a segment shorter than S
frames has no path, and 99.1% of the ls-100 utterances contain a one-frame segment.
"""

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
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.spec import Spec
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.transitions import (
    OracleBoundaryTransitions,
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
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.setup import gmm_weights_training as train
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import oracle_segmentation as seg
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import free_segmentation as unseg

CHECK_EXP_DIR = "vq_gmm_tau_oracle_trans"
NOISE_EXP_DIR = "vq_gmm_tau_boundary_noise"
version = 1

AM_SCALE = 0.35

#: The check: enough for a trajectory to diverge if the routes differ, short of the 60
#: the reference ran.
CHECK_EPOCHS = 10
CHECK_DECODE_EPOCHS = [5, 10]

#: The noise arms: where the endpoints have separated (31.1 against 82.9). Raising it
#: continues an arm and recomputes nothing.
NOISE_EPOCHS = 20
NOISE_DECODE_EPOCHS = [10, 20]
#: The free arm every noise arm is built on: S = 1 at the MLE mean duration of 4
#: frames, p = 0.75.
NUM_STATES = 1
LOOP = train.loop_probability(unseg.MEAN_DURATION_FRAMES, NUM_STATES)

#: The two error rates bracket what a boundary has to pay for itself: the LM charges
#: ~1.89 nats for one more phoneme and the loop-0.75 prior a further logit(1/4) = 1.10,
#: so ~3 nats. The evidence pays lambda: 4.6 nats at eps = 0.01, above the price, and
#: 2.2 at 0.1, below it. 0.05 (2.9 nats) is the arm to run next if the first converges
#: and the second does not; the original grid also had 0.2 and 0.3.
BOUNDARY_ERRORS = [0.01, 0.1]
#: The original grid also had 0.5 and 2.
JITTERS = [1.0]
#: Postponed on 2026-10-12; the original grid was [1.0, 2.0] at BLUR_BOUNDARY_ERROR.
BLURS = []
BLUR_BOUNDARY_ERROR = 0.01


def arms():
    """``(family, value, OracleBoundaryTransitions kwargs)`` per noise arm. Only the
    knobs an arm sets go into the spec."""
    out = [("eps", e, {"boundary_error": e}) for e in BOUNDARY_ERRORS]
    out += [("jitter", j, {"jitter": j}) for j in JITTERS]
    out += [("blur", b, {"boundary_error": BLUR_BOUNDARY_ERROR, "blur": b}) for b in BLURS]
    return out


class _Runs:
    """The inputs both endpoint configs use, so every arm shares their jobs, and the
    training and decoding built on them."""

    def __init__(self):
        self.lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
        self.fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
        self.ls100 = train.frame_level_ls100()
        cv = silence_free_cv_features()
        global_cov = GlobalCovarianceJob(self.ls100.out_features).out_cov
        self.covs = ScaleCovsJob(
            DuplicateCovsJob(global_cov, train.NUM_CODEWORDS).out_covs, train.TAU
        ).out_covs
        self.init_table = NormalTableJob(
            train.NUM_LABELS, train.NUM_CODEWORDS, sigma=seg.SIGMA, seed=train.SEED
        ).out_table
        self.train_config = train.recog_config(1.0, 0.0, 1.0, use_fb=True)
        self.decode_config = train.recog_config(1.0, 0.0, None, use_fb=False)
        self.cv_dataset = DatasetConfig(
            audio_hdf_path=cv.out_features,
            sampling_method=SegmentFile(cv.out_segments),
            precomputed=True,
        )

    def _training(self, num_epochs, alias, *, num_chunks, rqmt, **search):
        """One weights-only training; ``search`` goes to the ``BackoffFBSearch``."""
        flavor = mixture_flavor(
            centroids=COLLEAGUE_CENTROIDS_K512,
            covs=self.covs,
            mixtures=self.init_table,
            recognition_config=self.train_config,
            lexicon=self.lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=AM_SCALE,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=train.NUM_WORKERS,
            backoff_fb=BackoffFBSearch(
                backoff_fb_root=tools.BACKOFF_FB,
                arpa_path=phonetic_lm_dict[train.LM_ORDER],
                lexicon=self.fb_lexicon,
                lm_scale=1.0,
                emission_scale=1.0,
                transition_scale=1.0,
                apply_sentence_end=True,
                checkpoint_interval=-1,
                storage_dtype="float32",
                **search,
            ),
        )
        return chunked_clustering(
            num_epochs=num_epochs,
            features_hdf=self.ls100.out_features,
            recognition_config=self.train_config,
            lexicon=self.lexicon,
            num_clusters=train.NUM_LABELS,
            flavor=flavor,
            distance_scale=AM_SCALE,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_workers=train.NUM_WORKERS,
            parent_threads=train.PARENT_THREADS,
            alias_prefix=f"guided_kmeans/{alias}",
            num_chunks=num_chunks,
            rqmt=rqmt,
        )

    def segments_route(self, num_epochs):
        """The am-0.35 arm of ``oracle_segmentation``, argument for argument."""
        return self._training(
            num_epochs, f"{seg.exp_dir}/weights_tau-{train.TAU}_am-{AM_SCALE}",
            num_chunks=seg.NUM_CHUNKS,
            rqmt=seg.EPOCH_RQMT,
            frame_labels=self.ls100.out_labels,
            loop_probability=0.0,
            silence_loop_probability=0.0,
            batch_size=seg.BATCH_SIZE,
            max_frames=seg.MAX_FRAMES,
        )

    def frames(self, num_epochs, alias, **search):
        """A search on the frames themselves. Without ``transitions`` at ``LOOP`` this is
        ``free_segmentation``'s S = 1 arm, argument for argument."""
        batch_size, max_frames = unseg.BATCH[NUM_STATES]
        return self._training(
            num_epochs, alias, num_chunks=train.NUM_CHUNKS, rqmt=train.EPOCH_RQMT,
            batch_size=batch_size, max_frames=max_frames, **search)

    def transitions(self, **knobs):
        return Spec(OracleBoundaryTransitions, {"frame_labels": self.ls100.out_labels, **knobs})

    def decode(self, name, model_dir):
        dc = DecodeConfig(
            centroids=COLLEAGUE_CENTROIDS_K512,
            model_dir=model_dir,
            recog_rasr_config=self.decode_config,
            distance_scale=train.BASE_DECODE_SCALE,
            write_frame_labels=True,
        )
        return decode_and_score(
            f"{name}_ds-{train.BASE_DECODE_SCALE}", "cv", dc, self.cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
        )

    def add_rows(self, report, result, *, name, decode_name, params, num_epochs, decode_epochs):
        """Row k is model k: the statistics of the pass that recognized with it (pass
        k + 1, hence epoch_offset=1) and, at the decode epochs, its PER."""
        stats = clustering_statistics_per_epoch(
            result.out_epoch_statistics, name=name, epoch_offset=1, lexicon=self.lexicon,
        )
        decodes = {e: self.decode(f"{decode_name}_ep-{e}", result.out_models[e])
                   for e in decode_epochs}
        for epoch in range(0, num_epochs + 1):
            report.add_row(result=decodes.get(epoch), params=params, epoch=epoch, statistics=stats)


def run_check():
    runs = _Runs()
    name = f"weights_tau-{train.TAU}_am-{AM_SCALE}"
    segments = runs.segments_route(CHECK_EPOCHS)
    per_frame = runs.frames(CHECK_EPOCHS, f"{CHECK_EXP_DIR}/{name}",
                            transitions=runs.transitions(), zero_topology=True)
    tk.register_output(
        f"guided_kmeans/{CHECK_EXP_DIR}/statistics/{name}.json", per_frame.out_statistics
    )

    report = TextTableReport(
        columns=[param("route", header=("Route",)), "epoch", "per", "log_likelihood",
                 "log_likelihood_gain", "posterior_entropy", "cluster_perplexity",
                 "max_cluster_fraction", "segment_duration_argmax", "boundary_rate",
                 "dead_clusters", "l1"],
        sort_by=["route"],
        drop_empty_rows=True,
        title=(
            f"The oracle segmentation by two routes, tau={train.TAU}, am={AM_SCALE}: "
            f"'segments' sums each alignment segment into one observation "
            f"(vq_gmm_tau_oracle_seg, reused), 'per-frame' runs the search on frames "
            f"with hard boundaries as per-frame transition scores on the zero "
            f"topology. The same model at one HMM state, so the two rows of an epoch "
            f"must agree up to float32 rounding. Row k is model k: the statistics "
            f"of the pass that recognized with it (k + 1), and at the decode epochs "
            f"its PER on mean-pooled cv, decoded as in vq_gmm_tau_oracle_seg."
        ),
    )
    for route, result in (("segments", segments), ("per-frame", per_frame)):
        runs.add_rows(report, result, name=f"{name}_{route}", decode_name=f"{name}_{route}",
                      params={"route": route}, num_epochs=CHECK_EPOCHS,
                      decode_epochs=CHECK_DECODE_EPOCHS)
    report.register(
        f"guided_kmeans/{CHECK_EXP_DIR}/comparison_{version}.txt",
        required=report, update_frequency=60,
    )


def run_noise():
    runs = _Runs()
    free_name = f"weights_tau-{train.TAU}_s-{NUM_STATES}_loop-{round(LOOP, 4)}_am-{AM_SCALE}"
    free_search = dict(loop_probability=LOOP, silence_loop_probability=None,
                       num_states=NUM_STATES)

    results = [("oracle", 0.0, "oracle", runs.segments_route(NOISE_EPOCHS))]
    for family, value, knobs in arms():
        name = f"{free_name}_{family}-{value}"
        result = runs.frames(NOISE_EPOCHS, f"{NOISE_EXP_DIR}/{name}",
                             transitions=runs.transitions(**knobs), **free_search)
        tk.register_output(f"guided_kmeans/{NOISE_EXP_DIR}/statistics/{name}.json",
                           result.out_statistics)
        results.append((family, value, name, result))
    results.append(("free", 0.5, "free", runs.frames(
        NOISE_EPOCHS, f"{unseg.DURATION_EXP_DIR}/{free_name}", transitions=None, **free_search)))
    # Table order: the eps axis from one endpoint to the other, then the
    # families that leave it.
    rank = {"oracle": 0, "eps": 1, "free": 2, "jitter": 3, "blur": 4}

    report = TextTableReport(
        columns=[param("family", header=("Oracle",)), param("value", header=("Value",)),
                 "epoch", "per", "del", "ins", "sub", "log_likelihood_gain",
                 "posterior_entropy", "cluster_perplexity", "max_cluster_fraction",
                 "segment_duration_argmax", "boundary_rate", "dead_clusters", "l1"],
        sort_by=["rank", "value"],
        drop_empty_rows=True,
        title=(
            f"The oracle segmentation degraded by degrees, tau={train.TAU}, am={AM_SCALE}. "
            f"Every arm is vq_gmm_tau_unseg's S=1 loop-{LOOP} search plus per-frame "
            f"boundary evidence from the GMM alignment: 'eps' a per-frame boundary "
            f"error rate, 'jitter' hard boundaries moved by round(sigma N(0,1)) "
            f"frames, 'blur' boundaries widened into a Gaussian of width sigma at "
            f"eps={BLUR_BOUNDARY_ERROR}. 'oracle' (vq_gmm_tau_oracle_seg) and 'free' "
            f"(vq_gmm_tau_unseg) are the endpoints, eps=0 and eps->0.5. Row k is "
            f"model k: the statistics of the pass that recognized with it, and at "
            f"the decode epochs its PER on mean-pooled cv. The alignment's own "
            f"segments average 3.99 frames at a boundary rate of 0.251."
        ),
    )
    for family, value, name, result in results:
        runs.add_rows(report, result, name=f"{NOISE_EXP_DIR}_{name}", decode_name=name,
                      params={"rank": rank[family], "family": family, "value": value},
                      num_epochs=NOISE_EPOCHS, decode_epochs=NOISE_DECODE_EPOCHS)
    report.register(
        f"guided_kmeans/{NOISE_EXP_DIR}/sweep_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run_check()
    run_noise()
