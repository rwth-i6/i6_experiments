"""Decoding trained GMM-weights models with other HMM topologies and scales.

CPU only, no training: the models are finished runs of other configs. Every decode is a
RASR Viterbi search on the same seeded 10% of cv with the 5-gram at LM scale 1.0, and
each sweep writes its own report.

With ``<SIL>`` forbidden a path's transition score is ``ts * T * log p``, the same for every
path, plus ``-S * lambda`` per phoneme. At a fixed number of states S the decode therefore
depends only on the AM scale relative to the LM's and on the boundary bonus, the share of
the LM's 1.888-nat phoneme cost the topology pays back (``gmm_weights/boundary_bonus``). The
``net price`` is what one more phoneme costs a path, the LM's cost minus the bonus.

``run_topologies`` (output folder ``vq_hmm_states_decode``)
    The first decodes with more than one state per phoneme, on the S = 2 bonus-0.5 model
    (``boundary_bonus``, epoch 200): S = 1, 2, 3 with transitions that charge nothing per
    boundary (``free``) and with the trained ones (``train-topology``); ``repro`` is the
    one-state decode on the old and the new RASR build, which must both give 21.0%. Also
    ``gmm_weights/untied_states``'s tied and untied arm with their training topology.

``run_two_states`` (``vq_gmm_tau_states_sweep``)
    AM scale x bonus around the training point of the same model, S = 1 and 3 at the
    training point, and ``<SIL>`` allowed (RASR's blank has a single state, a way around
    the minimum duration).

``run_three_states`` (``vq_gmm_tau_s3_decode_sweep``)
    Is the weaker free decode of ``gmm_weights/three_states`` a decoding artifact? Its
    bonus-2.5 arm gives 11.3% with the boundaries given, better than the S = 2 model's
    11.8%, but 17.0% against 12.6% decoded with its training topology. Training is
    full-sum, where the C(d-1, S-1) state paths of a phoneme count; Viterbi keeps one, so
    only the net price acts, and at bonus 2.5 that pays the decoder for every extra
    phoneme. *Result:* decoded with S = 2's topology (AM 1.0, bonus 0.25-0.5) it gives
    12.0%. The S = 2 model is the control for the opposite cross.

``run_silence`` (``vq_gmm_tau_silence_decode_sweep``)
    The same question for the two from-scratch runs of ``gmm_weights/silence_am_scale`` that
    left the plateau with silence kept: each model with both topology families (speech and
    silence together), with the original and the re-silenced training LM
    (``config/lm/vad_silence``), and with an offset per silence run. Silence is the S-state
    run simulated on RASR's one-state blank (``simulated_silence_scores``). The same models
    on the silence-free cv give the class quality without any silence decision.

Each sweep repeats a few decodes of the training configs as a check; the decode name is
not hashed, so these are their finished jobs. The expected numbers are in the reports.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
    GMM_ALIGNMENT_CV,
    INPUT_DATA as input_data,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    create_recog_rasr_config,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    decode_and_score,
    DecodeConfig,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    param,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.score import FrameErrorRateJob
from i6_experiments.example_setups.guided_kmeans.setup import gmm_weights_training as train
from i6_experiments.example_setups.guided_kmeans.setup import silence_training as silence
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import silence_am_scale as silence_am
from i6_experiments.example_setups.guided_kmeans.config.lm.vad_silence import (
    vad_silence_lm,
)

TOPOLOGIES_EXP_DIR = "vq_hmm_states_decode"
TWO_STATES_EXP_DIR = "vq_gmm_tau_states_sweep"
THREE_STATES_EXP_DIR = "vq_gmm_tau_s3_decode_sweep"
SILENCE_EXP_DIR = "vq_gmm_tau_silence_decode_sweep"
version = 1

_JOBS = ("mann/experiments/2026-06-09--guided-k-means/work/i6_experiments/"
         "example_setups/guided_kmeans/setup/chunked_clustering/GuidedClusteringEpochJob")


def _model(job, root="/work/asr4"):
    """A finished training epoch, as a path rather than the rebuilt run, so that this
    config holds no training job."""
    return tk.Path(f"{root}/{_JOBS}.{job}/output/model")


def loop_prob(fraction: float, num_states: int) -> float:
    """The loop probability paying back ``fraction`` of the LM's phoneme cost over
    ``num_states`` states."""
    return train.loop_for_lambda(train.bonus_lambda(fraction, num_states),
                                 train.TRANSITION_SCALE)


class _Sweep:
    """Collects the decodes of one sweep and registers its outputs."""

    def __init__(self, exp_dir, columns, title):
        self.exp_dir = exp_dir
        self.results = []
        self.seen = set()
        self.report = TextTableReport(
            columns=columns + train.STATES_COLUMNS,
            sort_by=[c.key for c in columns if c.key not in ("loop", "price")],
            drop_empty_rows=True,
            title=title,
        )

    def is_new(self, *key):
        """False if the sweep already holds this decode (the grids overlap)."""
        new = key not in self.seen
        self.seen.add(key)
        return new

    def add(self, res, epoch, **params):
        tk.register_output(f"guided_kmeans/{self.exp_dir}/per/{res.descriptor}_per", res.per)
        self.results.append(res)
        self.report.add_row(params=params, epoch=epoch, values=train.states_columns(res))

    def register(self):
        recog_report = create_report(self.results)
        tk.register_report(
            f"guided_kmeans/{self.exp_dir}/recognition/report_{version}.txt",
            values=recog_report, required=recog_report, update_frequency=60,
        )
        self.report.register(
            f"guided_kmeans/{self.exp_dir}/report_{version}.txt",
            required=self.report, update_frequency=60,
        )


STATES = param("states", header=("HMM", "states"))
AM = param("am", header=("AM", "scale"), fmt="{:g}")
BONUS = param("bonus", header=("Bonus", "frac."), fmt="{:g}")
LOOP = param("loop", header=("Loop", "prob."), fmt="{:.4f}")
PRICE = param("price", header=("Net price", "(nats)"), fmt="{:+.2f}")


# --- the first decodes with several states per phoneme ----------------------------------

#: The bonus-0.5 model at epoch 200, as ``S2_MODEL`` below but through the path this sweep
#: was run with (the path is hashed).
TOPOLOGIES_MODEL = _model("Kgbrdei8HIuC", root="/u")
#: ``untied_states``'s two arms at UNTIED_EPOCH: name -> (model directory, tied emissions).
#: The untied table has one row per state, so each state reads its own score column.
UNTIED_EPOCH = 50
UNTIED_MODELS = {
    "frames-tied": (_model("Ae4peBV0q7WZ"), True),
    "frames-untied": (_model("wLzGD1zceI6O"), False),
}
#: name -> (loop probability, transition scale)
TOPOLOGIES = {
    "free": (0.5, 1.0),
    "train-topology": (0.2061, 0.35),
}


def run_topologies():
    exp_dir = TOPOLOGIES_EXP_DIR
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    dataset = train.free_seg_dataset()
    cv_labels = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"],
        alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(0,),
        pooling="none",
    ).out_labels

    # decode name -> (model directory, number of states, tied emissions, (loop probability,
    #                 transition scale), forbid blank, RASR build)
    new_build = tools.RASR_PATH_HMM_STATES
    decodes = {
        "bonus-0.5_ep-200_repro_old-build": (TOPOLOGIES_MODEL, 1, True, TOPOLOGIES["free"], False, tools.RASR_PATH),
        "bonus-0.5_ep-200_repro": (TOPOLOGIES_MODEL, 1, True, TOPOLOGIES["free"], False, new_build),
    }
    for name, topology in TOPOLOGIES.items():
        for num_states in (1, 2, 3):
            decodes[f"bonus-0.5_ep-200_{name}_states-{num_states}"] = (
                TOPOLOGIES_MODEL, num_states, True, topology, True, new_build)
    for arm, (model_dir, tied) in UNTIED_MODELS.items():
        decodes[f"{arm}_ep-{UNTIED_EPOCH}_train-topology_states-2"] = (
            model_dir, 2, tied, TOPOLOGIES["train-topology"], True, new_build)

    recog_results = []
    for name, (model_dir, num_states, tied, (p, transition_scale), forbid_blank, rasr_path) in decodes.items():
        decode_name = f"{name}_loop-{p}_ts-{transition_scale}"
        decode_config = DecodeConfig(
            centroids=COLLEAGUE_CENTROIDS_K512,
            model_dir=model_dir,
            recog_rasr_config=create_recog_rasr_config(
                lm_scale=train.LM_SCALE,
                emission_scale=1.0,
                transition_scale=transition_scale,
                loop_probability=p,
                silence_loop_probability=p,
                lm_order=train.LM_ORDER,
                use_eow_phonemes=False,
                max_beam_size=train.BEAM_SIZE,
                forbid_blank=forbid_blank,
                num_hmm_states=num_states,
                tie_hmm_states=tied,
            ),
            distance_scale=train.AM_SCALE,
            write_frame_labels=True,
            num_workers=8,
        )
        res = decode_and_score(
            decode_name, "cv", decode_config, dataset,
            rasr_path=rasr_path, device="cpu", corpus_key="train-other-960",
            alias_prefix=f"guided_kmeans/{exp_dir}",
        )
        res.fer = FrameErrorRateJob(res.frame_labels, cv_labels, lexicon).out_fer
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        tk.register_output(f"guided_kmeans/{exp_dir}/eval/{decode_name}_fer", res.fer)
        recog_results.append(res)

    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=create_report(recog_results),
        required=True,
    )


# --- around the S=2 training point --------------------------------------------------------

#: ``boundary_bonus``'s bonus-0.5 segment-codebook arm at epoch 200.
S2_MODEL = _model("Kgbrdei8HIuC")
S2_EPOCH = 200
S2_TRAIN_BONUS = 0.5
S2_BONUSES = [0.0, 0.25, 0.5, 0.75, 1.0]


def run_two_states():
    name = "bonus-0.5_cb-segments_ep-200"
    dataset = train.free_seg_dataset()
    sweep = _Sweep(
        TWO_STATES_EXP_DIR,
        [param("sweep", header=("Sweep",)), STATES, AM, BONUS, LOOP,
         param("silence", header=("<SIL>",))],
        title=(
            f"Decode parameters around the training topology: vq_gmm_tau_bonus's "
            f"bonus-{S2_TRAIN_BONUS} arm (segment codebook) at epoch {S2_EPOCH}, "
            f"{int(100 * train.FREE_SEG_FRACTION)}% of the silence-free cv frames, LM "
            f"scale {train.MATCHED_DECODE_LM}, ts={train.TRANSITION_SCALE:g}. Training "
            f"point: S={train.NUM_STATES}, AM {train.AM_SCALE}, bonus {S2_TRAIN_BONUS}, "
            f"<SIL> forbidden. 'repro' is the one-state free-segmentation decode (loop "
            f"{train.FREE_SEG_LOOP} at ts=1) on the rebuilt RASR; it must give 21.0."
        ),
    )

    def add(group, num_states, am_scale, fraction, forbid_blank=True):
        p = loop_prob(fraction, num_states)
        res = train.states_decode(name, COLLEAGUE_CENTROIDS_K512, S2_MODEL, dataset,
                                  num_states, p, forbid_blank=forbid_blank, am_scale=am_scale)
        sweep.add(res, S2_EPOCH, sweep=group, states=num_states, am=am_scale, bonus=fraction,
                  loop=p, silence="forbidden" if forbid_blank else "allowed")

    for am_scale in (0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        for fraction in S2_BONUSES:
            add("grid", train.NUM_STATES, am_scale, fraction)
    for num_states in (1, 3):
        add("states", num_states, train.AM_SCALE, S2_TRAIN_BONUS)
    add("silence", train.NUM_STATES, train.AM_SCALE, S2_TRAIN_BONUS, forbid_blank=False)

    # The one-state decode itself, with frame labels written so that it is a new job on
    # the RASR rebuilt in place on 2026-10-29.
    repro = DecodeConfig(
        centroids=COLLEAGUE_CENTROIDS_K512,
        model_dir=S2_MODEL,
        recog_rasr_config=train.recog_config(
            train.MATCHED_DECODE_LM, train.FREE_SEG_LOOP, 1.0, use_fb=False),
        distance_scale=train.AM_SCALE,
        write_frame_labels=True,
        num_workers=train.DECODE_WORKERS,
    )
    res = decode_and_score(
        f"{name}_freeseg-lm-{train.MATCHED_DECODE_LM}_repro", "cv", repro, dataset,
        rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
    )
    sweep.add(res, S2_EPOCH, sweep="repro", states=1, am=train.AM_SCALE, bonus=0.0,
              loop=train.FREE_SEG_LOOP, silence="allowed")
    sweep.register()


# --- the S=3 models against the S=2 one ----------------------------------------------------

#: ``{name: (model dir, epoch or update)}``. The S=3 models are ``three_states``'s
#: bonus-2.5 arm at update 200 and its bonus-2.0 arm at update 280.
S3_SWEEP_MODELS = {
    "s3-bonus-2.5_upd-200": (_model("EpNvwHXzqRAl"), 200),
    "s3-bonus-2.0_upd-280": (_model("yeMJj9AOFmyj"), 280),
    "s2-bonus-0.5_ep-200": (S2_MODEL, S2_EPOCH),
}
S3_BONUSES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def run_three_states():
    dataset = train.free_seg_dataset()
    sweep = _Sweep(
        THREE_STATES_EXP_DIR,
        [param("model", header=("Model",)), param("sweep", header=("Sweep",)),
         STATES, AM, BONUS, LOOP, PRICE],
        title=(
            f"Decode sweep for S=3 against S=2 models: RASR Viterbi with S tied states, "
            f"<SIL> forbidden, LM scale {train.MATCHED_DECODE_LM}, ts="
            f"{train.TRANSITION_SCALE:g}, {int(100 * train.FREE_SEG_FRACTION)}% of the "
            f"silence-free cv frames. Bonus = share of the LM's "
            f"{train.LM_PHONEME_COST}-nat phoneme cost paid back; net price = what one "
            f"more phoneme costs a Viterbi path (LM minus bonus). Boundaries given: S=3 "
            f"2.5 11.3, S=3 2.0 11.4, S=2 0.5 11.8. Reproduction rows: S=3 2.5 at its "
            f"training topology 17.0, S=3 2.0 16.3, S=2 0.5 12.6."
        ),
    )

    def add(model, group, num_states, am_scale, fraction):
        if not sweep.is_new(model, num_states, am_scale, fraction):
            return
        model_dir, epoch = S3_SWEEP_MODELS[model]
        p = loop_prob(fraction, num_states)
        res = train.states_decode(model, COLLEAGUE_CENTROIDS_K512, model_dir, dataset,
                                  num_states, p, am_scale=am_scale)
        sweep.add(res, epoch, model=model, sweep=group, states=num_states, am=am_scale,
                  bonus=fraction, loop=p, price=(1.0 - fraction) * train.LM_PHONEME_COST)

    subject = "s3-bonus-2.5_upd-200"
    add(subject, "train AM", 3, train.AM_SCALE, 2.5)
    for am_scale in (0.5, 0.7, 1.0, 1.4, 2.0):
        for fraction in S3_BONUSES:
            add(subject, "grid S=3", 3, am_scale, fraction)
    for am_scale in (0.7, 1.0, 1.4, 2.0):
        for fraction in S2_BONUSES:
            add(subject, "grid S=2", 2, am_scale, fraction)
    for fraction in (0.0, 0.25):
        add(subject, "S=1", 1, train.STATES_DECODE_AM, fraction)

    control = "s2-bonus-0.5_ep-200"
    for fraction in (0.5, 1.0, 1.5, 2.0, 2.5):
        add(control, "cross S=3", 3, train.STATES_DECODE_AM, fraction)
    for am_scale in (1.0, 1.4, 2.0):
        for fraction in S2_BONUSES:
            add(control, "grid S=2", 2, am_scale, fraction)

    # A second S=3 model at the main points.
    second = "s3-bonus-2.0_upd-280"
    add(second, "grid S=2", 2, 1.0, 0.5)
    for fraction in (0.5, 1.0, 2.0):
        add(second, "grid S=3", 3, train.STATES_DECODE_AM, fraction)
    sweep.register()


# --- the runs with silence kept ---------------------------------------------------------------

#: ``{name: (training S, training silence loop)}``: ``silence_am_scale``'s pruned-mode
#: branches of the from-scratch loops-only arms, in their 4-update cycle from ~120 on.
SILENCE_MODELS = {
    "s2": (2, silence.SILENCE_LOOP),
    "s3-q0.2": (3, 0.2),
}
SILENCE_UPDATE = 160
#: ``{decode S: (silence loop, bonus grid, centre bonus)}``. Each family is one arm's
#: training topology; its silence has as many states as its speech. The centre is the
#: family's decode optimum on the silence-free frames.
FAMILIES = {
    2: (silence.SILENCE_LOOP, [0.0, 0.25, 0.5, 0.75, 1.0], 0.5),
    3: (0.2, [0.5, 1.0, 1.5, 2.0, 2.5], 1.5),
}
#: Offsets per silence run in nats (positive = cheaper silence), at each centre.
SILENCE_OFFSETS = [-2.0, -1.0, 1.0, 2.0]
TRAINING_LM = "vad-silence"


def silence_models():
    """``{name: model dir}`` at ``SILENCE_UPDATE``, from silence_am_scale's own chains."""
    _, _, branches = silence_am.build()
    found = {}
    for model, (num_states, q) in SILENCE_MODELS.items():
        (branch,) = [b for b in branches
                     if "_pruned-" in b[2] and b[4][5] == num_states and b[4][2] == q]
        _, _, _, chain, _, start = branch
        found[model] = chain.jobs[SILENCE_UPDATE - start - 1].out_model
    return found


def run_silence():
    #: The original LM (random <SIL>) connects to the numbers reported so far.
    lms = {"original": None, TRAINING_LM: vad_silence_lm(train.LM_ORDER)}
    cv = {"VAD": train.free_seg_dataset(keep_silence=True), "oracle": train.free_seg_dataset()}
    codebook = silence_am.vad_codebook()
    model_dirs = silence_models()
    sweep = _Sweep(
        SILENCE_EXP_DIR,
        [param("model", header=("Model",)), param("cv", header=("cv", "silence")),
         param("sweep", header=("Sweep",)), param("lm", header=("Decode", "LM")),
         STATES, AM, BONUS, LOOP, PRICE, param("silence", header=("Silence", "q, S, offset"))],
        title=(
            f"Decode sweep for the converged silence runs (vq_gmm_tau_silence_am, "
            f"loops only from scratch, update {SILENCE_UPDATE}): RASR Viterbi with S tied "
            f"states, LM scale {train.MATCHED_DECODE_LM}, ts={train.TRANSITION_SCALE:g}, "
            f"{int(100 * train.FREE_SEG_FRACTION)}% of cv. VAD cv: silence kept, the "
            f"family's S-state silence simulated on RASR's blank; oracle cv: alignment "
            f"silence removed, <SIL> forbidden. Bonus = share of the LM's "
            f"{train.LM_PHONEME_COST}-nat phoneme cost paid back; net price = LM minus "
            f"bonus per phoneme. Silence offset in nats per run, positive = cheaper. "
            f"Reproduction (training topology, AM 1.0, original LM): s2 15.2 VAD / 16.7 "
            f"oracle, s3-q0.2 20.9 / 23.4."
        ),
    )

    def add(model, group, condition, num_states, am_scale, fraction, lm="original",
            silence_topology=None):
        """One decode; ``silence_topology`` = ``(loop, states, offset)`` on VAD cv."""
        if condition == "oracle":
            assert silence_topology is None and lm == "original"
        if not sweep.is_new(model, condition, num_states, am_scale, fraction, lm, silence_topology):
            return
        p = loop_prob(fraction, num_states)
        name = f"{model}_upd-{SILENCE_UPDATE}"
        kwargs = dict(am_scale=am_scale, lm_path=lms[lm])
        silence_label = "-"
        if condition == "VAD":
            q, silence_states, offset = silence_topology
            # Speech: the decode's own loop, no exit offset; silence: the family's run.
            kwargs.update(forbid_blank=False, blank_scores=silence.simulated_silence_scores(
                p, 0.0, q, offset, None, silence_states, decode_loop=p))
            name += f"_cv-vad_sil-q-{q:g}-s-{silence_states}-b-{offset:g}"
            silence_label = f"{q:g}, {silence_states}, {offset:+g}"
        if lm != "original":
            name += f"_lm-{lm}"
        res = train.states_decode(name, codebook, model_dirs[model], cv[condition],
                                  num_states, p, **kwargs)
        sweep.add(res, SILENCE_UPDATE, model=model, cv=condition, sweep=group, lm=lm,
                  states=num_states, am=am_scale, bonus=fraction, loop=p,
                  price=(1.0 - fraction) * train.LM_PHONEME_COST, silence=silence_label)

    am = train.STATES_DECODE_AM
    for model, (train_states, train_q) in SILENCE_MODELS.items():
        for num_states, (q, fractions, centre) in FAMILIES.items():
            family = (q, num_states, 0.0)
            group = "own S" if num_states == train_states else "cross S"
            # The bonus grid at AM 1.0, both LMs; the oracle cv without silence.
            for fraction in fractions:
                for lm in lms:
                    add(model, group, "VAD", num_states, am, fraction, lm, family)
                add(model, group, "oracle", num_states, am, fraction)
            # Other AM scales at the three bonuses around the centre, training LM.
            i = fractions.index(centre)
            for am_scale in (0.7, 1.4):
                for fraction in fractions[max(0, i - 1):i + 2]:
                    add(model, group, "VAD", num_states, am_scale, fraction, TRAINING_LM,
                        family)
            for offset in SILENCE_OFFSETS:
                add(model, "silence offset", "VAD", num_states, am, centre, TRAINING_LM,
                    (q, num_states, offset))
            # The cross speech topology with the model's own training silence.
            if num_states != train_states:
                for lm in lms:
                    add(model, "cross S, own silence", "VAD", num_states, am, centre, lm,
                        (train_q, train_states, 0.0))
    sweep.register()


def py():
    run_topologies()
    run_two_states()
    run_three_states()
    run_silence()
