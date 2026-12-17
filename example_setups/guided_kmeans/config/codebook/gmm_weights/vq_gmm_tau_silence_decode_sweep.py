"""Decode sweep for the two silence runs that left the plateau.

``docs/free_segmentation/findings_and_directions.md`` §6.12 / §6.13. Two loops-only
arms of ``vq_gmm_tau_silence_am`` trained from scratch on the VAD frames (silence kept,
the re-silenced LM) took off; both are converged at update 160 (pruned-mode branches,
a 4-update cycle):

- S=2 (speech loop 0.2061 = bonus 0.5, silence loop 0.71): 15.2% PER with its training
  topology on VAD cv (AM 1.0, original LM), 16.6% with the boundaries given;
- S=3 q 0.2 (speech loop 0.011 = bonus 2.5, silence loop 0.2): 20.9%, 17.2% with the
  boundaries given - worse than its boundaries-given decode, by insertions (Ins 5.1
  against 1.8).

On the silence-free frames the same gap closed by decoding with the other topology:
``vq_gmm_tau_s3_decode_sweep`` took the S=3 bonus-2.5 model from 17.0% (its training
topology) to 12.0% with S=2's (AM 1.0, bonus 0.25-0.5), below the S=2 model's own 12.6%.
A Viterbi decode pays only the per-phoneme price, the LM's 1.888 nats minus the bonus:
-2.83 nats at bonus 2.5, so the decoder is paid for every extra phoneme. This sweep
asks the same of the silence runs, with the two things silence adds.

**Topology families.** Each arm's training topology, speech and silence together, is a
family: S=2 (silence loop 0.71, 2 states) and S=3 (silence loop 0.2, 3 states). Both
models are decoded with both families, the speech bonus swept around each family's
decode optimum on the silence-free frames (S=2: 0.5; S=3: 1.5), at AM 1.0 and, at the
three bonuses nearest it, at AM 0.7 and 1.4. Silence keeps its family's loop, so a
lower decode bonus also lowers the per-frame pull towards silence, ts ln(q / p): at
S=3 bonus 2.5 it is 1.01 nats, at S=2 bonus 0.5 with the S=2 silence 0.43. Silence is
the S-state run simulated on RASR's one-state blank
(``vq_gmm_tau_silence.simulated_silence_scores``; exact but for the minimum duration).

**What silence adds.**

- *LM.* RASR's linear search scores ``<SIL>`` with the LM when it enters the blank, as
  the op does in training. Every decode so far used the original LM (random ``<SIL>``:
  P(<SIL>|<s>) = 0.1, 0.1 per word boundary), while both arms trained with the
  re-silenced one (``vq_gmm_tau_silence_lm``: 0.952 at the start, 0.646 at the end,
  0.158 per word boundary, the ls-100 alignment's rates; the cv rates are the same).
  The AM-1.0 grid runs with both. The decode rule ("training parameters, AM 1.0") asks
  for the training LM; the original-LM rows connect to the numbers reported so far.
  The other rows use the training LM.
- *Silence offset.* At each family's centre (AM 1.0), an offset per silence run in nats
  (the op's ``exit_offset``, positive = cheaper silence), the knob that moved the
  trained silence share by ~1 point per nat in the calibration.
- *Own silence.* At the cross family's centre, the cross speech topology with the
  model's own training silence: whether a cross gain comes from the speech or the
  silence side.

**Silence-free cv.** Both families' AM-1.0 bonus grids on the oracle cv (alignment
silence removed, ``<SIL>`` forbidden, original LM): the class quality without any
silence decision, against the silence-free models' 12.0 / 12.6.

**Reproduction rows.** Each model at its training topology, AM 1.0, original LM, on both
cv conditions repeats vq_gmm_tau_silence's decodes (S=2: 15.2 / 16.7 on VAD / oracle cv;
S=3 q 0.2: 20.9 / 23.4). The decode name is not hashed, so these are that config's
finished jobs.

Cost: CPU only, ~100 RASR decodes on 10% of cv at ~8 min on 24 cores each.
"""

from sisyphus import tk

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    INPUT_DATA as input_data,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import (
    DatasetConfig,
    SegmentFile,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    param,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.vq.vq_unsupervised import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence as silence
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence_am as silence_am
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_states_sweep import (
    loop_prob,
)
from i6_experiments.example_setups.guided_kmeans.config.lm.vq_gmm_tau_silence_lm import (
    vad_silence_lm,
)

exp_dir = "vq_gmm_tau_silence_decode_sweep"
version = 1

#: ``{name: (training S, training silence loop)}``: silence_am's pruned-mode branches of
#: the from-scratch loops-only arms, decoded at ``MODEL_UPDATE``.
MODELS = {
    "s2": (2, silence.SILENCE_LOOP),
    "s3-q0.2": (3, 0.2),
}
#: The arms' last update; both are in their 4-update cycle from ~120 on.
MODEL_UPDATE = 160
#: ``{decode S: (silence loop, bonus grid, centre bonus)}``. Each family is one arm's
#: training topology; its silence has as many states as its speech. The centre is the
#: family's decode optimum on the silence-free frames (vq_gmm_tau_states_sweep,
#: vq_gmm_tau_s3_decode_sweep), the grids those sweeps' ranges.
FAMILIES = {
    2: (silence.SILENCE_LOOP, [0.0, 0.25, 0.5, 0.75, 1.0], 0.5),
    3: (0.2, [0.5, 1.0, 1.5, 2.0, 2.5], 1.5),
}
#: AM scales besides STATES_DECODE_AM, at the three bonuses around each centre.
NEAR_AM_SCALES = [0.7, 1.4]
#: Offsets per silence run in nats (positive = cheaper silence), at each centre.
SILENCE_OFFSETS = [-2.0, -1.0, 1.0, 2.0]
#: Decode LMs: the original (random <SIL>, every decode so far) and the training one.
LMS = {"original": None, "vad-silence": vad_silence_lm(bonus.LM_ORDER)}
TRAINING_LM = "vad-silence"


def vad_free_seg_dataset():
    """The free-segmentation cv frames with silence kept: vq_gmm_tau_silence's VAD cv
    condition (the same 10% of utterances as ``bonus.free_seg_dataset()``)."""
    frames = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"],
        alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(),
        pooling="none",
    ).out_features
    segments = ShuffleAndSplitSegmentsJob(
        silence_free_cv_features().out_segments,
        split={"decode": bonus.FREE_SEG_FRACTION, "rest": 1.0 - bonus.FREE_SEG_FRACTION},
    ).out_segments["decode"]
    return DatasetConfig(audio_hdf_path=frames, sampling_method=SegmentFile(segments),
                         precomputed=True)


def models():
    """``{name: model dir}`` at ``MODEL_UPDATE``, from silence_am's own chains."""
    _, _, branches = silence_am.build()
    found = {}
    for model, (num_states, q) in MODELS.items():
        (branch,) = [b for b in branches
                     if "_pruned-" in b[2] and b[4][5] == num_states and b[4][2] == q]
        _, _, _, chain, _, start = branch
        found[model] = chain.jobs[MODEL_UPDATE - start - 1].out_model
    return found


def run():
    cv = {"VAD": vad_free_seg_dataset(), "oracle": bonus.free_seg_dataset()}
    codebook = silence_am.vad_codebook()
    model_dirs = models()
    ts = bonus.TRANSITION_SCALE

    report = TextTableReport(
        columns=[
            param("model", header=("Model",)),
            param("cv", header=("cv", "silence")),
            param("sweep", header=("Sweep",)),
            param("lm", header=("Decode", "LM")),
            param("states", header=("HMM", "states")),
            param("am", header=("AM", "scale"), fmt="{:g}"),
            param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
            param("loop", header=("Loop", "prob."), fmt="{:.4f}"),
            param("price", header=("Net price", "(nats)"), fmt="{:+.2f}"),
            param("silence", header=("Silence", "q, S, offset")),
        ] + bonus.STATES_COLUMNS,
        sort_by=["model", "cv", "sweep", "lm", "states", "am", "bonus", "silence"],
        drop_empty_rows=True,
        title=(
            f"Decode sweep for the converged silence runs (vq_gmm_tau_silence_am, "
            f"loops only from scratch, update {MODEL_UPDATE}): RASR Viterbi with S tied "
            f"states, LM scale {bonus.MATCHED_DECODE_LM}, ts={ts:g}, "
            f"{int(100 * bonus.FREE_SEG_FRACTION)}% of cv. VAD cv: silence kept, the "
            f"family's S-state silence simulated on RASR's blank; oracle cv: alignment "
            f"silence removed, <SIL> forbidden. Bonus = share of the LM's "
            f"{bonus.LM_PHONEME_COST}-nat phoneme cost paid back; net price = LM minus "
            f"bonus per phoneme. Silence offset in nats per run, positive = cheaper. "
            f"Reproduction (training topology, AM 1.0, original LM): s2 15.2 VAD / 16.7 "
            f"oracle, s3-q0.2 20.9 / 23.4."
        ),
    )
    recog_results = []
    seen = set()

    def add(model, sweep, condition, num_states, am_scale, fraction, lm="original",
            silence_topology=None):
        """One decode; ``silence_topology`` = ``(loop, states, offset)`` on VAD cv."""
        if condition == "oracle":
            assert silence_topology is None and lm == "original"
        key = (model, condition, num_states, am_scale, fraction, lm, silence_topology)
        if key in seen:
            return
        seen.add(key)
        p = loop_prob(fraction, num_states)
        name = f"{model}_upd-{MODEL_UPDATE}"
        kwargs = dict(am_scale=am_scale, lm_path=LMS[lm])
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
        res = bonus.states_decode(name, codebook, model_dirs[model], cv[condition],
                                  num_states, p, **kwargs)
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{res.descriptor}_per", res.per)
        recog_results.append(res)
        report.add_row(
            params={"model": model, "cv": condition, "sweep": sweep, "lm": lm,
                    "states": num_states, "am": am_scale, "bonus": fraction, "loop": p,
                    "price": (1.0 - fraction) * bonus.LM_PHONEME_COST,
                    "silence": silence_label},
            epoch=MODEL_UPDATE, values=bonus.states_columns(res),
        )

    am = bonus.STATES_DECODE_AM
    for model, (train_states, train_q) in MODELS.items():
        for num_states, (q, fractions, centre) in FAMILIES.items():
            family = (q, num_states, 0.0)
            sweep = "own S" if num_states == train_states else "cross S"
            # The bonus grid at AM 1.0, both LMs; the oracle cv without silence.
            for fraction in fractions:
                for lm in LMS:
                    add(model, sweep, "VAD", num_states, am, fraction, lm, family)
                add(model, sweep, "oracle", num_states, am, fraction)
            # AM scale at the three bonuses around the centre, training LM.
            i = fractions.index(centre)
            for am_scale in NEAR_AM_SCALES:
                for fraction in fractions[max(0, i - 1):i + 2]:
                    add(model, sweep, "VAD", num_states, am_scale, fraction, TRAINING_LM,
                        family)
            # Silence offset at the centre, training LM.
            for offset in SILENCE_OFFSETS:
                add(model, "silence offset", "VAD", num_states, am, centre, TRAINING_LM,
                    (q, num_states, offset))
            # The cross speech topology with the model's own training silence.
            if num_states != train_states:
                for lm in LMS:
                    add(model, "cross S, own silence", "VAD", num_states, am, centre, lm,
                        (train_q, train_states, 0.0))

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )
    report.register(
        f"guided_kmeans/{exp_dir}/report_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run()
