"""
GMM from scratch on LibriSpeech 960 h, with the hyperparameters as settings.

Recipe of ``gmm/scratch_960h``: random means, one tied full covariance and the mixture weights, all
trained by the ``backoff_fb`` op; 120 shards, 3 per update (40 updates per pass); online EM; exact,
then pruned. Start means and covariance from 12 training shards; every input is built in the graph.

A run is an entry of ``RUNS`` (a name and the settings it changes); ``EXPERIMENTS`` are built.
Never change a default once runs use it (new hashes); set the other value in the run instead.

Settings [default]:

* ``lm`` ["text-only"], ``lm_order`` [5]: the phoneme LM. ``"vad-silence"``: the old LM of
  ``gmm/scratch_960h`` (contains training transcriptions; for comparison only).
* ``lm_text`` ["no-librivox"]: the text of the phoneme, criterion and word LMs (``setup/lm_text.py``):
  Meta's LibriSpeech LM text without the LibriVox books (wav2vec-U), or ``"librispeech"``, the
  official one, which contains the books of the training transcriptions.
* ``alpha`` [0.35]: AM scale = transition scale.
* ``lm_scale`` [1.0].
* ``bonus`` ["rule"]: per-phoneme bonus as a fraction of the LM cost of one phoneme; ``"rule"`` =
  ``lm_scale - alpha``, or a number.
* ``silence_loop`` [``Learned(0.5)``]: a fixed value, or learned by EM in the exact phase and then
  fixed at the branch point's value.
* ``num_states`` [2]: HMM states per phoneme and for silence; 1 only for supervised runs.
* ``num_densities`` [512], ``seed`` [42].
* ``pruning_update`` [20], ``pruning_beam`` [12.5]: the pruned branch starts after this update.
* ``updates`` [160].
* ``supervised`` [False]: baseline, the reference labels of the GMM alignment instead of the search;
  one chain, no pruning; the other settings set only its decoding (silence loop fixed).
* ``word_lm`` ["4gram"]: 4-gram of ``lm_text`` (as RASR LM image) or ``"tgsmall"`` (``"librispeech"``
  only; ``setup/word_lm.py``).
* ``word_lm_scale`` [1.0].
* ``silence_decoding`` ["states"]: silence as real states, or ``"simulated"`` as ``gmm/scratch_960h``.

Decodes: dev-other every ``DECODE_EVERY`` updates; at the last update all dev/test sets, phonemes
(PER) and words (WER). LM criterion (``setup/lm_criterion.py``) at every decoded update.

"""

import math
from dataclasses import dataclass, replace
from typing import Dict, Union

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.features.w2vu import EVAL_SETS, TRAIN_SHARDS
from i6_experiments.example_setups.guided_kmeans.config.lm.vad_silence import vad_silence_lm
from i6_experiments.example_setups.guided_kmeans.config.lm.vad_silence_text_only import (
    lm_phoneme_cost,
    text_only_vad_silence_lm,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.reference_labels import (
    ReferenceLabelRecognizer,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.spec import Spec
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.flavors import (
    BackoffFBSearch,
    label_covariance_flavor,
)
from i6_experiments.example_setups.guided_kmeans.setup import gmm_common as train
from i6_experiments.example_setups.guided_kmeans.setup import silence_training as silence
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    EMAConfig,
    GlobalCovarianceJob,
    NormalTableJob,
    RandomCentroidsJob,
    chunked_clustering,
)
from i6_experiments.example_setups.guided_kmeans.setup.constants import GMM_ALIGNMENT_LS960_FRAME, W2VU_PCA_COLLEAGUE
from i6_experiments.example_setups.guided_kmeans.setup.corpus_setup import phoneme_counts
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import DatasetConfig, SegmentFile
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import DecodeConfig, decode_and_score
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    Column,
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    relabel,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans.setup import lm_criterion as criterion
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_fb_lexicon,
    create_lexicon,
    create_recog_rasr_config,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.shard_reference_labels import ShardReferenceLabelsJob
from i6_experiments.example_setups.guided_kmeans.setup.topology_jobs import (
    LoopsOnlyRasrScoresJob,
    loops_only_costs,
)
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import LS960_CV_SEGMENTS, w2vu_features
from i6_experiments.example_setups.guided_kmeans.setup.lm_text import LM_TEXTS
from i6_experiments.example_setups.guided_kmeans.setup.word_lm import WORD_LMS, word_lexicon, word_lm, word_lm_image

exp_dir = "gmm_scratch_960h_experiments"
version = 1


@dataclass(frozen=True)
class Learned:
    """The silence loop learned by EM, starting at ``start``."""

    start: float = 0.5


@dataclass(frozen=True)
class Settings:
    lm: str = "text-only"
    lm_order: int = 5
    lm_text: str = "no-librivox"
    alpha: float = 0.35
    lm_scale: float = 1.0
    bonus: Union[str, float] = "rule"
    silence_loop: Union[float, Learned] = Learned(0.5)
    num_states: int = 2
    num_densities: int = 512
    seed: int = 42
    pruning_update: int = 20
    pruning_beam: float = 12.5
    updates: int = 160
    supervised: bool = False
    silence_decoding: str = "states"
    word_lm: str = "4gram"
    word_lm_scale: float = 1.0


#: The settings of ``gmm/scratch_960h``, for the check (not a run).
RECIPE_SCRATCH_960H = Settings(lm="vad-silence", lm_text="librispeech", bonus=0.5, silence_loop=0.71,
                               pruning_update=40, silence_decoding="simulated", word_lm="tgsmall")

#: The planned runs; only ``EXPERIMENTS`` are built. A series can start from a base:
#:
#:     BASE_ALPHA_05 = Settings(alpha=0.5, bonus=0.5)
#:     RUNS["alpha-0.5-bonus-0.5"] = BASE_ALPHA_05
#:     RUNS["alpha-0.5-bonus-0.5-q-0.71"] = replace(BASE_ALPHA_05, silence_loop=0.71)
RUNS: Dict[str, Settings] = {
    "main": Settings(),
    # fixed silence loop for its decoding
    "supervised": Settings(supervised=True, silence_loop=0.71),
    "silence-fixed-0.71": Settings(silence_loop=0.71),
    "alpha-0.25": Settings(alpha=0.25),
    "alpha-0.5": Settings(alpha=0.5),
    "bonus-0.5": Settings(bonus=0.5),
    "states-3": Settings(num_states=3),
}
EXPERIMENTS = ["main"]

def lm_cost(s: Settings) -> float:
    """LM cost of one phoneme in nats: read from ``config/lm/vad_silence_text_only.py``'s cost job
    (run that config first); the old LM's as ``gmm/scratch_960h``."""
    return train.LM_PHONEME_COST if s.lm == "vad-silence" else lm_phoneme_cost(s.lm_order, s.lm_text)

# --- fixed, as gmm/scratch_960h ------------------------------------------------------------
EMA = EMAConfig(alpha=0.0)
MIXTURE_FLOOR = 1e-2
#: 120 / 3 = 40 updates per pass.
SHARDS_PER_BATCH = 3
assert TRAIN_SHARDS % SHARDS_PER_BATCH == 0
BATCHES_PER_PASS = TRAIN_SHARDS // SHARDS_PER_BATCH
#: Training shards the start means and covariance are drawn from: 12 of 120, about as much
#: audio as ls-100h (cv excluded like all training shards).
START_SHARDS = 12
CHUNKS = 16
#: as gmm/scratch_960h
WORD_BEAM = 1024
#: Unhashed.
RQMT = dict(train.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb,gpu_24gb"])
#: Unhashed.
CACHE_FEATURES = False
DECODE_EVERY = 10
#: The set decoded every ``DECODE_EVERY`` updates.
MONITOR_SET = "dev-other"
assert MONITOR_SET in EVAL_SETS


def bonus_fraction(s: Settings) -> float:
    return round(s.lm_scale - s.alpha, 6) if s.bonus == "rule" else float(s.bonus)


def speech_loop(s: Settings) -> float:
    """The speech loop that carries the bonus (as ``gmm_common.loop_for_lambda``)."""
    lam = round(-bonus_fraction(s) * lm_cost(s) / s.num_states, 3) + 0.0
    return 1.0 / (1.0 + math.exp(-lam / s.alpha))


def setting_text(s: Settings, field: str) -> str:
    """A setting as the report shows it: the effective bonus for the rule, a learned loop's start."""
    value = getattr(s, field)
    if s.supervised and field in ("pruning_update", "pruning_beam"):
        return "-"
    if field == "bonus":
        return f"rule ({bonus_fraction(s):g})" if value == "rule" else f"{value:g}"
    if field == "silence_loop":
        return f"learned from {value.start:g}" if isinstance(value, Learned) else f"{value:g}"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


#: Report headers of the settings.
SETTING_HEADERS = {
    "lm": ("LM",), "lm_order": ("LM", "order"), "lm_text": ("LM", "text"), "alpha": ("alpha",), "lm_scale": ("LM", "scale"),
    "bonus": ("Bonus",), "silence_loop": ("Sil. loop",), "num_states": ("States",),
    "num_densities": ("Densi-", "ties"), "seed": ("Seed",), "pruning_update": ("Pruned", "from"),
    "pruning_beam": ("Pruning", "beam"), "updates": ("Up-", "dates"), "supervised": ("Super-", "vised"),
    "silence_decoding": ("Sil.", "decoding"), "word_lm": ("Word", "LM"),
    "word_lm_scale": ("Word LM", "scale"),
}


def training_lm(s: Settings) -> tk.Path:
    return (text_only_vad_silence_lm(s.lm_order, s.lm_text) if s.lm == "text-only"
            else vad_silence_lm(s.lm_order))


def decoding_lm(s: Settings):
    """The run's own LM. ``gmm/scratch_960h`` decodes with RASR's default LM (None)."""
    return text_only_vad_silence_lm(s.lm_order, s.lm_text) if s.lm == "text-only" else None


def check(s: Settings):
    if s.lm_text not in LM_TEXTS:
        raise ValueError(f"lm_text={s.lm_text!r}, one of {LM_TEXTS}")
    if s.lm == "vad-silence" and s.lm_text != "librispeech":
        raise ValueError("the vad-silence LM is trained on the librispeech text")
    if s.lm not in ("text-only", "vad-silence"):
        raise ValueError(f"lm={s.lm!r}, 'text-only' or 'vad-silence'")
    if s.lm == "vad-silence" and s.lm_order != 5:
        raise ValueError("the vad-silence LM is a 5-gram")
    if s.bonus != "rule" and not isinstance(s.bonus, (int, float)):
        raise ValueError(f"bonus is 'rule' or a number, got {s.bonus!r}")
    if s.supervised and isinstance(s.silence_loop, Learned):
        raise ValueError("a supervised run learns no silence loop; set a fixed one for its decoding")
    if s.num_states == 1 and not s.supervised:
        raise ValueError("S = 1 does not train from scratch (vq_gmm_one_state: no start learned); "
                         "it is allowed for supervised runs only")
    if not 0 < s.pruning_update < s.updates:
        raise ValueError("pruning_update must lie after the start and before the last update")
    if s.word_lm not in WORD_LMS:
        raise ValueError(f"word_lm={s.word_lm!r}, one of {WORD_LMS}")
    if s.word_lm == "tgsmall" and s.lm_text != "librispeech":
        raise ValueError("tgsmall exists for the librispeech text only")
    if s.silence_decoding not in ("states", "simulated"):
        raise ValueError(f"silence_decoding={s.silence_decoding!r}")
    if s.silence_decoding == "simulated" and isinstance(s.silence_loop, Learned):
        raise ValueError("simulated silence decoding needs a fixed silence loop")


def chain_name(s: Settings) -> str:
    if s.supervised:
        # The training depends on none of the search settings.
        return (f"ls960_gmm-supervised-reference-labels_means-rand{s.num_densities}-seed{s.seed}"
                f"_cov-tied-full-init-global_online-shards{SHARDS_PER_BATCH}x{BATCHES_PER_PASS}"
                f"_ema-{EMA.alpha:g}")
    q = (f"q-learned-from-{s.silence_loop.start:g}" if isinstance(s.silence_loop, Learned)
         else f"q-{s.silence_loop:g}")
    lm = ("lm-vadsil" if s.lm == "vad-silence" else f"lm-textonly-{s.lm_order}gram" if s.lm_text == "librispeech"
          else f"lm-nolibrivox-{s.lm_order}gram")
    return (f"ls960_gmm-scratch_means-rand{s.num_densities}-seed{s.seed}_cov-tied-full-init-global"
            f"_s-{s.num_states}_loops-ts-{s.alpha:g}_p-{round(speech_loop(s), 4)}_{q}"
            f"_online-shards{SHARDS_PER_BATCH}x{BATCHES_PER_PASS}_ema-{EMA.alpha:g}_{lm}")


def training_shard_batches():
    """The 960 h training features as ``BATCHES_PER_PASS`` batches of ``SHARDS_PER_BATCH`` shards."""
    job = w2vu_features("train-other-960", W2VU_PCA_COLLEAGUE, exclude_segments=LS960_CV_SEGMENTS,
                        num_shards=TRAIN_SHARDS)
    shards = job.out_hdf_files
    return [shards[i : i + SHARDS_PER_BATCH] for i in range(0, len(shards), SHARDS_PER_BATCH)]


@dataclass(frozen=True)
class _Value:
    """Report column source reading ``row.values[key]`` (module level: reports are hashed)."""

    key: str

    def __call__(self, row):
        return row.values.get(self.key)


def _passes(row):
    return row.values.get("passes")


class _Data:
    """The jobs all runs share."""

    def __init__(self):
        self.lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
        self.fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
        # Not read by the op (it carries its own LM and topology); the interfaces require it.
        self.train_config = train.recog_config(train.LM_SCALE, 0.0, 1.0, use_fb=True)
        self.batches = training_shard_batches()
        self.start_shards = [path for batch in self.batches for path in batch][:START_SHARDS]
        self.init_covs = DuplicateCovsJob(GlobalCovarianceJob(self.start_shards).out_cov,
                                          train.NUM_LABELS).out_covs
        self.phoneme_counts = phoneme_counts("train-clean-100")
        self.reference_labels = ShardReferenceLabelsJob(
            [path for batch in self.batches for path in batch], GMM_ALIGNMENT_LS960_FRAME)
        self._lm_criteria = {}
        eval_jobs = {key: w2vu_features(key, W2VU_PCA_COLLEAGUE) for key in EVAL_SETS}
        self.eval_sets = {key: DatasetConfig(audio_hdf_path=job.out_shards[0],
                                             sampling_method=SegmentFile(job.out_segments), precomputed=True)
                          for key, job in eval_jobs.items()}

    def lm_criterion(self, lm_text: str) -> criterion.LMCriterion:
        """The criterion with the text-only LM of ``lm_text``."""
        if lm_text not in self._lm_criteria:
            self._lm_criteria[lm_text] = criterion.LMCriterion(
                text_only_vad_silence_lm(criterion.LM_ORDER, lm_text))
        return self._lm_criteria[lm_text]

    def uniform(self, s: Settings) -> tk.Path:
        return NormalTableJob(train.NUM_LABELS, s.num_densities, sigma=0.0, seed=train.SEED).out_table


def build_run(run: str, s: Settings, data: _Data, report, progress_report, recog_results):
    """Training chains, decodes and report rows of one run."""
    check(s)
    ts = s.alpha
    p = speech_loop(s)
    learned = isinstance(s.silence_loop, Learned)
    q_start = s.silence_loop.start if learned else s.silence_loop
    lm = training_lm(s)
    uniform = data.uniform(s)

    def search(train_topology, prune_beam=None):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=lm,
            lexicon=data.fb_lexicon,
            lm_scale=s.lm_scale,
            emission_scale=1.0,
            loop_probability=p,
            silence_loop_probability=q_start,
            transition_scale=ts,
            num_states=s.num_states,
            apply_sentence_end=True,
            batch_size=train.BATCH_SIZE,
            max_frames=train.MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=None,
            prune_beam=prune_beam,
            **({"train_topology": "silence"} if train_topology else {}),
        )

    def flavor(centroids, covs, mixtures, backoff_fb):
        return label_covariance_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=data.train_config,
            lexicon=data.lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=s.alpha,
            use_forward_backward=True,
            mixture_floor=MIXTURE_FLOOR,
            update_means=True,
            covariance="full",
            covariance_relevance=math.inf,
            num_workers=train.NUM_WORKERS,
            backoff_fb=backoff_fb,
        )

    def chain(name, chain_flavor, passes, batches, **kwargs):
        return chunked_clustering(
            num_epochs=passes,
            batch_files=batches,
            cache_features=CACHE_FEATURES,
            flavor=chain_flavor,
            ema=EMA,
            num_chunks=CHUNKS,
            rqmt=RQMT,
            recognition_config=data.train_config,
            lexicon=data.lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=s.alpha,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_workers=train.NUM_WORKERS,
            parent_threads=train.PARENT_THREADS,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **kwargs,
        )

    def exact_then_pruned(name, init_means):
        """The exact chain to ``pruning_update``, then the pruned branch to ``updates``."""
        # Epoch jobs are hashed without their pass number: a branch inside a pass gets the batch
        # list rotated to the next shards. Jobs after the branch point / last update never run.
        exact = chain(name, flavor(init_means, data.init_covs, uniform, search(learned)),
                      -(-s.pruning_update // BATCHES_PER_PASS), data.batches)
        exact_jobs = {k: job for k, job in enumerate(exact.jobs, start=1) if k <= s.pruning_update}
        start = exact_jobs[s.pruning_update]
        pruned_name = f"{name}_branch-upd{s.pruning_update}_pruned-beam-{s.pruning_beam:g}"
        offset = s.pruning_update % BATCHES_PER_PASS
        pruned = chain(
            pruned_name,
            flavor(start.artifact("centroids"), start.artifact("covs"), start.artifact("mixtures"),
                   search(False, prune_beam=s.pruning_beam)),
            -(-(s.updates - s.pruning_update) // BATCHES_PER_PASS),
            data.batches[offset:] + data.batches[:offset],
            **({"fixed_topology": start.out_topology} if learned else {}),
        )
        pruned_jobs = {s.pruning_update + k: job for k, job in enumerate(pruned.jobs, start=1)
                       if s.pruning_update + k <= s.updates}
        return [("exact", name, exact_jobs, exact, False),
                (f"pruned from {s.pruning_update}", pruned_name, pruned_jobs, pruned, True)], start

    # --- training: exact, then the pruned branch (supervised: one chain) ----------------------
    name = chain_name(s)
    init_means = RandomCentroidsJob(data.start_shards, s.num_densities, seed=s.seed).out_centroids
    if s.supervised:
        supervised_flavor = replace(
            label_covariance_flavor(
                centroids=init_means, covs=data.init_covs, mixtures=uniform,
                # Inert: the recognizer built from them is replaced below.
                recognition_config=None, lexicon=None, num_clusters=train.NUM_LABELS,
                mixture_floor=MIXTURE_FLOOR, update_means=True, covariance="full",
                covariance_relevance=math.inf, num_workers=0),
            recognizer=Spec(ReferenceLabelRecognizer, {"labels": data.reference_labels.out_labels,
                                                       "num_clusters": train.NUM_LABELS}),
            statistics=None,
        )
        result = chain(name, supervised_flavor, -(-s.updates // BATCHES_PER_PASS), data.batches,
                       segments=data.reference_labels.out_segments)
        jobs = {k: job for k, job in enumerate(result.jobs, start=1) if k <= s.updates}
        phases, start = [("supervised", name, jobs, result, True)], None
    else:
        phases, start = exact_then_pruned(name, init_means)

    # --- decodes -----------------------------------------------------------------------------
    decode_lm = decoding_lm(s)
    if s.silence_decoding == "simulated":
        blank_scores = silence.simulated_silence_scores(p, 0.0, q_start, 0.0, ts, s.num_states,
                                                        decode_loop=p)

    def topology_config(topology_dir):
        """The training topology: the model's own silence loop (a learned one read at run time)."""
        if s.silence_decoding == "simulated":
            return train.states_recog_config(s.num_states, p, forbid_blank=False,
                                             blank_scores=blank_scores, lm_path=decode_lm)
        scores = (LoopsOnlyRasrScoresJob(topology_dir, ts).out_scores if learned
                  else loops_only_costs(p, q_start, ts))
        return create_recog_rasr_config(
            lm_scale=1.0, emission_scale=1.0, lm_order=s.lm_order, lm_path=decode_lm,
            use_eow_phonemes=False, max_beam_size=train.BEAM_SIZE, num_hmm_states=s.num_states,
            num_silence_hmm_states=s.num_states, transition_scores=scores)

    def topology_name(model_name):
        if s.silence_decoding == "simulated":
            return (f"{model_name}_states-{s.num_states}_loop-{round(p, 4)}"
                    f"_am-{train.STATES_DECODE_AM}_sil-simulated")
        q = "learned" if learned else f"{q_start:g}"
        return (f"{model_name}_states-{s.num_states}_loop-{round(p, 4)}_sil-states-{s.num_states}"
                f"-q-{q}_am-{train.STATES_DECODE_AM}")

    def decode(model_name, model_dir, config, key):
        res = decode_and_score(
            f"{topology_name(model_name)}_{key}", key,
            DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=config,
                         distance_scale=train.STATES_DECODE_AM, num_workers=train.DECODE_WORKERS),
            data.eval_sets[key], rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key=key)
        recog_results.append(res)
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{run}/{model_name}_{key}_per", res.per)
        return res

    def word_config(topology_dir):
        """Word decode with the training topology on the HMM tree (a learned silence loop is read
        from the trained table)."""
        common = dict(lm_scale=s.word_lm_scale, emission_scale=1.0, use_tree_search=True, hmm_tree=True,
                      num_hmm_states=s.num_states, num_silence_hmm_states=s.num_states,
                      lexicon_path=word_lexicon(s.lm_text), lm_path=word_lm(s.word_lm, s.lm_text),
                      use_eow_phonemes=False, max_beam_size=WORD_BEAM,
                      **({} if s.word_lm == "tgsmall" else {"lm_image": word_lm_image(s.word_lm, s.lm_text)}))
        if learned:
            return create_recog_rasr_config(
                transition_scores=LoopsOnlyRasrScoresJob(topology_dir, ts).out_scores, **common)
        return create_recog_rasr_config(
            transition_scale=ts, loop_probability=p, silence_loop_probability=q_start,
            transition_score_overrides={"blank_to_blank_score": -math.log(1.0 - q_start)}, **common)

    def word_decode(model_name, model_dir, topology_dir, key):
        q = "_q-learned" if learned else ""
        res = decode_and_score(
            f"{model_name}_words_hmmtree-{s.num_states}state-train-topology{q}"
            f"_{s.word_lm}-lm-{s.word_lm_scale:g}_{key}", key,
            DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=word_config(topology_dir),
                         distance_scale=1.0, num_workers=train.DECODE_WORKERS),
            data.eval_sets[key], rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key=key,
            reference="words")
        tk.register_output(f"guided_kmeans/{exp_dir}/wer/{run}/{model_name}_{key}_wer", res.per)
        return res

    def lm_criterion(model_name, model_dir):
        job = data.lm_criterion(s.lm_text)(model_name, model_dir, uniform,
                                f"guided_kmeans/{exp_dir}/lm_criterion/{run}/{model_name}")
        return {"crit_changed": job.out_changed, "crit_lm_cost": job.out_lm_cost,
                "crit_verdict": job.out_verdict}

    # --- report rows -------------------------------------------------------------------------
    for phase, phase_name, chain_jobs, chain_result, with_devtest in phases:
        params = {"run": run, "phase": phase, **{f: setting_text(s, f) for f in SETTING_HEADERS}}
        statistics = {k: job.out_statistics for k, job in chain_jobs.items()}
        stats = clustering_statistics_per_epoch(statistics, data.phoneme_counts, name=phase_name,
                                                epoch_offset=1, lexicon=data.lexicon)
        progress = clustering_statistics_per_epoch(statistics, data.phoneme_counts, name=phase_name,
                                                   epoch_offset=0, lexicon=data.lexicon)
        for k in chain_jobs:
            progress_report.add_row(params=dict(params), epoch=k, statistics=progress,
                                    values={"passes": k / BATCHES_PER_PASS})
        first, last = min(chain_jobs), max(chain_jobs)
        for k in range(first - 1 + DECODE_EVERY - (first - 1) % DECODE_EVERY, last + 1, DECODE_EVERY):
            job = chain_jobs[k]
            # learned silence loop: this update's (exact) or the branch point's (pruned)
            topology_dir = None
            if learned:
                topology_dir = job.out_topology if job.out_topology is not None else start.out_topology
            model_name = f"{phase_name}_upd-{k}"
            config = topology_config(topology_dir)
            res = decode(model_name, job.out_model, config, MONITOR_SET)
            values = {"passes": k / BATCHES_PER_PASS, **lm_criterion(model_name, job.out_model)}
            if with_devtest and k == last:
                for key in EVAL_SETS:
                    if key != MONITOR_SET:
                        values[f"{key}_per"] = decode(model_name, job.out_model, config, key).per
                    values[f"{key}_wer"] = word_decode(model_name, job.out_model, topology_dir, key).per
            report.add_row(result=res, params=dict(params), epoch=k, statistics=stats, values=values)
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{run}/{phase_name}.json",
                           chain_result.out_statistics)


def make_reports(settings: Dict[str, Settings]):
    """A column for every setting that differs between the runs; the others go in the title."""
    varied = [f for f in SETTING_HEADERS if len({setting_text(s, f) for s in settings.values()}) > 1]
    first = next(iter(settings.values()))
    fixed = ", ".join(f"{f} {setting_text(first, f)}" for f in SETTING_HEADERS if f not in varied)
    passes = Column("passes", ("Corpus", "passes"), _passes, fmt="{:g}")
    update = relabel("epoch", "Update")
    run_columns = ([param("run", header=("Run",))] + [param(f, header=SETTING_HEADERS[f]) for f in varied]
                   + [param("phase", header=("Phase",))])
    silence_columns = [
        statistic("topology_p_silence", ("Sil.", "loop q"), fmt="{:.3f}"),
        statistic("silence_share_soft", ("Sil.", "share [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_share_argmax", ("Sil. share", "argmax [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_duration_argmax", ("Sil. dur.", "(argmax)"), fmt="{:.2f}"),
        statistic("speech_duration_argmax", ("Phon. dur.", "(argmax)"), fmt="{:.2f}"),
    ]
    devtest = [Column(f"{key}_per", (key, "PER [\\%]"), _Value(f"{key}_per"), fmt="{:.1f}", block="devtest")
               for key in EVAL_SETS if key != MONITOR_SET]
    criterion = [
        Column("crit_changed", ("LM crit.", "changed [%]"), _Value("crit_changed"), fmt="{:.1f}",
               block="criterion"),
        Column("crit_lm_cost", ("LM crit.", "LM cost"), _Value("crit_lm_cost"), fmt="{:.2f}",
               block="criterion"),
        Column("crit_verdict", ("LM crit.", "verdict"), _Value("crit_verdict"), fmt="{}",
               block="criterion"),
    ]
    words = [Column(f"{key}_wer", (key, "WER [\\%]"), _Value(f"{key}_wer"), fmt="{:.1f}", block="words")
             for key in EVAL_SETS]
    report = TextTableReport(
        columns=run_columns + [update, passes, "per", "del", "ins", "sub"] + devtest + words + criterion + ["posterior_entropy"] + silence_columns,
        sort_by=["run", "phase"],
        drop_empty_rows=True,
        title=("GMM from scratch on LibriSpeech 960 h minus cv (random means, tied full covariance, "
               f"all trained; online EM, {BATCHES_PER_PASS} updates per pass), one row per run, phase "
               f"and decoded update (config/gmm/scratch_960h_experiments.py). All runs: {fixed}. "
               f"PER/Del/Ins/Sub = {MONITOR_SET}, every {DECODE_EVERY} updates; the other dev/test sets "
               "at the last update. Whole utterances, training topology, the run's LM, silence kept, "
               "AM 1.0. WER: word decode at the last update (tree search, word lexicon, word LM, "
               "training topology on the HMM tree, AM 1.0). LM crit.: label-free, on 278 cv utterances with a fixed no-bonus decode; "
               "changed > 70%: no-learn; < 45%: stuck if LM cost > 2.6, else ok; otherwise open "
               "(reliable from update 30)."),
    )
    progress_report = TextTableReport(
        columns=run_columns + [update, passes, "posterior_entropy", "cluster_perplexity"]
                + silence_columns + ["boundary_rate", "dead_clusters"],
        sort_by=["run", "phase"],
        drop_empty_rows=True,
        title="Per-update convergence (a row: the job of that update, measured with the previous "
              "model on that step's three shards; Sil. loop q: that update's M-step, learned runs). "
              f"All runs: {fixed}.",
    )
    return report, progress_report


def run(experiments=None, runs=None, name=version):
    """Build ``experiments`` (names in ``runs``; default ``EXPERIMENTS`` of ``RUNS``) and their reports."""
    runs = RUNS if runs is None else runs
    experiments = EXPERIMENTS if experiments is None else experiments
    data = _Data()
    report, progress_report = make_reports({r: runs[r] for r in experiments})
    recog_results = []
    for run_name in experiments:
        build_run(run_name, runs[run_name], data, report, progress_report, recog_results)
    recog_report = create_report(recog_results)
    tk.register_report(f"guided_kmeans/{exp_dir}/recognition/report_{name}.txt",
                       values=recog_report, required=recog_report, update_frequency=60)
    report.register(f"guided_kmeans/{exp_dir}/report_{name}.txt", required=report, update_frequency=60)
    progress_report.register(f"guided_kmeans/{exp_dir}/convergence_{name}.txt",
                             required=progress_report, update_frequency=60)


def check_recipe_scratch_960h():
    """Only ``RECIPE_SCRATCH_960H``: for comparing the jobs with ``gmm/scratch_960h``."""
    run(experiments=["recipe"], runs={"recipe": RECIPE_SCRATCH_960H}, name="check")


def py():
    run()
