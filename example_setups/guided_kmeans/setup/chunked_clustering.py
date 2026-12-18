"""
Sisyphus wiring for chunked guided k-means.

One job per epoch. Each job runs ``num_chunks`` independent ``recognize``
tasks (the expensive RASR search, spread over the cluster) followed by a
single ``reduce`` mini-task that merges their sufficient statistics into the
next model. Epochs are chained by model directory, so every epoch's model is a
first-class job output that downstream decoding can consume as soon as that
epoch finishes - rather than after the whole run, as with the monolithic
forward job.

The existing ``clustering()`` pipeline in :mod:`.clustering_config` is
untouched and keeps working; migrating a config means swapping the call.
"""

from __future__ import annotations

__all__ = [
    "ClusteringFlavor",
    "EMAConfig",
    "GuidedClusteringEpochJob",
    "BatchedEMAEpochJob",
    "IdentityCovsJob",
    "MaterializeModelJob",
    "MergeEpochStatisticsJob",
    "PerturbedMeanCentroidsJob",
    "RandomCentroidsJob",
    "DuplicateCovsJob",
    "ScaleCovsJob",
    "GlobalCovarianceJob",
    "ClusterCovarianceJob",
    "RandomMixturesJob",
    "NormalTableJob",
    "RepeatCovsJob",
    "SelectCovJob",
    "SplitCentroidsJob",
    "UniformMixturesJob",
    "ChunkedClusteringExpResult",
    "chunked_clustering",
    "batch_segment_files",
    "KEEP_VALUE_BATCH_INTERMEDIATE",
    "euclidean_flavor",
    "gaussian_flavor",
    "mixture_flavor",
    "per_label_mixture_flavor",
    "unguided_flavor",
    "vq_flavor",
    "prepare_worker_sys_path",
    "parent_thread_budget",
]

import gzip
import json
import logging
import os
import pickle
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import i6_experiments
from typing import Any, Dict, List, Optional, Sequence, Union

from sisyphus import Job, Task, tk
import sisyphus.global_settings as gs

import numpy as np

from .array_job import ArrayJob
from .score import JiwerScoringJob, ScoreResult
from ..lib.guided_kmeans.util import (
    DEFAULT_EXCLUDED_LEMMATA,
    ProgressLogger,
    posteriors_to_text,
    traceback_to_text,
)
from ..lib.guided_kmeans.chunked import (
    ClusteringFlavor,
    EMA_MODES,
    EuclideanModel,
    GaussianModel,
    HDFFeatureSource,
    per_label_mixture_flavor,
    Spec,
    blend_parameters,
    default_stats_hooks,
    effective_window,
    ema_statistics,
    euclidean_flavor,
    gaussian_flavor,
    load_state,
    merge_chunks,
    mixture_flavor,
    save_state,
    StationaryTopology,
    unguided_flavor,
    vq_flavor,
    reduce_chunks,
    run_chunk,
    save_chunk,
)

_CHUNK_FILE = "chunk.{num_chunks}.{index}.pkl"


class _Inert:
    """Stands in for every class while reading a ``job.save``, so the manager
    can look into a pickled job without constructing it. A real unpickle would
    resolve to the live singleton for that sis_id and overwrite its state."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__["state"] = state

    # Pickled dict/list subclasses are filled through these.
    def __setitem__(self, key, value):
        pass

    def append(self, item):
        pass

    def extend(self, items):
        pass


class _InertUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _Inert


def _pickled_job_attribute(save_path: str, name: str) -> Any:
    """One attribute of the job pickled in ``save_path``, read without
    unpickling the job itself (see :class:`_Inert`)."""
    with gzip.open(save_path) as fp:
        state = _InertUnpickler(fp).load().state
    if isinstance(state, tuple):  # (__dict__, slots)
        state = state[0]
    return state[name]


#: keep_value for the batch steps of a batched run that no output is keyed to.
#: A run at ``batches_per_epoch = B`` builds B epoch jobs per pass, of which
#: only two are ever read again: batch ``B - 1`` becomes ``out_models[epoch]``
#: (and so every ``out_artifacts[...][epoch]``), and batch ``0`` carries the
#: hypotheses and statistics an epoch's report row is built from. The B - 2 in
#: between exist only to hand their model to the next step, and are dead the
#: moment that step finishes.
#:
#: Below ``gs.JOB_DEFAULT_KEEP_VALUE`` (50), which is what a job without an
#: explicit value counts as, so::
#:
#:     tk.cleaner.cleanup_keep_value(min_keep_value=30)
#:
#: sweeps exactly these and nothing else. Sisyphus additionally refuses to
#: remove any job an unfinished job still needs, so running it mid-run cannot
#: cut the chain it is walking - see scripts/RECLAIM.md.
#:
#: NOT hashed: keep_value is job metadata (``_sis_keep_value``), not a
#: constructor argument, so setting it leaves every existing job's hash - and
#: therefore its work directory - exactly where it was.
KEEP_VALUE_BATCH_INTERMEDIATE = 20


def _artifact_sources(model: Spec) -> Dict[str, str]:
    """
    ``{artifact: path}`` for the artifacts ``model`` is built from files - the
    ``sources`` that let :meth:`.ArtifactModel.save` hardlink a parameter a step
    left unchanged instead of writing one more copy of it.

    Read off the spec rather than the built model, because a model holds arrays,
    not paths. Only ``tk.Path`` values qualify: an artifact given inline has no
    file to link to, and ``save`` writes it exactly as before.
    """
    return {
        name: value.get_path()
        for name, value in model.kwargs.items()
        if isinstance(value, tk.Path)
    }


def prepare_worker_sys_path(rasr_path: Optional[tk.Path] = None) -> None:
    """
    Make ``i6_experiments`` and ``librasr`` importable in the recognition
    worker processes.

    ParallelSegmentRecognizer's pool uses the "spawn" start method (see that
    module - "fork" is unsafe with a live CUDA context). A spawned child is a
    fresh interpreter that receives the parent's ``sys.path`` via
    multiprocessing's preparation data, but *not* the parent's
    ``sys.meta_path``. Sisyphus resolves recipe modules through a custom
    meta-path finder (loader.RecipeFinder) rather than through sys.path, so
    without this the child cannot import the module holding ``_init_worker``
    and dies with ModuleNotFoundError: i6_experiments before it ever runs a
    search.

    The old pipeline got this for free: its RETURNN config prolog does the same
    absolute ``sys.path.insert`` (see clustering_config.get_base_config).

    Module-level rather than a method because every job that drives a RASR
    worker pool needs it, not just the epoch job.
    """
    recipe_root = str(Path(i6_experiments.__file__).parent.parent)
    for path in (recipe_root, rasr_path.get_path() if rasr_path else None):
        if path and path not in sys.path:
            sys.path.insert(0, path)


@contextmanager
def parent_thread_budget(num_threads: int, num_workers: Optional[int] = None):
    """
    Run the block with this process's BLAS/OpenMP/torch pools at
    ``num_threads``, and report how much of that it used.

    A recognize task splits its CPUs between two kinds of work: the
    recognizer's ``num_workers`` search processes, one thread each, and this
    process, which reads features, scores them (a torch Mahalanobis pass for
    the Gaussian models) and accumulates statistics (numpy). The worker
    processes are already at one thread - settings.py's worker_wrapper starts
    every task with OMP_NUM_THREADS=1, and a spawned worker inherits that - so
    only this process is changed here. It read that same 1 at startup, which is
    why raising it has to happen at runtime: threadpoolctl resizes the pools of
    libraries already loaded, and numpy and torch both are by the time a task
    runs, since this module imports them.

    The report is the tuning signal, together with the recognizer's own
    ``concurrency=`` line printed when it drains: a parent using close to all
    ``num_threads`` while the workers' concurrency sits well below
    ``num_workers`` means the workers wait on the parent - move a CPU from
    workers to threads - and the reverse means move one back.
    """
    from threadpoolctl import threadpool_limits
    import torch

    torch_threads = torch.get_num_threads()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    try:
        with threadpool_limits(limits=num_threads):
            torch.set_num_threads(num_threads)
            yield
    finally:
        torch.set_num_threads(torch_threads)
        wall = time.perf_counter() - wall_start
        # process_time counts every thread of this process and none of its
        # children, so the worker processes' search does not inflate it.
        cores = (time.process_time() - cpu_start) / wall if wall > 0 else float("nan")
        print(
            f"[THREADS] parent process used {cores:.2f} cores on average over {wall:.0f}s "
            f"with parent_threads={num_threads}"
            + (f", alongside num_workers={num_workers} recognizer workers" if num_workers else ""),
            flush=True,
        )


@dataclass(frozen=True)
class EMAConfig:
    """
    Damping applied between the batches of an epoch.

    A run that re-estimates B times per pass over the corpus takes each M-step
    from 1/B of the data, which is too noisy to accept whole; this says how it
    is mixed with what came before. Which of the two rules is used is a real
    modelling choice, not an implementation detail - see
    :mod:`...lib.guided_kmeans.chunked.ema` for what each one does and why they
    differ.

    :param alpha: weight kept on the previous state, in ``[0, 1)``. Note that
        ``alpha`` and the batch size are one knob, not two: the effective
        averaging window is ``batch_size / (1 - alpha)`` sequences, so halving
        the batch size without halving ``1 - alpha`` changes the experiment
        rather than just its schedule. Each epoch job records the window it
        actually used in its statistics.
    :param mode: ``"statistics"`` damps the sufficient statistics
        (``S <- a*S + (1-a)*N``, online EM - for a VQ run, an EMA on the
        counts); ``"parameters"`` damps the re-estimated model
        (``theta <- a*theta + (1-a)*M(N)`` - an EMA on the normalized table).
        ``"statistics"`` weights each batch by the evidence it carried and is
        the better-founded rule, at the cost of carrying the running statistic
        from one job to the next; ``"parameters"`` needs no state at all.
    """

    alpha: float
    mode: str = "statistics"

    def __post_init__(self):
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(f"ema alpha must be in [0, 1), got {self.alpha}")
        if self.mode not in EMA_MODES:
            raise ValueError(
                f"ema mode must be one of {list(EMA_MODES)}, got {self.mode!r}"
            )

    @property
    def carries_state(self) -> bool:
        """Whether this rule needs the previous step's statistics as an input."""
        return self.mode == "statistics"


class GuidedClusteringEpochJob(Job):
    """
    One guided k-means epoch: recognize the corpus with the current model,
    accumulate sufficient statistics, produce the next model.

    :param features: spec for a FeatureSource; built per task with
        ``chunk``/``num_chunks`` injected
    :param model: spec for the ScoreModel this epoch recognizes with
    :param recognizer: spec for the Recognizer
    :param accumulator: spec for the Accumulator; built with ``num_clusters``
        injected
    :param lexicon: lexicon defining the label inventory, used for the default
        statistics hooks
    :param num_chunks: how many parallel tasks the epoch is split into.
        UNHASHED - the accumulators' merge is associative, so the partition
        cannot change the result; it is purely a scheduling knob.
    :param statistics: optional spec for a statistics counter. UNHASHED, and
        deliberately not exposed by :func:`chunked_clustering` - which
        diagnostics get recorded must not change a job's identity.
    :param exclude_lemmata: lemmata dropped when writing ``out_hypotheses``;
        silence by default, because the references those hypotheses get scored
        against do not contain it. Hash-excluded at its default value, so
        adding this parameter left every existing job's hash untouched - but
        that only holds for the default *tuple*: passing the equivalent list
        changes the hash.
    :param ema: damping against the previous step, for a run that updates more
        than once per pass over the corpus. ``None`` is the whole-epoch update:
        re-estimate from this job's statistics and nothing else. Hashed, since
        it changes what the job computes, but hash-excluded at ``None`` so
        every existing epoch job keeps its identity.
    :param prior_state: the previous step's running statistics, for
        ``ema.mode == "statistics"``. ``None`` at the first step of a run,
        where there is nothing to damp against yet and the batch is taken
        whole. Unused - and rejected - for any other mode.
    :param parent_threads: threads for the task's own process (feature
        reading, scoring, accumulation), next to the recognizer's
        ``num_workers`` single-threaded search processes. UNHASHED - a
        scheduling knob, like ``num_chunks``. ``rqmt["cpu"]`` should be
        ``num_workers + parent_threads``, which :func:`chunked_clustering` sets;
        see :func:`parent_thread_budget` for how to tell which side to grow.
    :param transitions: optional spec for a fixed
        :class:`...lib.guided_kmeans.chunked.interfaces.TransitionModel`, whose
        per-frame scores the recognizer adds to its transition weights. Hashed,
        but hash-excluded at ``None`` so every existing epoch job keeps its
        identity.
    :param topology_accumulator: optional spec for a
        :class:`...lib.guided_kmeans.chunked.topology.TopologyAccumulator`.
        Given one, the epoch also re-estimates the search's loop probabilities:
        the recognizer reports every sequence's transition counts, the chunks
        sum them, and ``reduce`` writes the updated table to ``out_topology``,
        with what it did in ``statistics.json``. The recognizer must be a
        :class:`...lib.guided_kmeans.chunked.recognizers.BackoffFBRecognizer`.
        Hashed, but hash-excluded at ``None``.
    :param topology: the loop probabilities to recognize with, as the
        previous epoch's ``out_topology``. ``None`` at the first epoch of a run,
        which recognizes with the recognizer's own loop settings. With a
        ``topology_accumulator`` the job carries on training it; without one it
        only recognizes with it, e.g. a pruned branch (which cannot count
        transitions) holding the table an exact run learned (2026-12-10).
        Hash-excluded at ``None``.
    :param silence_accumulator: optional spec for a
        :class:`...lib.guided_kmeans.chunked.silence.SilenceAccumulator`
        (backoff_fb's SPEC.md 17.4). Given one, the epoch also re-estimates the
        rates of the recognizer's ``OptionalSilence`` duration model: the
        recognizer reports transition counts, the chunks sum them with the
        posteriors at the first and last frame, and ``reduce`` writes the
        updated model to ``out_silence``, with what it did in
        ``statistics.json``. Hashed, but hash-excluded at ``None``.
    :param silence: the silence model to recognize with, as the previous
        epoch's ``out_silence``. ``None`` at the first epoch of a run, which
        recognizes with the recognizer spec's own model. Needs a
        ``silence_accumulator``. Hash-excluded at ``None``.
    """

    __sis_hash_exclude__ = {
        "exclude_lemmata": DEFAULT_EXCLUDED_LEMMATA,
        "ema": None,
        "prior_state": None,
        "transitions": None,
        "topology_accumulator": None,
        "topology": None,
        "silence_accumulator": None,
        "silence": None,
    }

    def __init__(
        self,
        *,
        features: Spec,
        model: Spec,
        recognizer: Spec,
        accumulator: Spec,
        num_clusters: int,
        lexicon: Optional[tk.Path] = None,
        rasr_path: Optional[tk.Path] = None,
        num_chunks: int = 30,
        statistics: Optional[Spec] = None,
        exclude_lemmata: Sequence[str] = DEFAULT_EXCLUDED_LEMMATA,
        ema: Optional[EMAConfig] = None,
        prior_state: Optional[tk.Path] = None,
        verbosity: int = 1,
        rqmt: Optional[Dict[str, Any]] = None,
        parent_threads: int = 1,
        transitions: Optional[Spec] = None,
        topology_accumulator: Optional[Spec] = None,
        topology: Optional[tk.Path] = None,
        silence_accumulator: Optional[Spec] = None,
        silence: Optional[tk.Path] = None,
    ):
        if prior_state is not None and (ema is None or not ema.carries_state):
            raise TypeError(
                "prior_state is only meaningful for ema mode 'statistics'; a "
                f"job with ema={ema!r} has nothing to do with it"
            )
        if parent_threads < 1:
            raise ValueError(f"parent_threads must be >= 1, got {parent_threads}")
        # Undamped steps (EMAConfig(alpha=0.0), the online runs' convention) are
        # fine: each step re-estimates the loops from its own counts, as it does
        # the emissions. Damping would apply to the emissions only.
        if topology_accumulator is not None and ema is not None and ema.alpha > 0.0:
            raise NotImplementedError(
                "training the topology under a damping EMA (alpha > 0) is not "
                "implemented: the damping applies to the emission statistics only")
        if silence is not None and silence_accumulator is None:
            raise TypeError(
                "a silence input is the previous epoch's trained model and needs a "
                "silence_accumulator to carry on training it")
        if silence_accumulator is not None and ema is not None and ema.alpha > 0.0:
            raise NotImplementedError(
                "training the silence rates under a damping EMA (alpha > 0) is not "
                "implemented: the damping applies to the emission statistics only")
        if silence_accumulator is not None and topology_accumulator is not None:
            raise NotImplementedError(
                "training the silence rates and the loops together is not implemented")
        self.features = features
        self.model = model
        self.recognizer = recognizer
        self.accumulator = accumulator
        self.num_clusters = num_clusters
        self.lexicon = lexicon
        self.rasr_path = rasr_path
        self.num_chunks = num_chunks
        self.statistics = statistics
        self.exclude_lemmata = tuple(exclude_lemmata)
        self.ema = ema
        self.prior_state = prior_state
        self.verbosity = verbosity
        self.parent_threads = parent_threads
        self.transitions = transitions
        self.topology_accumulator = topology_accumulator
        self.topology = topology
        self.silence_accumulator = silence_accumulator
        self.silence = silence

        self.rqmt = {"cpu": 9, "mem": 16, "time": 4}
        if rqmt:
            self.rqmt.update(rqmt)

        # The whole model is one directory output; which files land in it is
        # the model class's business (see chunked.models: artifacts + manifest),
        # so a model with a different parameter set needs no change here.
        # Reach individual artifacts with self.artifact("centroids"), following
        # the i6_core convention of `some_dir_path.join_right("file")`.
        self.out_model = self.output_path("model", directory=True)
        self.out_statistics = self.output_path("statistics.json")
        # The epoch's recognition of the whole corpus, in the format
        # ClusteringDecodeCallback writes, so a JiwerScoringJob can score it
        # against a TaggedCorpusToTxtJob reference exactly like a decode's.
        # Written unconditionally: the search that produces it dominates epoch
        # wall time and has already run, so a run that turns out to want PER
        # should not have to repeat it. Gzipped - ~17 MB of text per epoch for
        # ls-100 compresses to a few MB, and nothing reads it hot.
        #
        # NB these hypotheses come from recognizing with the model this epoch
        # *started* from, i.e. from `model`, not from the model it produces.
        # A forward-backward search writes the frame-wise argmax of its
        # posteriors (see _posterior_transcriber) - empty lines for epochs that
        # ran before that existed.
        self.out_hypotheses = self.output_path("hyp.txt.gz")
        # The damped running statistic this step hands to the next one. Declared
        # only for the mode that produces it, following JiwerScoringJob's
        # out_alignment: sisyphus marks a job finished when its tasks are, not
        # when its declared outputs exist, so an output that never gets written
        # would leave a consumer chasing a missing file rather than failing here.
        self.out_accumulator_state = (
            self.output_path("accumulator_state.pkl")
            if ema is not None and ema.carries_state
            else None
        )
        # The loop probabilities the next epoch recognizes with
        # (StationaryTopology.save: loop_probabilities.npy and a manifest).
        # Declared only when the job trains them, for the same reason.
        self.out_topology = (
            self.output_path("topology", directory=True)
            if topology_accumulator is not None
            else None
        )
        # The silence model the next epoch recognizes with (DurationModel.save:
        # a manifest), declared only when the job trains it.
        self.out_silence = (
            self.output_path("silence", directory=True)
            if silence_accumulator is not None
            else None
        )

    @classmethod
    def hash(cls, kwargs):
        """
        Exclude everything that only affects *how* the epoch is executed, not
        what it computes. ``num_chunks`` belongs in this list because merging
        is associative; if that ever stops holding, it has to move back into
        the hash. Specs additionally drop their own unhashed arguments (worker
        counts, timeouts).
        """
        unhashed = {"num_chunks", "statistics", "verbosity", "rqmt", "parent_threads"}
        return super().hash(
            {
                k: (v.hashed() if isinstance(v, Spec) else v)
                for k, v in kwargs.items()
                if k not in unhashed
            }
        )

    def artifact(self, name: str) -> tk.Path:
        """
        Path to one of the produced model's artifacts, e.g. ``"centroids"``.

        Which artifacts exist is decided by the model class, not by this job,
        so these are derived from the model directory rather than declared as
        separate outputs - the same shape as ``MakeJob``'s output repository or
        ``returnn_root.join_right("rnn.py")`` in i6_core. Dependency tracking
        is unaffected: the creator is still this job.
        """
        return self.out_model.join_right(f"{name}.npy")

    def _pin_num_chunks(self) -> int:
        """
        Adopt the ``num_chunks`` an already set-up job was started with.

        Workers run from ``job.save``; the manager runs from the config. Being
        unhashed, ``num_chunks`` can differ between the two after a config edit
        and a manager restart. Two things then go wrong: the manager schedules
        task ids the pickled job does not have, and - because the first
        submission after a restart re-pickles the in-memory job into
        ``job.save`` (``_sis_setup_directory`` with ``_sis_setup_since_restart``
        unset) - a later task of the same epoch, typically ``reduce``, runs with
        the new count against chunks written under the old one. So once the
        directory exists its value is copied onto this object: a new
        ``num_chunks`` takes effect from the next epoch on, and an epoch in
        flight finishes with the partition it started with.
        """
        save = self._sis_path(gs.JOB_SAVE)
        if os.path.isfile(save):
            try:
                self.num_chunks = _pickled_job_attribute(save, "num_chunks")
            except (EOFError, OSError, pickle.UnpicklingError, KeyError, AttributeError) as e:
                # An empty or truncated job.save (2026-12-02: written while the volume was
                # full) must not take the whole manager down; the config's value is used.
                logging.warning(f"could not read num_chunks from {save} ({e!r}); "
                                f"using the configured {self.num_chunks}")
        return self.num_chunks

    def _sis_setup_directory(self, force=False):
        # Before the re-pickle, so job.save keeps the count its chunks used.
        self._pin_num_chunks()
        super()._sis_setup_directory(force=force)

    def tasks(self):
        num_chunks = self._pin_num_chunks()
        yield Task(
            "recognize",
            resume="recognize",
            args=range(num_chunks),
            rqmt=self.rqmt,
            parallel=num_chunks,
        )
        yield Task("reduce", mini_task=True)

    def _chunk_path(self, index: int) -> str:
        # Relative to the task's cwd, which sisyphus sets to the job's work/
        # directory (Task.run -> execute_in_dir(JOB_WORK_DIR)). reduce() removes
        # the chunk files once the epoch's outputs are written (settings.py now
        # keeps work/ directories, JOB_CLEANUP_KEEP_WORK = True), so per-chunk
        # statistics - ~161 MB each for the full-covariance model - do not
        # accumulate across epochs. num_chunks is part of the filename because it is unhashed:
        # re-running with a different value must not silently mix results from
        # two different partitions of the corpus.
        return _CHUNK_FILE.format(num_chunks=self.num_chunks, index=index)

    def _prepare_worker_sys_path(self):
        prepare_worker_sys_path(self.rasr_path)

    def _build_accumulator(self):
        return self.accumulator.build(num_clusters=self.num_clusters)

    def _build_statistics(self):
        if self.statistics is not None:
            return self.statistics.build()
        if self.lexicon is None:
            return None
        from ..lib.guided_kmeans.chunked.recognizers import PhonemeIdxMap

        return default_stats_hooks(PhonemeIdxMap(self.lexicon.get_path()))

    def _posterior_transcriber(self, recognizer):
        """
        ``run_chunk``'s ``transcribe_posteriors`` for a recognizer that reports
        label posteriors, or None.

        A forward-backward search has no path to write, so before this its
        ``out_hypotheses`` were empty lines. Reading the frame-wise argmax off
        the posteriors it already computed gives a hypothesis for free - the
        training search's current belief, scored like any other by
        ``chunked_clustering(score_reference=...)`` - and is what lets a run
        whose model RASR cannot decode (untied HMM states) report a PER at all.
        See :func:`..lib.guided_kmeans.util.posteriors_to_text` for what it is
        and is not.

        Only recognizers that state their column layout take part
        (``label_layout``: the CUDA op's). Any mismatch between that layout and
        the lexicon disables it with a warning rather than failing the task: a
        diagnostic must not cost an epoch.
        """
        layout = getattr(recognizer, "label_layout", None)
        if layout is None or self.lexicon is None:
            return None
        from ..lib.guided_kmeans.chunked.recognizers import PhonemeIdxMap

        inverse = PhonemeIdxMap(self.lexicon.get_path()).inverse()
        names = [inverse[k] for k in sorted(inverse)]
        if sorted(inverse) != list(range(len(names))) or len(names) != layout.num_phonemes:
            print(
                f"[WARNING] posterior hypotheses disabled: the lexicon has "
                f"{len(names)} phonemes, the recognizer's layout {layout}",
                flush=True,
            )
            return None
        return partial(
            posteriors_to_text, names=names, layout=layout,
            exclude_lemmata=self.exclude_lemmata,
        )

    def recognize(self, index: int):
        # A recognition failure raises RecognizerAborted out of run_chunk, so
        # sisyphus' own Task.run error handling records the task as failed.
        # Nothing to do here beyond letting it propagate.
        self._prepare_worker_sys_path()

        model = self.model.build()
        # getattr: a job pickled before transitions existed runs its remaining
        # tasks with this code too, and it had none. The same for the topology.
        transitions = getattr(self, "transitions", None)
        topology_accumulator = getattr(self, "topology_accumulator", None)
        # Values only this task knows, handed to the recognizer spec's build:
        # whether to count, and the table the previous epoch trained.
        runtime = {}
        if topology_accumulator is not None:
            runtime["transition_counts"] = True
        topology = self._input_topology()
        if topology is not None:
            runtime["loop_table"] = topology.loop_probabilities
        silence_accumulator = getattr(self, "silence_accumulator", None)
        if silence_accumulator is not None:
            runtime["transition_counts"] = True
            silence_model = self._input_silence()
            if silence_model is not None:
                runtime["trained_duration_model"] = silence_model
        # getattr: a job pickled before parent_threads existed runs its
        # remaining tasks with this code too.
        with parent_thread_budget(
            getattr(self, "parent_threads", 1), self.recognizer.unhashed_kwargs.get("num_workers")
        ):
            recognizer = self.recognizer.build(**runtime)
            if "loop_table" in runtime and list(topology.symbols) != list(recognizer.symbols):
                raise ValueError(
                    f"the input topology's symbols {topology.symbols[:5]}... are not the "
                    f"recognizer's lexicon order {recognizer.symbols[:5]}...")
            result = run_chunk(
                features=self.features.build(chunk=index, num_chunks=self.num_chunks),
                model=model,
                recognizer=recognizer,
                accumulator=self._build_accumulator(),
                counter=self._build_statistics(),
                transcribe=partial(traceback_to_text, exclude_lemmata=self.exclude_lemmata),
                transcribe_posteriors=self._posterior_transcriber(recognizer),
                transitions=transitions.build() if transitions is not None else None,
                topology_accumulator=(topology_accumulator.build()
                                      if topology_accumulator is not None else None),
                silence_accumulator=(silence_accumulator.build()
                                     if silence_accumulator is not None else None),
                verbosity=self.verbosity,
            )
        save_chunk(result, self._chunk_path(index))

    def _input_topology(self):
        """The trained loop probabilities this epoch recognizes with, or None
        for the recognizer's own (the first epoch of a run)."""
        topology = getattr(self, "topology", None)
        if topology is None:
            return None
        return StationaryTopology.load(topology.get_path())

    def _input_silence(self):
        """The trained silence model this epoch recognizes with, as a
        SavedDuration of the previous epoch's out_silence, or None for the
        recognizer spec's own (the first epoch of a run)."""
        silence = getattr(self, "silence", None)
        if silence is None:
            return None
        from ..lib.guided_kmeans.duration import SavedDuration

        num_states = self.recognizer.kwargs["duration_model"].num_states
        return SavedDuration(silence.get_path(), num_states)

    def _update_silence(self, merged_silence, statistics: Dict[str, Any]) -> None:
        """The silence M-step (backoff_fb's SPEC.md 17.4): the summed counts
        against the model this epoch ran with; the result is saved for the next
        epoch, and the counts and rates go into the statistics."""
        recognizer = self.recognizer.build()
        previous = self._input_silence()
        if previous is None:
            previous = self.recognizer.kwargs["duration_model"]
        symbols = recognizer.symbols
        updated = merged_silence.finalize(previous, symbols)
        updated.save(self.out_silence.get_path(), symbols)
        summary = merged_silence.summary(previous, updated, symbols)
        statistics.update(summary)
        print("Silence: " + ", ".join(
            f"{part} {summary[f'silence_{part}_previous']:.4f} -> {summary[f'silence_{part}']:.4f} "
            f"(posterior {summary[f'silence_{part}_posterior']:.4f})"
            for part in ("begin", "inside", "end") if f"silence_{part}" in summary), flush=True)

    def _update_topology(self, merged_topology, statistics: Dict[str, Any]) -> None:
        """The topology M-step: finalize the summed counts against the table
        this epoch ran with, write the result, and record what it did."""
        # Only the constructor runs, which reads nothing but its arguments; the
        # graph is compiled in start(), which the reduce step never calls.
        recognizer = self.recognizer.build()
        previous = self._input_topology()
        if previous is None:
            previous = recognizer.topology()
        updated = merged_topology.finalize(previous)
        updated.save(self.out_topology.get_path())
        statistics.update(merged_topology.summary(previous, updated, recognizer.transition_scale))
        print(
            f"Topology ({merged_topology.tying}): global estimate "
            f"p = {statistics['topology_p_global']:.4f}, "
            f"lambda = {statistics['topology_lambda_global']:+.4f} at "
            f"s = {recognizer.transition_scale}, "
            f"{statistics['topology_mean_duration']:.3f} frames per phoneme; {updated}",
            flush=True,
        )

    def _update(self, accumulator, previous_model, totals: Dict[str, int]):
        """
        Turn this step's merged statistics into the next model.

        Without an ``ema`` this is the plain M-step ``reduce_chunks`` does. With
        one, the damping goes either before or after it, and which of the two it
        is *is* the choice between the modes:

        * ``"statistics"`` damps first - ``S <- a*S + (1-a)*N``, then
          ``finalize(S)``. The running statistic is written out for the next
          step, and it is the only thing that has to travel.
        * ``"parameters"`` damps after - ``finalize(N)``, then interpolate with
          the model this step recognized with. Nothing travels: the previous
          model is already an input.

        Note what ``previous_model`` means in the second case. It is the model
        this step *recognized with*, which for a batched run is the model the
        step before produced - so the interpolation is against the immediately
        preceding step, as intended, and not against the last full epoch.
        """
        if self.ema is not None and self.ema.carries_state:
            prior = None
            if self.prior_state is not None:
                prior = self._build_accumulator().load_state_dict(
                    load_state(self.prior_state.get_path())
                )
            accumulator = ema_statistics(prior, accumulator, self.ema.alpha)
            # Before finalize, so a run whose M-step fails still leaves the
            # statistic that produced the failure on disk to be inspected.
            save_state(accumulator, self.out_accumulator_state.get_path())
            print(
                f"EMA on statistics: alpha={self.ema.alpha}, "
                f"{'damped against the previous step' if prior is not None else 'first step, taken whole'}",
                flush=True,
            )

        model = accumulator.finalize(previous_model)
        # An over-relaxed M-step reports the step it took (MixtureGaussianAccumulator).
        step = getattr(accumulator, "step_statistics", None)
        if step:
            totals.update(step)

        if self.ema is not None and not self.ema.carries_state:
            model = blend_parameters(previous_model, model, self.ema.alpha)
            print(f"EMA on parameters: alpha={self.ema.alpha}", flush=True)

        if self.ema is not None:
            # Recorded rather than left to be recomputed from the config: the
            # window is what the two knobs jointly mean, and a run's batches are
            # only nominally equal in size.
            totals["ema_alpha"] = self.ema.alpha
            totals["ema_mode"] = self.ema.mode
            totals["ema_effective_window_seqs"] = effective_window(
                totals["num_seqs"], self.ema.alpha
            )
        return model

    def reduce(self):
        chunk_paths = [self._chunk_path(i) for i in range(self.num_chunks)]
        missing = [p for p in chunk_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} chunk result(s) missing, e.g. {missing[:3]}. "
                f"If num_chunks was changed after some chunks ran, delete "
                f"{os.getcwd()} (the job's work/ directory) and rerun."
            )

        previous_model = self.model.build()
        topology_accumulator = getattr(self, "topology_accumulator", None)
        silence_accumulator = getattr(self, "silence_accumulator", None)
        merge_kwargs = {}
        if silence_accumulator is not None:
            merge_kwargs["silence_accumulator_factory"] = silence_accumulator.build
        merged = merge_chunks(
            chunk_paths=chunk_paths,
            accumulator_factory=self._build_accumulator,
            topology_accumulator_factory=(
                topology_accumulator.build if topology_accumulator is not None else None),
            **merge_kwargs,
        )
        model = self._update(merged.accumulator, previous_model, merged.totals)
        statistics, totals, hypotheses = (
            merged.statistics,
            merged.totals,
            merged.hypotheses,
        )
        statistics = dict(statistics)
        if topology_accumulator is not None:
            self._update_topology(merged.topology_accumulator, statistics)
        if silence_accumulator is not None:
            self._update_silence(merged.silence_accumulator, statistics)

        # save() writes the manifest and verifies every artifact it lists was
        # actually written, so there is nothing model-specific to check here.
        # Handing it the input spec's paths is what keeps a frozen parameter -
        # gmm_weights/covariance_scale's covariances, any VQ codebook - from being copied into
        # every epoch: unchanged artifacts become hardlinks to their source.
        model.save(self.out_model.get_path(), sources=_artifact_sources(self.model))

        # Sorted by tag, so the file is a function of the epoch alone: chunk
        # order would otherwise leak num_chunks, an unhashed knob, into the
        # content of a hashed output.
        with gzip.open(self.out_hypotheses.get_path(), "wt") as fp:
            for seq_tag in sorted(hypotheses):
                fp.write(f"{seq_tag}\t{hypotheses[seq_tag]}\n")

        statistics = dict(statistics)
        statistics.update(totals)
        with open(self.out_statistics.get_path(), "w") as fp:
            json.dump(statistics, fp, indent=4, default=str)

        print(f"Epoch done: {totals}")

        # The chunk results are read by this reduce only, and every output is written by
        # now. settings.py keeps work/ directories (JOB_CLEANUP_KEEP_WORK = True since some
        # point), so without this they stayed: 16 x 161 MB per epoch (2026-12-02). Should
        # the reduce ever have to run again, the job is cleared and its chunks recomputed.
        freed = 0
        for path in chunk_paths:
            try:
                freed += os.path.getsize(path)
                os.remove(path)
            except OSError as e:
                print(f"[WARNING] could not remove {path}: {e}")
        print(f"Removed {len(chunk_paths)} chunk results ({freed / 2**30:.2f} GiB)")


class BatchedEMAEpochJob(Job):
    """
    One VQ epoch with within-epoch EMA table updates.

    Instead of accumulating over the whole corpus and performing one update,
    the corpus is streamed in mini-batches of ``ema_minibatch_size`` sequences.
    After each mini-batch the table is updated as:

        table <- ema_alpha * table + (1 - ema_alpha) * table_minibatch

    where ``table_minibatch`` is the normalised p(codeword | label) from that
    mini-batch alone, computed by the same :class:`.VectorQuantizedAccumulator`
    as the full-epoch job. Centroids are never re-estimated.

    Runs as a **single task** (no job array). Parallelism comes from the
    recogniser's ``num_workers`` RASR processes, which handle each mini-batch
    concurrently inside :func:`.run_chunk`.

    :param ema_alpha: weight on the old table. 0.8 is the default; 0.0 would
        replace the table after every mini-batch; 1.0 would never update it.
    :param ema_minibatch_size: sequences processed per EMA update step. Memory
        usage scales with this: at 2 000 sequences, ~120 frames each, 512-D
        float64, expect ~1 GB in the mini-batch buffer.
    """

    def __init__(
        self,
        *,
        features: Spec,
        model: Spec,
        recognizer: Spec,
        accumulator: Spec,
        num_clusters: int,
        ema_alpha: float,
        ema_minibatch_size: int,
        lexicon: Optional[tk.Path] = None,
        rasr_path: Optional[tk.Path] = None,
        statistics: Optional[Spec] = None,
        verbosity: int = 1,
        rqmt: Optional[Dict[str, Any]] = None,
        parent_threads: int = 1,
    ):
        if parent_threads < 1:
            raise ValueError(f"parent_threads must be >= 1, got {parent_threads}")
        self.features = features
        self.model = model
        self.recognizer = recognizer
        self.accumulator = accumulator
        self.num_clusters = num_clusters
        self.ema_alpha = ema_alpha
        self.ema_minibatch_size = ema_minibatch_size
        self.lexicon = lexicon
        self.rasr_path = rasr_path
        self.statistics = statistics
        self.verbosity = verbosity
        self.parent_threads = parent_threads

        self.rqmt = {"cpu": 9, "mem": 16, "time": 168}
        if rqmt:
            self.rqmt.update(rqmt)

        self.out_model = self.output_path("model", directory=True)
        self.out_statistics = self.output_path("statistics.json")
        # Written empty: the streaming loop does not collect per-sequence
        # transcriptions. Kept as an output so chunked_clustering() can populate
        # out_hypotheses with the same code path as for GuidedClusteringEpochJob.
        self.out_hypotheses = self.output_path("hyp.txt.gz")

    @classmethod
    def hash(cls, kwargs):
        unhashed = {"statistics", "verbosity", "rqmt", "parent_threads"}
        return super().hash(
            {
                k: (v.hashed() if isinstance(v, Spec) else v)
                for k, v in kwargs.items()
                if k not in unhashed
            }
        )

    def artifact(self, name: str) -> tk.Path:
        return self.out_model.join_right(f"{name}.npy")

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def _build_accumulator(self):
        return self.accumulator.build(num_clusters=self.num_clusters)

    def run(self):
        prepare_worker_sys_path(self.rasr_path)

        current_model = self.model.build()
        # chunk=0, num_chunks=1 -> the whole corpus in one shot, read lazily.
        source = self.features.build(chunk=0, num_chunks=1)

        totals = {"num_seqs": 0, "num_frames": 0, "num_recognized": 0}
        num_updates = 0

        # getattr: see GuidedClusteringEpochJob.recognize.
        with parent_thread_budget(
            getattr(self, "parent_threads", 1), self.recognizer.unhashed_kwargs.get("num_workers")
        ):
            batch: list = []
            for item in source:
                batch.append(item)
                if len(batch) >= self.ema_minibatch_size:
                    current_model = self._run_and_ema(batch, current_model, totals)
                    num_updates += 1
                    batch = []

            if batch:  # trailing partial mini-batch
                current_model = self._run_and_ema(batch, current_model, totals)
                num_updates += 1

        current_model.save(self.out_model.get_path(), sources=_artifact_sources(self.model))

        with gzip.open(self.out_hypotheses.get_path(), "wt") as fp:
            pass

        statistics = dict(totals)
        statistics["num_ema_updates"] = num_updates
        with open(self.out_statistics.get_path(), "w") as fp:
            json.dump(statistics, fp, indent=4, default=str)

        print(f"Epoch done: {totals}, {num_updates} EMA updates", flush=True)

    def _run_and_ema(self, batch, current_model, totals):
        result = run_chunk(
            features=batch,
            model=current_model,
            recognizer=self.recognizer.build(),
            accumulator=self._build_accumulator(),
            verbosity=self.verbosity,
        )
        totals["num_seqs"] += result.num_seqs
        totals["num_frames"] += result.num_frames
        totals["num_recognized"] += result.num_recognized

        acc = self._build_accumulator().load_state_dict(result.accumulator_state)
        pi_new = acc.finalize(current_model)

        old_table = current_model.artifacts()["table"]
        new_table = pi_new.artifacts()["table"]
        ema_table = self.ema_alpha * old_table + (1.0 - self.ema_alpha) * new_table
        return type(pi_new)(
            centroids=pi_new.artifacts()["centroids"],
            table=ema_table,
            device=getattr(current_model, "device", None),
        )


class MergeEpochStatisticsJob(Job):
    """
    Combine the per-epoch statistics files into the single
    ``{epoch: {...}}`` document the configs already register as an output,
    matching what ``EpochwiseStatisticsLogger`` wrote for the old pipeline.
    """

    def __init__(self, statistics: Dict[int, tk.Path]):
        self.statistics = statistics
        self.out_statistics = self.output_path("epoch_statistics.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        merged = {}
        for epoch, path in sorted(self.statistics.items()):
            with open(path.get_path()) as fp:
                merged[str(epoch)] = json.load(fp)
        with open(self.out_statistics.get_path(), "w") as fp:
            json.dump(merged, fp, indent=4)


class MaterializeModelJob(Job):
    """Write a model built from loose artifact files out as a model directory.

    Epoch 0 - whatever a run was initialized with - is the one model in a run
    that exists only as separate ``.npy`` files, because it was never produced
    by an epoch job. Everything that consumes a *model* rather than a pair of
    arrays therefore could not see it: notably decoding, since
    ``DecodeConfig(model_dir=...)`` is the only way to score with a model whose
    parameters are not exactly ``(centroids, covs)``.

    That gap matters more than it sounds. The initialization is the one point
    in a run whose quality is known in advance - for a cheating init it should
    already recognize well - so being unable to decode it removes the obvious
    way to tell a broken update from a broken model.

    Takes the model :class:`Spec` rather than the artifacts, so it works for
    any model class without being told which: the spec already knows how to
    build one, and ``save`` already knows how to write one.
    """

    def __init__(self, model: Spec, rqmt: Optional[Dict[str, Any]] = None):
        self.model = model
        self.out_model = self.output_path("model", directory=True)
        # Not a mini-task: constructing a covariance model inverts every
        # covariance eagerly, which at 120 densities and D=512 is a few hundred
        # megabytes and more than the local engine's default allowance.
        self.rqmt = {"cpu": 1, "mem": 8, "time": 1}
        if rqmt:
            self.rqmt.update(rqmt)

    @classmethod
    def hash(cls, kwargs):
        return super().hash({k: v for k, v in kwargs.items() if k != "rqmt"})

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        self.model.build().save(self.out_model.get_path(), sources=_artifact_sources(self.model))


class RandomCentroidsJob(ArrayJob):
    """Sample K random frames from a feature HDF as initial centroids.

    Reads only K rows from ``inputs`` (total-frames x feature-dim), so memory
    usage is O(K x feature-dim) regardless of corpus size.
    """

    OUTPUTS = ("centroids",)

    def __init__(self, features_hdf: tk.Path, num_clusters: int, seed: int = 42):
        self.features_hdf = features_hdf
        self.num_clusters = num_clusters
        self.seed = seed
        super().__init__()

    def compute(self):
        import h5py

        rng = np.random.RandomState(self.seed)
        with h5py.File(self.features_hdf.get_path(), "r") as f:
            total_frames = f["inputs"].shape[0]
            indices = np.sort(rng.choice(total_frames, size=self.num_clusters, replace=False))
            return f["inputs"][indices]


class PerturbedMeanCentroidsJob(ArrayJob):
    """K copies of the corpus mean, each pushed off it by ``scale * N(0, Sigma)``: a flat start.

    The codebook-free initialization: every density starts on the corpus mean,
    and only the perturbation tells them apart. Pair it with the corpus
    covariance as the densities' covariance (``GlobalCovarianceJob`` gives both).

    ``scale`` is per dimension, in units of the corpus' own standard deviations,
    so a perturbation's length is about ``scale * sqrt(D)`` of them - at D=512,
    0.1 is already 2.3 standard deviations and no longer small. Measured with
    label-blind EM on 200k ls-100 segments (tied covariance re-estimated, 512
    densities): 0.1 leaves the symmetric start within 2-3 iterations, 0.01
    stalls for ~6 and is out by 10-15, 44 densities having died on the way.

    :param mean: ``[D]``, e.g. ``GlobalCovarianceJob.out_mean``
    :param cov: ``[D, D]``, e.g. ``GlobalCovarianceJob.out_cov``
    :param scale: the perturbation's standard deviation, per dimension
    """

    OUTPUTS = ("centroids",)

    def __init__(self, mean: tk.Path, cov: tk.Path, num_clusters: int, scale: float,
                 seed: int = 42):
        self.mean = mean
        self.cov = cov
        self.num_clusters = num_clusters
        self.scale = scale
        self.seed = seed
        super().__init__()

    def compute(self):
        if self.scale <= 0:
            raise ValueError(f"scale must be > 0, got {self.scale}")
        mean = self.load(self.mean, ndim=1, name="mean")
        cov = self.load(self.cov, ndim=2, name="covariance")
        rng = np.random.RandomState(self.seed)
        noise = rng.randn(self.num_clusters, len(mean)) @ np.linalg.cholesky(cov).T
        return mean[np.newaxis, :] + self.scale * noise


class IdentityCovsJob(ArrayJob):
    """Write K identity covariance matrices as the initial state for covariance models.

    With identity covariances the Mahalanobis distance degenerates to Euclidean,
    so the first epoch of a random-init covariance run behaves like plain k-means.
    Subsequent epochs learn cluster-specific covariances from the data.

    For a less arbitrary start, :class:`DuplicateCovsJob` tiles a real
    covariance - the corpus-wide one, say - across the same K slots.
    """

    OUTPUTS = ("covs",)

    def __init__(self, num_clusters: int, feature_dim: int = 512):
        self.num_clusters = num_clusters
        self.feature_dim = feature_dim
        super().__init__()

    def compute(self):
        return np.stack([np.eye(self.feature_dim) for _ in range(self.num_clusters)])


class GlobalCovarianceJob(ArrayJob):
    """The covariance of every frame in the corpus, in one pass.

    ``out_cov`` is ``[D, D]`` and feeds :class:`DuplicateCovsJob` directly, so a
    run can start every density from the shape of the data rather than from the
    identity without any covariance having to exist beforehand - which is what
    makes a mixture config self-contained. ``out_mean`` comes along for free and
    is worth a look: the encoder's output is not centred, and how far the mean
    is from zero says something about what the distances are measuring.

    Reads through :class:`...lib.guided_kmeans.chunked.HDFFeatureSource` with a
    single chunk rather than over the raw ``inputs`` rows. That costs
    per-sequence reads instead of big block reads, and buys exactness: segment
    filtering and subsampling are applied the same way the clustering applies
    them, so the covariance describes the frames the model will actually see.
    Pass the same ``segments``/``subsampling``/``pooling_function`` the run
    uses, or the two disagree silently.

    One pass, O(D^2) memory. Accumulated about a shift - the first sequence's
    mean - rather than as raw second moments. The per-cluster accumulators can
    use raw moments because they sum over a cluster's frames at a scale where
    the cancellation is harmless (see SoftGaussianAccumulator); here the sum
    runs over every frame in the corpus, tens of millions of them, and shifting
    costs one subtraction to remove the question entirely.
    """

    __sis_hash_exclude__ = {"rqmt": None}

    OUTPUTS = ("cov", "mean")

    def __init__(
        self,
        features_hdf: Union[tk.Path, Sequence[tk.Path]],
        segments: Optional[tk.Path] = None,
        subsampling: Optional[int] = None,
        pooling_function: str = "maxpool_time_np",
        rqmt: Optional[Dict[str, Any]] = None,
    ):
        self.features_hdf = features_hdf
        self.segments = segments
        self.subsampling = subsampling
        self.pooling_function = pooling_function
        super().__init__()

        # Dominated by reading the features: ~29 GB for ls-100 over a ~100 MB/s
        # filesystem, plus a [T, D] x [D, T] product per sequence. Memory is
        # one sequence plus the two D x D accumulators, i.e. megabytes.
        self.rqmt = {"cpu": 4, "mem": 8, "time": 4}
        if rqmt:
            self.rqmt.update(rqmt)

    def compute(self):
        files = (
            list(self.features_hdf)
            if isinstance(self.features_hdf, (list, tuple))
            else [self.features_hdf]
        )
        source = HDFFeatureSource(
            files=[f.get_path() for f in files],
            segments=self.segments.get_path() if self.segments else None,
            subsampling=self.subsampling,
            pooling_function=self.pooling_function,
        )

        num_frames = 0
        shift = None
        total = None            # sum of (x - shift)
        outer = None            # sum of (x - shift)(x - shift)^T
        progress = ProgressLogger(max(len(source), 1), bar_length=40, logging_step=256)
        progress.start()
        for seq_idx, (_seq_tag, features) in enumerate(source):
            features = np.asarray(features, dtype=np.float64)
            if shift is None:
                dim = features.shape[1]
                # Any constant works; the corpus mean is unknown at this point
                # and the first sequence's is close enough to keep the shifted
                # values small.
                shift = features.mean(axis=0)
                total = np.zeros(dim, dtype=np.float64)
                outer = np.zeros((dim, dim), dtype=np.float64)
            elif features.shape[1] != len(shift):
                raise ValueError(
                    f"feature dim changed: {len(shift)} -> {features.shape[1]}"
                )
            centered = features - shift
            num_frames += len(features)
            total += centered.sum(axis=0)
            outer += centered.T @ centered
            progress.progress(seq_idx)

        if not num_frames:
            raise RuntimeError("no frames read; check the segment list and the HDF files")

        offset = total / num_frames                     # mean - shift
        mean = shift + offset
        # sum (x - shift)(x - shift)^T = sum (x - mean)(x - mean)^T + n * offset offset^T
        cov = (outer - num_frames * np.outer(offset, offset)) / num_frames
        cov = (cov + cov.T) / 2

        # Checked here rather than left to blow up inside np.linalg.inv two
        # jobs downstream, where nothing points back at the cause. The test is
        # numerical rank, not strict positivity: a direction the data does not
        # span comes out as a tiny *positive* eigenvalue rather than a negative
        # one, and inverting that is what produces the garbage. Same threshold
        # np.linalg.matrix_rank uses.
        eigenvalues = np.linalg.eigvalsh(cov)
        threshold = eigenvalues.max() * len(eigenvalues) * np.finfo(np.float64).eps
        if eigenvalues.min() <= threshold:
            raise ValueError(
                f"covariance is numerically singular over {num_frames} frames: "
                f"{int((eigenvalues <= threshold).sum())} of {len(eigenvalues)} eigenvalues "
                f"are at or below {threshold:.3g} (smallest {eigenvalues.min():.3g}, "
                f"condition {eigenvalues.max() / max(eigenvalues.min(), np.finfo(np.float64).tiny):.3g}). "
                f"Expected with fewer frames than dimensions; otherwise some feature "
                f"dimensions are linearly dependent, and every model inverting this "
                f"covariance would produce nonsense"
            )
        print(
            f"{num_frames} frames, dim {len(mean)}: |mean| {np.linalg.norm(mean):.3f}, "
            f"eigenvalues {eigenvalues.min():.4g}..{eigenvalues.max():.4g}, "
            f"condition {eigenvalues.max() / eigenvalues.min():.3g}"
        )
        return {"cov": cov, "mean": mean}


class ClusterCovarianceJob(Job):
    """Per-cluster covariances over a fixed partition - the plan's "stage 2".

    Takes a codebook that some earlier run converged on, assigns every frame in
    the corpus to its nearest centroid, and estimates one covariance per
    cluster from the frames that landed there. Nothing is re-partitioned: the
    centroids are an input and come out unchanged, so this measures the shape
    of a partition rather than looking for one.

    A separate job rather than an epoch flavor because it is not an epoch. It
    runs once between a partition-finding stage and whatever consumes the
    covariances, its output plugs straight into ``mixture_flavor(covs=...)`` as
    a ``[K, D, D]`` array like any other, and re-estimating with a different
    ``structure`` or ``ridge`` re-runs this alone rather than a clustering run.

    **The point of ``structure``.** A full ``[D, D]`` covariance has D(D+1)/2
    free parameters - 131k at D=512 - and ls-100 supplies roughly 18M frames
    total, so at K=512 each cluster gets ~35k frames: a quarter of a parameter's
    worth of evidence each, and the estimate is singular by construction rather
    than by bad luck. Frames within a segment are strongly correlated too, so
    the effective count is lower still. The three settings span what can be done
    about that:

    ``"full"``
        Every parameter free. Included to be *shown* failing rather than
        asserted to fail: pair it with a ``ridge`` sweep and the point at which
        the ridge needed for invertibility is large enough to swamp the
        estimate is the empirical statement that there was nothing to estimate.
        ``out_diagnostics`` carries the condition numbers that make that
        concrete.
    ``"diagonal"``
        Diagonal in the space ``assignment_covs`` whitens, which is the
        "diagonal covariance plus a shared linear transform" arrangement -
        semi-tied covariances with the transform taken from the corpus
        covariance rather than re-estimated. D free parameters per cluster
        instead of D(D+1)/2, a factor of ~256 at D=512, so the evidence per
        parameter goes from a quarter of a frame to ~70. The result is still
        written as a dense ``[K, D, D]`` stack, because a covariance of the form
        ``L diag(v) L^T`` *is* a full covariance - the constraint is on how it
        was estimated, not on what it can be used by, and nothing downstream
        needs to know.
    ``"shared"``
        One covariance for every cluster, pooled over the corpus. The control:
        if per-cluster estimation is worth anything, it has to beat this.

    :param features_hdf: the feature file(s) the partition was found on
    :param centroids: ``[K, D]`` codebook, e.g. an unguided run's
        ``out_centroids[N]``
    :param assignment_covs: ``[K, D, D]`` covariances defining the metric
        frames are assigned under - normally the same fixed covariance the
        partition was found with, so that this job reproduces exactly that
        partition. Omit for squared-Euclidean assignment. Also supplies the
        whitening transform for ``structure="diagonal"``, which is why it is
        one argument rather than two: the space clusters are measured in should
        be the space they were found in.
    :param ridge: added to each covariance's diagonal as a fraction of its own
        mean variance, i.e. ``Sigma += ridge * trace(Sigma)/D * I``. Relative
        rather than absolute so one value means the same thing across feature
        scalings and across clusters of very different spread. 0.0 leaves the
        estimate untouched, which is what the ``"full"`` arm wants at the
        bottom of its sweep.
    :param min_frames: a cluster with fewer frames than this keeps the pooled
        corpus covariance instead of its own. Defaults to the feature
        dimension, below which a sample covariance is singular by rank
        regardless of ridge; set it higher to decide by evidence rather than by
        rank.
    """

    __sis_hash_exclude__ = {"rqmt": None}

    def __init__(
        self,
        features_hdf: Union[tk.Path, Sequence[tk.Path]],
        centroids: tk.Path,
        assignment_covs: Optional[tk.Path] = None,
        structure: str = "full",
        ridge: float = 0.0,
        min_frames: Optional[int] = None,
        segments: Optional[tk.Path] = None,
        subsampling: Optional[int] = None,
        pooling_function: str = "maxpool_time_np",
        rqmt: Optional[Dict[str, Any]] = None,
    ):
        if structure not in ("full", "diagonal", "shared"):
            raise ValueError(
                f"structure must be 'full', 'diagonal' or 'shared', got {structure!r}"
            )
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        self.features_hdf = features_hdf
        self.centroids = centroids
        self.assignment_covs = assignment_covs
        self.structure = structure
        self.ridge = ridge
        self.min_frames = min_frames
        self.segments = segments
        self.subsampling = subsampling
        self.pooling_function = pooling_function

        self.out_covs = self.output_path("covs.npy")
        self.out_counts = self.output_path("counts.npy")
        self.out_diagnostics = self.output_path("diagnostics.json")

        # Dominated by reading the features (~29 GB for ls-100), as for
        # GlobalCovarianceJob. Memory is the difference: a full second moment is
        # K x D x D float64, which at K=512, D=512 is 1.07 GB, and the finished
        # stack is another. A diagonal run holds K x D and needs almost nothing.
        self.rqmt = {"cpu": 4, "mem": 8 if structure == "diagonal" else 32, "time": 6}
        if rqmt:
            self.rqmt.update(rqmt)

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        centroids = np.load(self.centroids.get_path())
        if centroids.ndim != 2:
            raise ValueError(f"expected centroids [K, D], got {centroids.shape}")
        num_clusters, dim = centroids.shape

        assignment_covs = (
            np.load(self.assignment_covs.get_path()) if self.assignment_covs else None
        )
        if assignment_covs is not None and assignment_covs.shape != (num_clusters, dim, dim):
            raise ValueError(
                f"expected assignment covariances [{num_clusters}, {dim}, {dim}], "
                f"got {assignment_covs.shape}"
            )

        # The same scoring the unguided epoch used, so the partition this job
        # measures is the partition that run produced rather than a near miss.
        model = (
            GaussianModel(centroids, assignment_covs, device="cpu")
            if assignment_covs is not None
            else EuclideanModel(centroids)
        )

        # For "diagonal": the whitening the shared covariance induces. Taken
        # from cluster 0 because the assignment covariances are one matrix
        # duplicated - the transform is shared by definition, and a per-cluster
        # transform would defeat the parameter saving this exists for.
        transform = None
        if self.structure == "diagonal":
            shared = assignment_covs[0] if assignment_covs is not None else np.eye(dim)
            if assignment_covs is not None and not np.allclose(
                assignment_covs, shared[np.newaxis], atol=0, rtol=1e-10
            ):
                raise ValueError(
                    "structure='diagonal' needs one shared assignment covariance to take "
                    "the transform from, but the covariances differ between clusters; "
                    "a per-cluster transform is a full covariance by another name"
                )
            # Sigma_shared = L L^T, y = L^-1 x. Cholesky rather than an
            # eigendecomposition: it is the transform the Mahalanobis distance
            # already factors through, so "diagonal in this space" means
            # diagonal in the coordinates the assignment metric uses.
            transform = np.linalg.cholesky(shared)

        source = HDFFeatureSource(
            files=[
                f.get_path()
                for f in (
                    list(self.features_hdf)
                    if isinstance(self.features_hdf, (list, tuple))
                    else [self.features_hdf]
                )
            ],
            segments=self.segments.get_path() if self.segments else None,
            subsampling=self.subsampling,
            pooling_function=self.pooling_function,
        )

        counts = np.zeros(num_clusters, dtype=np.float64)
        # Accumulated about each cluster's own centroid, which is already the
        # right order of magnitude for its mean - so the second moment needs no
        # shift trick and the subtraction below cancels almost nothing.
        first = np.zeros((num_clusters, dim), dtype=np.float64)
        if self.structure == "diagonal":
            second = np.zeros((num_clusters, dim), dtype=np.float64)
        else:
            second = np.zeros((num_clusters, dim, dim), dtype=np.float64)
        pooled = np.zeros((dim, dim), dtype=np.float64)

        progress = ProgressLogger(max(len(source), 1), bar_length=40, logging_step=256)
        progress.start()
        num_frames = 0
        for seq_idx, (_seq_tag, features) in enumerate(source):
            features = np.asarray(features, dtype=np.float64)
            if features.shape[1] != dim:
                raise ValueError(f"feature dim {features.shape[1]} != centroid dim {dim}")
            labels = model.scores(features).argmin(axis=1)
            num_frames += len(features)
            for k in np.unique(labels):
                block = features[labels == k] - centroids[k]
                counts[k] += len(block)
                first[k] += block.sum(axis=0)
                if self.structure == "diagonal":
                    # Whitened coordinates: y - L^-1 c = L^-1 (x - c).
                    whitened = np.linalg.solve(transform, block.T).T
                    second[k] += (whitened ** 2).sum(axis=0)
                else:
                    second[k] += block.T @ block
                    pooled += block.T @ block
            progress.progress(seq_idx)

        if not num_frames:
            raise RuntimeError("no frames read; check the segment list and the HDF files")

        min_frames = self.min_frames if self.min_frames is not None else dim
        alive = counts >= max(min_frames, 1)
        safe = np.where(counts > 0, counts, 1.0)[:, np.newaxis]
        offset = first / safe                       # mean - centroid

        if self.structure == "diagonal":
            # Var along each whitened axis, then back: Sigma = L diag(v) L^T.
            whitened_offset = np.linalg.solve(transform, offset.T).T
            variances = second / safe - whitened_offset ** 2
            variances = np.maximum(variances, 0.0)
            covs = np.einsum("ij,kj,lj->kil", transform, variances, transform)
            # Pooled fallback in the same family, so a starved cluster does not
            # silently get a differently-shaped covariance from its neighbours.
            pooled_cov = (
                transform
                @ np.diag((second[alive].sum(0) / max(counts[alive].sum(), 1.0)))
                @ transform.T
                if alive.any()
                else np.eye(dim)
            )
        else:
            covs = second / safe[:, :, np.newaxis] - offset[:, :, np.newaxis] * offset[:, np.newaxis, :]
            pooled_cov = pooled / num_frames

        covs = (covs + covs.transpose(0, 2, 1)) / 2
        pooled_cov = (pooled_cov + pooled_cov.T) / 2

        if self.structure == "shared":
            covs = np.repeat(pooled_cov[np.newaxis], num_clusters, axis=0)
            alive = np.ones(num_clusters, dtype=bool)

        # Starved clusters take the pooled covariance rather than their own.
        # Not a repair of a bad estimate but a refusal to make one: below D
        # frames the sample covariance is singular by rank, and no ridge that
        # leaves it meaningful will fix that.
        starved = ~alive
        if starved.any():
            covs[starved] = pooled_cov

        if self.ridge:
            # Relative to each covariance's own mean variance, so one ridge
            # value means the same thing for a tight cluster and a diffuse one.
            scale = np.trace(covs, axis1=1, axis2=2) / dim
            covs = covs + (self.ridge * scale)[:, None, None] * np.eye(dim)[None]

        eigenvalues = np.linalg.eigvalsh(covs)
        smallest = eigenvalues[:, 0]
        largest = eigenvalues[:, -1]
        condition = largest / np.maximum(smallest, np.finfo(np.float64).tiny)
        threshold = largest * dim * np.finfo(np.float64).eps
        singular = smallest <= threshold
        _, logdet = np.linalg.slogdet(covs)

        diagnostics = {
            "structure": self.structure,
            "ridge": self.ridge,
            "num_clusters": int(num_clusters),
            "dim": int(dim),
            "num_frames": int(num_frames),
            # The headline number for the negative-result arm: how much evidence
            # each free parameter of a full covariance actually got.
            "free_parameters_per_cluster": int(dim * (dim + 1) // 2)
            if self.structure != "diagonal"
            else int(dim),
            "frames_per_free_parameter": float(
                num_frames
                / num_clusters
                / (dim * (dim + 1) / 2 if self.structure != "diagonal" else dim)
            ),
            "num_singular": int(singular.sum()),
            "num_starved": int(starved.sum()),
            "min_frames_threshold": int(min_frames),
            "counts": {
                "min": float(counts.min()),
                "median": float(np.median(counts)),
                "max": float(counts.max()),
                "empty_clusters": int((counts == 0).sum()),
            },
            "condition_number": {
                "min": float(condition.min()),
                "median": float(np.median(condition)),
                "p95": float(np.percentile(condition, 95)),
                "max": float(condition.max()),
            },
            "log_determinant": {
                "min": float(logdet.min()),
                "median": float(np.median(logdet)),
                "max": float(logdet.max()),
            },
            "smallest_eigenvalue": {
                "min": float(smallest.min()),
                "median": float(np.median(smallest)),
            },
        }
        print(
            f"{num_frames} frames over {num_clusters} clusters, structure={self.structure}, "
            f"ridge={self.ridge}: {diagnostics['frames_per_free_parameter']:.2f} frames per "
            f"free parameter, {int(singular.sum())} singular, {int(starved.sum())} starved, "
            f"median condition {np.median(condition):.3g}",
            flush=True,
        )
        if singular.any() and not self.ridge:
            print(
                f"WARNING: {int(singular.sum())} of {num_clusters} covariances are "
                f"numerically singular. Every model inverting them produces nonsense - "
                f"GaussianModelNumpy uses np.linalg.inv and casts to float32, so this "
                f"surfaces as meaningless scores rather than as an exception. Raise "
                f"ridge, raise min_frames, or use structure='diagonal'.",
                flush=True,
            )

        np.save(self.out_covs.get_path(), covs)
        np.save(self.out_counts.get_path(), counts)
        with open(self.out_diagnostics.get_path(), "w") as fp:
            json.dump(diagnostics, fp, indent=4)


class ScaleCovsJob(ArrayJob):
    """Multiply a covariance stack by a scalar - the softness knob of a mixture.

    ``[K, D, D] -> [K, D, D]``, every entry times ``factor``. Trivial
    arithmetic; the reason it exists is not.

    For a shared codebook, the covariance *scale* is what decides whether the
    model behaves like a discrete VQ table or like a genuine mixture. Writing
    ``Sigma_c = tau * Sigma_0``, the label score is

        score_l(x) = -log sum_c w_lc N(x; mu_c, tau*Sigma_0)

    and as ``tau -> 0`` this becomes ``-log w_{l,c*} + C(x, tau)`` where ``c*``
    is the nearest density and ``C`` depends on the frame but not the label. A
    label-independent per-frame term cancels in both searches - Viterbi because
    every path consumes every frame, forward-backward because it divides out of
    the per-frame posterior - so **a mixture at small tau is exactly a VQ table**,
    and measurably so: on a trained model the best density beat the second by a
    median 16.9 nats and the VQ approximation reproduced the mixture's own label
    ranking on 97.7% of frames.

    That makes ``tau`` the only knob that buys anything a discrete model does not
    already have, and it trades two things against each other. Measured on this
    setup's features with a colleague's k512 codebook and table:

        tau    label-dependence of the        label contrast seen
               centroid update (mean TV)      by the search (nats)
        0.25            0.045                   14.75  (97% of VQ)
        1.0             0.167                   13.06  (86%)
        2.0               -                     11.56  (76%)
        4.0             0.483                    8.22  (54%)
        8.0               -                      4.35  (29%)
        16.0            0.894                    1.98  (13%)

    The left column is why a mixture can fine-tune centroids where a VQ model
    cannot: the density responsibility that drives the mean update is
    ``sum_l gamma_tl p(c | l, x)``, and when one density dominates ``p(c*|l,x) = 1``
    for *every* label, so the update collapses to plain k-means and never sees
    the labels. At the corpus covariance it is ~83% label-blind. The right
    column is the price: as ``tau`` grows, ``score_l -> -log sum_c w_lc = 0``
    and the acoustic model stops discriminating at all.

    So the useful window is roughly ``tau`` in [2, 8], and a sweep over it wants
    ``distance_scale`` compensated by the contrast ratio above - otherwise it
    measures the AM/LM balance drifting rather than the softness changing.

    Pair with ``update_covariances=False``: re-estimating the covariance pulls
    the scale straight back to the data's own within an epoch, so ``tau`` is
    only a stable hyperparameter while the shapes are frozen.
    """

    OUTPUTS = ("covs",)

    def __init__(self, covs: tk.Path, factor: float):
        self.covs = covs
        self.factor = factor
        super().__init__()

    def compute(self):
        if self.factor <= 0:
            raise ValueError(f"factor must be > 0, got {self.factor}")
        covs = self.load(self.covs, ndim=3, name="covariances")
        scaled = covs * self.factor
        print(
            f"scaled {covs.shape} covariances by {self.factor}: "
            f"mean variance {np.trace(covs, axis1=1, axis2=2).mean() / covs.shape[-1]:.4g} "
            f"-> {np.trace(scaled, axis1=1, axis2=2).mean() / scaled.shape[-1]:.4g}",
            flush=True,
        )
        return scaled


class SelectCovJob(ArrayJob):
    """Pick one matrix out of a stack of covariances.

    ``[K, D, D] -> [D, D]``. Exists because the covariances lying around this
    setup are mostly stacks - ``constants.SHARED_COVS`` is the corpus-wide
    covariance already duplicated 40 times - while the jobs that build an
    initial state from *one* covariance want the single matrix. Composes:
    ``SelectCovJob(SHARED_COVS) -> DuplicateCovsJob(..., 128)`` re-tiles that
    same matrix to whatever density count a run needs.
    """

    OUTPUTS = ("cov",)

    def __init__(self, covs: tk.Path, index: int = 0):
        self.covs = covs
        self.index = index
        super().__init__()

    def compute(self):
        covs = self.load(self.covs, ndim=3, name="covariances")
        if not -len(covs) <= self.index < len(covs):
            raise IndexError(f"index {self.index} out of range for {len(covs)} covariances")
        return covs[self.index]


class DuplicateCovsJob(ArrayJob):
    """Tile one covariance matrix across ``num_densities`` slots.

    ``[D, D] -> [num_densities, D, D]``. The point of starting every density
    from the same real covariance - the corpus-wide one, say - rather than from
    the identity is that the first epoch already scores in a whitened space,
    so the initial partition reflects the shape of the data instead of the
    arbitrary scaling of the encoder's dimensions. Each density then specializes
    from that common starting point.

    This is what ``constants.SHARED_COVS`` was built by hand to be. Accepts a
    ``[1, D, D]`` input too, since that is how a single matrix often ends up
    saved.
    """

    OUTPUTS = ("covs",)

    def __init__(self, cov: tk.Path, num_densities: int):
        self.cov = cov
        self.num_densities = num_densities
        super().__init__()

        # Not a mini-task: a covariance stack at D=512 is 2 MB per matrix, so a few
        # hundred densities is most of a gigabyte and well past the local engine's
        # allowance. Set after super().__init__() rather than taken as a constructor
        # argument, so it stays out of the hash.
        self.rqmt = {"cpu": 1, "mem": 8, "time": 1}

    def compute(self):
        cov = self.load(self.cov, ndim=(2, 3), name="covariance")
        if cov.ndim == 3:
            if len(cov) != 1:
                raise ValueError(
                    f"expected a single covariance to duplicate, got a stack of "
                    f"{len(cov)}; use RepeatCovsJob to expand a stack in place"
                )
            cov = cov[0]
        if cov.shape[0] != cov.shape[1]:
            raise ValueError(f"expected a square covariance, got {cov.shape}")
        return np.broadcast_to(cov, (self.num_densities, *cov.shape)).copy()


class RepeatCovsJob(ArrayJob):
    """Repeat each covariance in a stack ``repeats`` times, in place.

    ``[K, D, D] -> [K * repeats, D, D]``, with each input matrix's copies
    adjacent - the layout :class:`SplitCentroidsJob` produces and
    :class:`...lib.guided_kmeans.chunked.PerLabelMixtureModel` reads, so the two
    line up density for density when a label's centroid is split into several.
    """

    OUTPUTS = ("covs",)

    def __init__(self, covs: tk.Path, repeats: int):
        self.covs = covs
        self.repeats = repeats
        super().__init__()

        # Not a mini-task: a covariance stack at D=512 is 2 MB per matrix, so a few
        # hundred densities is most of a gigabyte and well past the local engine's
        # allowance. Set after super().__init__() rather than taken as a constructor
        # argument, so it stays out of the hash.
        self.rqmt = {"cpu": 1, "mem": 8, "time": 1}

    def compute(self):
        covs = self.load(self.covs, ndim=3, name="covariances")
        # repeat(), not tile(): copies of one matrix have to be adjacent.
        return np.repeat(covs, self.repeats, axis=0)


class UniformMixturesJob(ArrayJob):
    """Uniform mixture weights, the starting point for either mixture layout.

    ``[num_labels, num_densities]`` filled with ``1 / num_densities``. What
    ``num_densities`` means depends on the layout the weights are for: pass the
    codebook size for :class:`...lib.guided_kmeans.chunked.GaussianMixtureModel`
    (every label starts able to use every density equally), or the per-label
    density count for
    :class:`...lib.guided_kmeans.chunked.PerLabelMixtureModel`.

    Uniform on purpose: the weights are the one parameter that carries no
    information at initialization - the densities do - so a uniform start lets
    the first E-step assign weight from the data rather than from a guess. It
    also means no weight starts at zero, which matters because zero is
    absorbing under the default ``mixture_floor=0``.

    For a shared codebook, identical weights make every label score
    identically, so the first recognition pass sees no acoustic difference
    between labels at all. That was once read as a reason to avoid it there; it
    is not one. The search's language model breaks the symmetry on its own: the
    first E-step's label posteriors are the LM's positional prior, which already
    differs per label, and the M-step turns that into distinct weights.
    Measured on the VQ table runs (``NormalTableJob(sigma=0.0)``, the same start
    in that layout): a sigma=0.02 perturbation adds only ~8% to the first
    step's I(label; codeword), larger perturbations converge more slowly, and
    sigma=0.1 breaks training outright, while exactly uniform converges fastest
    (``docs/free_segmentation/findings_and_directions.md`` §3.8, §6.4). So this
    is the default start for either layout. :class:`RandomMixturesJob` remains
    for when random symmetry breaking is itself the thing under test.
    """

    OUTPUTS = ("mixtures",)

    def __init__(self, num_labels: int, num_densities: int):
        self.num_labels = num_labels
        self.num_densities = num_densities
        super().__init__()

    def compute(self):
        return np.full((self.num_labels, self.num_densities), 1.0 / self.num_densities)


class RandomMixturesJob(ArrayJob):
    """Random mixture weights, one Dirichlet draw per label.

    The initializer to use for a *shared* codebook, where uniform weights are
    not a neutral starting point but a degenerate one: if every label weights
    the codebook identically then every label scores identically, and the first
    recognition pass has no acoustic information to go on at all - it is driven
    entirely by the language model and the transition costs. Drawing each
    label's weights separately breaks that symmetry before the first pass.

    Per-label densities do not have this problem, because the densities
    themselves already differ per label; :class:`UniformMixturesJob` is the
    right neutral start there.

    :param concentration: Dirichlet parameter. 1.0 draws uniformly from the
        simplex; below it the draws are sparser, so labels commit harder to a
        few densities from the outset.
    """

    OUTPUTS = ("mixtures",)

    def __init__(
        self,
        num_labels: int,
        num_densities: int,
        concentration: float = 1.0,
        seed: int = 42,
    ):
        self.num_labels = num_labels
        self.num_densities = num_densities
        self.concentration = concentration
        self.seed = seed
        super().__init__()

    def compute(self):
        rng = np.random.RandomState(self.seed)
        mixtures = rng.dirichlet(
            np.full(self.num_densities, self.concentration), size=self.num_labels
        )
        # A draw can underflow to exactly zero, and zero is absorbing unless
        # mixture_floor is set - which would silently shrink the codebook
        # before the first epoch. Renormalize away from it.
        mixtures = np.maximum(mixtures, np.finfo(np.float64).tiny)
        mixtures /= mixtures.sum(axis=-1, keepdims=True)
        return mixtures


class NormalTableJob(ArrayJob):
    """Initial ``p(codeword | label)``: a normal draw per entry, rows normalized.

    ``table[l, c] = max(1 + sigma * z, eps)`` with ``z ~ N(0, 1)``, then each row
    divided by its sum. Written around a mean of 1 rather than ``1/C`` because
    normalization removes the mean anyway - what survives it is the *relative*
    spread, so ``sigma`` is the coefficient of variation and means the same
    thing at any codebook size.

    With a frozen codebook the table is the entire model, so a table that
    starts (near-)uniform gives every label the same score column and hands the
    first counting step an alignment produced by the language model alone.
    That is not the degenerate point it looks like: the LM's positional prior
    already differs per label, so the first M-step yields distinct rows, and the
    symmetry is broken by the LM rather than by ``sigma``. Measured on these
    runs, ``sigma = 0.02`` adds only ~8% to the first step's I(label; codeword)
    over ``sigma = 0``; in the segmented runs larger ``sigma`` converges more
    slowly and 0.1 breaks training, while ``sigma = 0`` (exactly uniform)
    converges fastest (``docs/free_segmentation/findings_and_directions.md``
    §3.8, §6.4). ``sigma = 0`` is therefore the default start; ``sigma`` is a
    perturbation of it, not what makes training possible.

    For calibration against :class:`RandomMixturesJob`, whose Dirichlet draws do
    the same job for the mixture models: a Dirichlet(alpha) row over C
    categories has coefficient of variation ``sqrt((C-1)/(C*alpha+1))``, so at
    C=512 alpha=1.0 corresponds to ``sigma`` near 1.0, alpha=0.1 to about 3.1.

    :param sigma: relative standard deviation before normalizing
    :param clip: floor applied to a draw before normalizing. Normal draws go
        negative once ``sigma`` approaches 1 (16% of entries at sigma=1), and a
        negative probability is not a small problem - the fraction clipped is
        reported so a sigma large enough to distort the distribution is visible
        rather than silent.
    """

    OUTPUTS = ("table",)

    def __init__(
        self,
        num_labels: int,
        num_codewords: int,
        sigma: float = 0.1,
        seed: int = 42,
        clip: float = 1e-6,
    ):
        self.num_labels = num_labels
        self.num_codewords = num_codewords
        self.sigma = sigma
        self.seed = seed
        self.clip = clip
        super().__init__()

    def compute(self):
        rng = np.random.RandomState(self.seed)
        draws = 1.0 + self.sigma * rng.randn(self.num_labels, self.num_codewords)
        clipped = int((draws < self.clip).sum())
        if clipped:
            print(
                f"WARNING: {clipped} of {draws.size} entries "
                f"({100 * clipped / draws.size:.1f}%) were negative at sigma={self.sigma} "
                f"and were clipped to {self.clip}. The draw is no longer normal at this "
                f"width; treat sigma as a shape knob rather than a standard deviation.",
                flush=True,
            )
        draws = np.maximum(draws, self.clip)
        table = draws / draws.sum(axis=1, keepdims=True)
        print(
            f"table [{self.num_labels}, {self.num_codewords}] at sigma={self.sigma}: "
            f"row min {table.min():.3e}, row max {table.max():.3e}, "
            f"relative spread {table.std() / table.mean():.3f}",
            flush=True,
        )
        return table


class SplitCentroidsJob(ArrayJob):
    """Split each centroid into ``num_densities`` displaced copies.

    Takes ``[L, D]`` and produces ``[L * num_densities, D]`` in the layout
    :class:`...lib.guided_kmeans.chunked.PerLabelMixtureModel` expects - label
    ``l``'s densities contiguous at ``l * num_densities`` - so a converged
    single-Gaussian run can seed a per-label mixture run. Pair it with
    :class:`RepeatCovsJob` on the same centroids' covariances to get a matching
    ``[L * num_densities, D, D]``.

    The copies must not be identical. Densities that start equal receive equal
    responsibility for every frame and stay equal forever, so EM would never
    break the tie and the run would be a slower single-density run.

    How they are displaced depends on whether ``covs`` is given:

    ``covs=None``
        Isotropic jitter, scaled by the per-dimension spread of the centroid
        set. Needs no covariance, but knows nothing about the shape of the
        cluster it is splitting, so some copies land in directions the data
        never goes.

    ``covs`` given
        Copies are placed along the cluster's principal axis, at offsets spread
        symmetrically over ``+/- perturbation * sqrt(largest eigenvalue)``. This
        is the classic mixture-splitting move: the principal axis is where the
        cluster is widest, so it is where a second density has something to
        explain, and the offset is in the units of that spread rather than of
        the encoder's arbitrary scaling. Deterministic - no seed is used.

    :param covs: ``[L, D, D]``, one covariance per input centroid, or ``[D, D]``
        to use one shared covariance for every split. Hash-excluded at its
        default, so adding it left the random-jitter form's hash untouched.
    :param perturbation: displacement scale. Against ``covs`` it multiplies the
        principal standard deviation, where ~0.2 is the conventional value;
        without it, the per-dimension spread of the centroid set.
    """

    __sis_hash_exclude__ = {"covs": None}

    OUTPUTS = ("centroids",)

    def __init__(
        self,
        centroids: tk.Path,
        num_densities: int,
        perturbation: float = 0.05,
        seed: int = 42,
        covs: Optional[tk.Path] = None,
    ):
        self.centroids = centroids
        self.num_densities = num_densities
        self.perturbation = perturbation
        self.seed = seed
        self.covs = covs
        super().__init__()

    def _offsets(self) -> np.ndarray:
        """``[num_densities]`` multiples of the displacement, symmetric about 0.

        ``linspace`` rather than a +/- pair so this generalizes past a binary
        split; for ``num_densities == 1`` it is a single zero, i.e. a no-op.
        """
        if self.num_densities == 1:
            return np.zeros(1)
        return np.linspace(-1.0, 1.0, self.num_densities)

    def _principal_axes(self, centroids: np.ndarray) -> np.ndarray:
        """``[L, D]``: each cluster's widest direction, scaled by its spread."""
        covs = self.load(self.covs, ndim=(2, 3), name="covariances")
        if covs.ndim == 2:
            covs = np.broadcast_to(covs, (len(centroids), *covs.shape))
        elif len(covs) != len(centroids):
            raise ValueError(
                f"got {len(covs)} covariances for {len(centroids)} centroids; pass one "
                f"per centroid or a single [D, D] to share"
            )
        if covs.shape[1:] != (centroids.shape[1], centroids.shape[1]):
            raise ValueError(
                f"covariances {covs.shape} do not match centroids {centroids.shape}"
            )
        # eigh, not eig: covariances are symmetric, and eigh returns real
        # eigenvalues in ascending order, so the last column is the principal
        # axis. Eigenvectors are unit length, so scaling by sqrt(eigenvalue)
        # makes the offset one standard deviation along that axis.
        eigenvalues, eigenvectors = np.linalg.eigh(covs)
        principal = eigenvectors[:, :, -1]                       # [L, D]
        spread = np.sqrt(np.maximum(eigenvalues[:, -1], 0.0))    # [L]
        return principal * spread[:, np.newaxis]

    def compute(self):
        centroids = self.load(self.centroids, ndim=2, name="centroids")
        # repeat() rather than tile(): label l's copies have to be adjacent,
        # because the model reads density l * n + k as label l's k-th.
        split = np.repeat(centroids, self.num_densities, axis=0)
        offsets = np.tile(self._offsets(), len(centroids))[:, np.newaxis]

        if self.covs is not None:
            direction = np.repeat(self._principal_axes(centroids), self.num_densities, axis=0)
        else:
            rng = np.random.RandomState(self.seed)
            direction = centroids.std(axis=0, keepdims=True) * rng.randn(*split.shape)
            # The random form displaces every copy independently rather than
            # spreading them along one axis, so the offsets would only rescale
            # an already-random direction - and would put one copy exactly on
            # the centroid for odd counts.
            offsets = 1.0

        return split + self.perturbation * offsets * direction


@dataclass
class ChunkedClusteringExpResult:
    """
    ``out_models[epoch]`` is the authoritative result: a model directory that
    can be loaded without knowing the model class. ``out_models[0]`` is the
    starting point, assembled from the caller's loose files by
    :class:`MaterializeModelJob` so that every epoch including the initial one
    can be decoded the same way. ``out_centroids`` and
    ``out_covs`` are conveniences pointing inside those directories, kept
    because the existing decode configs take individual ``tk.Path``s
    (``DecodeConfig(centroids=..., covs=...)``); a model with other parameters
    is reached with ``result.jobs[epoch - 1].artifact("name")``.

    ``out_hypotheses`` and ``out_guided_scores`` are keyed like the models they
    describe, not like the job that produced them: epoch ``e``'s job recognizes
    with model ``e - 1``, so its hypotheses and PER are filed under ``e - 1``,
    next to ``out_centroids[e - 1]``. The last model therefore has no entry -
    no epoch ever recognized with it. Getting its number needs one decode of
    its own (or one more clustering epoch whose model you ignore).
    """

    jobs: List[GuidedClusteringEpochJob]
    out_centroids: Dict[int, tk.Path]
    out_statistics: tk.Path
    out_models: Dict[int, tk.Path]
    out_covs: Optional[Dict[int, tk.Path]] = None
    out_hypotheses: Optional[Dict[int, tk.Path]] = None
    out_guided_scores: Optional[Dict[int, ScoreResult]] = None
    #: ``{epoch: statistics.json}``, one file per epoch job, alongside the merged
    #: ``out_statistics``. A report on a finished run can read the merged file; one
    #: on a run still going has to read these, because the merge cannot happen until
    #: the last epoch does - see ``latex_report.clustering_statistics_per_epoch``.
    out_epoch_statistics: Optional[Dict[int, tk.Path]] = None
    #: ``{artifact_name: {epoch: path}}`` for whatever this run's model class
    #: declares, epoch 0 being the caller's starting point. ``out_centroids``
    #: and ``out_covs`` are the two named views of it that predate it and that
    #: the decode configs take directly; a model with other parameters (mixture
    #: weights, say) is reached through here without adding a field per model.
    out_artifacts: Optional[Dict[str, Dict[int, tk.Path]]] = None
    #: Updates per pass over the corpus; 1 for a whole-epoch run. Everything
    #: keyed by epoch above means the same thing at any value of it - see the
    #: comment in :func:`chunked_clustering`'s loop for which batch each of
    #: those outputs comes from and why.
    batches_per_epoch: int = 1
    #: ``{(epoch, batch): model dir}``, the within-epoch trajectory a batched
    #: run produces and the reason for running one. None unless batched; for the
    #: per-epoch view use ``out_models``, which is ``(epoch, B - 1)``.
    out_batch_models: Optional[Dict[Any, tk.Path]] = None
    #: ``{epoch: running statistics}`` for a ``mode="statistics"`` run, the
    #: input a continuation needs alongside the artifacts - the model on its own
    #: does not determine the next step there.
    out_accumulator_states: Optional[Dict[int, tk.Path]] = None
    #: ``{epoch: topology directory}`` for a run that trains its loop
    #: probabilities (``BackoffFBSearch(train_topology=...)``): the table epoch
    #: ``e + 1`` recognizes with, keyed like ``out_models``. Epoch 0 is there only
    #: if the run was given an ``initial_topology``. A continuation passes
    #: ``out_topologies[N]`` as its ``initial_topology`` next to the artifacts.
    #: In a batched run it is the table of the epoch's last step; every step's
    #: own is ``jobs[k].out_topology``.
    out_topologies: Optional[Dict[int, tk.Path]] = None
    #: ``{epoch: silence model directory}`` for a run that trains its optional
    #: silence (``BackoffFBSearch(train_silence=True)``), keyed like
    #: ``out_topologies``; a continuation passes ``out_silences[N]`` as its
    #: ``initial_silence``.
    out_silences: Optional[Dict[int, tk.Path]] = None

    def guided_score_row(self, epoch: int) -> Dict[str, Any]:
        """
        ``values=`` dict for ``LatexTableReport.add_row``, filling the
        ``guided_per``/``guided_del``/``guided_ins``/``guided_sub``/
        ``guided_hyp_ref`` columns::

            latex_report.add_row(
                result=res, epoch=epoch, statistics=statistics,
                values=exp_result.guided_score_row(epoch),
            )

        Empty for an epoch that has no guided score - the last one, or any
        epoch if the run was built without ``score_reference`` - so it can be
        passed unconditionally and those cells simply stay blank.
        """
        score = (self.out_guided_scores or {}).get(epoch)
        if score is None:
            return {}
        return {
            "guided_per": score.wer,
            "guided_del": score.deletions,
            "guided_ins": score.insertions,
            "guided_sub": score.substitutions,
            "guided_hyp_ref": 1 - score.deletions + score.insertions,
        }


def _flavor_from_flags(
    *,
    initial_centroids: Optional[tk.Path],
    initial_covs: Optional[tk.Path],
    initial_mixtures: Optional[tk.Path],
    recognition_config: tk.Path,
    lexicon: tk.Path,
    num_clusters: int,
    distance_scale: float,
    use_forward_backward: bool,
    num_workers: int,
    task_timeout: Optional[float],
) -> ClusteringFlavor:
    """
    The pre-flavor keyword form, translated.

    Kept so that every existing config keeps building exactly the jobs it built
    before - the specs these factories produce are the ones this function used
    to construct inline, which the recorded hashes in ``test_chunked`` pin
    down. New combinations should be expressed as a flavor rather than as
    another initial_* argument here.
    """
    if initial_centroids is None:
        raise TypeError("chunked_clustering() needs either initial_centroids or a flavor")
    if initial_mixtures is not None and initial_covs is None:
        raise TypeError("initial_mixtures needs initial_covs: a mixture is a mixture of Gaussians")

    common = dict(
        recognition_config=recognition_config,
        lexicon=lexicon,
        num_clusters=num_clusters,
        distance_scale=distance_scale,
        use_forward_backward=use_forward_backward,
        num_workers=num_workers,
        task_timeout=task_timeout,
    )
    if initial_mixtures is not None:
        return mixture_flavor(
            centroids=initial_centroids, covs=initial_covs, mixtures=initial_mixtures, **common
        )
    if initial_covs is not None:
        return gaussian_flavor(centroids=initial_centroids, covs=initial_covs, **common)
    return euclidean_flavor(centroids=initial_centroids, **common)


def batch_segment_files(
    segments: tk.Path, num_batches: int, shuffle_seed: int = 0x3C5EA3E47D4E0077
) -> List[tk.Path]:
    """
    Split a corpus segment list into ``num_batches`` equal, shuffled parts.

    One part is one update step's share of the corpus. Shuffled rather than
    taken in corpus order, because the parts have to be interchangeable samples:
    LibriSpeech segment order is by speaker, so a contiguous split would hand
    each step a different set of speakers and turn the batch index into a
    confound.

    The partition is fixed for the whole run - step ``b`` of every epoch sees
    the same sequences. That is cyclic online EM, and it is what keeps a run
    reproducible and its jobs shared between a run and its continuation; a
    fresh permutation per epoch would make every epoch's jobs depend on the
    epoch number and defeat both.

    Uses i6_core's ``ShuffleAndSplitSegmentsJob`` rather than a local job. Note
    that it assigns the splits in ``sorted(split)`` order, hence the zero-padded
    keys: with ``part_10`` sorting before ``part_2`` the parts would be
    correctly sized but misnamed, which nothing downstream would notice.
    """
    from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob

    if num_batches < 1:
        raise ValueError(f"num_batches must be >= 1, got {num_batches}")
    width = len(str(num_batches - 1))
    keys = [f"part_{i:0{width}d}" for i in range(num_batches)]
    job = ShuffleAndSplitSegmentsJob(
        segment_file=segments,
        split={key: 1.0 / num_batches for key in keys},
        shuffle=True,
        shuffle_seed=shuffle_seed,
    )
    return [job.out_segments[key] for key in keys]


def _with_segments(features: Spec, segments: tk.Path) -> Spec:
    """This step's share of the corpus, as a feature source spec."""
    return Spec(features.cls, {**features.kwargs, "segments": segments}, features.unhashed_kwargs)


def _with_files(features: Spec, files: Sequence[tk.Path]) -> Spec:
    """This step's share of the corpus as whole files (``batch_files``), as a feature source spec."""
    return Spec(features.cls, {**features.kwargs, "files": list(files)}, features.unhashed_kwargs)


def chunked_clustering(
    *,
    num_epochs: int,
    features_hdf: Union[tk.Path, Sequence[tk.Path], None] = None,
    recognition_config: Optional[tk.Path] = None,
    lexicon: Optional[tk.Path] = None,
    num_clusters: int,
    initial_centroids: Optional[tk.Path] = None,
    initial_covs: Optional[tk.Path] = None,
    initial_mixtures: Optional[tk.Path] = None,
    flavor: Optional[ClusteringFlavor] = None,
    segments: Optional[tk.Path] = None,
    subsampling: Optional[int] = None,
    pooling_function: str = "maxpool_time_np",
    pooling_kernel_size: Optional[int] = None,
    distance_scale: float = 1.0,
    use_forward_backward: bool = False,
    score_reference: Optional[tk.Path] = None,
    rasr_path: Optional[tk.Path] = None,
    num_chunks: int = 30,
    num_workers: int = 8,
    parent_threads: int = 1,
    task_timeout: Optional[float] = 1800.0,
    rqmt: Optional[Dict[str, Any]] = None,
    alias_prefix: str = "guided_kmeans/chunked",
    batches_per_epoch: int = 1,
    ema: Optional[EMAConfig] = None,
    initial_accumulator_state: Optional[tk.Path] = None,
    batch_shuffle_seed: int = 0x3C5EA3E47D4E0077,
    batch_files: Optional[Sequence[Sequence[tk.Path]]] = None,
    cache_features: bool = True,
    ema_alpha: float = 0.0,
    ema_minibatch_size: int = 2000,
    initial_topology: Optional[tk.Path] = None,
    initial_silence: Optional[tk.Path] = None,
    fixed_topology: Optional[tk.Path] = None,
) -> ChunkedClusteringExpResult:
    """
    Chain ``num_epochs`` clustering epochs.

    Starts from an existing set of centroids: unlike the single-process
    pipeline, initialization is not folded into the run as a phase-0 pass over
    the corpus. Use a separate initialization job (or the cheating centroids
    the configs already reference) and pass its output here - which also makes
    the starting point a reusable, independently inspectable artifact.

    **Continuing a run is free.** Extending an experiment by calling this again
    with the previous result's last centroids::

        first = chunked_clustering(num_epochs=5, initial_centroids=init, ...)
        more  = chunked_clustering(num_epochs=5,
                                   initial_centroids=first.out_centroids[5], ...)

    produces exactly the jobs a single ``num_epochs=10`` call would, so nothing
    is recomputed and the two spellings of the same experiment share results.
    This holds because every epoch's model spec has the same shape - same model
    class, same artifact names - whether its inputs are the caller's files or
    the previous epoch's model directory. Keep it that way: introducing a
    different spec form for the first epoch silently breaks continuation, which
    is why ``test_chunked`` asserts the 5+5 == 10 property.

    :param recognition_config: RASR config for the guiding search. Optional
        only because an unguided flavor has no search to configure - every
        RASR-guided flavor needs one, and builds its recognizer spec around it.
    :param lexicon: the label inventory. Optional on the same grounds: it is
        what makes the cluster axis mean *phonemes*, so a run whose clusters
        are not labels (:func:`...lib.guided_kmeans.chunked.unguided_flavor`)
        has none, and the epoch job then records no traceback-driven
        statistics. Leave ``score_reference`` unset for such a run too - there
        is nothing to score its hypotheses against.
    :param initial_covs: pass to run with full-covariance Gaussian scoring;
        omit for plain squared-Euclidean k-means. For continuation pass the
        previous result's ``out_covs[N]`` alongside its ``out_centroids[N]``.
    :param score_reference: tagged phoneme reference for the clustering corpus
        (``TaggedCorpusToTxtJob(phoneme_corpus(setup_corpus(...))).out_txt``).
        Given one, every epoch's own recognition of the corpus is scored, which
        is where ``out_guided_scores`` comes from. Note what that PER measures:
        the *guiding* search, over the training corpus, with this run's
        recognition config - not a decoding of held-out data with the decoding
        config, so it is a convergence diagnostic rather than a number to
        compare against the decode tables. For a run whose recognition config
        has ``cheating=True`` it is degenerate by construction (the search is
        constrained to the reference), so leave it unset there.

        Scoring is a separate job rather than part of the epoch: the reference
        stays out of the expensive job's inputs and hash, and re-scoring - with
        different lemma exclusions, or with a metric not invented yet - never
        re-runs a RASR search.
    :param num_workers: recognizer worker processes per task. Given a
        ``flavor``, this only sizes the CPU request - the recognizer runs with
        the count its own spec carries - so pass the flavor the same value.
    :param parent_threads: threads for each task's own process, which scores
        the features and accumulates statistics while the ``num_workers``
        processes search; each task requests ``num_workers + parent_threads``
        CPUs. Both are unhashed, so the split can be retuned mid-run without
        recomputing anything. The default 1 suits a cheap model (Euclidean,
        VQ); a covariance model's Mahalanobis pass is heavy enough to leave
        the workers waiting at 1. To tune, read the task log: the
        ``[THREADS] parent process used X cores`` line against the
        recognizer's ``concurrency=Yx`` line (see
        :func:`parent_thread_budget`). Keep the sum even - Slurm rounds an odd
        request up, and the extra CPU goes unused.
    :param batches_per_epoch: how many times the model is re-estimated per pass
        over the corpus. The default 1 is the whole-epoch update and builds
        exactly the graph it always did. Above 1, each epoch becomes B jobs,
        each seeing its own 1/B of the corpus (see :func:`batch_segment_files`,
        which is why ``segments`` becomes required), and each re-estimating from
        it.

        **What this buys and what it costs.** Recognition cost per sequence is
        unchanged, so B updates per epoch cost the same compute as one - but the
        B steps are strictly sequential, and each pays a job transition
        (~2 minutes of sisyphus polling and cluster queueing) that a single
        epoch pays once. Parallelism therefore has to come from within a batch:
        ``num_chunks`` is per *batch* here, so a run that kept the whole-epoch
        value would end up with chunks too small to amortize their own startup.
        Budget it the other way round - pick the chunk size that keeps a task
        worth scheduling, then let B follow.
    :param batch_files: the batches as whole files - one list of HDF files per
        update step, e.g. groups of ``Wav2Vec2FeaturesJob`` shards - instead of
        ``features_hdf`` split by ``segments``. Sets ``batches_per_epoch`` to its
        length. For a corpus too large to hand every chunk task in full: a chunk
        task opens (and, with ``cache_features``, copies) only its batch's files.
        The files have to be a random partition for the steps to be
        interchangeable samples, which ``assign_shards`` guarantees and corpus-order
        files do not. ``segments``, if also given, filters within every batch.
    :param cache_features: copy the feature files to node-local disk first
        (:func:`...lib.guided_kmeans.chunked.features.cached_file`). Not hashed.
        Off pays off when a task needs a small part of large files that change
        every step - a ``batch_files`` run, where each step's files are new to
        every node and a chunk task reads ~1/``num_chunks`` of them.
    :param ema: how a batch's estimate is damped against the previous step's.
        Leaving it None with ``batches_per_epoch > 1`` means no damping at all,
        i.e. every 1/B of the corpus replaces the model outright; that is a
        legitimate but rarely wanted experiment, and ``EMAConfig(alpha=0.0)``
        says it deliberately.
    :param initial_accumulator_state: running statistics to start from, for
        continuing an ``ema.mode == "statistics"`` run. Needed alongside the
        previous run's final artifacts for a continuation to be equivalent to an
        uninterrupted run - the model alone does not determine the next step
        there, the statistic behind it does.
    :param ema_alpha: **the older, single-task batched EMA** - routes every
        epoch to :class:`BatchedEMAEpochJob`, which streams the corpus in
        mini-batches inside one job instead of splitting it across jobs. Kept
        for the configs built on it. Mutually exclusive with ``ema`` /
        ``batches_per_epoch``, which are the chunked route to the same idea.
    :param initial_topology: the loop probabilities to start from, for a run
        whose flavor trains them (``BackoffFBSearch(train_topology=...)``):
        a previous run's ``out_topologies[N]``, to continue it. None starts
        from the search's own ``loop_probability``. A topology-training run
        updates the loops at every step, from that step's counts: once per epoch,
        or ``batches_per_epoch`` times with undamped steps (no ``ema``, or
        ``EMAConfig(alpha=0.0)``). Damping is refused.
    :param fixed_topology: loop probabilities that every job recognizes with,
        untrained: for a run whose flavor does not train them, e.g. a pruned
        branch (the op counts no transitions in pruned mode) of an exact run that
        did; pass its ``out_topologies[N]`` or a job's ``out_topology``.
        Excludes ``initial_topology``.
    """
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {num_epochs}")
    if batches_per_epoch < 1:
        raise ValueError(f"batches_per_epoch must be >= 1, got {batches_per_epoch}")
    if batch_files is not None:
        batch_files = [list(batch) for batch in batch_files]
        if features_hdf is not None:
            raise TypeError("pass features_hdf or batch_files, not both")
        if not batch_files or not all(batch_files):
            raise ValueError("batch_files needs at least one batch, and no batch may be empty")
        if batches_per_epoch not in (1, len(batch_files)):
            raise ValueError(
                f"batches_per_epoch={batches_per_epoch} disagrees with the {len(batch_files)} "
                f"batch_files; leave it at 1 and the batch count follows the files"
            )
        batches_per_epoch = len(batch_files)
    elif features_hdf is None:
        raise TypeError("chunked_clustering needs features_hdf (or batch_files)")
    if ema_alpha > 0.0 and (ema is not None or batches_per_epoch > 1):
        raise TypeError(
            "ema_alpha drives the single-task BatchedEMAEpochJob and ema/"
            "batches_per_epoch drive the chunked one; pick a route, not both"
        )
    if batches_per_epoch > 1 and segments is None and batch_files is None:
        raise TypeError(
            "batches_per_epoch > 1 needs a segments file to split into batches - "
            "pass the corpus segment list the features were built with "
            "(e.g. SegmentedFeaturesFromAlignmentJob.out_segments)"
        )
    if initial_accumulator_state is not None and (ema is None or not ema.carries_state):
        raise TypeError(
            "initial_accumulator_state only continues a run whose ema mode is "
            f"'statistics'; got ema={ema!r}"
        )

    if batch_files is not None:
        # Only the template of the per-batch specs below; no job reads all of them.
        files = [path for batch in batch_files for path in batch]
    else:
        files = list(features_hdf) if isinstance(features_hdf, (list, tuple)) else [features_hdf]

    features_spec = Spec(
        HDFFeatureSource,
        {
            "files": files,
            "segments": segments,
            "subsampling": subsampling,
            "pooling_function": pooling_function,
            # only when set, so the default (window 2 * subsampling) keeps every
            # existing run's hash
            **({"pooling_kernel_size": pooling_kernel_size} if pooling_kernel_size is not None else {}),
        },
        # Unhashed, and absent unless switched off, so every existing spec is unchanged.
        {} if cache_features else {"cache": False},
    )
    # Which model, which search and which updating routine go together is one
    # decision, not three independent flags, so it arrives as one object. The
    # legacy keyword form builds the same object here, which is why callers
    # that never heard of a flavor keep producing the jobs they always did.
    if flavor is None:
        flavor = _flavor_from_flags(
            initial_centroids=initial_centroids,
            initial_covs=initial_covs,
            initial_mixtures=initial_mixtures,
            recognition_config=recognition_config,
            lexicon=lexicon,
            num_clusters=num_clusters,
            distance_scale=distance_scale,
            use_forward_backward=use_forward_backward,
            num_workers=num_workers,
            task_timeout=task_timeout,
        )
    elif any(a is not None for a in (initial_centroids, initial_covs, initial_mixtures)):
        raise TypeError(
            "pass either a flavor or the initial_* artifacts, not both: a flavor "
            "already carries its own starting point"
        )

    # The model class and its artifact names are fixed for the whole run, and
    # both come from the flavor rather than from a branch here - which is what
    # lets a new model be a new factory in lib.guided_kmeans.chunked.flavors
    # instead of another case in this function.
    artifact_names = flavor.artifact_names
    recognizer_spec = flavor.recognizer
    accumulator_spec = flavor.accumulator
    # Damping shrinks the step that over-relaxation stretches. In the linearized
    # update the slowest direction moves eta*(1-a) / (1-a + eta*a) times as fast
    # as undamped EM - below eta for any a > 0, and bounded by (1-a)/a however
    # large eta gets - while the fast directions still need eta < 2. So the two
    # only combine as a deliberate trade of speed for noise; refused until a run
    # needs that (docs/free_segmentation/findings_and_directions.md §7).
    if accumulator_spec.kwargs.get("over_relaxation", 1.0) != 1.0 and (
        ema_alpha > 0.0 or (ema is not None and ema.alpha > 0.0)
    ):
        raise NotImplementedError(
            "over_relaxation with EMA damping (alpha > 0): the damping undoes most of "
            "the extrapolation; use undamped steps (EMAConfig(alpha=0.0)) or no ema")
    statistics_spec = flavor.statistics
    model_spec = flavor.model
    # Fixed for the whole run: ClusteringFlavor refuses a trainable transition
    # model, so unlike model_spec this never moves on to a later epoch's
    # artifacts.
    transitions_spec = flavor.transitions
    if transitions_spec is not None and ema_alpha > 0.0:
        raise NotImplementedError(
            "BatchedEMAEpochJob (ema_alpha) takes no transition model; use the "
            "chunked route (ema/batches_per_epoch) or none")
    # Like the transition model, the same spec for every epoch; what moves on
    # from epoch to epoch is the table, through each job's out_topology.
    topology_spec = flavor.topology_accumulator
    # Batched (online) runs train it too: every step re-estimates the loops from
    # its own batch's counts and hands the table to the next step, as it does the
    # model. Only damping is refused - it would act on the emissions alone - and
    # BatchedEMAEpochJob (ema_alpha) has no topology at all.
    if topology_spec is not None and (ema_alpha > 0.0 or (ema is not None and ema.alpha > 0.0)):
        raise NotImplementedError(
            "a topology-training run takes undamped steps only: ema_alpha and an "
            "EMAConfig with alpha > 0 are not implemented for it (batches_per_epoch > 1 "
            "with no ema or EMAConfig(alpha=0.0) is)")
    if initial_topology is not None and topology_spec is None:
        raise TypeError(
            "initial_topology continues a run that trains its loop probabilities; "
            "this flavor does not (BackoffFBSearch(train_topology=...)); "
            "fixed_topology recognizes with a table without training it")
    if fixed_topology is not None and (topology_spec is not None or initial_topology is not None):
        raise TypeError(
            "fixed_topology is for a run that does not train its loop probabilities; "
            "a topology-training run starts from initial_topology")
    if fixed_topology is not None and ema_alpha > 0.0:
        raise NotImplementedError("BatchedEMAEpochJob takes no topology")
    topology = initial_topology if fixed_topology is None else fixed_topology
    out_topologies: Dict[int, tk.Path] = {}
    if initial_topology is not None:
        out_topologies[0] = initial_topology
    # Optional silence (backoff_fb's SPEC.md 17.4), the same way: one spec for
    # every step, the trained model handed on through each job's out_silence.
    silence_spec = getattr(flavor, "silence_accumulator", None)
    if silence_spec is not None and (ema_alpha > 0.0 or (ema is not None and ema.alpha > 0.0)):
        raise NotImplementedError(
            "a silence-training run takes undamped steps only: ema_alpha and an "
            "EMAConfig with alpha > 0 are not implemented for it")
    if initial_silence is not None and silence_spec is None:
        raise TypeError(
            "initial_silence continues a run that trains its optional silence; this "
            "flavor does not (BackoffFBSearch(train_silence=True))")
    silence = initial_silence
    out_silences: Dict[int, tk.Path] = {}
    if initial_silence is not None:
        out_silences[0] = initial_silence

    job_rqmt = {"cpu": num_workers + parent_threads, "mem": 16, "time": 168}
    if rqmt:
        job_rqmt.update(rqmt)

    jobs: List[GuidedClusteringEpochJob] = []
    out_models: Dict[int, tk.Path] = {}
    statistics: Dict[int, tk.Path] = {}
    # Epoch 0 is the starting point the flavor carries, exposed in the same
    # per-epoch shape as the produced models so decode loops can index it.
    out_artifacts: Dict[str, Dict[int, tk.Path]] = {
        name: {0: flavor.model.kwargs[name]} for name in artifact_names
    }
    # Epoch 0 as a model directory as well as loose files, so a consumer that
    # takes whole models - decoding a parameter set that is not (centroids,
    # covs) - can reach the starting point too. Costs nothing unless something
    # asks for it: sisyphus only runs jobs a registered output depends on.
    initial_model_job = MaterializeModelJob(flavor.model)
    initial_model_job.add_alias(f"{alias_prefix}/epoch_000")
    out_models[0] = initial_model_job.out_model
    out_hypotheses: Dict[int, tk.Path] = {}
    out_guided_scores: Dict[int, ScoreResult] = {}
    out_batch_models: Dict[Any, tk.Path] = {}
    out_accumulator_states: Dict[int, tk.Path] = {}

    # One features spec per batch, or the single whole-corpus one. Built once
    # rather than per epoch: the partition is fixed for the run, so every epoch
    # reuses the same B specs and the same split job.
    if batch_files is not None:
        batch_features = [_with_files(features_spec, batch) for batch in batch_files]
    elif batches_per_epoch > 1:
        batch_features = [
            _with_segments(features_spec, part)
            for part in batch_segment_files(segments, batches_per_epoch, batch_shuffle_seed)
        ]
    else:
        batch_features = [features_spec]
    prior_state = initial_accumulator_state

    for epoch in range(1, num_epochs + 1):
        for batch in range(batches_per_epoch):
            if ema_alpha > 0.0:
                job = BatchedEMAEpochJob(
                    features=features_spec,
                    model=model_spec,
                    recognizer=recognizer_spec,
                    accumulator=accumulator_spec,
                    num_clusters=num_clusters,
                    ema_alpha=ema_alpha,
                    ema_minibatch_size=ema_minibatch_size,
                    lexicon=lexicon,
                    rasr_path=rasr_path,
                    statistics=statistics_spec,
                    rqmt=job_rqmt,
                    parent_threads=parent_threads,
                )
            else:
                job = GuidedClusteringEpochJob(
                    features=batch_features[batch],
                    model=model_spec,
                    recognizer=recognizer_spec,
                    accumulator=accumulator_spec,
                    num_clusters=num_clusters,
                    lexicon=lexicon,
                    rasr_path=rasr_path,
                    num_chunks=num_chunks,
                    statistics=statistics_spec,
                    ema=ema,
                    prior_state=prior_state,
                    rqmt=job_rqmt,
                    parent_threads=parent_threads,
                    transitions=transitions_spec,
                    topology_accumulator=topology_spec,
                    topology=topology,
                    **({} if silence_spec is None
                       else {"silence_accumulator": silence_spec, "silence": silence}),
                )
                if topology_spec is not None:
                    topology = job.out_topology
                    out_topologies[epoch] = job.out_topology
                if silence_spec is not None:
                    silence = job.out_silence
                    out_silences[epoch] = job.out_silence
            # The unbatched alias is left exactly as it was, so an existing run's
            # alias tree does not move under it.
            job.add_alias(
                f"{alias_prefix}/epoch_{epoch:03d}"
                if batches_per_epoch == 1
                else f"{alias_prefix}/epoch_{epoch:03d}/batch_{batch:02d}"
            )
            # Mark the steps nothing is keyed to, so a cleanup pass can find
            # them without having to re-derive the (epoch, batch) bookkeeping
            # below. Both ends of the epoch are load-bearing - see the comment
            # on the two `if batch ==` branches - so only the interior is
            # marked, and an unbatched run marks nothing at all.
            if 0 < batch < batches_per_epoch - 1:
                job.set_keep_value(KEEP_VALUE_BATCH_INTERMEDIATE)
            jobs.append(job)
            out_batch_models[(epoch, batch)] = job.out_model
            if ema is not None and ema.carries_state:
                prior_state = job.out_accumulator_state

            # Everything keyed by epoch keeps meaning what it meant for an
            # unbatched run, which is why the two halves come from different
            # batches. A *model* numbered `epoch` is what the epoch ended with,
            # so it comes from the last batch. A *recognition* numbered
            # `epoch - 1` is one performed with the model of epoch - 1, and only
            # the first batch of the epoch still holds that model - by the second
            # it has already been updated. So a batched run's per-epoch
            # hypotheses and statistics describe the same model they always did,
            # measured on the 1/B of the corpus that batch saw rather than on all
            # of it. JiwerScoringJob scores the tags the two files share, so a
            # partial hypothesis file scores as the subset it is.
            if batch == 0:
                statistics[epoch] = job.out_statistics
                out_hypotheses[epoch - 1] = job.out_hypotheses
                if score_reference is not None:
                    score_job = JiwerScoringJob(
                        score_reference,
                        job.out_hypotheses,
                        # Full corpus: the per-sentence visualization would be
                        # hundreds of megabytes per epoch, and the counts no
                        # longer come from it.
                        write_alignment=False,
                    )
                    score_job.add_alias(f"{alias_prefix}/guided_score/epoch_{epoch - 1:03d}")
                    out_guided_scores[epoch - 1] = ScoreResult.from_job(score_job)
            if batch == batches_per_epoch - 1:
                out_models[epoch] = job.out_model
                for name in artifact_names:
                    out_artifacts[name][epoch] = job.artifact(name)
                # getattr, not an attribute access: BatchedEMAEpochJob is a
                # different class on this same loop and has no state to hand on.
                state = getattr(job, "out_accumulator_state", None)
                if state is not None:
                    out_accumulator_states[epoch] = state

            # Structurally identical to the initial spec above - same class, same
            # artifact names, only the paths now point into this step's model
            # directory. That sameness is what keeps a continued run hash-identical
            # to an uninterrupted one, and building it through the flavor is what
            # stops a model from being able to break it.
            model_spec = flavor.next_model(
                {name: job.artifact(name) for name in artifact_names}
            )

    merge_job = MergeEpochStatisticsJob(statistics)

    return ChunkedClusteringExpResult(
        jobs=jobs,
        out_centroids=out_artifacts["centroids"],
        out_covs=out_artifacts.get("covs"),
        out_models=out_models,
        out_statistics=merge_job.out_statistics,
        out_hypotheses=out_hypotheses,
        out_guided_scores=out_guided_scores or None,
        out_epoch_statistics=statistics,
        out_artifacts=out_artifacts,
        batches_per_epoch=batches_per_epoch,
        out_batch_models=out_batch_models if batches_per_epoch > 1 else None,
        out_accumulator_states=out_accumulator_states or None,
        out_topologies=out_topologies or None,
        out_silences=out_silences or None,
    )
