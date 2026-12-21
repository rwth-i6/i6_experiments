"""Unified speech-LLM inference job + overlay-checkpoint resolver, shared by both benchmarks.

``SpeechInference`` collapses the former ``MoshiInference`` (knowledge) and
``FullDuplexBenchEval_Inference`` (FDB) into one job: the backend access (server / offline
driver / RAG retrieval) is the shared ``BackendInferenceMixin``; the two ``mode``s differ only
in how clips are enumerated, the on-disk output layout, and FDB's inline NeMo-ASR scoring.

Attribute names are now uniform (``server`` / ``venv_python_path``) so the mixin's
name-indirection hooks are trivial -- the recipe builders map a ``BackendSpec`` onto these.

``ResolveOverlayCheckpoint`` merges the former ``ResolveLoraCheckpoint`` (Moshi LoRA: a
``config.json`` + ``lora.safetensors`` pair) and ``ResolvePersonaPlexCheckpoint`` (PersonaPlex:
a single ``trained_heads`` partial state-dict) behind one ``overlay_kind`` discriminator. Both
feed the same per-run ``lora_weights`` / ``lora_config`` overlay seam on ``SpeechInference``.
"""

from __future__ import annotations

from typing import ClassVar
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from sisyphus import Job, Task, tk

from .lib.clip_store import is_clip_dataset, materialise_clips, open_clips, write_clips
from .common import nested_shard, projects_dir, run_cmds_per_gpu, visible_gpus, worker_env
from .lib.file_tree_store import is_tree_dataset, pack_tree

from .lib.inference_harness import (
    BackendInferenceMixin,
    StreamOptions,
    write_pair_manifest,
    fdb_files_for_tasks,
    FDB_TASK_MAP,
)
from .moshi_client import MoshiFileClient, _ws_url, moshi_server


#: The trainer's default checkpoint cadence. ``finetune.py``'s config template renders 500 when a run
#: does not override ``save_every``; this is the ONE copy the graph-build guard below and
#: ``attach_knowledge_evals`` validate against (``quick_knowledge_eval`` re-exports it).
SAVE_EVERY = 500

#: Overlay kinds stored as ``run_dir/checkpoints/checkpoint_<step>/`` -- the layout ``run_training``
#: writes at every ``save_every`` multiple and at ``max_steps``. PersonaPlex heads live elsewhere.
CHECKPOINT_DIR_KINDS = ("lora", "full", "audex_stage0")

#: The knowledge benchmark's lead-in: seconds of user-channel silence before the question. The recipe-side copy of
#: ``moshi_family.offline_cli.DEFAULT_LEAD_IN_S`` (the drivers' default, and RL's ``knowledge_segments.LEAD_IN_S``);
#: ``tests/policy/check_lead_in_default.py`` keeps every copy equal.
DEFAULT_LEAD_IN_S = 2.0


def impossible_checkpoint_reason(step, *, max_steps, save_every: int = SAVE_EVERY, save_steps=()):
    """Why ``step`` can NEVER be a checkpoint of a run that stops at ``max_steps`` and saves every
    ``save_every`` -- or ``None`` when it can.

    The trainer writes ``checkpoint_<step>`` at every positive multiple of ``save_every`` and at
    ``max_steps`` itself (the final save in ``run_training``), and nothing else. ``step=None`` names
    the latest checkpoint and is always possible. ``max_steps=None`` is a run sized at RUN time
    (``num_epochs``), so its end is unknowable here and only the cadence rule applies.

    One rule, two callers: ``attach_knowledge_evals`` applies it to a whole track when the track is
    declared, and ``assert_checkpoint_will_exist`` applies it to every single checkpoint reference
    the graph mints, whichever path built it.
    """
    if step is None:
        return None
    _cadence = step > 0 and save_every > 0 and step % save_every == 0
    if not _cadence and step not in tuple(save_steps or ()) and step != max_steps:
        return (
            f"is not a checkpoint -- must be a positive multiple of save_every={save_every}, "
            f"one of save_steps={tuple(save_steps or ())}, or max_steps ({max_steps}) itself"
        )
    if max_steps is not None and step > max_steps:
        return (
            f"is past the end of the run (max_steps={max_steps}); that checkpoint will never exist "
            f"and its eval job would fail"
        )
    return None


def final_save_step(max_steps, stop_at_step):
    """The step of a run's final save: ``max_steps``, or ``min(stop_at_step, max_steps)`` for a run that stops before
    its LR schedule ends (``train_loop.run_training``'s ``last_step``: a stop past ``max_steps`` changes nothing).
    ``max_steps`` None (a run sized at run time, ``num_epochs``): None with a stop -- the run ends at
    ``min(stop, its total)``, unknown here, so the stop is not claimed as a save."""
    if stop_at_step is None:
        return max_steps
    return None if max_steps is None else min(int(stop_at_step), int(max_steps))


def run_final_step(run) -> int | None:
    """The step of a training run's final checkpoint (:func:`final_save_step` of its ``max_steps`` and
    ``hparams["stop_at_step"]``). A run with a stop whose total is resolved at run time (``num_epochs``): None = its
    latest checkpoint. Without a stop: ``run.max_steps`` as before (eval jobs hash it)."""
    hp = getattr(run, "hparams", None)
    stop = hp.get("stop_at_step") if isinstance(hp, dict) else None
    if stop is None:
        return run.max_steps
    epochs = (
        getattr(run, "num_epochs", None)
        if not isinstance(hp, dict) or hp.get("num_epochs") is None
        else hp["num_epochs"]
    )
    return final_save_step(None if epochs is not None else run.max_steps, stop)


def expected_checkpoint_glob(run_dir: str, overlay_kind: str, step) -> str:
    """Where ``ResolveOverlayCheckpoint.run`` will look for ``step`` of ``overlay_kind`` -- as a glob,
    so ``step=None`` (latest) matches any checkpoint. Kept next to the resolver so the two cannot
    disagree about the layout."""
    if overlay_kind in CHECKPOINT_DIR_KINDS:
        name = "checkpoint_*" if step is None else f"checkpoint_{step:06d}"
        return os.path.join(run_dir, "checkpoints", name)
    name = "trained_heads.safetensors" if step is None else f"trained_heads.step{step}.safetensors"
    return os.path.join(run_dir, "consolidated", name)


def assert_checkpoint_will_exist(run_dir: tk.Path, overlay_kind: str, step) -> None:
    """Graph-build guard (2026-09-09): an eval must never be wired to a checkpoint
    that cannot arrive. Refuse it HERE, on the login node while the manager loads the config, not
    hours later in a job that has already allocated a GPU -- or, worse, never at all.

    Sisyphus waits on input *paths*, not input jobs: a job whose input lives under a run that has
    already FINISHED without writing it is not an error to the manager, it is merely "waiting", and
    it waits forever with the graph looking healthy. Two earlier incidents were the milder, visible
    form of the same mistake (a8-4gpu's track named steps past the run's end, a11_full's named
    steps its 1250 cadence never wrote; both failed in ``run()`` after the graph had accepted them).

    Three sources of truth, strongest first:

    1. **The disk.** If the checkpoint is already there, it exists -- whatever the rules below think.
    2. **The run's state.** If the run has finished (its ``finished`` marker is written, or a
       creator-less ``run_dir`` already exists on disk) and the checkpoint is not there, it never
       will be. Fail, naming what the run *did* write.
    3. **The run's declared shape.** For a run still to come, its ``hparams`` (``max_steps``,
       ``save_every``) say which steps the trainer will save; ``impossible_checkpoint_reason`` is
       the rule. Only for the ``checkpoints/checkpoint_<step>`` layouts -- the PersonaPlex heads
       cadence is not declared this way, so it gets (1) and (2) only.

    Reads the creator's finished marker directly (``sisyphus.job.job_finished``) rather than calling
    ``Job._sis_finished()``, which is rate-limited and recurses into runnability checks.
    """
    import glob

    from sisyphus.job import job_finished

    run_path = run_dir.get_path()
    pattern = expected_checkpoint_glob(run_path, overlay_kind, step)
    if glob.glob(pattern):
        return
    creator = run_dir.creator
    finished = os.path.isdir(run_path) if creator is None else job_finished(creator._sis_path())
    if finished:
        parent = os.path.dirname(pattern)
        have = sorted(os.listdir(parent)) if os.path.isdir(parent) else f"no {os.path.basename(parent)}/ at all"
        raise AssertionError(
            f"{os.path.basename(pattern)} of {run_path} will never exist: the run has already "
            f"finished and did not write it (it wrote {have}). An eval wired to it would wait "
            f"forever without ever showing as an error. Fix the step list / save_every of the "
            f"caller, or the run's overlay_kind ({overlay_kind!r}) if the layout is wrong."
        )
    hparams = getattr(creator, "hparams", None)
    if step is not None and overlay_kind in CHECKPOINT_DIR_KINDS and isinstance(hparams, dict):
        # SpeechFinetune carries max_steps as an attribute, not in hparams; without it the final save
        # of a run whose length is not a save_every multiple was refused (found on p4, 2026-09-23). A
        # num_epochs run's end is unknown here, so its (default) max_steps attribute is not used.
        max_steps = hparams.get("max_steps")
        if max_steps is None and hparams.get("num_epochs") is None and getattr(creator, "num_epochs", None) is None:
            max_steps = getattr(creator, "max_steps", None)
        if hparams.get("stop_at_step") is not None and max_steps is not None:  # a run that stops before its end
            max_steps = final_save_step(max_steps, hparams["stop_at_step"])  # (sized at run time: the cadence only)
        reason = impossible_checkpoint_reason(
            step,
            max_steps=max_steps,
            save_every=int(hparams.get("save_every", SAVE_EVERY)),
            save_steps=tuple(hparams.get("save_steps", ()) or ()),
        )
        assert reason is None, (
            f"checkpoint step {step} of {run_path} {reason}. The run has not finished yet, but its "
            f"declared shape already rules this step out -- the eval would fail after the run, on a "
            f"missing file, or wait forever."
        )


#: A training run's checkpoint ``step`` as its own output (``RLFinetuneV2.checkpoint``), relative to the job's output.
CHECKPOINT_OUTPUT = "run_dir/checkpoints/checkpoint_{step:06d}/consolidated"
_CHECKPOINT_OUTPUT_RE = re.compile(r"run_dir/checkpoints/checkpoint_\d{6}/consolidated")


def checkpoint_output_available(path) -> bool:
    """For a training job's ``path_available`` (as ``ReturnnTrainingJob`` does for its epochs): a checkpoint output is
    available once written, while the run trains: its ``config.json`` (LoRA trainers write it after the weights) or
    ``model.safetensors`` (full finetunes: written to a tmp file and renamed, no config)."""
    if not _CHECKPOINT_OUTPUT_RE.fullmatch(path.path):
        return False
    d = path.get_path()
    return os.path.isfile(os.path.join(d, "config.json")) or os.path.isfile(os.path.join(d, "model.safetensors"))


class CheckpointOutputs:
    """Training-job mixin (before ``Job`` in the bases): ``checkpoint(step)`` is that checkpoint's consolidated dir as
    an output of its own, released by ``path_available`` once written, so an eval on it starts while the run trains.
    ``checkpoint_outputs`` opts a run in (set from its policy; an attribute, not hashed); off, nothing changes."""

    checkpoint_outputs = False

    def checkpoint(self, step: int) -> tk.Path:
        assert self.checkpoint_outputs, f"{self}: declared without checkpoint outputs (an older policy)"
        assert_checkpoint_will_exist(self.out_rundir, "lora", step)  # the step rule; lora / full share the layout
        # a plain Path, not output_path(directory=True):
        # setup would pre-create the dir and resume would take it for a save
        return tk.Path(CHECKPOINT_OUTPUT.format(step=step), creator=self)

    def path_available(self, path):
        if self.checkpoint_outputs and checkpoint_output_available(path):
            return True
        return super().path_available(path)


class ResolveOverlayCheckpoint(Job):
    """Resolve a finetune ``run_dir`` to the overlay file(s) the offline driver loads on top
    of the base model.

    ``overlay_kind``:
      * ``"lora"`` (Moshi): ``run_dir/checkpoints/checkpoint_<step>/consolidated/`` ->
        ``out_weights`` = ``lora.safetensors``, ``out_config`` = ``config.json``.
      * ``"personaplex_heads"`` (PersonaPlex): ``run_dir/consolidated/trained_heads[.step<N>].safetensors``
        -> ``out_weights`` only (``out_config`` is ``None``; PersonaPlex is a partial state-dict, no config).
    ``step=None`` -> latest checkpoint (lora) / final consolidated (personaplex).
    ``checkpoint`` (instead of ``run_dir``): the run's own output for that step (``RLFinetuneV2.checkpoint``), available
    as soon as the checkpoint is written, so the eval starts while the run trains (new evals only: hashed when set).
    """

    __sis_hash_exclude__: ClassVar[dict] = {"checkpoint": None}

    def __init__(
        self,
        *,
        run_dir: tk.Path | None = None,
        overlay_kind: str = "lora",
        step: int | None = None,
        checkpoint: tk.Path | None = None,
    ):
        assert overlay_kind in ("lora", "personaplex_heads", "audex_stage0", "full"), overlay_kind
        assert (run_dir is None) != (checkpoint is None), "pass run_dir or checkpoint"
        if checkpoint is not None:
            assert overlay_kind in ("lora", "full") and step is not None, (overlay_kind, step)
        # Every checkpoint reference in the graph is minted here, so this is the one place a
        # never-to-exist step can be refused at graph build. Not hashed (no new argument).
        if checkpoint is not None:
            assert_checkpoint_will_exist(tk.Path("run_dir", creator=checkpoint.creator), overlay_kind, step)
        else:
            assert_checkpoint_will_exist(run_dir, overlay_kind, step)
        self.checkpoint = checkpoint
        self.run_dir = run_dir
        self.overlay_kind = overlay_kind
        self.step = step  # None -> latest (lora) / final consolidated (personaplex)
        _weights_name = {
            "lora": "lora.safetensors",
            "personaplex_heads": "trained_heads.safetensors",
            "audex_stage0": "stage0.safetensors",
            # A full finetune: the whole LM state dict, not an adapter. Same checkpoint layout as
            # "lora", so it resolves through the same branch below.
            "full": "model.safetensors",
        }[overlay_kind]
        self.out_weights = self.output_path(_weights_name)
        self.out_config = self.output_path("config.json") if overlay_kind == "lora" else None

    def tasks(self):
        yield Task("run", mini_task=True)

    @staticmethod
    def _link(target: Path, link_name: str) -> None:
        """Symlink ``target`` -> ``link_name``, refusing a target that does not exist.

        ``os.symlink`` creates a DANGLING link without complaining, so a wrong ``overlay_kind``
        used to make this job finish successfully while pointing at files the checkpoint never
        wrote. Sisyphus then marked it finished, released the downstream SpeechInference, and that
        died with a bare "Job isn't runnable, probably some inputs are not ready" -- an empty
        error.run.1, no log.run.1, and a SLURM state of COMPLETED in one second. Two weeks of the
        graph stalled on a failure that named neither the missing file nor the job that wanted it
        (a11_full, 2026-08-21). Fail here instead, where the path is still in hand.
        """
        siblings = (
            sorted(p.name for p in target.parent.iterdir())
            if target.parent.is_dir()
            else f"{target.parent} is not a directory"
        )
        assert target.exists(), (
            f"{target} does not exist, so symlinking it would create a dangling link that only "
            f"fails much later, in a downstream job, with no mention of this path. Check that "
            f"overlay_kind matches what this run actually wrote: "
            f"{siblings}"
        )
        os.symlink(target, link_name)

    def run(self):
        if getattr(self, "checkpoint", None) is not None:  # getattr: a resolver pickled before the field existed
            chosen = Path(self.checkpoint.get()).parent
            print(f"Resolved {self.overlay_kind} checkpoint output: {chosen.name}", flush=True)
            consolidated = chosen / "consolidated"
            if self.overlay_kind == "lora":
                self._link(consolidated / "config.json", self.out_config.get())
            self._link(consolidated / {"lora": "lora.safetensors", "full": "model.safetensors"}[self.overlay_kind],
                       self.out_weights.get())  # fmt: skip
        elif self.overlay_kind in ("lora", "audex_stage0", "full"):
            ckpt_root = Path(self.run_dir.get()) / "checkpoints"
            ckpts = sorted(ckpt_root.glob("checkpoint_*"), key=lambda p: int(p.name.split("_")[-1]))
            assert ckpts, f"No checkpoints found in {ckpt_root}"
            if self.step is not None:
                chosen = ckpt_root / f"checkpoint_{self.step:06d}"
                assert chosen.exists(), f"{chosen} not found; have {[c.name for c in ckpts]}"
            else:
                chosen = ckpts[-1]
            consolidated = chosen / "consolidated"
            print(f"Resolved {self.overlay_kind} checkpoint: {chosen.name}", flush=True)
            if self.overlay_kind == "lora":
                self._link(consolidated / "config.json", self.out_config.get())
                self._link(consolidated / "lora.safetensors", self.out_weights.get())
            elif self.overlay_kind == "full":  # whole state dict, no LoRA config to carry
                self._link(consolidated / "model.safetensors", self.out_weights.get())
            else:  # audex_stage0/stage1: partial state-dict overlay, no config
                import glob as _glob

                cands = sorted(_glob.glob(str(consolidated / "stage*.safetensors")))
                assert len(cands) == 1, f"expected one stage*.safetensors in {consolidated}, got {cands}"
                self._link(Path(cands[0]), self.out_weights.get())
        else:  # personaplex_heads
            consolidated = Path(self.run_dir.get()) / "consolidated"
            name = (
                f"trained_heads.step{self.step}.safetensors" if self.step is not None else "trained_heads.safetensors"
            )
            chosen = consolidated / name
            assert chosen.exists(), (
                f"{chosen} not found; have {[p.name for p in consolidated.glob('trained_heads*.safetensors')]}"
            )
            print(f"Resolved PersonaPlex checkpoint: {chosen.name}", flush=True)
            self._link(chosen, self.out_weights.get())


#: A staging dir must be real disk with room. Both halves are load-bearing:
#:
#: * **tmpfs/ramfs pages count against the job's cgroup memory limit.** Staging B6's 12,000 clips
#:   (~5.7 GB) on a RAM-backed $TMPDIR turns a disk problem into an OOM kill -- and a confusing one,
#:   because psutil's RSS does NOT include those pages, so the log shows ~9.6 GB against a 16 G
#:   limit right up to the moment the kernel kills the step. Suspected cause of the 46-minute OOM
#:   of SpeechInference.uziPMiwrfY8G on c25g (2026-09-11); c23ms hands out a 1.5 TB NVMe instead, so
#:   probing one partition says nothing about another.
#: * **Free space**, because a node-local disk is shared with every other job on that node.
_MIN_SCRATCH_BYTES = 20 * 1024**3


#: knowledge-mode reply scratch, packed into output/ at the end: node-local for an offline driver (``_scratch``), else
#: in the task's cwd (the job's work/ dir)
CLIP_SCRATCH = "clip_scratch"
#: The clip count of a node-local reply scratch, mirrored into the job's work/ dir (one small file) so the manager on
#: the login node still sees progress (``completed_fraction`` / ``info``).
CLIP_PROGRESS = "clip_progress"


def _mirror_progress(scratch: Path, every_s: float = 30.0):
    """Write ``scratch``'s wav count to ``CLIP_PROGRESS`` (in the cwd: the job's work dir) now and every ``every_s``;
    returns ``stop()``, which ends the thread and writes the final count."""
    import threading

    target = Path(CLIP_PROGRESS).absolute()
    done = threading.Event()

    def write():
        try:
            tmp = target.with_suffix(".tmp")
            tmp.write_text(str(SpeechInference._count_wavs(str(scratch))))
            os.replace(tmp, target)
        except OSError as e:  # progress is observability only: never fail the run over it
            print(f"[clips] progress mirror: {e}", flush=True)

    def loop():
        while not done.wait(every_s):
            write()

    write()
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()

    def stop():
        done.set()
        thread.join()
        write()

    return stop


def _usable_scratch(path: str) -> bool:
    """True if ``path`` is disk-backed (not tmpfs/ramfs) and has room to stage a corpus."""
    try:
        best, fstype = "", ""
        real = os.path.realpath(path)
        with open("/proc/mounts") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1]
                if (real == mp or real.startswith(mp.rstrip("/") + "/")) and len(mp) > len(best):
                    best, fstype = mp, parts[2]
        if fstype in ("tmpfs", "ramfs"):
            print(f"[clips] {path} is {fstype} (RAM-backed) -- staging on the job dir instead", flush=True)
            return False
        st = os.statvfs(path)
        free = st.f_bavail * st.f_frsize
        if free < _MIN_SCRATCH_BYTES:
            print(f"[clips] {path} has only {free / 1024**3:.1f} GB free -- staging on the job dir", flush=True)
            return False
        return True
    except OSError:
        return False


def collect_eval_perf(scratch: Path, final_dir: Path) -> None:
    """The offline drivers' ``eval_perf.<first clip>.json`` (``moshi_family.offline_cli.write_eval_perf``: the decode
    preset each worker ran) -> one ``eval_perf.json`` in ``final_dir``. Workers that disagree fail the job: an
    output is one preset. A driver that writes none (no ``--eval_perf`` seam) leaves no file."""
    parts = [json.loads(p.read_text()) for p in sorted(scratch.glob("eval_perf.*.json"))]
    if not parts:
        return
    assert all(p == parts[0] for p in parts), f"workers ran different eval_perf presets: {parts}"
    (final_dir / "eval_perf.json").write_text(json.dumps({**parts[0], "workers": len(parts)}, indent=2))


class SpeechInference(BackendInferenceMixin, Job):
    """Unified speech-LLM inference for the knowledge benchmark and Full-Duplex-Bench.

    ``mode="knowledge"``: enumerate ``*.wav`` in ``in_dir`` (optionally sharded ``[shard::num_shards]``),
        produce one reply per clip, packed into ``out_dir`` as one arrow clip store (``clip_store``, exact FLAC).
    ``mode="fdb"``: enumerate the FDB dataset clips for ``fdb_task`` into a manifest, produce
        ``<ind>/output.wav`` in ``out_dir``, then score with the benchmark's NeMo ASR.
    """

    __sis_hash_exclude__: ClassVar[dict] = {
        # Pluggable speech-LLM backend (see speech_backends.py); excluded at the Moshi defaults
        # so a base-Moshi job's hash does not carry unused-feature noise. A non-Moshi backend's
        # server / offline_module / retrieval_llm differ and so already yield a distinct hash.
        "server": moshi_server,
        "file_client": MoshiFileClient,
        "ws_url": _ws_url,
        "unmute_llm": None,
        "offline_script": None,
        "offline_module": None,
        "offline_extra_args": (),
        "cloud_api": False,
        "retrieval_llm": None,
        "lora_weights": None,
        "lora_config": None,
        "hf_repo": None,
        "seed": None,
        # FDB-only attrs are absent (None) for knowledge jobs and vice-versa, so excluding their
        # "absent" default keeps each mode's hash clean.
        "asr_venv_python": None,
        "oracle_dataset": None,
        # Hashed code-version knob: bump to force a fresh hash (and cascade re-runs to downstream
        # transcription/grading/eval) after a lib-code fix that is NOT part of the hash. Excluded
        # at the default (1) so it is a no-op until bumped.
        "code_version": 1,
        # Clip storage layout for knowledge mode: "wav" wrote one reply <i>.wav, "hf" one arrow dataset. Since
        # 2026-12-06 both write the arrow clip store (exact FLAC), a run()-side change: the knob only keeps hashes.
        # Excluded at the "wav" default so no existing job re-hashes. fdb mode ignores it.
        "storage": "wav",
        # (fdb mode: since 2026-10-14 the output is ALWAYS a packed tree, file_tree_store; that is a run()-side
        # change with no knob, so no hash moves -- see _run_fdb.)
        # Opt-in text-logit probe (knowledge mode, PersonaPlex lib driver only): the first ``max_clips`` clips of
        # this job's shard, and a per-frame dump of the inner-monologue text logits (moshi_family/personaplex/
        # text_logits.py). Excluded at the defaults so no existing job re-hashes.
        "max_clips": None,
        "dump_text_logits": False,
        # served backends: an abnormal websocket close retries the clip (StreamOptions.strict_close); excluded at the
        # old behaviour so no existing job re-hashes (2026-12-03). New served-backend runs pass True.
        "strict_close": False,
    }

    #: The only driver that implements ``--text_logits_out``.
    TEXT_LOGITS_MODULE = "moshi_family.personaplex.offline_inference"

    @classmethod
    def hash(cls, parsed_args):
        # ``extra_inputs`` only records dependencies (paths the offline args name as strings); it never changes what
        # the job computes, so it never enters the hash: converting a raw path into one moves no existing job.
        return super().hash({k: v for k, v in parsed_args.items() if k != "extra_inputs"})

    def __init__(
        self,
        *,
        mode: str,
        venv_python_path: tk.AbstractPath | None = None,
        server=moshi_server,
        file_client=MoshiFileClient,
        ws_url=_ws_url,
        unmute_llm: str | None = None,
        offline_script: str | None = None,
        offline_module: str | None = None,
        offline_extra_args: tuple = (),
        extra_inputs: tuple = (),
        cloud_api: bool = False,
        retrieval_llm: str | None = None,
        lora_weights: tk.Path | None = None,
        lora_config: tk.Path | None = None,
        hf_repo: str | None = None,
        seed: int | None = None,
        code_version: int = 1,
        # --- knowledge mode ---
        in_dir: tk.Path | None = None,
        shard: int | None = None,
        num_shards: int | None = None,
        lead_in_s: float = DEFAULT_LEAD_IN_S,
        capture_s: float = 24.0,
        batch_size: int = 32,
        oracle_dataset: tk.Path | None = None,
        storage: str = "wav",
        max_clips: int | None = None,
        dump_text_logits: bool = False,
        strict_close: bool = False,
        # --- fdb mode ---
        fdb_task: str | None = None,
        asr_venv_python: tk.AbstractPath | None = None,
    ):
        """Arguments as the class docstring and the comments below; most are excluded from the hash at their defaults
        (``__sis_hash_exclude__``). ``offline_extra_args``: driver CLI args, strings or ``tk.Path`` job outputs (never a
        job output as a path string; ``legacy_path_hash``)."""
        assert mode in ("knowledge", "fdb"), mode
        self.mode = mode
        # Interpreter the server/offline driver runs under (None -> the worker's own .venv).
        self.venv_python_path = venv_python_path
        # Pluggable backend: server ctx-mgr + streaming client + handle->url adapter (Moshi default).
        self.server = server
        self.file_client = file_client
        self.ws_url = ws_url
        self.unmute_llm = unmute_llm
        # Offline driver: a script under dorian_koch/ OR a ``python -m <module>`` (moshi_family lib).
        self.offline_script = offline_script
        self.offline_module = offline_module
        # 🔴 A job output in the driver args is its tk.Path, NEVER a path string (str(job.out_x), .get_path(), a literal
        # /…/work/… path): a string records no dependency and its hash moves with the setup root. resolve_args turns
        # Paths into strings at run time. Args declared before 2026-11-30 with a string keep their hash through
        # legacy_path_hash.legacy_str_hashed (frozen sites; never extend). Guard: check_no_raw_job_paths.
        self.offline_extra_args = tuple(offline_extra_args)
        # Legacy (unhashed): job outputs that older ``offline_extra_args`` named as path strings, held so Sisyphus
        # recorded the dependency. Not needed when the arg is the tk.Path itself; kept so pickled jobs still load.
        self.extra_inputs = tuple(extra_inputs)
        # Cloud realtime backend => remote model, no GPU: run as a login-node mini_task.
        self.cloud_api = cloud_api
        # RAG retrieval LLM served (vllm_server) as the offline driver's retrieval backend (MoshiRAG).
        self.retrieval_llm = retrieval_llm
        # Optional fine-tuned overlay (LoRA or PersonaPlex heads); None -> base model.
        self.lora_weights = lora_weights
        self.lora_config = lora_config
        # Override the model HF repo the moshi server loads (e.g. a released RL checkpoint like
        # kyutai/moshika-rl-seamless); None -> the server DEFAULT_REPO (base Moshi). Hashed (excluded
        # at None in __sis_hash_exclude__) so a different repo yields a distinct job.
        self.hf_repo = hf_repo
        # RNG seed forwarded to the moshi server (via the seeded-server wrapper); None -> the
        # server's hardcoded default (42424242). Hashed (excluded at None) so each seed is a
        # distinct replicate job -- used to measure generation seed-sensitivity of the metrics.
        self.seed = seed
        # Hashed code-version knob (see __sis_hash_exclude__); default 1 == current behaviour.
        self.code_version = code_version

        # knowledge-mode inputs
        self.in_dir = in_dir
        self.shard = shard
        self.num_shards = num_shards
        # Feed `lead_in_s` of silence (Moshi greets), the question, then `capture_s` of trailing
        # silence, capturing Moshi's ENTIRE reply (greeting included, nothing trimmed).
        self.lead_in_s = lead_in_s
        self.capture_s = capture_s
        self.batch_size = batch_size
        # KAME oracle source (sampled dataset; None for all other backends).
        self.oracle_dataset = oracle_dataset
        # MoshiRAG (retrieval_llm backend) is a serial per-clip retrieval pump with no batched path
        # (batching would re-introduce the fork's batched-server deadlock). Refuse B>1 at graph-build
        # time so it fails here, not after a wasted GPU allocation. See moshirag/offline_inference.py.
        assert not (self.retrieval_llm is not None and batch_size != 1), (
            f"MoshiRAG (retrieval backend) only supports batch_size=1; got {batch_size}"
        )

        # fdb-mode inputs
        self.fdb_task = fdb_task
        self.asr_venv_python = asr_venv_python
        if mode == "fdb":
            self.fdb_data = tk.Path(
                os.path.join(projects_dir(), "Full-Duplex-Bench", "v1_v1.5", "dataset", "v1.0"),
                hash_overwrite="FullDuplexBench-datasets",
            )

        assert storage in ("wav", "hf"), f"storage must be 'wav' or 'hf', got {storage!r}"
        # Hash only (see __sis_hash_exclude__):
        # every knowledge run packs a clip store, fdb mode a packed tree (_run_fdb).
        self.storage = storage if mode == "knowledge" else "wav"
        self.out_dir = self.output_path("speech_output", directory=True)

        # Text-logit probe. max_clips = the first N clips of THIS job's shard (the driver takes the prefix after
        # sharding), so with the benchmark's own shard/batch/seed a probe reproduces that benchmark's first N
        # replies byte for byte and its logits line up with the scored transcripts.
        assert max_clips is None or (mode == "knowledge" and max_clips > 0), (mode, max_clips)
        self.max_clips = max_clips
        self.dump_text_logits = dump_text_logits
        self.strict_close = strict_close
        # the cloud realtime clients take no strict_close (they would fail every clip on the unknown kwarg)
        assert not (strict_close and cloud_api), "strict_close is for the served backends, not cloud_api ones"
        if dump_text_logits or max_clips is not None:
            assert mode == "knowledge" and offline_module == self.TEXT_LOGITS_MODULE, (
                f"max_clips / dump_text_logits are implemented only by {self.TEXT_LOGITS_MODULE} in knowledge mode"
            )
        if dump_text_logits:
            # float16 [frames, 32000] per clip: ~25 MB for a 30 s knowledge clip -- keep max_clips small.
            assert max_clips is not None and max_clips <= 200, "dump_text_logits needs max_clips <= 200 (~25 MB/clip)"
            self.out_text_logits = self.output_path("text_logits", directory=True)

        # rqmt is NOT part of the Sisyphus hash (it is an instance attribute, not a
        # constructor arg). Callers tune walltime/GPUs per-backend by mutating job.rqmt
        # AFTER construction (see sharded_knowledge_inference / fdb.py), so a resource
        # change never re-hashes the job.
        if mode == "knowledge":
            # one clip at a time (per-clip context, MoshiRAG) took up to 140 min per 500 clips; batched <= 55 min
            self.rqmt = {"gpu": 1, "cpu": 4, "mem": 16, "time": 4 if batch_size == 1 else 2}
        else:
            self.rqmt = {"gpu": 1, "cpu": 2, "mem": 16, "time": 2}

    def tasks(self):
        if self.cloud_api:
            yield Task("run", mini_task=True)  # remote model: no GPU, needs login-node internet
        else:
            yield Task("run", rqmt=self.rqmt)

    # --- BackendInferenceMixin hooks (now trivial: uniform attribute names) ---
    def _server_callable(self):
        return self.server

    def _python_exe(self):
        return self.venv_python_path.get() if self.venv_python_path is not None else None

    # --- Sisyphus observability (manager-side, runtime-only -> no hash change). Knowledge mode
    # only: its scratch holds a flat ``<i>.wav`` per input so one scandir counts progress. FDB writes
    # nested ``<ind>/output.wav`` (and is single-shard/fast), so no progress estimate there. ---
    @staticmethod
    def _count_wavs(d: str) -> int:
        try:
            with os.scandir(d) as it:
                return sum(1 for e in it if e.name.endswith(".wav"))
        except OSError:
            return 0

    def _progress_dir(self) -> str:
        """Where clips are accumulating right now: the scratch ``run`` packs at the end (output/ for a run started
        before 2026-12-06 with storage="wav", which wrote its wavs there)."""
        from sisyphus import global_settings as gs

        scratch = os.path.join(self._sis_path(gs.JOB_WORK_DIR), CLIP_SCRATCH)
        return scratch if os.path.isdir(scratch) else self.out_dir.get_path()

    def _done_clips(self) -> int:
        """Clips written so far: the run's mirrored count (node-local scratch), else the wavs in ``_progress_dir``."""
        from sisyphus import global_settings as gs

        try:
            return int(Path(self._sis_path(gs.JOB_WORK_DIR), CLIP_PROGRESS).read_text())
        except (OSError, ValueError):
            return self._count_wavs(self._progress_dir())

    def _shard_total(self) -> "int | None":
        cached = getattr(self, "_total_cache", 0)
        if cached:
            return cached
        # The input may be either layout, so count through the store rather than globbing wavs.
        in_path = self.in_dir.get_path()
        n = len(open_clips(in_path)) if is_clip_dataset(in_path) else self._count_wavs(in_path)
        if n and self.shard is not None and self.num_shards:
            n = len(range(self.shard, n, self.num_shards))
        if n and getattr(self, "max_clips", None):
            n = min(n, self.max_clips)
        if n:
            self._total_cache = n
        return n or None

    def completed_fraction(self):
        if self.mode != "knowledge":
            return None
        try:
            total = self._shard_total()
            return max(0.0, min(1.0, self._done_clips() / total)) if total else None
        except Exception:
            return None

    def info(self):
        if self.mode != "knowledge":
            return None
        try:
            total = self._shard_total()
            return f"{self._done_clips()}/{total} clips" if total else None
        except Exception:
            return None

    # --- run ---
    def run(self):
        if self.mode == "knowledge":
            self._run_knowledge()
        else:
            self._run_fdb()

    @staticmethod
    def _scratch(name: str) -> Path:
        """Per-job NODE-LOCAL scratch for loose wavs, falling back to the job work dir.

        SLURM sets ``$TMPDIR`` to ``/w0/tmp/slurm_<user>.<jobid>`` -- a 1.5 TB node-local NVMe with
        ~1.4 TB free, created and cleaned per job (measured 2026-09-11, probe job 3984135).

        This exists because ``storage="hf"`` saved inodes at WRITE time and spent them straight back
        at READ time. ``materialise_clips`` unpacks an arrow corpus to one wav per clip for the
        offline drivers, and the same is true of the reply scratch before it is packed; on B6's
        12,000-clip corpus that is ~24,000 project inodes per job. Four evals ran at once on
        2026-09-11, exhausted ``/hpcwork/p0023999``'s inode quota, and stalled the whole graph with
        ``[Errno 122]``. Node-local costs ZERO project inodes and is faster for many small files.

        ⚠ Node-local only works because these jobs are single-node -- the per-GPU fan-out
        puts every worker on the same node. A multi-node job would need shared storage
        and should not use this.

        Falls back to the old job-dir path when ``$TMPDIR`` is unset (login node, mini_task), so
        behaviour off the batch system is unchanged.
        """
        base = os.environ.get("TMPDIR")
        p = Path(base) / name if base and os.path.isdir(base) and _usable_scratch(base) else Path(name).absolute()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _run_knowledge(self):
        """One reply per question clip of this shard, packed into one arrow dataset in output/ (either ``storage``).

        The driver / streaming path still writes loose wavs, but into a scratch dir that is packed and dropped at the
        end, so every offline driver (and its job venv) stays untouched while the durable output costs ~3 inodes
        instead of one per clip. An offline driver's scratch is NODE-LOCAL (``_scratch``): its clips never touch
        /hpcwork before the one packed write, and its count is mirrored into the work dir (``_mirror_progress``). On
        2026-11-26 Lustre handed back finished reply wavs zero-filled or with foreign bytes in place of the RIFF
        header (the BayLing/Lychee suite jobs, at the pack and in FDB's ASR); the offline drivers do not resume, so
        node-local loses nothing. The streaming path keeps its scratch in the work dir (a retry resumes from it)."""
        final_dir = Path(self.out_dir.get())
        offline = self.offline_script is not None or self.offline_module is not None
        out_dir = self._scratch(CLIP_SCRATCH) if offline else Path(CLIP_SCRATCH).absolute()
        if final_dir.is_dir() and any(final_dir.iterdir()) and not is_clip_dataset(final_dir):
            # loose wavs of a storage="wav" run interrupted before 2026-12-06 (that path never resumed): start over
            print(f"[clips] dropping the partial loose-wav output of an earlier attempt in {final_dir}", flush=True)
            shutil.rmtree(final_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        final_dir.mkdir(parents=True, exist_ok=True)

        # Materialise an arrow input to scratch wavs HERE, for every path, rather than expecting the
        # driver to understand arrow. offline_cli.resolve_run can do it for the five moshi_family
        # drivers, but the FORK-era drivers (i6_experiments/.../moshi_offline_inference.py, used by
        # the default MOSHI_BACKEND, and personaplex_offline_inference.py) do not go through it --
        # they glob *.wav directly. Passing them an arrow dir silently yields zero pairs and an empty
        # output, which is how storage_ab_hf failed on 2026-08-02. Doing it at the job makes the
        # input contract driver-agnostic: every driver, fork or lib, always sees a dir of <i>.wav.
        in_path = Path(self.in_dir.get())
        if is_clip_dataset(in_path):
            # NODE-LOCAL (see _scratch): this unpacks one wav per clip, and on B6's 12,000-clip
            # corpus that was ~12,000 PROJECT inodes per job. Four evals doing it at once exhausted
            # /hpcwork/p0023999 on 2026-09-11 and stalled the graph. Nothing counts this dir -- it
            # is pure input staging -- so moving it off Lustre costs no observability.
            # The output scratch of an offline driver is node-local too; the manager sees its count through
            # CLIP_PROGRESS (_mirror_progress), since it cannot list a node-local dir from the login node.
            in_path = self._scratch("clip_input")
            materialise_clips(self.in_dir.get(), in_path)
            print(
                f"[clips] materialised arrow input -> {in_path} ({len(list(in_path.glob('*.wav')))} wavs)", flush=True
            )

        if offline:
            common = {
                "python_exe": self._python_exe(),
                "in_dir": str(in_path),
                "out_dir": str(out_dir),
                "lead_in_s": self.lead_in_s,
                "capture_s": self.capture_s,
                "batch_size": self.batch_size,
                "oracle_dataset": (self.oracle_dataset.get() if self.oracle_dataset is not None else None),
                "driver_args": self._probe_driver_args(),
            }
            # Per-GPU fan-out: the driver's own sharding is strided by clip index
            # (wavs[shard::num_shards]), so worker k of n inside this job's shard is the NESTED
            # stride (shard + k*num_shards, num_shards*n) -- a partition of the job's clips with no
            # driver change. Outputs are index-disjoint wavs in the same scratch dir, packed once.
            # A retrieval-backed backend pins its driver to one card itself, so it stays single.
            plan = self._driver_shards()
            # The prefix semantics of max_clips hold per driver; a GPU fan-out would take N per sub-shard.
            assert len(plan) == 1 or getattr(self, "max_clips", None) is None, "max_clips needs a 1-GPU job"
            stop_mirror = _mirror_progress(out_dir)
            try:
                if len(plan) == 1:
                    shard, num_shards, _env = plan[0]
                    self._offline(shard=shard, num_shards=num_shards, **common)
                else:
                    workers = []
                    for shard, num_shards, env in plan:
                        self._offline(shard=shard, num_shards=num_shards, extra_env=env, collect=workers, **common)
                    # cwd stays the job dir: the drivers' paths are job-relative
                    run_cmds_per_gpu(workers, log_label="offline driver", worker_cwd=False)
            finally:
                stop_mirror()
            self._pack_clips(out_dir, final_dir)
            return
        wav_files = sorted(in_path.glob("*.wav"))
        if self.shard is not None and self.num_shards is not None:
            wav_files = wav_files[self.shard :: self.num_shards]
        items = [(wav, out_dir / wav.name) for wav in wav_files]
        self._stream(
            items,
            opts=StreamOptions(
                lead_in_s=self.lead_in_s,
                capture_s=self.capture_s,
                progress_every=50,
                strict_close=getattr(self, "strict_close", False),  # a job pickled before the knob: False
            ),
        )
        self._pack_clips(out_dir, final_dir)

    def _probe_driver_args(self) -> tuple:
        """``--max_clips`` / ``--text_logits_out`` for the offline driver; () for every existing job."""
        args = ()
        if getattr(self, "max_clips", None) is not None:
            args += ("--max_clips", str(self.max_clips))
        if getattr(self, "dump_text_logits", False):
            args += ("--text_logits_out", self.out_text_logits.get_path())
        return args

    def _pack_clips(self, scratch: Path, final_dir: Path) -> None:
        """Fold the scratch wavs (+ monologue/trace sidecars) into one dataset (exact FLAC rows: ``write_clips``)."""
        clips = open_clips(scratch)
        # Zero clips means the run produced nothing -- almost always an empty/missing input rather
        # than a model that legitimately said nothing for every single prompt. Writing an empty
        # arrow dataset here would put a valid-looking but contentless output into output/, and the
        # failure would then surface downstream (the shard merge blowing up inside pyarrow) far from
        # its cause. Fail here, where the input is still in view: assert non-empty
        # counts at job boundaries rather than best-effort.
        assert len(clips) > 0, (
            f"produced 0 clips from {self.in_dir.get()!r} -- refusing to write an empty dataset to "
            f"{final_dir}. Check that the input clip store is non-empty and that the shard "
            f"({self.shard}/{self.num_shards}) actually covers some of it."
        )
        monologues, traces = {}, {}
        for i in clips:
            mono = clips.sidecar(i, "monologue")
            if mono is not None:
                monologues[i] = mono
            trace = clips.sidecar(i, "trace")
            if trace is not None:
                traces[i] = trace
        # A GENERATOR, not a list comprehension. Each clip is read off disk, handed to arrow and
        # dropped; materialising the list first held the whole shard in RAM and OOM-killed all four
        # B6 evals on 2026-09-11 at the very last step, with inference already finished and paid for.
        write_clips(
            final_dir,
            ((i, *clips[i]) for i in clips),
            monologues=monologues,
            traces=traces,
        )
        print(f"[clips] packed {len(clips)} clips into {final_dir}", flush=True)
        # The engine's per-worker truncation stats (truncation.<first clip>.json) would go with the scratch: sum them.
        parts = [json.loads(p.read_text()) for p in sorted(scratch.glob("truncation.*.json"))]
        if parts:
            total = {k: v for k, v in parts[0].items() if k not in ("clips", "truncated", "truncated_fraction")}
            total["clips"] = sum(p["clips"] for p in parts)
            total["truncated"] = sum(p["truncated"] for p in parts)
            total["truncated_fraction"] = total["truncated"] / total["clips"] if total["clips"] else 0.0
            total["workers"] = len(parts)
            (final_dir / "truncation.json").write_text(json.dumps(total, indent=2))
        collect_eval_perf(scratch, final_dir)
        shutil.rmtree(scratch, ignore_errors=True)

    def _driver_shards(self) -> list:
        """The (shard, num_shards, extra_env) per offline-driver worker this allocation runs.

        One entry -- this job's own Sisyphus shard, no pinning -- unless several GPUs are visible
        and the backend does not need one of them for a retrieval LLM, in which case each visible
        GPU gets a nested strided sub-shard and a CUDA_VISIBLE_DEVICES pin."""
        gpus = visible_gpus()
        if len(gpus) <= 1 or getattr(self, "retrieval_llm", None):
            return [(self.shard, self.num_shards, None)]
        n = len(gpus)
        return [(*nested_shard(self.shard, self.num_shards, k, n), {"CUDA_VISIBLE_DEVICES": gpus[k]}) for k in range(n)]

    def _run_fdb(self):
        """The FDB task's replies (``<item>/output.wav`` + sidecars), scored by the benchmark's ASR, packed as one tree
        dataset in output/. An offline driver builds the tree node-local (``_scratch``), the streaming path in the
        work dir (resumable)."""
        assert os.path.exists(os.path.join(self.fdb_data, "candor_pause_handling/1/pause.json")), (
            f"Dataset not found at {self.fdb_data}"
        )
        files = fdb_files_for_tasks(Path(self.fdb_data.get_path()), [self.fdb_task])
        assert len(files) > 0, f"No files found for task {self.fdb_task} in dataset {self.fdb_data.get_path()}"

        # The benchmark's ASR and evaluators need the nested <item>/output.wav tree, but stored as files it costs ~6
        # inodes per item (306K over 433 jobs, 2026-10-14). So the tree is built in a scratch dir and packed into ONE
        # arrow dataset at the end (file_tree_store: bytes verbatim, every json validated). Readers unpack it with
        # file_tree_store.tree_root; finished outputs from before 2026-10-14 are plain trees and read the same way.
        # The streaming path builds it in the job's work dir (Lustre: a retry resumes from it); an offline driver,
        # which does not resume, builds it NODE-LOCAL (_scratch; why: _run_knowledge).
        final_dir = Path(self.out_dir.get_path())
        offline = self.offline_script is not None or self.offline_module is not None
        out_root = self._scratch("fdb_scratch") if offline else Path("fdb_scratch").absolute()
        if (
            not offline
            and not out_root.exists()
            and final_dir.is_dir()
            and any(final_dir.iterdir())
            and not is_tree_dataset(final_dir)
        ):
            # A run interrupted under the old code left a partial tree in output/: resume from it.
            final_dir.rename(out_root)
            final_dir.mkdir()
        out_root.mkdir(parents=True, exist_ok=True)
        items = [(inp, out_root / str(inp.parent.name) / "output.wav") for _task, inp in files]
        if offline:
            assert self.venv_python_path is not None, "offline FDB needs venv_python_path (the model venv)"
            gpus = visible_gpus()
            if len(gpus) <= 1 or getattr(self, "retrieval_llm", None):
                manifest = write_pair_manifest(items, copy_sidecars=True)
                self._offline(python_exe=self._python_exe(), manifest=manifest)
            else:
                # Per-GPU fan-out: the clip pairs are strided over the visible GPUs,
                # one manifest each, every driver pinned to its card. Output paths are per clip, so
                # the workers never touch the same file; the ASR scoring below runs once over all.
                n = len(gpus)
                workers = []
                for k in range(n):
                    manifest = write_pair_manifest(
                        items[k::n], copy_sidecars=True, name=f"offline_manifest.gpu{k}.json"
                    )
                    self._offline(
                        python_exe=self._python_exe(),
                        manifest=manifest,
                        extra_env={"CUDA_VISIBLE_DEVICES": gpus[k]},
                        collect=workers,
                    )
                run_cmds_per_gpu(workers, log_label="offline FDB driver", worker_cwd=False)
        else:
            self._stream(
                items,
                opts=StreamOptions(
                    resume=True,
                    copy_sidecars=True,
                    length_check=True,
                    retry_sleep_s=1.0,
                    strict_close=getattr(self, "strict_close", False),
                ),
            )

        # Score the generated audio with the benchmark's NeMo ASR (asr.py writes output.json
        # next to each output.wav), in a dedicated CreateVenv (NeMo >=2.2).
        assert self.asr_venv_python is not None, "asr_venv_python is required for scoring"
        # Pin the recipe dir on sys.path so ``moshified_fdb_v1_v15`` (a recipe-root module)
        # imports regardless of the worker's cwd (Sisyphus RecipeFinder is cwd-relative).
        import i6_experiments as _i6e

        _recipe_dir = os.path.dirname(os.path.dirname(_i6e.__file__))
        if _recipe_dir not in sys.path:
            sys.path.insert(0, _recipe_dir)
        import moshified_fdb_v1_v15

        asr_script = os.path.join(os.path.dirname(moshified_fdb_v1_v15.__file__), "get_transcript", "asr.py")
        asr_task = (
            "user_interruption" if FDB_TASK_MAP.get(self.fdb_task, self.fdb_task) == "user_interruption" else "default"
        )
        cmd = [self.asr_venv_python.get(), asr_script, "--root_dir", str(out_root), "--task", asr_task]
        print("[asr]", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=worker_env(offline=False, pythonpath=None), check=True)

        n = pack_tree(out_root, final_dir)
        print(f"[fdb] packed {n} files of {out_root} into {final_dir}", flush=True)
        shutil.rmtree(out_root)
