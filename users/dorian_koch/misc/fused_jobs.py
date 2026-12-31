"""General Sisyphus job merger: run a subgraph of existing ``Job``s sequentially inside one SLURM job.

Usage (decorator or context manager)::

    @fuse_jobs(FuseOptions(label="ckpt_evals", passes=(collapse_sharded_inference,), exclude=(ResultNotify,)))
    def eval_checkpoint(ckpt):
        ...
        return {"kb": grade_job, "sp": spj2_job}

    with fuse_jobs(label="ckpt_evals") as fused:
        ...

Key guarantees:
  * Captures newly created unfinished ``Job``s (leaving finished jobs outside as cached external inputs); a job
    a set-up bundle captured stays in that bundle even once its standalone dir finished
    (``_resumed_members``), so a hand-run standalone dir never changes a bundle's membership or hash.
  * Never patches ``tk.register_output``; redirects newly registered ``tk.sis_graph.targets`` and
    absorbed ``SisPath``s (including ``join_right`` sub-paths) to the single :class:`FusedJobs`.
  * Hashes canonical sub-job identities, executable state (excluding ``rqmt``), tasks, edges, and
    external inputs.
  * Runs slots in affinity-ordered topological order inside isolated ``work/sub/<slot>`` and per-slot
    ``$TMPDIR`` directories, commits atomic ``work/done.<slot>.json`` markers for resume across SLURM
    timeouts (``resumable=True``), isolates failures by branch when ``continue_on_error=True``, and
    enforces runtime-hook lifecycle (``before_slot``, ``set_next_key``, ``after_slot``, ``close_all``
    on any error) so resident servers never leak onto unrelated GPU work.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
import copy
from dataclasses import dataclass, fields as dc_fields, is_dataclass, replace
from functools import wraps
import gc
import importlib
import json
import os
from pathlib import Path as FsPath
import shutil
import signal
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, ClassVar
import uuid

from sisyphus import Job, Task, gs, tk
from sisyphus.hash import short_hash, sis_hash_helper
import sisyphus.job as _sis_job
from sisyphus.job_path import Path as SisPath

__all__ = [
    "CaptureRecord",
    "FuseOptions",
    "FusedJobInterrupted",
    "FusedJobProxy",
    "FusedJobs",
    "FusedJobsError",
    "InternalRef",
    "SubJobSpec",
    "TaskSpec",
    "aggregate_rqmt",
    "collect_paths",
    "disable_fusing",
    "exclude_from_fusion",
    "fuse_existing_jobs",
    "fuse_jobs",
    "job_all_paths",
    "path_key",
]


@dataclass(frozen=True)
class InternalRef:
    """Pointer to an output (or ``join_right`` sub-path) produced by an earlier slot in the same ``FusedJobs``."""

    slot: str
    rel_path: str
    is_dir: bool = False


@dataclass(frozen=True)
class TaskSpec:
    """Serializable description of one Sisyphus ``Task`` inside a :class:`SubJobSpec`."""

    start: str
    args: tuple | None
    mini_task: bool


@dataclass(frozen=True)
class SubJobSpec:
    """Serializable, pickle-safe specification of one absorbed Sisyphus ``Job``."""

    slot: str
    cls_module: str
    cls_name: str
    orig_sis_id: str
    state: dict[str, Any]
    deps: tuple[str, ...]
    outputs: tuple[tuple[str, bool], ...]
    tasks: tuple[TaskSpec, ...]
    resource_key: Any = None
    adoptable: bool = False


@dataclass(frozen=True)
class FuseOptions:
    """Configuration for :func:`fuse_jobs` (single source of truth shared by decorator and context manager)."""

    label: str | None = None
    alias: str | None = None
    passes: tuple[Callable, ...] = ()
    resource_key_fn: Callable[[Job], Any] | None = None
    phase_order_fn: Callable[[Any], Any] | None = None
    runtime_hooks: tuple[Callable, ...] = ()
    exclude: tuple[type, ...] = ()
    include_finished: bool = False
    skip_root_mini_tasks: bool = True
    continue_on_error: bool = True
    adopt_standalone: bool = True
    min_jobs: int = 2
    min_time_h: float = 0.5
    max_time_h: float = 23.0
    rqmt_override: dict | None = None


@dataclass(frozen=True)
class CaptureRecord:
    """The scope that formed a bundle (``_resumed_members``): ``scope`` = every job id the capture saw, finished or
    not; ``captured`` = the ids it took in; ``at`` = when the record was written (``time_ns``; 0 before)."""

    scope: frozenset[str]
    captured: frozenset[str]
    at: int = 0

    def key(self) -> str:
        """File name of this record: the same (scope, captured) always maps to the same file."""
        return short_hash(sis_hash_helper((sorted(self.scope), sorted(self.captured))))

    def to_json(self) -> dict:
        return {"scope": sorted(self.scope), "captured": sorted(self.captured), "at": self.at}

    @classmethod
    def from_json(cls, d: dict) -> CaptureRecord:
        return cls(scope=frozenset(d["scope"]), captured=frozenset(d["captured"]), at=int(d["at"]))


class FusedJobInterrupted(RuntimeError):
    """Raised when ``FusedJobs.run`` stops cleanly on ``SIGTERM`` between sub-jobs."""


class FusedJobsError(RuntimeError):
    """Raised at the end of ``FusedJobs.run`` when one or more sub-jobs failed."""

    def __init__(self, message: str, *, succeeded: list[str], failed: dict[str, str], skipped: dict[str, str]):
        super().__init__(message)
        self.succeeded = succeeded
        self.failed = failed
        self.skipped = skipped


class FusedJobProxy:
    """Lightweight shim around an absorbed ``Job`` whose ``out_*`` attributes resolve to ``FusedJobs`` paths."""

    def __init__(self, orig_job: Job, fused_job: FusedJobs, slot: str, remap_fn: Callable[[Any], Any]):
        object.__setattr__(self, "orig_job", orig_job)
        object.__setattr__(self, "fused_job", fused_job)
        object.__setattr__(self, "slot", slot)
        object.__setattr__(self, "_remap_fn", remap_fn)

    def __getattr__(self, name: str):
        return self._remap_fn(getattr(self.orig_job, name))

    def __repr__(self) -> str:
        return f"FusedJobProxy({type(self.orig_job).__name__}, slot={self.slot!r})"


def _atomic_write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # not mkstemp: its 0600 hides the record from teammates' managers sharing this work dir; "x" keeps the umask's mode
    tmp = os.path.join(os.path.dirname(path), f".tmp_{uuid.uuid4().hex}")
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        os.chmod(tmp, os.stat(os.path.dirname(path)).st_mode & 0o666)  # mkstemp's file is its writer's alone
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def path_key(p: Any) -> tuple[str, str] | None:
    """Return ``(creator_sis_id, rel_path)`` for a job-created ``SisPath``, else ``None``."""
    if isinstance(p, SisPath) and getattr(p, "creator", None) is not None:
        return (p.creator._sis_id(), p.path)
    return None


def _is_user_dataclass(obj: Any) -> bool:
    """Return True for user-defined dataclass instances (excluding internal fusion spec types)."""
    return is_dataclass(obj) and not isinstance(obj, (type, InternalRef, TaskSpec, SubJobSpec, FuseOptions))


def _map_seq(seq: Any, leaf_fn: Callable[[Any], Any], ctor: Callable) -> Any:
    vals = [_map_tree(v, leaf_fn) for v in seq]
    return seq if all(nv is ov for nv, ov in zip(vals, seq)) else ctor(vals)


def _map_tree(obj: Any, leaf_fn: Callable[[Any], Any]) -> Any:
    """Recursively transform container/dataclass trees via ``leaf_fn``, preserving identity when unchanged."""
    if isinstance(obj, dict):
        items = [(_map_tree(k, leaf_fn), _map_tree(v, leaf_fn)) for k, v in obj.items()]
        return obj if all(nk is ok and nv is ov for (nk, nv), (ok, ov) in zip(items, obj.items())) else dict(items)
    if isinstance(obj, list):
        return _map_seq(obj, leaf_fn, list)
    if isinstance(obj, tuple):
        ctor = (lambda vs: type(obj)(*vs)) if hasattr(obj, "_fields") else tuple
        return _map_seq(obj, leaf_fn, ctor)
    if isinstance(obj, set):
        return _map_seq(obj, leaf_fn, set)
    if isinstance(obj, frozenset):
        return _map_seq(obj, leaf_fn, frozenset)
    if _is_user_dataclass(obj):
        updates: dict[str, Any] = {}
        for f in dc_fields(obj):
            cur = getattr(obj, f.name)
            nxt = _map_tree(cur, leaf_fn)
            if nxt is not cur:
                assert f.init, f"FusedJobs cannot remap init=False dataclass field {type(obj).__name__}.{f.name}"
                updates[f.name] = nxt
        return replace(obj, **updates) if updates else obj
    return leaf_fn(obj)


def collect_paths(obj: Any, out: list[SisPath]) -> None:
    """Append every ``SisPath`` reachable in container/dataclass tree ``obj`` without constructing copies."""
    if isinstance(obj, SisPath):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            collect_paths(k, out)
            collect_paths(v, out)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            collect_paths(v, out)
    elif _is_user_dataclass(obj):
        for f in dc_fields(obj):
            collect_paths(getattr(obj, f.name), out)


def job_all_paths(job: Job) -> list[SisPath]:
    """Return every ``SisPath`` referenced by ``job``'s public attributes and ``_sis_inputs``."""
    found: list[SisPath] = []
    for k, v in job.__dict__.items():
        if k.startswith("_sis_") or k == "current_block":
            continue
        collect_paths(v, found)
    found.extend(p for p in getattr(job, "_sis_inputs", ()) if isinstance(p, SisPath))
    return found


def _rebind_job_attrs(job: Job, leaf_fn: Callable[[Any], Any]) -> None:
    """Apply ``leaf_fn`` across all non-internal attributes of ``job``."""
    for attr, val in list(job.__dict__.items()):
        if attr.startswith("_sis_"):
            continue
        new_val = _map_tree(val, leaf_fn)
        if new_val is not val:
            setattr(job, attr, new_val)


def _extract_job_tasks(job: Job) -> list[TaskSpec]:
    """Capture a job's ``tasks()`` plan as :class:`TaskSpec` records."""
    out: list[TaskSpec] = []
    for t in job.tasks():
        args = getattr(t, "_args", None)
        out.append(
            TaskSpec(
                start=t._start,
                args=tuple(args) if args is not None else None,
                mini_task=bool(getattr(t, "mini_task", False)),
            )
        )
    return out


def aggregate_rqmt(
    jobs: list[Job],
    *,
    min_time_h: float = 0.5,
    max_time_h: float = 23.0,
    rqmt_override: dict | None = None,
) -> dict:
    """Aggregate SLURM requirements across fused jobs: max GPU/CPU/mem/gpu_mem_gb, sum of times."""
    gpu, cpu, mem, gpu_mem_gb, total_time = 0, 1, 4.0, 0, 0.0
    requires: set[str] = set()
    all_mini = True
    for j in jobs:
        for t in j.tasks():
            is_mini = bool(getattr(t, "mini_task", False))
            all_mini = all_mini and is_mini
            r = getattr(t, "_rqmt", None)
            if not isinstance(r, dict):
                continue
            gpu = max(gpu, int(r.get("gpu", 0) or 0))
            cpu = max(cpu, int(r.get("cpu", 1) or 1))
            mem = max(mem, float(r.get("mem", 4) or 4))
            gpu_mem_gb = max(gpu_mem_gb, int(r.get("gpu_mem_gb", 0) or 0))
            if not is_mini:
                task_args = getattr(t, "_args", None)
                n_calls = len(task_args) if isinstance(task_args, (list, tuple)) and task_args else 1
                total_time += float(r.get("time", 0.25) or 0.25) * n_calls
            requires.update(str(req) for req in (r.get("requires", ()) or ()))
    if all_mini:
        rqmt: dict[str, Any] = {"cpu": cpu, "mem": mem, "time": min_time_h, "_mini_only": True}
    else:
        time_h = round(min(max_time_h, max(min_time_h, total_time)), 2)
        rqmt = {"cpu": cpu, "mem": mem, "time": time_h}
        if gpu > 0:
            rqmt["gpu"] = gpu
        if gpu_mem_gb > 0:
            rqmt["gpu_mem_gb"] = gpu_mem_gb
        if requires:
            rqmt["requires"] = sorted(requires)
    return {**rqmt, **rqmt_override} if rqmt_override else rqmt


def _default_phase_order(resource_key: Any) -> tuple:
    """Domain-agnostic phase tie-breaker: jobs tagged ``('cpu', ...)`` first to unblock GPU work."""
    if not resource_key:
        return (1, ())
    if isinstance(resource_key, tuple) and resource_key[0] == "cpu":
        return (0, ())
    return (1, tuple(str(x) for x in resource_key) if isinstance(resource_key, tuple) else (str(resource_key),))


def _cuda_barrier() -> bool:
    """Free Python/CUDA cache between sub-jobs. Returns False if the main CUDA context is poisoned."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return True
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[fused] CUDA context poisoned after error: {exc}", flush=True)
        return False
    return True


def _ensure_import_paths() -> None:
    """Anchor relative ``gs.IMPORT_PATHS`` entries to ``gs.BASE_DIR`` on ``sys.path``.

    Sisyphus's ``RecipeFinder`` resolves relative ``IMPORT_PATHS`` (e.g. ``"recipe/"``) against
    ``os.getcwd()``. Because ``Task.run`` chdirs into ``work/`` before ``FusedJobs.run()`` imports
    sub-job modules, top-level packages under ``recipe/`` (such as ``speech_llm``) fail to import
    unless the anchored directories are on ``sys.path``.
    """
    base = getattr(gs, "BASE_DIR", None)
    if not base:
        return
    for load_path in getattr(gs, "IMPORT_PATHS", ()):
        if load_path.endswith(os.sep):
            target = os.path.normpath(os.path.join(base, load_path.rstrip(os.sep)))
        else:
            parent = os.path.dirname(load_path)
            target = os.path.normpath(os.path.join(base, parent)) if parent else os.path.normpath(base)
        if os.path.isdir(target) and target not in sys.path:
            sys.path.append(target)


def _reconstruct_subjob(
    spec: SubJobSpec,
    *,
    sub_work: str,
    sub_out: str,
    resolver: Callable[[InternalRef], SisPath],
) -> Job:
    """Instantiate an isolated sub-job whose ``_sis_path`` points at ``sub_work`` / ``sub_out``."""
    _ensure_import_paths()
    mod = importlib.import_module(spec.cls_module)
    cls = getattr(mod, spec.cls_name)
    obj = object.__new__(cls)
    hydrated = _map_tree(spec.state, lambda v: resolver(v) if isinstance(v, InternalRef) else v)
    # Deep-copy mutable slot state (preserving intra-slot aliases and init=False dataclass fields via copy.deepcopy)
    # while keeping SisPath instances identical via memo so slot mutations never leak into sibling slots or spec.state.
    sis_paths: list[SisPath] = []
    collect_paths(hydrated, sis_paths)
    obj.__dict__.update(copy.deepcopy(hydrated, {id(p): p for p in sis_paths}))
    obj._sis_id_cache = spec.orig_sis_id
    obj._sis_tags = set()
    obj._sis_outputs = {}
    obj._sis_output_dirs = set()
    obj._sis_inputs = set()

    def _shimmed_sis_path(path_type=None, task_id=None, abspath=False):
        if path_type == gs.JOB_OUTPUT:
            base = sub_out
        elif path_type in (None, gs.JOB_WORK_DIR):
            base = sub_work
        else:
            base = path_type if os.path.isabs(path_type) else os.path.join(sub_work, path_type)
        if task_id is not None:
            base = f"{base}.{task_id}"
        return os.path.abspath(base) if abspath else base

    obj._sis_path = _shimmed_sis_path
    return obj


def _invoke_task(inner: Job, task_spec: TaskSpec, resolver: Callable[[InternalRef], SisPath]) -> None:
    """Invoke a captured ``TaskSpec`` on ``inner``, hydrating any ``InternalRef`` in ``task_spec.args``."""
    fn = getattr(inner, task_spec.start)
    if task_spec.args is None:
        fn()
        return
    hydrated_args = _map_tree(task_spec.args, lambda v: resolver(v) if isinstance(v, InternalRef) else v)
    for item in hydrated_args:
        if isinstance(item, (list, tuple)):
            fn(*item)
        else:
            fn(item)


def _propagate_skips(
    pending: list[str],
    spec_by_slot: dict[str, SubJobSpec],
    failed_slots: dict[str, str],
    skipped_slots: dict[str, str],
) -> None:
    """Mark every pending slot whose upstream dependency failed/skipped as skipped."""
    progressed = True
    while progressed:
        progressed = False
        for slot in list(pending):
            bad = [d for d in spec_by_slot[slot].deps if d in failed_slots or d in skipped_slots]
            if bad:
                skipped_slots[slot] = bad[0]
                pending.remove(slot)
                progressed = True
                print(f"[fused][skip] {slot} (upstream failed: {bad[0]})", flush=True)


def _pick_next_slot(
    ready: list[str],
    spec_by_slot: dict[str, SubJobSpec],
    idx_by_slot: dict[str, int],
    last_rk: Any,
    phase_order_fn: Callable[[Any], Any],
) -> str:
    """Pick the next ready slot: prefer matching ``last_rk`` for server reuse, else phase order then index."""

    def _key(slot: str):
        rk = spec_by_slot[slot].resource_key
        same = 0 if (last_rk is not None and rk == last_rk) else 1
        return (same, phase_order_fn(rk), idx_by_slot[slot])

    return min(ready, key=_key)


def _peek_next_resource_key(
    current_slot: str,
    pending: list[str],
    done_slots: set[str],
    spec_by_slot: dict[str, SubJobSpec],
    idx_by_slot: dict[str, int],
    current_rk: Any,
    phase_order_fn: Callable[[Any], Any],
) -> Any:
    """Predict the resource key of the *immediately next* slot that will run after ``current_slot`` finishes."""
    if not pending:
        return None
    next_done = done_slots | {current_slot}
    next_ready = [s for s in pending if all(d in next_done for d in spec_by_slot[s].deps)]
    if not next_ready:
        return None
    nxt = _pick_next_slot(next_ready, spec_by_slot, idx_by_slot, current_rk, phase_order_fn)
    return spec_by_slot[nxt].resource_key


class FusedJobs(Job):
    """Execute a captured DAG of Sisyphus ``Job`` specs sequentially inside one allocation."""

    __sis_hash_exclude__: ClassVar[dict] = {
        "rqmt": None,
        "label": None,
        "continue_on_error": True,
        "runtime_hooks": (),
        "phase_order_fn": None,
        "adopt_standalone": True,
        "capture": None,
    }

    @classmethod
    def hash(cls, parsed_args):
        """Hash canonical sub-job identities, executable state (minus ``rqmt``), tasks, edges, and external inputs."""
        canon_specs = [
            (
                s.slot,
                s.cls_module,
                s.cls_name,
                s.orig_sis_id,
                s.deps,
                s.outputs,
                tuple((t.start, t.args, t.mini_task) for t in s.tasks),
                {k: v for k, v in s.state.items() if k != "rqmt"},
                *(("non_adoptable",) if not s.adoptable else ()),
            )
            for s in parsed_args["specs"]
        ]
        return short_hash(sis_hash_helper({"specs": canon_specs, "external_inputs": parsed_args["external_inputs"]}))

    def __init__(
        self,
        *,
        specs: list[SubJobSpec] | tuple[SubJobSpec, ...],
        external_inputs: tuple[SisPath, ...],
        rqmt: dict,
        label: str | None = None,
        continue_on_error: bool = True,
        runtime_hooks: tuple[Callable, ...] = (),
        phase_order_fn: Callable[[Any], Any] | None = None,
        adopt_standalone: bool = True,
        capture: CaptureRecord | None = None,
    ):
        """:param capture: the scope that formed this bundle (not hashed; one load never forms a bundle from two
            scopes, guarded), recorded when its dir is set up (``_record_members``)"""
        self.specs: tuple[SubJobSpec, ...] = tuple(specs)
        self.external_inputs = external_inputs
        self.rqmt = dict(rqmt)
        self.label = label
        self.continue_on_error = continue_on_error
        self.runtime_hooks = tuple(runtime_hooks)
        self.phase_order_fn = phase_order_fn
        self.adopt_standalone = adopt_standalone
        self.capture = capture

        self._slot_outputs: dict[tuple[str, str], SisPath] = {}
        for spec in self.specs:
            for rel_path, is_dir in spec.outputs:
                self._slot_outputs[(spec.slot, rel_path)] = self.output_path(
                    f"sub/{spec.slot}/{rel_path}", directory=is_dir
                )
        self.out_timings = self.output_path("fused_timings.json")

    @classmethod
    def _spec_and_rel_for(cls, path: SisPath) -> tuple[SubJobSpec, str] | None:
        creator = getattr(path, "creator", None)
        if not isinstance(creator, cls):
            return None
        parts = str(getattr(path, "path", "")).split("/", 2)
        if len(parts) == 3 and parts[0] == "sub":
            for spec in creator.specs:
                if spec.slot == parts[1]:
                    return spec, parts[2]
        return None

    def source_class_for(self, path: SisPath) -> str | None:
        """Return the original inner Job class name for ``path`` (used by ``result_notify``)."""
        found = self._spec_and_rel_for(path)
        return found[0].cls_name if found is not None else None

    @classmethod
    def source_id_for(cls, path: SisPath) -> tuple[str, str] | None:
        """Return ``(orig_sis_id, rel_path)`` if ``path`` belongs to a :class:`FusedJobs`, else ``None``."""
        found = cls._spec_and_rel_for(path)
        return (found[0].orig_sis_id, found[1]) if found is not None else None

    @classmethod
    def source_job_for(cls, path: SisPath) -> tuple[Job, str] | None:
        """Return ``(absorbed job, rel_path)`` if ``path`` belongs to a :class:`FusedJobs`, else ``None``."""
        found = cls.source_id_for(path)
        return (_sis_job.created_jobs[found[0]], found[1]) if found is not None else None

    @classmethod
    def find_fused_consumer(cls, cls_name: str, in_paths: list[SisPath], out_rel: str) -> SisPath | None:
        """Find an already-fused ``cls_name`` slot consuming ``in_paths`` (supports mixed standalone + fused inputs).

        Handles both all-fused inputs and partial-finish inputs (e.g. shard 0 finished standalone while shard 1
        and ``MergeMoshiOutputsViaSymlinks`` were absorbed into one ``FusedJobs``).
        """
        fused_creators = {
            getattr(p, "creator", None) for p in in_paths if isinstance(getattr(p, "creator", None), cls)
        }
        if len(fused_creators) != 1:
            return None
        fused = next(iter(fused_creators))
        fused_slots: set[str] = set()
        ext_keys: set[tuple[str, str]] = set()
        for p in in_paths:
            if getattr(p, "creator", None) is fused:
                found = cls._spec_and_rel_for(p)
                if found is None:
                    return None
                fused_slots.add(found[0].slot)
            else:
                pk = path_key(p)
                if pk is None:
                    return None
                ext_keys.add(pk)
        want_deps = tuple(sorted(fused_slots))
        for spec in fused.specs:
            if spec.cls_name != cls_name or spec.deps != want_deps:
                continue
            spec_ext_paths: list[SisPath] = []
            collect_paths(spec.state, spec_ext_paths)
            spec_ext_keys = {k for sp in spec_ext_paths if (k := path_key(sp)) is not None}
            if ext_keys == spec_ext_keys:
                return fused.output_for(spec.slot, out_rel)
        return None

    def output_for(self, slot: str, rel_path: str) -> SisPath:
        if (slot, rel_path) in self._slot_outputs:
            return self._slot_outputs[(slot, rel_path)]
        return SisPath(f"sub/{slot}/{rel_path}", creator=self)

    def slot_outputs(self, slot: str) -> dict[str, SisPath]:
        return {rel: p for (s, rel), p in self._slot_outputs.items() if s == slot}

    def tasks(self):
        if self.rqmt.get("_mini_only"):
            yield Task("run", mini_task=True)
        else:
            rqmt = {k: v for k, v in self.rqmt.items() if not k.startswith("_")}
            yield Task("run", rqmt=rqmt, resumable=True)

    def completed_fraction(self) -> float | None:
        if not self.specs:
            return None
        work_dir = self._sis_path(gs.JOB_WORK_DIR, abspath=True)
        if not os.path.isdir(work_dir):
            return 0.0
        done = sum(1 for s in self.specs if os.path.isfile(os.path.join(work_dir, f"done.{s.slot}.json")))
        return done / len(self.specs)

    def _record_members(self) -> None:
        """Write this bundle's capture record and its members' markers (``_resumed_members``): its jobs then stay in it
        even if their standalone dirs finish (the slots adopt them). Idempotent; a failure only loses that
        protection, never the setup."""
        cap = self.capture
        if cap is None:
            return
        try:
            path = os.path.join(_capture_dir(self._sis_id()), f"{cap.key()}.json")
            if not os.path.exists(path):
                _atomic_write_json(path, replace(cap, at=time.time_ns()).to_json())
            for jid in sorted(cap.captured):
                if self._sis_id() not in _read_lines(_member_marker(jid)):
                    with open(_member_marker(jid), "a", encoding="utf-8") as f:
                        f.write(self._sis_id() + "\n")
        except OSError as exc:
            print(f"[fused] could not record members of {self._sis_id()}: {exc}", flush=True)

    def _sis_setup_directory(self, force=False):
        super()._sis_setup_directory(force=force)
        self._record_members()

    def _done_marker(self, slot: str) -> str:
        return os.path.join(self._sis_path(gs.JOB_WORK_DIR, abspath=True), f"done.{slot}.json")

    def _fail_marker(self, slot: str) -> str:
        return os.path.join(self._sis_path(gs.JOB_WORK_DIR, abspath=True), f"failed.{slot}.txt")

    def _status_path(self) -> str:
        return os.path.join(self._sis_path(gs.JOB_WORK_DIR, abspath=True), "fused_status.json")

    def _slot_outputs_exist(self, spec: SubJobSpec) -> bool:
        for rel_path, is_dir in spec.outputs:
            p = self.output_for(spec.slot, rel_path).get_path()
            if (is_dir and not os.path.isdir(p)) or (not is_dir and not os.path.exists(p)):
                return False
        return True

    def _try_adopt_standalone(self, spec: SubJobSpec) -> bool:
        """If the original standalone work dir already finished on disk, symlink its outputs into this slot."""
        if not (self.adopt_standalone and spec.adoptable):
            return False
        orig_root = os.path.join(gs.BASE_DIR, gs.WORK_DIR, spec.orig_sis_id)
        finished = os.path.exists(os.path.join(orig_root, "finished")) or os.path.isfile(
            os.path.join(orig_root, "finished.tar.gz")
        )
        orig_out = os.path.join(orig_root, gs.JOB_OUTPUT)
        if not (finished and os.path.isdir(orig_out)):
            return False
        for rel_path, is_dir in spec.outputs:
            src = os.path.join(orig_out, rel_path)
            if (is_dir and not os.path.isdir(src)) or (not is_dir and not os.path.exists(src)):
                return False
        sub_out = os.path.join(self._sis_path(gs.JOB_OUTPUT, abspath=True), "sub", spec.slot)
        if os.path.exists(sub_out):
            shutil.rmtree(sub_out)
        os.makedirs(sub_out, exist_ok=True)
        for rel_path, _ in spec.outputs:
            dst = os.path.join(sub_out, rel_path)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.abspath(os.path.join(orig_out, rel_path)), dst)
        return True

    def _scan_resumable_slots(self) -> tuple[set[str], dict[str, dict]]:
        """Populate already-done slots from ``done.<slot>.json`` markers or finished standalone dirs."""
        done_slots: set[str] = set()
        timings: dict[str, dict] = {}
        for spec in self.specs:
            marker = self._done_marker(spec.slot)
            if os.path.isfile(marker):
                if self._slot_outputs_exist(spec):
                    try:
                        info = json.loads(FsPath(marker).read_text(encoding="utf-8"))
                    except Exception:
                        info = {}
                    done_slots.add(spec.slot)
                    timings[spec.slot] = {
                        "cls": spec.cls_name,
                        "elapsed_s": info.get("elapsed_s", 0.0),
                        "resumed": True,
                    }
                    print(f"[fused][resume] skip {spec.slot} ({spec.cls_name}, cached)", flush=True)
                    continue
                os.unlink(marker)
            if self._try_adopt_standalone(spec):
                done_slots.add(spec.slot)
                timings[spec.slot] = {"cls": spec.cls_name, "elapsed_s": 0.0, "adopted": True}
                _atomic_write_json(
                    marker,
                    {
                        "slot": spec.slot,
                        "orig_sis_id": spec.orig_sis_id,
                        "cls": spec.cls_name,
                        "elapsed_s": 0.0,
                        "adopted": True,
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )
                print(f"[fused][adopt] linked finished standalone {spec.slot} ({spec.orig_sis_id})", flush=True)
        return done_slots, timings

    def _prepare_slot_dirs(self, spec: SubJobSpec) -> tuple[str, str]:
        """Keep ``work/sub/<slot>`` across retries (intra-slot resume), reset partial ``output/sub/<slot>``."""
        sub_work = os.path.join(self._sis_path(gs.JOB_WORK_DIR, abspath=True), "sub", spec.slot)
        sub_out = os.path.join(self._sis_path(gs.JOB_OUTPUT, abspath=True), "sub", spec.slot)
        os.makedirs(sub_work, exist_ok=True)
        if os.path.exists(sub_out):
            shutil.rmtree(sub_out)
        os.makedirs(sub_out, exist_ok=True)
        for rel_path, is_dir in spec.outputs:
            full = os.path.join(sub_out, rel_path)
            os.makedirs(full if is_dir else os.path.dirname(full), exist_ok=True)
        return sub_work, sub_out

    def _run_slot(self, spec: SubJobSpec, resolver: Callable[[InternalRef], SisPath]) -> float:
        """Execute one sub-job slot inside isolated ``work/sub/<slot>`` and per-slot ``$TMPDIR``."""
        t0 = time.monotonic()
        sub_work, sub_out = self._prepare_slot_dirs(spec)
        orig_cwd = os.getcwd()
        orig_env = os.environ.copy()
        orig_tmpdir = orig_env.get("TMPDIR")
        slot_tmpdir = None
        if orig_tmpdir and os.path.isdir(orig_tmpdir):
            # mkdtemp: a fixed name would collide with the same slot of another FusedJobs sharing this $TMPDIR
            slot_tmpdir = tempfile.mkdtemp(prefix=f"fused_{spec.slot}.", dir=orig_tmpdir)
            os.environ["TMPDIR"] = slot_tmpdir
        try:
            inner = _reconstruct_subjob(spec, sub_work=sub_work, sub_out=sub_out, resolver=resolver)
            os.chdir(sub_work)
            for task_spec in spec.tasks:
                _invoke_task(inner, task_spec, resolver)
            if not self._slot_outputs_exist(spec):
                missing = [
                    rel for rel, _ in spec.outputs if not os.path.exists(self.output_for(spec.slot, rel).get_path())
                ]
                raise RuntimeError(f"{spec.cls_name} ({spec.slot}) missing outputs: {missing}")
        finally:
            os.chdir(orig_cwd)
            os.environ.clear()
            os.environ.update(orig_env)
            if slot_tmpdir and os.path.isdir(slot_tmpdir):
                shutil.rmtree(slot_tmpdir, ignore_errors=True)
        return time.monotonic() - t0

    def _record_status(
        self,
        *,
        done_slots: set[str],
        failed_slots: dict[str, str],
        skipped_slots: dict[str, str],
        timings: dict[str, dict],
    ) -> None:
        _atomic_write_json(
            self._status_path(),
            {
                "label": self.label,
                "total": len(self.specs),
                "done": sorted(done_slots),
                "failed": failed_slots,
                "skipped": skipped_slots,
                "timings": timings,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )

    def _notify_hooks(self, hooks: list, method: str, *args) -> None:
        for hook in hooks:
            fn = getattr(hook, method, None)
            if callable(fn):
                fn(*args)

    def _execute_ready_loop(
        self,
        *,
        done_slots: set[str],
        failed_slots: dict[str, str],
        skipped_slots: dict[str, str],
        timings: dict[str, dict],
        stop_flag: list[bool],
    ) -> tuple[list[str], bool]:
        """Run pending slots in affinity-ordered topological order with branch-isolated error handling."""
        total = len(self.specs)
        spec_by_slot = {s.slot: s for s in self.specs}
        idx_by_slot = {s.slot: i for i, s in enumerate(self.specs)}
        pending = [s.slot for s in self.specs if s.slot not in done_slots]
        phase_fn = self.phase_order_fn or _default_phase_order
        last_rk: Any = None
        cuda_ok = True

        def _resolver(ref: InternalRef) -> SisPath:
            return self.output_for(ref.slot, ref.rel_path)

        with ExitStack() as stack:
            active_hooks = [stack.enter_context(h()) for h in self.runtime_hooks]
            while pending and not stop_flag[0]:
                _propagate_skips(pending, spec_by_slot, failed_slots, skipped_slots)
                ready = [s for s in pending if all(d in done_slots for d in spec_by_slot[s].deps)]
                if not ready:
                    break
                slot = _pick_next_slot(ready, spec_by_slot, idx_by_slot, last_rk, phase_fn)
                spec = spec_by_slot[slot]
                pending.remove(slot)
                rk = spec.resource_key

                # Enforce server teardown BEFORE any incompatible slot runs, and pass lookahead key
                self._notify_hooks(active_hooks, "before_slot", rk)
                next_rk = _peek_next_resource_key(slot, pending, done_slots, spec_by_slot, idx_by_slot, rk, phase_fn)
                self._notify_hooks(active_hooks, "set_next_key", next_rk)

                fail_file = self._fail_marker(slot)
                if os.path.isfile(fail_file):
                    os.unlink(fail_file)

                step_num = len(done_slots) + len(failed_slots) + len(skipped_slots) + 1
                print(f"=== [fused {step_num}/{total}] START {slot} ({spec.cls_name}, rk={rk}) ===", flush=True)
                try:
                    elapsed = self._run_slot(spec, _resolver)
                except Exception as exc:
                    # Always tear down any retained servers immediately on failure (predicted next slot may be invalid)
                    self._notify_hooks(active_hooks, "close_all")
                    tb = traceback.format_exc()
                    FsPath(fail_file).parent.mkdir(parents=True, exist_ok=True)
                    FsPath(fail_file).write_text(
                        f"slot: {slot}\norig_sis_id: {spec.orig_sis_id}\nerror: {exc!r}\n\n{tb}",
                        encoding="utf-8",
                    )
                    failed_slots[slot] = f"{type(exc).__name__}: {exc}"
                    timings[slot] = {"cls": spec.cls_name, "failed": True, "error": failed_slots[slot]}
                    print(f"=== [fused] FAILED {slot}: {failed_slots[slot]} ===\n{tb}", flush=True)
                    self._record_status(
                        done_slots=done_slots, failed_slots=failed_slots, skipped_slots=skipped_slots, timings=timings
                    )
                    cuda_ok = _cuda_barrier()
                    if not self.continue_on_error or not cuda_ok:
                        break
                    continue

                done_slots.add(slot)
                last_rk = rk
                timings[slot] = {"cls": spec.cls_name, "elapsed_s": round(elapsed, 2)}
                _atomic_write_json(
                    self._done_marker(slot),
                    {
                        "slot": slot,
                        "orig_sis_id": spec.orig_sis_id,
                        "cls": spec.cls_name,
                        "elapsed_s": round(elapsed, 2),
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )
                self._record_status(
                    done_slots=done_slots, failed_slots=failed_slots, skipped_slots=skipped_slots, timings=timings
                )
                print(f"=== [fused {len(done_slots)}/{total}] DONE {slot} in {elapsed:.1f}s ===", flush=True)
                cuda_ok = _cuda_barrier()
                if not cuda_ok:
                    self._notify_hooks(active_hooks, "close_all")
                    break
        return pending, cuda_ok

    def run(self):
        total = len(self.specs)
        stop_flag = [False]

        def _on_sigterm(_signum, _frame):
            stop_flag[0] = True
            print("[fused] SIGTERM received; stopping cleanly after current boundary", flush=True)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)
        print(f"[fused] starting {self.label or self._sis_id()} ({total} slots)", flush=True)

        done_slots, timings = self._scan_resumable_slots()
        failed_slots: dict[str, str] = {}
        skipped_slots: dict[str, str] = {}
        self._record_status(
            done_slots=done_slots, failed_slots=failed_slots, skipped_slots=skipped_slots, timings=timings
        )

        try:
            pending, cuda_ok = self._execute_ready_loop(
                done_slots=done_slots,
                failed_slots=failed_slots,
                skipped_slots=skipped_slots,
                timings=timings,
                stop_flag=stop_flag,
            )
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)

        self._record_status(
            done_slots=done_slots, failed_slots=failed_slots, skipped_slots=skipped_slots, timings=timings
        )
        if stop_flag[0]:
            raise FusedJobInterrupted(
                f"FusedJobs interrupted by SIGTERM ({len(done_slots)}/{total} done, safe to resume)"
            )
        if failed_slots:
            summary = (
                f"FusedJobs {self.label or self._sis_id()}: "
                f"{len(done_slots)}/{total} done (cached for resume), "
                f"{len(failed_slots)} failed ({list(failed_slots)}), "
                f"{len(skipped_slots)} skipped ({list(skipped_slots)}). "
                "See work/failed.<slot>.txt for tracebacks."
            )
            raise FusedJobsError(summary, succeeded=sorted(done_slots), failed=failed_slots, skipped=skipped_slots)
        if pending or not cuda_ok:
            raise RuntimeError(f"FusedJobs stopped with {len(pending)} unfinished slots: {pending}")

        _atomic_write_json(
            self.out_timings.get_path(),
            {
                "label": self.label,
                "total_slots": total,
                "timings": timings,
                "total_elapsed_s": round(sum(t.get("elapsed_s", 0.0) for t in timings.values()), 2),
            },
        )


def _topo_sort_jobs(
    jobs: list[Job],
    resolve_alias: Callable[[SisPath], SisPath] | None = None,
) -> tuple[list[Job], dict[str, set[str]]]:
    """Return jobs in deterministic topological order + internal dependency map (jid -> upstream jids)."""
    by_id = {j._sis_id(): j for j in jobs}
    order_hint = {j._sis_id(): i for i, j in enumerate(jobs)}
    deps: dict[str, set[str]] = {jid: set() for jid in by_id}
    rdeps: dict[str, set[str]] = defaultdict(set)
    for jid, j in by_id.items():
        for p in job_all_paths(j):
            p_res = resolve_alias(p) if resolve_alias is not None else p
            cr = getattr(p_res, "creator", None)
            if cr is not None:
                cid = cr._sis_id()
                if cid in by_id and cid != jid:
                    deps[jid].add(cid)
                    rdeps[cid].add(jid)

    indeg = {jid: len(d) for jid, d in deps.items()}
    ready = sorted([jid for jid, deg in indeg.items() if deg == 0], key=lambda x: order_hint[x])
    ordered: list[Job] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(by_id[cur])
        for nxt in sorted(rdeps[cur], key=lambda x: order_hint[x]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=lambda x: order_hint[x])
    assert len(ordered) == len(jobs), f"Cycle detected in fused jobs: {set(by_id) - {j._sis_id() for j in ordered}}"
    return ordered, deps


def _is_mini_only_job(job: Job) -> bool:
    """Return True iff every task declared by ``job`` is a login-node ``mini_task``."""
    tasks = list(job.tasks())
    return bool(tasks) and all(getattr(t, "mini_task", False) for t in tasks)


def _peel_root_mini_tasks(
    ordered: list[Job],
    deps_by_id: dict[str, set[str]],
) -> tuple[list[Job], dict[str, set[str]]]:
    """Iteratively peel root ``mini_task``-only jobs when at least one non-mini job is present.

    Root ``mini_task``s (e.g. ``ResolveOverlayCheckpoint``, ~1 s on login node) are often shared across
    sibling ``fuse_jobs`` scopes; absorbing one into the first ``FusedJobs`` mutates its output ``Path``
    and serializes every later ``FusedJobs`` behind the first. Leaving root ``mini_task``s outside keeps
    them fast and shared while non-root ``mini_task``s (with internal GPU deps) stay fused inside.
    """
    if all(_is_mini_only_job(j) for j in ordered):
        return ordered, deps_by_id
    remaining = {j._sis_id(): j for j in ordered}
    deps = {jid: set(d) for jid, d in deps_by_id.items()}
    while True:
        roots = [jid for jid, j in remaining.items() if not deps[jid] and _is_mini_only_job(j)]
        if not roots:
            break
        for jid in roots:
            del remaining[jid]
            del deps[jid]
        for d in deps.values():
            d.difference_update(roots)
    return [j for j in ordered if j._sis_id() in remaining], deps


def _members_dir() -> str:
    """``work/.fused_members``: ``<job id>`` files list the set-up bundles that captured the job, one id per line;
    ``captures/<bundle id>/<key>`` holds one capture record (``FusedJobs.capture``, ``CaptureRecord.to_json``) per
    scope that formed the bundle, ``key`` = ``CaptureRecord.key``: written once, atomically, never read-modify-written,
    so concurrent config loads (manager, steward reviews) never lose each other's records."""
    return os.path.join(gs.BASE_DIR, gs.WORK_DIR, ".fused_members")


def _member_marker(jid: str) -> str:
    return os.path.join(_members_dir(), jid.replace("/", "_"))


def _capture_dir(bundle_id: str) -> str:
    return os.path.join(_members_dir(), "captures", bundle_id.replace("/", "_"))


def _read_lines(path: str) -> set[str]:
    try:
        return set(FsPath(path).read_text(encoding="utf-8").split())
    except OSError:
        return set()


def _read_records(bundle_id: str) -> list[CaptureRecord]:
    """The bundle's capture records (none if its dir is missing; an atomically written file is never partial, so a
    malformed one raises)."""
    try:
        names = sorted(n for n in os.listdir(_capture_dir(bundle_id)) if n.endswith(".json"))
    except OSError:
        return []
    return [
        CaptureRecord.from_json(json.loads(FsPath(_capture_dir(bundle_id), n).read_text(encoding="utf-8")))
        for n in names
    ]


def _resumed_members(scope: set[str], selected_ids: set[str], finished_ids: set[str]) -> set[str]:
    """The finished jobs to keep: those of the set-up bundle that this exact scope (every job id the capture saw,
    finished or not) formed earlier, i.e. its members finished standalone since. A record counts only if its bundle
    dir still exists and it holds every unfinished job selected now; of several (the same scope re-formed, e.g. after
    a ``code_version`` bump) the newest record (``at``) wins."""
    matches = []
    for bid in sorted(set().union(*(_read_lines(_member_marker(jid)) for jid in finished_ids))):
        if not os.path.isdir(os.path.join(gs.BASE_DIR, gs.WORK_DIR, bid)):
            continue  # a deleted bundle
        matches.extend(
            (rec.at, bid, rec.captured)
            for rec in _read_records(bid)
            if rec.scope == scope and selected_ids <= rec.captured <= selected_ids | finished_ids
        )
    return max(matches, key=lambda m: m[:2])[2] - selected_ids if matches else set()


def _select_fusable_jobs(
    candidates: list[Job],
    opts: FuseOptions,
    *,
    skip_ids: set[str] | None = None,
) -> tuple[list[Job], frozenset[str]]:
    """Filter candidate jobs for fusion (dedup, exclude, finished check, worker-wrapper validation); returns them and
    the scope (every id that passed all but the finished check). Finished jobs stay out, except members of the
    set-up bundle this scope formed (``_resumed_members``)."""
    seen: set[str] = set()
    picked: list[tuple[Job, bool]] = []
    for j in candidates:
        jid = j._sis_id()
        if (skip_ids is not None and jid in skip_ids) or jid in seen or isinstance(j, (FusedJobs, *opts.exclude)):
            continue
        seen.add(jid)
        picked.append((j, not opts.include_finished and j._sis_finished()))
    keep = _resumed_members(
        seen, {j._sis_id() for j, fin in picked if not fin}, {j._sis_id() for j, fin in picked if fin}
    )
    selected = [j for j, fin in picked if not fin or j._sis_id() in keep]
    for j in selected:
        wrapper = getattr(j, "_sis_worker_wrapper", gs.worker_wrapper)
        if wrapper is not None and wrapper is not gs.worker_wrapper:
            raise ValueError(f"FusedJobs does not support custom _sis_worker_wrapper on {j._sis_id()}")
    return selected, frozenset(seen)


def _resolve_alias_chain(p: SisPath, alias_paths: dict[tuple[str, str], SisPath]) -> SisPath:
    cur = p
    visited: set[tuple[str, str]] = set()
    while True:
        k = path_key(cur)
        if k is None or k not in alias_paths or k in visited:
            return cur
        visited.add(k)
        cur = alias_paths[k]


_FUSE_DEPTH: int = 0
_ACTIVE_EXCLUDED_JIDS: list[set[str]] = []


@contextmanager
def disable_fusing():
    """Suppress nested :func:`fuse_jobs` scopes inside this block (makes ``fuse_evals=False`` recursive)."""
    global _FUSE_DEPTH
    _FUSE_DEPTH += 1
    try:
        yield
    finally:
        _FUSE_DEPTH -= 1


@contextmanager
def exclude_from_fusion(enabled: bool = True):
    """Exclude any ``Job`` created inside this block from the enclosing :func:`fuse_jobs` capture.

    When ``enabled=False``, acts as a transparent no-op. Use for assertion-only probe jobs, shared
    upstream data/TTS jobs, or login-node API judges so an enclosing GPU fusion scope never absorbs them.
    """
    if not enabled:
        yield
        return
    before = set(_sis_job.created_jobs.keys())
    try:
        yield
    finally:
        if _ACTIVE_EXCLUDED_JIDS:
            created = set(_sis_job.created_jobs.keys()) - before
            for bucket in _ACTIVE_EXCLUDED_JIDS:
                bucket.update(created)


def _job_state_digest(job: Job) -> bytes:
    """Hash a job's non-internal state (minus ``rqmt``) so passes that mutate state disable standalone adoption."""
    state = {k: v for k, v in job.__dict__.items() if not k.startswith("_sis_") and k not in ("current_block", "rqmt")}
    return sis_hash_helper(state)


class _FuseContext:
    """Context manager / decorator backend for :func:`fuse_jobs` (nested scopes pass through to the outermost)."""

    def __init__(self, opts: FuseOptions):
        self.opts = opts
        self.fused_job: FusedJobs | None = None
        self.path_map: dict[tuple[str, str], SisPath] = {}
        self.id_to_slot: dict[str, str] = {}
        self.proxies: dict[str, FusedJobProxy] = {}
        self._before_ids: set[str] = set()
        self._before_targets: set = set()
        self._excluded_ids: set[str] = set()
        self._nested: bool = False

    def __enter__(self) -> _FuseContext:
        global _FUSE_DEPTH
        self._nested = _FUSE_DEPTH > 0
        _FUSE_DEPTH += 1
        if not self._nested:
            self._before_ids = set(_sis_job.created_jobs.keys())
            self._before_targets = set(tk.sis_graph.targets)
            self._excluded_ids = set()
            _ACTIVE_EXCLUDED_JIDS.append(self._excluded_ids)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _FUSE_DEPTH
        _FUSE_DEPTH -= 1
        if not self._nested and _ACTIVE_EXCLUDED_JIDS and _ACTIVE_EXCLUDED_JIDS[-1] is self._excluded_ids:
            _ACTIVE_EXCLUDED_JIDS.pop()
        if exc_type is not None or self._nested:
            return False
        self._finalize()
        return False

    def _remap_leaf(self, val: Any, *, wrap_jobs: bool) -> Any:
        if isinstance(val, SisPath):
            pk = path_key(val)
            if pk is not None:
                if pk in self.path_map:
                    return self.path_map[pk]
                if self.fused_job is not None and pk[0] in self.id_to_slot:
                    return self.fused_job.output_for(self.id_to_slot[pk[0]], pk[1])
            return val
        if wrap_jobs and isinstance(val, Job):
            return self.proxies.get(val._sis_id(), val)
        return val

    def remap(self, value: Any) -> Any:
        """Remap any ``SisPath`` (incl. ``join_right``) or captured ``Job`` in ``value`` to fused outputs/proxies."""
        if self.fused_job is None:
            return value
        return _map_tree(value, lambda v: self._remap_leaf(v, wrap_jobs=True))

    def _collect_captured_jobs(self) -> tuple[list[Job], frozenset[str]]:
        return _select_fusable_jobs(
            list(_sis_job.created_jobs.values()),
            self.opts,
            skip_ids=self._before_ids | self._excluded_ids,
        )

    def _build_specs_and_externals(
        self,
        ordered: list[Job],
        deps_by_id: dict[str, set[str]],
        alias_paths: dict[tuple[str, str], SisPath],
        orig_digests: dict[str, bytes],
    ) -> tuple[list[SubJobSpec], tuple[SisPath, ...], dict[str, str], dict[str, list[tuple[str, bool]]]]:
        """Serialize captured jobs into pickle-safe :class:`SubJobSpec`s and external inputs."""
        id_to_slot = {
            j._sis_id(): f"{idx:02d}_{type(j).__name__}_{j._sis_id().rsplit('.', 1)[-1][:8]}"
            for idx, j in enumerate(ordered)
        }
        internal_map: dict[tuple[str, str], InternalRef] = {}
        job_outputs: dict[str, list[tuple[str, bool]]] = {}
        for j in ordered:
            jid, slot = j._sis_id(), id_to_slot[j._sis_id()]
            seen_rel: set[str] = set()
            outs: list[tuple[str, bool]] = []
            for p in j._sis_outputs.values():
                if p.path in seen_rel:
                    continue
                seen_rel.add(p.path)
                is_dir = p in j._sis_output_dirs
                outs.append((p.path, is_dir))
                internal_map[(jid, p.path)] = InternalRef(slot=slot, rel_path=p.path, is_dir=is_dir)
            job_outputs[jid] = sorted(outs)

        for old_key, target_p in list(alias_paths.items()):
            rk = path_key(_resolve_alias_chain(target_p, alias_paths))
            if rk is not None and rk in internal_map:
                internal_map[old_key] = internal_map[rk]

        def _to_ref(val: Any) -> Any:
            if isinstance(val, SisPath):
                pk = path_key(val)
                if pk is not None:
                    if pk in internal_map:
                        return internal_map[pk]
                    if pk[0] in id_to_slot:
                        return InternalRef(slot=id_to_slot[pk[0]], rel_path=pk[1], is_dir=False)
            return val

        specs: list[SubJobSpec] = []
        adoptable_by_id: dict[str, bool] = {}
        external_by_key: dict[tuple[str | None, str], SisPath] = {}
        for j in ordered:
            jid, slot = j._sis_id(), id_to_slot[j._sis_id()]
            for p in job_all_paths(j):
                p_res = _resolve_alias_chain(p, alias_paths)
                pk = path_key(p_res)
                if pk is not None and (pk in internal_map or pk[0] in id_to_slot):
                    continue
                cid = p_res.creator._sis_id() if getattr(p_res, "creator", None) is not None else None
                if cid != jid:
                    external_by_key[(cid, p_res.path)] = p_res
            state = {
                k: _map_tree(v, _to_ref)
                for k, v in j.__dict__.items()
                if not k.startswith("_sis_") and k != "current_block"
            }
            tasks = tuple(
                TaskSpec(start=t.start, args=_map_tree(t.args, _to_ref), mini_task=t.mini_task)
                for t in _extract_job_tasks(j)
            )
            specs.append(
                SubJobSpec(
                    slot=slot,
                    cls_module=type(j).__module__,
                    cls_name=type(j).__name__,
                    orig_sis_id=jid,
                    state=state,
                    deps=tuple(sorted(id_to_slot[d] for d in deps_by_id[jid])),
                    outputs=tuple(job_outputs[jid]),
                    tasks=tasks,
                    resource_key=self.opts.resource_key_fn(j) if self.opts.resource_key_fn is not None else None,
                    adoptable=(
                        adoptable_by_id.setdefault(
                            jid,
                            jid in orig_digests
                            and _job_state_digest(j) == orig_digests[jid]
                            and all(adoptable_by_id.get(d, True) for d in deps_by_id[jid]),
                        )
                    ),
                )
            )
        external_inputs = tuple(external_by_key[k] for k in sorted(external_by_key, key=lambda x: (x[0] or "", x[1])))
        return specs, external_inputs, id_to_slot, job_outputs

    def _redirect_absorbed_outputs(
        self,
        new_jobs: list[Job],
        ordered: list[Job],
        fused: FusedJobs,
        job_outputs: dict[str, list[tuple[str, bool]]],
        alias_paths: dict[tuple[str, str], SisPath],
        *,
        target_scope: set,
        external_jobs: list[Job],
    ) -> None:
        """Remap absorbed job outputs, registered graph targets, and external consumers to ``fused``."""
        for j in ordered:
            jid = j._sis_id()
            for rel_path, _ in job_outputs[jid]:
                self.path_map[(jid, rel_path)] = fused.output_for(self.id_to_slot[jid], rel_path)
        for old_key, target_p in alias_paths.items():
            resolved = _resolve_alias_chain(target_p, alias_paths)
            rk = path_key(resolved)
            self.path_map[old_key] = self.path_map[rk] if (rk is not None and rk in self.path_map) else resolved

        remap_paths = lambda v: self._remap_leaf(v, wrap_jobs=False)  # noqa: E731
        for j in ordered:
            jid = j._sis_id()
            self.proxies[jid] = FusedJobProxy(j, fused, self.id_to_slot[jid], lambda v: _map_tree(v, remap_paths))
            _rebind_job_attrs(j, remap_paths)

        absorbed_ids = {j._sis_id() for j in ordered} | {k[0] for k in alias_paths}
        paths_to_redirect: list[SisPath] = [
            p for j in new_jobs if j._sis_id() in absorbed_ids for p in j._sis_outputs.values()
        ]
        paths_to_redirect.extend(
            p for target in target_scope for p in getattr(target, "required_full_list", ()) if isinstance(p, SisPath)
        )
        # Collect external/excluded jobs' paths BEFORE clearing _sis_inputs (preserves paths added only via add_input),
        # then re-insert _sis_inputs after in-place Path mutation so set hashes stay valid.
        saved_ext_inputs = [(j, list(j._sis_inputs)) for j in external_jobs]
        paths_to_redirect.extend(p for j in external_jobs for p in job_all_paths(j))
        for j, _ in saved_ext_inputs:
            j._sis_inputs.clear()
        for p in paths_to_redirect:
            self._redirect_path(p, fused)
        for j, items in saved_ext_inputs:
            j._sis_inputs.update(items)

    def _redirect_path(self, p: SisPath, fused: FusedJobs) -> None:
        pk = path_key(p)
        if pk is None:
            return
        target = self.path_map.get(pk)
        if target is not None and p is not target:
            p.creator, p.path = target.creator, target.path
            p.users.clear()
        elif pk[0] in self.id_to_slot:
            p.creator, p.path = fused, f"sub/{self.id_to_slot[pk[0]]}/{pk[1]}"
            p.users.clear()

    def _finalize_jobs(
        self,
        new_jobs: list[Job],
        *,
        scope: frozenset[str],
        target_scope: set,
        external_jobs: list[Job],
    ) -> FusedJobs | None:
        """Build the bundle from the captured jobs (passes, topo order, specs, rqmt) and redirect their outputs to it;
        None below ``min_jobs``. A bundle whose dir already exists records its members (``_record_members``)."""
        if len(new_jobs) < self.opts.min_jobs:
            return None

        orig_digests = {j._sis_id(): _job_state_digest(j) for j in new_jobs}
        jobs = list(new_jobs)
        alias_paths: dict[tuple[str, str], SisPath] = {}
        for pass_fn in self.opts.passes:
            jobs, alias_update = pass_fn(jobs)
            if alias_update:
                alias_paths.update(alias_update)
                for j in jobs:
                    _rebind_job_attrs(j, lambda v, am=alias_update: am.get(path_key(v), v))

        ordered, deps_by_id = _topo_sort_jobs(jobs, lambda p: _resolve_alias_chain(p, alias_paths))
        if self.opts.skip_root_mini_tasks:
            ordered, deps_by_id = _peel_root_mini_tasks(ordered, deps_by_id)
        if len(ordered) < self.opts.min_jobs:
            return None

        specs, external_inputs, id_to_slot, job_outputs = self._build_specs_and_externals(
            ordered, deps_by_id, alias_paths, orig_digests
        )
        self.id_to_slot = id_to_slot
        rqmt = aggregate_rqmt(
            ordered,
            min_time_h=self.opts.min_time_h,
            max_time_h=self.opts.max_time_h,
            rqmt_override=self.opts.rqmt_override,
        )
        fused = FusedJobs(
            specs=specs,
            external_inputs=external_inputs,
            rqmt=rqmt,
            label=self.opts.label,
            continue_on_error=self.opts.continue_on_error,
            runtime_hooks=self.opts.runtime_hooks,
            phase_order_fn=self.opts.phase_order_fn,
            adopt_standalone=self.opts.adopt_standalone,
            capture=CaptureRecord(scope=scope, captured=frozenset(j._sis_id() for j in new_jobs)),
        )
        if self.opts.alias:
            fused.add_alias(self.opts.alias)
        if os.path.isdir(os.path.join(gs.BASE_DIR, fused._sis_path())):
            fused._record_members()  # bundles set up before the member index existed
        self.fused_job = fused
        self._redirect_absorbed_outputs(
            new_jobs,
            ordered,
            fused,
            job_outputs,
            alias_paths,
            target_scope=target_scope,
            external_jobs=external_jobs,
        )
        return fused

    def _finalize(self) -> None:
        new_jobs, scope = self._collect_captured_jobs()
        excluded_jobs = [
            j
            for jid, j in list(_sis_job.created_jobs.items())
            if jid not in self._before_ids and (jid in self._excluded_ids or isinstance(j, self.opts.exclude))
        ]
        self._finalize_jobs(
            new_jobs,
            scope=scope,
            target_scope=tk.sis_graph.targets - self._before_targets,
            external_jobs=excluded_jobs,
        )


def fuse_existing_jobs(
    jobs: list[Job],
    opts: FuseOptions | None = None,
    *,
    consumers: list[Job] | None = None,
    **kwargs,
) -> FusedJobs | None:
    """Fuse an explicit list of already-declared unfinished ``Job``s into one :class:`FusedJobs`.

    Used for post-declaration batching (e.g. grouping standalone leaf judge jobs by vLLM model).
    Shares candidate filtering with :class:`_FuseContext` and redirects targets and ``consumers``.
    """
    base = opts if opts is not None else FuseOptions()
    resolved = replace(base, **kwargs) if kwargs else base
    selected, scope = _select_fusable_jobs(list(jobs), resolved)
    if len(selected) < resolved.min_jobs:
        return None
    selected_ids = {j._sis_id() for j in selected}
    if consumers is None:
        consumers = [
            j
            for jid, j in list(_sis_job.created_jobs.items())
            if jid not in selected_ids
            and any(
                getattr(p, "creator", None) is not None and p.creator._sis_id() in selected_ids for p in j._sis_inputs
            )
        ]
    ctx = _FuseContext(resolved)
    return ctx._finalize_jobs(selected, scope=scope, target_scope=set(tk.sis_graph.targets), external_jobs=consumers)


def fuse_jobs(fn: Callable | None = None, opts: FuseOptions | None = None, **kwargs):
    """Decorator OR context manager that fuses all unfinished Sisyphus ``Job``s created in its scope.

    Accepts a :class:`FuseOptions` instance or its keyword fields; works as ``@fuse_jobs``,
    ``@fuse_jobs(...)``, or ``with fuse_jobs(...) as ctx:``.
    """
    base = opts if opts is not None else FuseOptions()
    resolved = replace(base, **kwargs) if kwargs else base

    def _decorate(target: Callable) -> Callable:
        @wraps(target)
        def _wrapped(*args, **kw):
            call_opts = replace(resolved, label=target.__name__) if resolved.label is None else resolved
            with _FuseContext(call_opts) as ctx:
                res = target(*args, **kw)
            return ctx.remap(res)

        return _wrapped

    if fn is not None:
        return _decorate(fn)

    class _Dual:
        """Supports both ``with fuse_jobs(...):`` and ``@fuse_jobs(...)``."""

        def __init__(self):
            self._ctx: _FuseContext | None = None

        def __call__(self, target: Callable) -> Callable:
            return _decorate(target)

        def __enter__(self) -> _FuseContext:
            self._ctx = _FuseContext(resolved)
            return self._ctx.__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            assert self._ctx is not None
            return self._ctx.__exit__(exc_type, exc_val, exc_tb)

    return _Dual()
