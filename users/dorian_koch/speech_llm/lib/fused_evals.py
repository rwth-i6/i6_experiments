"""Speech-LLM passes and pre-wired wrapper for :mod:`i6_experiments.users.dorian_koch.misc.fused_jobs`.

Provides:
  * :func:`collapse_sharded_inference`: opt-in build-time pass that collapses ``N`` identical
    ``SpeechInference(shard=0..N-1, num_shards=N)`` jobs + ``MergeMoshiOutputsViaSymlinks``
    into one unsharded ``SpeechInference`` (scaling walltime by ``N``).
  * :func:`speech_llm_resource_key` & :func:`speech_llm_phase_order`: phase/model affinity
    classifier running CPU -> model inference -> ASR -> vLLM judging grouped by judge model.
  * :func:`fuse_checkpoint_evals`: decorator/context manager pre-wired with affinity scheduling,
    shared vLLM server leasing (``common.vllm_server_pool``), and ``ResultNotify`` exclusion.
"""

from __future__ import annotations

from collections import defaultdict
from functools import wraps
import inspect
import re
from typing import Any, Callable

from sisyphus import Job, tk
import sisyphus.job as _sis_job
from sisyphus.job_path import Path as SisPath

from i6_experiments.users.dorian_koch.misc.fused_jobs import (
    FuseOptions,
    FusedJobs,
    disable_fusing,
    fuse_existing_jobs,
    fuse_jobs,
    job_all_paths,
    path_key,
)
from i6_experiments.users.dorian_koch.speech_llm.common import vllm_server_pool

__all__ = [
    "batch_ready_leaf_evals",
    "collapse_sharded_inference",
    "fusable_eval",
    "fuse_checkpoint_evals",
    "fused_scope",
    "speech_llm_phase_order",
    "speech_llm_resource_key",
]


def _speech_inference_kwargs(job: Job) -> dict:
    """Extract ``SpeechInference.__init__`` keyword arguments from an instance."""
    sig = inspect.signature(type(job).__init__)
    return {name: getattr(job, name) for name in sig.parameters if name != "self"}


def _job_reference_users(jobs: list[Job]) -> dict[str, set[str]]:
    """Map each job id -> set of downstream job ids in ``jobs`` that reference its outputs."""
    ref_users: dict[str, set[str]] = {}
    for j in jobs:
        jid = j._sis_id()
        for p in job_all_paths(j):
            cr = getattr(p, "creator", None)
            if cr is not None and cr._sis_id() != jid:
                ref_users.setdefault(cr._sis_id(), set()).add(jid)
    return ref_users


def _match_shard_group(merge_job: Job, by_id: dict[str, Job], ref_users: dict[str, set[str]], si_cls: type):
    """Return ``(shards, common_kwargs)`` if ``merge_job`` merges a collapsible shard group, else None."""
    merge_id = merge_job._sis_id()
    in_dirs = list(getattr(merge_job, "in_dirs", ()))
    if len(in_dirs) < 2:
        return None
    shards = []
    for p in in_dirs:
        cr = getattr(p, "creator", None)
        if not isinstance(cr, si_cls) or cr._sis_id() not in by_id:
            return None
        if cr.mode != "knowledge" or cr.shard is None or cr.num_shards != len(in_dirs):
            return None
        if cr.max_clips is not None or cr.dump_text_logits:
            return None
        if ref_users.get(cr._sis_id(), set()) - {merge_id}:
            return None
        shards.append(cr)
    if sorted(s.shard for s in shards) != list(range(len(shards))):
        return None
    base_kw = {k: v for k, v in _speech_inference_kwargs(shards[0]).items() if k not in ("shard", "num_shards")}
    if not all(
        {k: v for k, v in _speech_inference_kwargs(s).items() if k not in ("shard", "num_shards")} == base_kw
        for s in shards[1:]
    ):
        return None
    return shards, base_kw


def collapse_sharded_inference(jobs: list[Job]) -> tuple[list[Job], dict[tuple[str, str], SisPath]]:
    """Collapse sharded ``SpeechInference`` + ``MergeMoshiOutputsViaSymlinks`` into one unsharded job."""
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import MergeMoshiOutputsViaSymlinks
    from i6_experiments.users.dorian_koch.speech_llm.speech_inference import SpeechInference

    by_id = {j._sis_id(): j for j in jobs}
    ref_users = _job_reference_users(jobs)
    remove_ids: set[str] = set()
    replacements: dict[str, Job] = {}
    alias_map: dict[tuple[str, str], SisPath] = {}

    for j in jobs:
        if not isinstance(j, MergeMoshiOutputsViaSymlinks):
            continue
        matched = _match_shard_group(j, by_id, ref_users, SpeechInference)
        if matched is None:
            continue
        shards, base_kw = matched
        unsharded = SpeechInference(**base_kw, shard=None, num_shards=None)
        shard_rqmt = dict(getattr(shards[0], "rqmt", {}) or {})
        if shard_rqmt:
            unsharded.rqmt = {**unsharded.rqmt, **shard_rqmt}
            # Scale single-shard walltime by shard count so the collapsed unsharded job never times out
            unsharded.rqmt["time"] = round(min(8.0, max(1.0, float(shard_rqmt.get("time", 1.0)) * len(shards))), 2)
        merge_id = j._sis_id()
        remove_ids.update(s._sis_id() for s in shards)
        remove_ids.add(merge_id)
        replacements[merge_id] = unsharded
        alias_map[path_key(j.out_merged)] = unsharded.out_dir

    if not remove_ids:
        return jobs, {}
    new_jobs = [
        replacements.get(j._sis_id(), j) for j in jobs if j._sis_id() not in remove_ids or j._sis_id() in replacements
    ]
    return new_jobs, alias_map


def speech_llm_phase_order(resource_key: Any) -> tuple:
    """Order phases CPU first (unblocks GPU jobs), then model inference -> ASR -> vLLM judging."""
    if not isinstance(resource_key, tuple) or not resource_key:
        return (4, ())
    order = {"cpu": 0, "model": 1, "asr": 2, "vllm": 3}.get(resource_key[0], 4)
    return (order, tuple(str(x) for x in resource_key))


def _has_gpu_task(job: Job) -> bool:
    """Return True if any task declared by ``job`` requests at least 1 GPU."""
    for t in job.tasks():
        r = getattr(t, "_rqmt", None)
        if r is None:
            continue
        if not isinstance(r, dict):
            raise TypeError(f"Unexpected non-dict task _rqmt on {type(job).__name__}: {r!r}")
        if (r.get("gpu", 0) or 0) > 0:
            return True
    return False


#: Explicit ``cls_name -> model attribute`` table for vLLM-backed judge jobs (single source of truth).
_VLLM_JUDGE_MODEL_ATTR: dict[str, str] = {
    "VoiceBenchScore": "local_judge_model",
    "VoiceBenchPackedScore": "local_judge_model",
    "FullDuplexBenchEval_Evaluation": "hf_model",
    "LLMGrading": "llm_name",
    "SelfPlayJudgeV2": "llm_name",
    "SelfPlayCoherenceJudge": "llm_name",
    "FDBUpstreamJudge": "judge",
    "OABScore": "judge",
    "MRQAScore": "judge_llm",
}


def speech_llm_resource_key(job: Job) -> tuple | None:
    """Classify a Speech-LLM job for affinity-ordered execution inside :class:`FusedJobs`."""
    cls_name = type(job).__name__

    if cls_name in _VLLM_JUDGE_MODEL_ATTR:
        model = getattr(job, _VLLM_JUDGE_MODEL_ATTR[cls_name], None)
        if not model or not _has_gpu_task(job):
            return ("cpu",)
        return ("vllm", str(model))

    if cls_name in ("WhisperTranscription", "SelfPlayTranscribe", "FDBUpstreamTranscribe", "McifDuplexTranscribe"):
        asr = getattr(job, "asr", None) or getattr(job, "model_size", "whisper")
        return ("asr", str(asr))

    if cls_name in (
        "SpeechInference",
        "PersonaSelfPlay",
        "VoiceBenchResponses",
        "PersonaHeldoutLoss",
        "TextModeKnowledgeProbe",
    ):
        return ("model", cls_name)

    try:
        tasks = list(job.tasks())
        if tasks and all(getattr(t, "mini_task", False) for t in tasks):
            return ("cpu",)
    except Exception:
        pass
    return None


def fuse_checkpoint_evals(
    fn: Callable | None = None,
    *,
    collapse_shards: bool = False,
    reuse_vllm: bool = True,
    extra_passes: tuple[Callable, ...] = (),
    extra_exclude: tuple[type, ...] = (),
    **kwargs,
):
    """Decorator or context manager pre-configured for Speech-LLM checkpoint evals.

    ``collapse_shards`` defaults to ``False`` (preserves exact sharded RNG/batching parity unless opted in).
    ``kwargs`` forwards any :class:`FuseOptions` field (e.g. ``label``, ``alias``, ``min_time_h``).
    """
    from i6_core.tools.git import CloneGitRepositoryJob

    from i6_experiments.users.dorian_koch.jobs.venv import CreateVenv
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import InstallFFmpeg
    from i6_experiments.users.dorian_koch.speech_llm.result_notify import ResultNotify

    kwargs.setdefault("max_time_h", 6.0)  # resumable per-slot; settings.py doubles on timeout for better backfill
    # Exclude ResultNotify + pure root infra jobs (shared @lru_cache'd venvs / ffmpeg / repo clones)
    # that have zero eval inputs, so no fused scope can ever absorb them and chain sibling evals behind it.
    opts = FuseOptions(
        passes=((collapse_sharded_inference,) if collapse_shards else ()) + tuple(extra_passes),
        resource_key_fn=speech_llm_resource_key,
        phase_order_fn=speech_llm_phase_order,
        runtime_hooks=(vllm_server_pool,) if reuse_vllm else (),
        exclude=(ResultNotify, CreateVenv, InstallFFmpeg, CloneGitRepositoryJob, *extra_exclude),
        **kwargs,
    )
    return fuse_jobs(fn, opts=opts)


def fused_scope(enabled: bool, label: str, *, alias: str | None = None, **kwargs):
    """Return a checkpoint fusion context when ``enabled=True``, else recursively suppress inner fusion."""
    if not enabled:
        return disable_fusing()
    return fuse_checkpoint_evals(label=label, alias=alias or f"fused_eval/{label}", **kwargs)


def fusable_eval(label_fn: Callable[[dict[str, Any]], str]):
    """Decorator adding ``fuse_evals: bool = True`` and wrapping a builder in :func:`fused_scope`.

    ``label_fn`` receives ``bound.arguments`` (all positional, keyword, and default arguments of the
    decorated function) and returns the fused bundle label. Nested calls transparently pass through
    to the outermost active fusion scope.
    """

    def _decorate(fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        @wraps(fn)
        def _wrapped(*args, fuse_evals: bool = True, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            with fused_scope(fuse_evals, label_fn(bound.arguments)):
                return fn(*args, **kwargs)

        return _wrapped

    return _decorate


def _batchable_leaf_types() -> tuple[type[Job], ...]:
    """Return the real standalone true-leaf GPU judge ``Job`` classes eligible for leaf batching."""
    from i6_experiments.users.dorian_koch.speech_llm.fdb import FullDuplexBenchEval_Evaluation
    from i6_experiments.users.dorian_koch.speech_llm.fdb_upstream.jobs import FDBUpstreamJudge
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import LLMGrading
    from i6_experiments.users.dorian_koch.speech_llm.moshirag_qa_bench import MRQAScore
    from i6_experiments.users.dorian_koch.speech_llm.voicebench import VoiceBenchPackedScore, VoiceBenchScore
    from speech_llm.full_duplex.evaluations.openaudiobench.score import OABScore

    return (
        LLMGrading,
        FDBUpstreamJudge,
        VoiceBenchScore,
        VoiceBenchPackedScore,
        MRQAScore,
        OABScore,
        FullDuplexBenchEval_Evaluation,
    )


def _walk_graph_jobs() -> dict[str, Job]:
    """Iteratively collect every ``Job`` reachable from ``tk.sis_graph.targets`` (safe at arbitrary depth)."""
    found: dict[str, Job] = {}
    stack = [p for target in tk.sis_graph.targets for p in getattr(target, "required_full_list", ())]
    while stack:
        p = stack.pop()
        cr = getattr(p, "creator", None)
        if cr is None:
            continue
        jid = cr._sis_id()
        if jid in found:
            continue
        found[jid] = cr
        stack.extend(cr._sis_inputs)
    return found


def _leaf_judge_groups(
    all_jobs: dict[str, Job],
    result_notify_cls: type,
    leaf_types: tuple[type[Job], ...],
) -> tuple[dict[tuple, list[Job]], dict[str, set[str]]]:
    """Group unfinished standalone true-leaf GPU judges by :func:`speech_llm_resource_key` in declaration order.

    Membership never reads upstream or ``ResultNotify`` completion state (so finishing an upstream or a
    downstream ``ResultNotify`` sink never self-invalidates a batch), and ordering follows declaration
    order (``_sis_job.created_jobs``) so appending new tracks only affects the trailing partial chunk.
    Assumes absorbed standalone leaves are not executed outside the batch (cancel superseded standalone
    SLURM jobs when merging).
    """
    rdeps: dict[str, set[str]] = defaultdict(set)
    for jid, j in all_jobs.items():
        for inp in j._sis_inputs:
            cr = getattr(inp, "creator", None)
            cid = cr._sis_id() if cr is not None else None
            if cid is not None and cid != jid:
                rdeps[cid].add(jid)

    groups: dict[tuple, list[Job]] = defaultdict(list)
    for jid, j in _sis_job.created_jobs.items():
        if jid not in all_jobs or j._sis_finished():
            continue
        if isinstance(j, FusedJobs) or not isinstance(j, leaf_types):
            continue
        # True-leaf guard: only batch jobs whose consumers (if any) are ResultNotify sinks (never check
        # ResultNotify._sis_finished(), otherwise finishing the batch + sink would self-invalidate the batch!).
        if any(c in all_jobs and not isinstance(all_jobs[c], result_notify_cls) for c in rdeps[jid]):
            continue
        rk = speech_llm_resource_key(j)
        if rk and rk[0] == "vllm":
            groups[rk].append(j)
    return groups, rdeps


def batch_ready_leaf_evals(
    *,
    max_vllm_batch: int = 12,
    max_time_h: float = 6.0,
    min_jobs: int = 2,
    reuse_vllm: bool = True,
) -> list[FusedJobs]:
    """Batch unfinished standalone true-leaf GPU judge jobs into vLLM-model-grouped ``FusedJobs``.

    Runs once at the end of graph declaration (before ``attach_result_sinks``). Chunks deterministically
    in declaration order without reading upstream or ``ResultNotify`` completion state (assumes absorbed
    standalone leaves are not run outside the batch; appending new tracks never shifts earlier full chunks).
    """
    from i6_experiments.users.dorian_koch.speech_llm.result_notify import ResultNotify

    all_jobs = _walk_graph_jobs()
    groups, rdeps = _leaf_judge_groups(all_jobs, ResultNotify, _batchable_leaf_types())
    created: list[FusedJobs] = []
    for rk in sorted(groups):
        items = groups[rk]
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(str(x) for x in rk)).strip("_")
        for idx in range(0, len(items), max_vllm_batch):
            chunk = items[idx : idx + max_vllm_batch]
            if len(chunk) < min_jobs:
                continue
            chunk_ids = {j._sis_id() for j in chunk}
            consumers = list(
                {
                    all_jobs[c]._sis_id(): all_jobs[c]
                    for jid in chunk_ids
                    for c in rdeps[jid]
                    if c in all_jobs and c not in chunk_ids
                }.values()
            )
            opts = FuseOptions(
                label=f"leaf_batch_{slug}_{idx // max_vllm_batch}",
                alias=f"fused_eval/leaf_batch_{slug}_{idx // max_vllm_batch}",
                resource_key_fn=speech_llm_resource_key,
                phase_order_fn=speech_llm_phase_order,
                runtime_hooks=(vllm_server_pool,) if reuse_vllm else (),
                exclude=(ResultNotify,),
                min_jobs=min_jobs,
                max_time_h=max_time_h,
            )
            fused = fuse_existing_jobs(chunk, opts=opts, consumers=consumers)
            if fused is not None:
                created.append(fused)
    return created
