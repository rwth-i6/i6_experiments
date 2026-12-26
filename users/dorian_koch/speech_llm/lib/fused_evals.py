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

import inspect
from typing import Any, Callable

from sisyphus import Job
from sisyphus.job_path import Path as SisPath

from i6_experiments.users.dorian_koch.misc.fused_jobs import (
    FuseOptions,
    disable_fusing,
    fuse_jobs,
    job_all_paths,
    path_key,
)
from i6_experiments.users.dorian_koch.speech_llm.common import vllm_server_pool

__all__ = [
    "collapse_sharded_inference",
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


def speech_llm_resource_key(job: Job) -> tuple | None:
    """Classify a Speech-LLM job for affinity-ordered execution inside :class:`FusedJobs`."""
    cls_name = type(job).__name__

    if cls_name in ("VoiceBenchScore", "VoiceBenchPackedScore"):
        model = getattr(job, "local_judge_model", None)
        return ("vllm", str(model)) if model else ("cpu",)

    if cls_name in ("LLMGrading", "SelfPlayJudgeV2", "SelfPlayCoherenceJudge", "FDBUpstreamJudge", "OABScore"):
        model = getattr(job, "llm_name", None) or getattr(job, "hf_model", None) or cls_name
        return ("vllm", str(model))

    if cls_name == "FullDuplexBenchEval_Evaluation":
        model = getattr(job, "hf_model", None)
        return ("vllm", str(model)) if model else ("cpu",)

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
    from i6_experiments.users.dorian_koch.speech_llm.result_notify import ResultNotify

    kwargs.setdefault("max_time_h", 6.0)  # resumable per-slot; settings.py doubles on timeout for better backfill
    opts = FuseOptions(
        passes=((collapse_sharded_inference,) if collapse_shards else ()) + tuple(extra_passes),
        resource_key_fn=speech_llm_resource_key,
        phase_order_fn=speech_llm_phase_order,
        runtime_hooks=(vllm_server_pool,) if reuse_vllm else (),
        exclude=(ResultNotify, *extra_exclude),
        **kwargs,
    )
    return fuse_jobs(fn, opts=opts)


def fused_scope(enabled: bool, label: str, *, alias: str | None = None, **kwargs):
    """Return a checkpoint fusion context when ``enabled=True``, else recursively suppress inner fusion."""
    if not enabled:
        return disable_fusing()
    return fuse_checkpoint_evals(label=label, alias=alias or f"fused_eval/{label}", **kwargs)
