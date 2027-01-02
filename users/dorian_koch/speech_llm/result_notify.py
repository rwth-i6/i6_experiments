"""'Never miss a result' sink.

The problem: we kick off experiments and forget to check them later. Fix: a downstream Sisyphus job that
DEPENDS on an experiment's output(s). Because Sisyphus only runs a job once its inputs exist, ``ResultNotify``
fires EXACTLY when the experiment finishes -- and when it fires it (a) writes a durable per-experiment digest
``output/RESULTS/<tag>.json`` (the parsed key metrics + source paths + a timestamp), and (b) appends one line
to a single central ``RESULTS.jsonl`` at the setup root. So a completed experiment ALWAYS leaves a fresh,
timestamped, easy-to-scan artifact -- nothing silently completes unseen.

Consumption: ``ls -lt output/RESULTS/`` or ``tail RESULTS.jsonl`` (newest last) at the start of any session.
It's a light ``mini_task`` (runs on the login node in the manager loop -- no GPU, negligible cost), so adding
one per experiment is free.

Usage (recipe):
    from i6_experiments.users.dorian_koch.speech_llm.result_notify import notify_result
    notify_result("audex_stage1_final", {"knowledge": grading.out_summary, "run_dir": ft.out_rundir})

Coverage does not depend on each track remembering ``notify_result``: :func:`attach_result_sinks`, called once after
the whole config is declared, gives every registered result output of a :data:`SINK_KINDS` class its own sink.
Read the log with ``read_results.py`` (``--recent N``: newest by when the result was produced).
"""

from __future__ import annotations

from typing import ClassVar
import contextlib
from pathlib import Path
import json
import os
import time

from sisyphus import Job, Task, tk
from .hashing.label_free_hash import hash_bytes as hash_bytes, label_free_hash, values_canon as values_canon


class ResultNotify(Job):
    """Fires when its `results` inputs are all produced; writes a digest file + appends to RESULTS.jsonl."""

    # Re-fire (new digest) whenever the tag or the tracked result set changes; `note` is cosmetic.
    __sis_hash_exclude__: ClassVar[dict] = {"note": ""}

    def __init__(self, *, tag: str, results: dict, note: str = ""):
        self.tag = tag
        self.results = results  # {label: tk.Path}  (a summary.json, a run_dir, any output to wait on)
        self.note = note
        self.out_digest = self.output_path("result.json")

    @classmethod
    def hash(cls, parsed_args):
        """The tag is not hashed for a new job (``label_free_hash``); the ``results`` keys (result kinds) are."""
        return label_free_hash(
            cls,
            parsed_args,
            canon=lambda a: {k: v for k, v in a.items() if k != "tag"},
            base_hash=lambda a: super(ResultNotify, cls).hash(a),
            labels=lambda a: a["tag"],
        )

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Write the digest of the finished results and append it to RESULTS.jsonl."""
        digest = {
            "tag": self.tag,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": self.note,
            "results": {},
        }
        produced = []
        for label, p in self.results.items():
            path = p.get()
            entry = {"path": path}
            with contextlib.suppress(OSError):
                produced.append(produced_time(path))
            try:
                base = os.path.basename(path)
                if os.path.isfile(path) and (path.endswith(".json") or "summary" in base):
                    entry["content"] = json.loads(Path(path).read_text())
                elif os.path.isfile(path) and path.endswith(".jsonl"):
                    entry["metrics"] = summarize_metrics_jsonl(path)
                elif os.path.isfile(path):
                    entry["preview"] = Path(path).read_text(encoding="utf-8", errors="replace")[:2000]
                else:
                    entry["is_dir"] = os.path.isdir(path)
                    if os.path.isdir(path):
                        # a training arm's only output is its run_dir: summarise the metrics inside it
                        found = sorted(f for f in os.listdir(path) if f.startswith("metrics") and f.endswith(".jsonl"))
                        if found:
                            entry["metrics"] = {f: summarize_metrics_jsonl(os.path.join(path, f)) for f in found}
            except Exception as e:  # a digest read must never fail the notify
                entry["read_error"] = str(e)
            digest["results"][label] = entry

        # when the result itself was written: a sink attached after the fact fires late, and its line must still sort
        # by the result's own time (read_results --recent)
        if produced:
            digest["produced_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(max(produced)))
        with open(self.out_digest.get(), "w") as f:
            json.dump(digest, f, indent=2, default=str)

        # central append-only log at the setup root (derived from our own path: the mini_task's cwd may differ). A
        # failed append raises, so the task is retried: a sink finished without its line would never turn READY.
        root = self.out_digest.get().split("/work/")[0]
        line = {
            "at": digest["finished_at"],
            "produced_at": digest.get("produced_at", digest["finished_at"]),
            "tag": self.tag,
            "note": self.note,
            "digest": self.out_digest.get(),
            # metrics before preview/path: the central log is what gets scanned
            "summary": {
                k: compact(v.get("content", v.get("metrics", v.get("preview", v.get("path")))))
                for k, v in digest["results"].items()
            },
        }
        with open(os.path.join(root, "RESULTS.jsonl"), "a") as f:
            f.write(json.dumps(line, default=str) + "\n")

        print(f"[result-notify] {self.tag} -> {self.out_digest.get()} (+ RESULTS.jsonl)", flush=True)


def produced_time(path: str) -> float:
    """When ``path`` was last written: a file's mtime, or the newest mtime in a directory tree (a run_dir's own mtime
    stops moving once its subdirectories exist, days before the run ends)."""
    newest = os.path.getmtime(path)
    if os.path.isdir(path):
        for root, dirs, files in os.walk(path):
            for name in dirs + files:
                with contextlib.suppress(OSError):  # pruned while we walk
                    newest = max(newest, os.lstat(os.path.join(root, name)).st_mtime)
    return newest


#: Scalars worth carrying into a digest, in the order a reader wants them. Anything else in the file
#: is ignored rather than dumped -- the point of a digest is that it fits in a notification.
DIGEST_KEYS = (
    "loss",
    "text_loss",
    "audio_loss",
    "eval_loss",
    "knowledge_accuracy",
    "knowledge_avg_quality",
    "grad_norm",
    "lr",
    # RL (metrics.train / metrics.probe of RLFinetune, RLFinetuneV2)
    "reward_mean",
    "kl",
    "clip_frac",
    "policy_lag",
    "correct_rate",
    "pass_at_4",
    "frac_silent",
    "overall_mean",
    "coherence_mean",
    "adherence_mean",
)

#: per-item detail kept in the digest file but dropped from the central line (it is scanned, not mined)
COMPACT_DROP = frozenset({"hist", "first32", "by_category", "gaps", "missing"})


def compact(obj, depth: int = 0):
    """``obj`` without :data:`COMPACT_DROP` keys and with long lists cut, for one readable ``RESULTS.jsonl`` line."""
    if isinstance(obj, dict):
        return {k: compact(v, depth + 1) for k, v in obj.items() if k not in COMPACT_DROP}
    if isinstance(obj, list):
        return [compact(v, depth + 1) for v in obj[:40]]
    return obj


def summarize_metrics_jsonl(path: str, keys=DIGEST_KEYS) -> dict:
    """first / last / min / max per tracked scalar in a metrics ``.jsonl``.

    A metrics file must NOT be digested with the generic head-preview branch: it is append-ordered,
    so the first 2000 characters are step 1 -- the state of the run before it trained, the least
    informative thing in the file. And it is append- not step-ordered (a preempted run replays steps
    on resume, see check_train_metrics_plot), so "last row" is not "highest step": rows are sorted by
    step here before first/last are taken.
    """
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a half-written final line while the writer is still live
    if not rows:
        return {"rows": 0}
    out = {"rows": len(rows)}
    steps = [r["step"] for r in rows if isinstance(r.get("step"), (int, float))]
    if steps:
        out["last_step"] = max(steps)
    for key in _with_structured(keys, rows):
        pairs = [
            (r.get("step", i), r[key])
            for i, r in enumerate(rows)
            if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)
        ]
        if not pairs:
            continue
        pairs.sort(key=lambda sv: sv[0])
        vals = [v for _, v in pairs]
        out[key] = {"first": vals[0], "last": vals[-1], "min": min(vals), "max": max(vals), "n": len(vals)}
    return out


def _with_structured(keys, rows) -> list:
    """``keys`` plus the structured RL names (``rl_metric_names``: ``<group>.[<task>.]<leaf>``) whose last segment is
    one of them (``rl_task.knowledge.correct_rate``, ``opt.kl``, ...), so a run that logs them digests the same way."""
    seen = {k for r in rows[-50:] for k in r if "." in k}
    want = set(keys)
    return list(keys) + sorted(k for k in seen if k.rsplit(".", 1)[-1] in want and k.count(".") <= 3)


def notify_result(tag: str, results: dict, note: str = "") -> ResultNotify:
    """Attach a 'never miss it' sink to an experiment. `results` = {label: tk.Path} to wait on + digest.
    Registers the digest under ``RESULTS/<tag>`` and returns the job."""
    job = ResultNotify(tag=tag, results=results, note=note)
    tk.register_output(f"RESULTS/{tag}", job.out_digest)
    return job


#: creator class name -> kind (the ``note``): every registered output of these classes that is a result (a
#: ``summary*.json``, or the run's ``out_rundir``) gets a sink from :func:`attach_result_sinks`
SINK_KINDS = {
    "LLMGrading": "knowledge",
    "AliasMatchGrading": "knowledge",
    "MRQAScore": "mrqa",
    "OABScore": "openaudiobench",
    "FullDuplexBenchEval_Evaluation": "mfdb",
    "SelfPlayJudgeV2": "spj2",
    "SelfPlayCoherenceJudge": "coherence",
    "PersonaHeldoutSummary": "heldout",
    "SpeechFinetune": "train",
    "RLFinetune": "rl",
    "RLFinetuneV2": "rl",
    "InteractionBenchGrade": "interaction_bench",
    "HumDialTranscribe": "humdial_asr",
    "HumDialScore": "humdial",
    "HumDialStopWindow": "humdial_stop",
    "WlInterjectionData": "wl_data",
    "FisherEventWindows": "wl_data",
    "HumDialTrack2Rows": "wl_data",
    "ResumeRows": "wl_data",
    "McifDuplexSummary": "mcif",
    "SftDataReport": "sft_data",
    "RlVoicePool": "voice_pool",
    "FDBUpstreamScore": "fdb_upstream",
}


#: Classes whose registered outputs LOOK like results (``summary*.json`` / ``eval.json`` / a run_dir) but get no sink,
#: each with the reason. Every such class must be in ``SINK_KINDS`` or here (guard ``check_result_notify.py --graph``):
#: a new eval Job is classified when it is written, so ``awaited.py add`` never refuses it later (2026-11-16:
#: ``InteractionBenchGrade`` was missing and its runs were never awaited).
NOT_SINK_KINDS = {
    "AudexDuplexFinetune": "data prep / legacy training: its summary describes data, not a result",
    "MoshiFinetune": "data prep / legacy training: its summary describes data, not a result",
    "OpenYapShards": "data prep / legacy training: its summary describes data, not a result",
    "PersonaHeldoutSet": "data prep / legacy training: its summary describes data, not a result",
    "KnowledgeAttachUserWords": "data prep / legacy training: its summary describes data, not a result",
    "KnowledgeConcatMeta": "data prep / legacy training: its summary describes data, not a result",
    "KnowledgeDialogueCodes": "data prep / legacy training: its summary describes data, not a result",
    "SftDialogueCodes": "data prep: SFT dialogues as a PersonaPlex codes corpus; its summary describes data, not a "
                        "result",
    "OwnReplyCodes": "data prep: a policy's own replies as a codes corpus; its summary describes data, not a result",
    "ResumeQuestions": "data prep: what a policy is asked for its own answers; its summary describes data",
    "UserDistractorPlan": "data prep: where the keep-talking rows get their distractors; its stats describe data",
    "KnowledgeKnownScore": "data prep / legacy training: its summary describes data, not a result",
    "KnowledgeVoiceConvert": "data prep / legacy training: its summary describes data, not a result",
    "KnowledgeVoicePool": "data prep / legacy training: its summary describes data, not a result",
    "AttachContentPrompts": "data prep / legacy training: its summary describes data, not a result",
    "EpisodeEdgeRows": "data prep / legacy training: its summary describes data, not a result",
    "EpisodeSplit": "data prep / legacy training: its summary describes data, not a result",
    "PersonaContentPromptGen": "data prep / legacy training: its summary describes data, not a result",
    "CensorFlaggedWords": "data prep / legacy training: its summary describes data, not a result",
    "FlaggedWordSpans": "data prep / legacy training: its summary describes data, not a result",
    "LexiconRows": "data prep / legacy training: its summary describes data, not a result",
    "MonologueRows": "data prep / legacy training: its summary describes data, not a result",
    "SelfPlayLexiconRates": "data prep / legacy training: its summary describes data, not a result",
    "ThresholdRowWeights": "data prep / legacy training: its summary describes data, not a result",
    "FDBTurnTakingRescore": "eval without a sink (audit 2026-11-16): move to SINK_KINDS before awaiting it",
    "KnowledgeForcedChoice": "eval without a sink (audit 2026-11-16): move to SINK_KINDS before awaiting it",
    "VoiceBenchScore": "eval without a sink (audit 2026-11-16): move to SINK_KINDS before awaiting it",
    "AudioJudgeAgreement": "eval without a sink (audit 2026-11-16): move to SINK_KINDS before awaiting it",
    "SelfPlayCopyStats": "eval without a sink (audit 2026-11-16): move to SINK_KINDS before awaiting it",
}


def _creator_class_name(path) -> str | None:
    """Creator class name for ``path``, unwrapping ``FusedJobs`` to the inner job class that produced it."""
    creator = getattr(path, "creator", None)
    if creator is None:
        return None
    src_fn = getattr(creator, "source_class_for", None)
    return (src_fn(path) if callable(src_fn) else None) or type(creator).__name__


def unclassified_result_kinds(kinds: dict = SINK_KINDS, skip: dict = NOT_SINK_KINDS) -> dict:
    """``{class name: an output name}`` for every class with a result-like registered output in neither ``kinds`` nor
    ``skip``."""
    out = {}
    for t in sorted(tk.sis_graph.targets, key=lambda t: t.name):
        for p in t.required_full_list:
            name = _creator_class_name(p)
            if name is None or name in kinds or name in skip or not _is_result(p, p.creator):
                continue
            out.setdefault(name, t.name)
    return out


def _is_result(path, creator) -> bool:
    if path is getattr(creator, "out_rundir", None):
        return True
    base = os.path.basename(path.get_path())
    return (base.startswith("summary") and base.endswith(".json")) or base == "eval.json"


def sinked_paths() -> set:
    """Every path some ``ResultNotify`` in the graph waits on. ``update_graph=False`` here and below: sinks are
    registered outputs, so no input check is needed (it stats every job's inputs, ~1.5 s per config load)."""
    return {
        q.get_path()
        for j in tk.sis_graph.jobs(update_graph=False)
        if isinstance(j, ResultNotify)
        for q in j.results.values()
        if hasattr(q, "get_path")
    }


def unsinked_results(kinds: dict = SINK_KINDS, sinked: set | None = None) -> dict:
    """``{registered output name: (kind, tk.Path)}`` for every result output of a ``kinds`` class that no
    ``ResultNotify`` in the graph waits on yet (one entry per path: the first name it was registered under)."""
    sinked = sinked_paths() if sinked is None else sinked
    out, seen = {}, set()
    for t in sorted(tk.sis_graph.targets, key=lambda t: t.name):
        for p in t.required_full_list:
            cname = _creator_class_name(p)
            kind = kinds.get(cname) if cname is not None else None
            if kind is None or not _is_result(p, p.creator):
                continue
            key = p.get_path()
            if key in sinked or key in seen:
                continue
            seen.add(key)
            out[t.name] = (kind, p)
    return out


SINKED_MANIFEST = "RESULTS_SINKED.json"


def write_sink_manifest(path: str = SINKED_MANIFEST) -> int:
    """Write every ``ResultNotify`` tag in the graph to ``path`` (setup root): what can ever reach RESULTS.jsonl.
    ``awaited.py add`` refuses a pattern that matches none of them (it could never turn READY)."""
    tags = sorted({j.tag for j in tk.sis_graph.jobs(update_graph=False) if isinstance(j, ResultNotify)})
    tmp = f"{path}.{os.getpid()}.tmp"  # every config load writes it (manager, guards, hash_snapshot) at once
    with open(tmp, "w") as f:
        json.dump({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "tags": tags}, f)
    os.replace(tmp, path)
    return len(tags)


def attach_result_sinks(kinds: dict = SINK_KINDS) -> int:
    """Give every result output of a ``kinds`` class its own sink (tag = its registered output name minus a trailing
    ``/summary``); call once, after the whole config is declared. Returns how many were attached."""
    todo = unsinked_results(kinds)
    for name, (kind, p) in todo.items():
        tag = name[: -len("/summary")] if name.endswith("/summary") else name
        notify_result(tag, {"run_dir" if kind in ("train", "rl") else "summary": p}, note=kind)
    return len(todo)
