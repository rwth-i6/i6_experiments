"""Sisyphus job for GRPO interactivity-alignment post-training (arXiv 2606.11167).

A thin Job that mirrors ``SpeechFinetune`` but for the RL trainer: it writes the
``moshi_family.rl.launcher`` YAML config and runs it under the same torchrun + PYTHONPATH machinery
(``finetune.launch_training``), so the lib (``moshi_family``) is on the path and the HF cache is wired
exactly as the SFT path. Unlike ``SpeechFinetune`` it needs **no arrow ``train_data``** (the GRPO data
is the per-axis ``SegmentSource``, not a teacher-forcing dataset), so it skips the duration/epoch
sizing; ``train_data`` is optional and only consumed by a real ``SeamlessSegmentSource``.

The saved adapter lands in the fork layout (``checkpoints/checkpoint_<step>/consolidated/
lora.safetensors``), so an RL-tuned model evaluates through the unchanged
``moshi_family_backend_spec(lora_rank=...)`` -- same overlay path as every other LoRA finetune here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar
import dataclasses
from pathlib import Path
from sisyphus import Job, Task, tk

from .finetune import (
    FinetuneAdapter,
    finetune_completed_fraction,
    launch_training,
    prepare_run_dir,
    render_launcher_fix_keys,
    render_train_perf_keys,
)


def _render_knowledge_keys(job: "RLFinetune") -> str:
    """Knowledge-GRPO keys (``moshi_family.rl.launcher._build_knowledge``), rendered only for
    ``segment_source="knowledge"`` (PersonaPlex, or base Moshi since 2026-10-02) -- every earlier config renders exactly
    as before."""
    if getattr(job, "segment_source", None) not in ("knowledge", "multitask"):
        return ""
    keys = f"""family: "{job.family}"
reward: "{getattr(job, "knowledge_reward", "knowledge")}"
reward_transcript: "{job.reward_transcript}"
rows_per_call: {job.rows_per_call}
context_frames: {job.context_frames}
probe_every: {job.probe_every}
probe_samples: {job.probe_samples}
log_every: {job.log_every}
skip_zero_signal: {str(bool(job.skip_zero_signal)).lower()}
advantage_split: {str(bool(getattr(job, "advantage_split", False))).lower()}
loss_norm: "{getattr(job, "loss_norm", "tokens")}"
brevity_weight: {getattr(job, "brevity_weight", 0.25)}
lr_schedule: "{getattr(job, "lr_schedule", "cosine")}"
garbled_weight: {getattr(job, "garbled_weight", 0.0)}
scale_std: {str(bool(getattr(job, "scale_std", True))).lower()}
questions_per_episode: {getattr(job, "questions_per_episode", 1)}
answer_end_pad_s: {getattr(job, "answer_end_pad_s", 1.0)}
"""
    if getattr(job, "ramble_weight", 0.0) or getattr(job, "long_capture_s", 0.0):  # absent at the defaults
        keys += (
            f"ramble_weight: {job.ramble_weight}\nlong_capture_s: {job.long_capture_s}\n"
            f"long_capture_every: {job.long_capture_every}\n"
        )
    if getattr(job, "knowledge_judge_version", "v1") != "v1":  # absent at the default (2026-10-11)
        keys += f'knowledge_judge_version: "{job.knowledge_judge_version}"\n'
    if getattr(job, "knowledge_judge_reasoning_tokens", 0):  # absent at the default (2026-10-18)
        keys += f"knowledge_judge_reasoning_tokens: {job.knowledge_judge_reasoning_tokens}\n"
    if getattr(job, "text_teacher", None):  # absent at the default (2026-10-11): text-mode OPD, rl.rewards.text_teacher
        keys += f'text_teacher: "{job.text_teacher}"\ntext_teacher_weight: {job.text_teacher_weight}\n'
    if getattr(job, "text_teacher_gate", None) is not None:  # absent at the default (2026-10-16): the qctx teacher gate
        keys += f'text_teacher_gate: "{job.text_teacher_gate.get()}"\n'
    if getattr(job, "opd_only", False):  # absent at the default (2026-10-16): distillation only, no GRPO advantage
        keys += "opd_only: true\n"
    if getattr(job, "text_teacher", None) == "qctx_traj":  # absent before 2026-10-30: trajectory distillation's weights
        keys += f"text_teacher_control_weight: {job.text_teacher_control_weight}\n"
        keys += f"text_teacher_hidden_weight: {job.text_teacher_hidden_weight}\n"
    if getattr(job, "knowledge_train_cycle", 0):  # absent at the default (2026-10-18): overfit diagnostics
        keys += f"knowledge_train_cycle: {job.knowledge_train_cycle}\n"
    if getattr(job, "teacher_grade_questions", 0):  # absent at the default (2026-10-16): the graded teacher pass
        keys += f"teacher_grade_questions: {job.teacher_grade_questions}\n"
    if getattr(job, "aux_tasks", None):  # absent at the default (2026-10-12): auxiliary prompt tasks, rl.data.aux_tasks
        mix = ", ".join(f"{k}: {float(v)}" for k, v in sorted(job.aux_tasks.items()))
        keys += f"aux_tasks: {{{mix}}}\nquestion_draw_offset: {job.question_draw_offset}\naux_seed: {job.aux_seed}\n"
        if getattr(job, "aux_prompt_set", "fixed") != "fixed":  # absent at the default
            keys += f'aux_prompt_set: "{job.aux_prompt_set}"\n'
        if getattr(job, "aux_echo_metric", "wer") != "wer":  # absent at the default (2026-10-16)
            keys += f'aux_echo_metric: "{job.aux_echo_metric}"\n'
    return keys + (f'init_lora: "{job.init_lora.get()}"\n' if getattr(job, "init_lora", None) is not None else "")


# Knobs the launcher reads for a run kind but whose renderer had no line for them (2026-10-12 audit): rendered only
# when they differ from the RLFinetune default, so every earlier config stays byte-identical.
# self-play: moshi_family.rl.launcher main() reads these for every PersonaPlex run (advantage split / component weights)
_SELFPLAY_EXTRA_KEYS = ("advantage_split", "scale_std", "brevity_weight", "garbled_weight", "ramble_weight")
# base-Moshi interactivity (synthetic / codes / seamless): main() reads these unconditionally. NOT brevity/garbled/
# ramble_weight: main() reads those only for PersonaPlex or knowledge,
# so rendering them would trip report_unread_config.
_INTERACTIVITY_EXTRA_KEYS = ("log_every", "skip_zero_signal", "probe_every", "loss_norm", "lr_schedule",
                             "advantage_split", "scale_std")  # fmt: skip
# every run kind (moshi_family.rl.launcher main() -> apply_rollout_text_sampler): the rollout TEXT sampler, "released"
# (T 0.7 / top-k 25, every run before 2026-10-12) or "t1" (T 1, no top-k = the trained pi)
_COMMON_EXTRA_KEYS = ("rollout_text_sampler",)


def _init_defaults() -> dict:
    """``RLFinetune.__init__``'s keyword defaults (the hash-relevant knobs' "unset" values)."""
    import inspect

    return {
        n: p.default
        for n, p in inspect.signature(RLFinetune.__init__).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


def _yaml_scalar(v) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    return f'"{v}"' if isinstance(v, str) else f"{v}"


def _render_non_default(job: "RLFinetune", keys) -> str:
    """One YAML line per knob in ``keys`` whose value differs from its ``__init__`` default; "" at the defaults."""
    defaults = _init_defaults()
    out = ""
    for k in keys:
        v = getattr(job, k, defaults[k])
        if v != defaults[k]:
            out += f"{k}: {_yaml_scalar(v)}\n"
    return out


def _render_interactivity_keys(job: "RLFinetune") -> str:
    """Base-Moshi interactivity GRPO (``segment_source`` synthetic / codes / seamless): trainer knobs, only when set."""
    return _render_non_default(job, _INTERACTIVITY_EXTRA_KEYS)


def _render_selfplay_keys(job: "RLFinetune") -> str:
    """PersonaPlex self-play GRPO keys (``moshi_family.rl.launcher._build_personaplex_selfplay``), rendered only for
    ``segment_source="selfplay"``."""
    return (
        f"""family: "{job.family}"
selfplay_policy: "{job.selfplay_policy}"
reward_transcript: "{job.reward_transcript}"
judge_rubric: "{job.out_judge_rubric.get()}"
convs_per_call: {job.convs_per_call}
conversation_s: {job.conversation_s}
conversation_s_start: {job.conversation_s_start if job.conversation_s_start is not None else job.conversation_s}
context_frames: {job.context_frames}
probe_every: {job.probe_every}
probe_samples: {job.probe_samples}
log_every: {job.log_every}
skip_zero_signal: {str(bool(job.skip_zero_signal)).lower()}
loss_norm: "{job.loss_norm}"
lr_schedule: "{job.lr_schedule}"
"""
        + _render_non_default(job, _SELFPLAY_EXTRA_KEYS)
        + _render_non_default(job, ("selfplay_stop_silent_s", "selfplay_stop_min_s", "selfplay_loss_norm_s"))
        + _render_partner_key(job)
    )


def _render_multitask_key(job: "RLFinetune") -> str:
    """Multi-task GRPO (``segment_source="multitask"``): the knowledge keys above plus ONE JSON line (valid YAML) with
    the trainer's axis order and the self-play builder's own keys (``moshi_family.rl.launcher`` multi-task branch)."""
    import json

    if getattr(job, "segment_source", None) != "multitask":
        return ""
    sp = job.multitask["selfplay"]
    mt = {
        "axis_cycle": list(job.multitask["axis_cycle"]),
        "selfplay": {
            "train_data": job.out_selfplay_manifest.get(),
            "judge_rubric": job.out_judge_rubric.get(),
            "selfplay_policy": "shared",
            "convs_per_call": job.convs_per_call,
            "conversation_s": job.conversation_s,
            "conversation_s_start": job.conversation_s_start
            if job.conversation_s_start is not None
            else job.conversation_s,
            "num_samples": sp["num_samples"],
            "probe_samples": sp["probe_samples"],
            "reward_transcript": sp["reward_transcript"],
            # the reward's own ASR (2026-10-26, moshi_family.rl.asr.fw_asr): only when set;
            # addon_python = a CreateVenv output
            **(
                {"asr": {k: (v.get() if hasattr(v, "get_path") else v) for k, v in sp["asr"].items()}}
                if sp.get("asr")
                else {}
            ),
            # early stop (2026-10-26): only when set, so every multi-task config before is unchanged
            **(
                {"selfplay_stop_silent_s": job.selfplay_stop_silent_s}
                if getattr(job, "selfplay_stop_silent_s", 0.0)
                else {}
            ),
            # no early stop before this many seconds (2026-10-27): only when set
            **({"selfplay_stop_min_s": job.selfplay_stop_min_s} if getattr(job, "selfplay_stop_min_s", 0.0) else {}),
            # multi-task partner channel (2026-10-26) and loss-normaliser pin: only when set
            **(
                {
                    "selfplay_partner": {
                        k: (v.get() if hasattr(v, "get_path") else v) for k, v in job.selfplay_partner.items()
                    }
                }
                if getattr(job, "selfplay_partner", None)
                else {}
            ),
            **(
                {"selfplay_loss_norm_s": job.selfplay_loss_norm_s}
                if getattr(job, "selfplay_loss_norm_s", None) is not None
                else {}
            ),
        },
    }
    if job.multitask.get("scorer_threads"):  # concurrent scoring (2026-10-26): only when set
        mt["scorer_threads"] = int(job.multitask["scorer_threads"])
    if job.multitask.get("max_staleness"):  # roll out step t+1 while step t scores (2026-10-27): only when set
        mt["max_staleness"] = int(job.multitask["max_staleness"])
    return f"multitask: {json.dumps(mt, sort_keys=True)}\n"


def _render_partner_key(job: "RLFinetune") -> str:
    """``init_lora`` and ``selfplay_partner`` (``moshi_family.rl.rollouts.partner_channel.DEFAULT_SPEC``, one JSON line
    = valid YAML), each rendered only when set -- every earlier self-play config renders exactly as before."""
    import json

    out = f'init_lora: "{job.init_lora.get()}"\n' if getattr(job, "init_lora", None) is not None else ""
    spec = getattr(job, "selfplay_partner", None)
    if not spec:
        return out
    spec = {k: (v.get() if hasattr(v, "get_path") else v) for k, v in spec.items()}
    return out + f"selfplay_partner: {json.dumps(spec, sort_keys=True)}\n"


def _render_rl_config(job: "RLFinetune") -> str:
    """Render the ``moshi_family.rl.launcher`` YAML (GRPO knobs; paper defaults)."""
    if getattr(job, "segment_source", None) in ("knowledge", "multitask"):
        train_data = job.out_knowledge_manifest.get()
    elif getattr(job, "segment_source", None) == "selfplay":
        train_data = job.out_selfplay_manifest.get()
    else:
        train_data = job.train_data.get() if job.train_data is not None else ""
    return (
        f"""# GRPO interactivity-alignment config (moshi_family.rl.launcher schema)
hf_repo_id: "{job.hf_repo_id}"
out_dir: "{job.out_rundir.get()}"
segment_source: "{job.segment_source}"
train_data: "{train_data}"
vad_backend: "{job.vad_backend}"
quality_asr: "{job.quality_asr}"
quality_asr_model: "{job.quality_asr_model or ""}"
quality_asr_num_beams: {getattr(job, "quality_asr_num_beams", 5)}
quality_asr_python: "{job.quality_asr_python.get() if getattr(job, "quality_asr_python", None) is not None else ""}"
max_steps: {job.max_steps}
grad_accum: {job.grad_accum}
num_samples: {job.num_samples}
group_micro_batch: {job.group_micro_batch}
capture_s: {job.capture_s}
lora_rank: {job.lora_rank}
lora_scaling: 2.0
lr: {job.lr}
warmup_steps: {job.warmup_steps}
grad_clip: 2.0
context_max_s: {job.context_max_s}
kl_beta: {job.kl_beta}
clip_eps: 0.2
save_every: {job.save_every}
seed: {job.seed}
"""
        + (
            _render_selfplay_keys(job)
            if getattr(job, "segment_source", None) == "selfplay"
            else (
                _render_knowledge_keys(job) + _render_multitask_key(job)
                if getattr(job, "segment_source", None) in ("knowledge", "multitask")
                else _render_interactivity_keys(job)
            )
        )
        + _render_non_default(job, _COMMON_EXTRA_KEYS)
        + render_launcher_fix_keys(
            getattr(job, "launcher_fixes", None), ("fp32_master_weights", "stable_softmax"), who="RL GRPO"
        )
        + render_train_perf_keys(
            # Training-speed keys (finetune.RL_FAST_TRAIN_PERF; runs.fast_train_hparams), only when set.
            # depformer_skip_masked = text-only log-prob forwards; no loader, so no prefetch.
            getattr(job, "train_perf", None) or {},
            ("contiguous_step_inputs", "fused_causal_attention", "fused_lora_add", "depformer_skip_masked"),
            who="RL GRPO",
        )
    )


_KNOWLEDGE_SOURCES, _SELFPLAY_SOURCES = ("knowledge", "multitask"), ("selfplay", "multitask")
#: Hash-relevant knobs that legitimately reach the run by another route than a same-named key of config.yaml:
#: knob -> (where it goes, the segment_sources that consume it; None = every run). Anything else that differs from its
#: __init__ default must appear in the rendered config (check_knobs_rendered).
KNOBS_CONSUMED_ELSEWHERE = {
    "rqmt": ("the run Task's SLURM request (not hashed when None)", None),
    "card": ("experiment_card.json/.md (not hashed)", None),
    "quality_judge": ("run(): the co-launched vLLM judge (RL_JUDGE_* env)", None),
    "judge_max_model_len": ("run(): the vLLM judge's max_model_len", None),
    "launcher_fixes": ("render_launcher_fix_keys (each set key checked below)", None),
    "train_perf": ("render_train_perf_keys (each set key checked below)", None),
    "knowledge_questions": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "knowledge_audio": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "knowledge_exclude": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "n_probe": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "knowledge_sources": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "knowledge_base_category": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "knowledge_balance": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "n_probe_per_category": ("knowledge_manifest.json", _KNOWLEDGE_SOURCES),
    "selfplay_scenarios": ("selfplay_manifest.json", _SELFPLAY_SOURCES),
    "n_probe_scenarios": ("selfplay_manifest.json", _SELFPLAY_SOURCES),
    "judge_rubric": ("judge_rubric.json (the rubric payload)", _SELFPLAY_SOURCES),
    "selfplay_reward": ("judge_rubric.json (the payload's reward spec)", _SELFPLAY_SOURCES),
}
#: knob -> its config key when the names differ
KNOB_CONFIG_KEY = {"knowledge_reward": "reward"}


def unrendered_knobs(job: "RLFinetune", text: str) -> list:
    """The hash-relevant knobs of ``job`` that differ from their ``__init__`` default but reach neither the rendered
    launcher config ``text`` (as a top-level ``key: `` line or a nested JSON ``"key": ``; a ``tk.Path`` value must
    appear verbatim) nor a route in :data:`KNOBS_CONSUMED_ELSEWHERE` that this run kind uses. Empty = all applied."""
    source = getattr(job, "segment_source", "synthetic")
    bad = []

    def rendered(key, value=None):
        if f"\n{key}: " not in text and f'"{key}": ' not in text:
            return False
        return not hasattr(value, "get_path") or value.get() in text

    for name, default in _init_defaults().items():
        value = getattr(job, name, default)
        if value == default:
            continue
        if name in KNOBS_CONSUMED_ELSEWHERE:
            consumers = KNOBS_CONSUMED_ELSEWHERE[name][1]
            if consumers is not None and source not in consumers:
                bad.append(name)
            elif name in ("launcher_fixes", "train_perf"):
                bad += [f"{name}.{k}" for k, v in sorted(value.items()) if v is not None and not rendered(k)]
            continue
        if not rendered(KNOB_CONFIG_KEY.get(name, name), value):
            bad.append(name)
    return bad


def check_knobs_rendered(job: "RLFinetune", text: str) -> None:
    """write_config's guard: a hashed knob the launcher never sees trains silently without it (2026-10-02: init_lora
    was not rendered for self-play, so a run "from p6" would have started from released PersonaPlex; 2026-10-12:
    self-play advantage_split/scale_std/brevity/garbled and the base-Moshi trainer knobs)."""
    bad = unrendered_knobs(job, text)
    if bad:
        raise RuntimeError(
            f"RLFinetune({getattr(job, 'segment_source', '?')}): knob(s) {bad} differ from their default but are not "
            "rendered into the launcher config (nor consumed via KNOBS_CONSUMED_ELSEWHERE) -- they would change the "
            "hash and nothing else"
        )


def _rl_render_shim(job: "RLFinetune", _batch_size: int, _max_steps: int) -> str:
    """Adapter ``render_config`` shim (must be a module-level fn, not a lambda -- the job is pickled by
    Sisyphus and a lambda is unpicklable). RL sizes nothing from the data, so the args are ignored."""
    return _render_rl_config(job)


if TYPE_CHECKING:  # go-to-definition target of launcher_module (run as a subprocess, never imported)
    from speech_llm.full_duplex.moshi_family.rl.launcher import main as rl_launcher_main  # noqa: F401

# The launcher_module + pythonpath_package are all ``launch_training`` reads off the adapter; the config is
# rendered by the job itself (no arrow sizing).
RL_LIB_ADAPTER = FinetuneAdapter(
    name="rl_grpo",
    batch_size=1,
    render_config=_rl_render_shim,
    launcher_module="moshi_family.rl.launcher",  # entry: main
    pythonpath_package="moshi_family",
)


@dataclasses.dataclass(frozen=True)
class _SelfplayKnobs:
    """Self-play / multi-task knobs of ``RLFinetune.__init__``."""

    segment_source: str
    quality_judge: str | None
    grad_accum: int
    num_samples: int
    rows_per_call: int
    init_lora: Any
    selfplay_scenarios: Any
    selfplay_policy: str
    conversation_s: float
    conversation_s_start: float | None
    convs_per_call: int
    judge_rubric: str
    n_probe_scenarios: int
    selfplay_reward: dict | None
    selfplay_partner: dict | None
    selfplay_stop_silent_s: float
    selfplay_stop_min_s: float
    selfplay_loss_norm_s: float | None
    multitask: dict | None


@dataclasses.dataclass(frozen=True)
class _KnowledgeKnobs:
    """Knowledge GRPO knobs of ``RLFinetune.__init__``: pool, probe, batching, reward shape."""

    segment_source: str
    quality_judge: str | None
    lora_rank: int
    family: str
    knowledge_questions: Any
    knowledge_audio: Any
    knowledge_exclude: Any
    n_probe: int
    reward_transcript: str
    rows_per_call: int
    context_frames: int
    probe_every: int
    probe_samples: int
    log_every: int
    skip_zero_signal: bool
    judge_max_model_len: int | None
    advantage_split: bool
    loss_norm: str
    brevity_weight: float
    lr_schedule: str
    garbled_weight: float
    ramble_weight: float
    long_capture_s: float
    long_capture_every: int
    scale_std: bool
    init_lora: Any
    questions_per_episode: int
    knowledge_reward: str
    answer_end_pad_s: float


@dataclasses.dataclass(frozen=True)
class _KnowledgePoolKnobs:
    """Broad-pool and judge-version knobs of ``RLFinetune.__init__``."""

    knowledge_reward: str
    knowledge_sources: tuple | None
    knowledge_base_category: str | None
    knowledge_balance: bool
    n_probe_per_category: int
    knowledge_judge_version: str
    knowledge_judge_reasoning_tokens: int


@dataclasses.dataclass(frozen=True)
class _TextTeacherKnobs:
    """Text-mode OPD knobs of ``RLFinetune.__init__``."""

    segment_source: str
    family: str
    reward_transcript: str
    skip_zero_signal: bool
    init_lora: Any
    questions_per_episode: int
    text_teacher: str | None
    text_teacher_weight: float
    text_teacher_gate: Any
    teacher_grade_questions: int
    opd_only: bool
    text_teacher_control_weight: float
    text_teacher_hidden_weight: float
    rollout_text_sampler: str


@dataclasses.dataclass(frozen=True)
class _AuxTaskKnobs:
    """Overfit-cycle, aux-task and rollout-sampler knobs of ``RLFinetune.__init__``."""

    segment_source: str
    family: str
    questions_per_episode: int
    text_teacher: str | None
    knowledge_train_cycle: int
    aux_tasks: dict | None
    question_draw_offset: int
    aux_seed: int
    aux_prompt_set: str
    aux_echo_metric: str
    rollout_text_sampler: str


def _selfplay_rubric_payload(k: _SelfplayKnobs) -> dict | None:
    """Check the self-play / multi-task knobs; -> the judge rubric payload shipped to the launcher (None otherwise)."""
    if k.segment_source not in ("selfplay", "multitask"):
        return None
    # imported here, in the manager: the worker running write_config cannot import selfplay_bench (its import
    # chain needs i6_core); the payload is pickled with the job and is not hashed (the hash has the digest)
    from .selfplay_bench import (
        SPJ2_REASON_CHARS,
        SPJ2_RUBRICS,
        judge_rubric_digest,
        rubric_json_schema,
        rubric_text_metrics,
    )

    assert k.judge_rubric in SPJ2_RUBRICS, k.judge_rubric
    # selfplay_reward (the recipe's reward spec): "rubric" (spj2 or selfplay_bench.SP_REWARD_RUBRICS) + the
    # keys of moshi_family.rl.rewards.selfplay.spec.DEFAULT_REWARD_SPEC (components, weights,
    # transcript format /
    # gap / source text, judge sampling), shipped to the launcher in the rubric JSON's "reward"
    spec = dict(k.selfplay_reward or {})
    rubric_name = spec.pop("rubric", k.judge_rubric)
    assert k.selfplay_reward is None or k.judge_rubric == "spj2_judge_v1", "name the rubric in selfplay_reward"
    unknown = set(spec) - {
        "components",
        "weights",
        "transcript_format",
        "transcript_gap_s",
        "transcript_overlap_words",
        "transcript_source",
        "judge_temperature",
        "judge_max_tokens",
        "judge_attempts",
        "rate_penalty",
    }
    assert not unknown, f"selfplay_reward: unknown keys {sorted(unknown)}"
    text, metrics = rubric_text_metrics(rubric_name)
    for c, m in (spec.get("components") or {}).items():
        assert all(x in metrics for x in ([m["shared"]] if "shared" in m else [m["a"], m["b"]])), (c, m)
    # default: the benchmark's rubric, schema and metric names, verbatim (the reward cannot drift from spj2)
    payload = {
        "name": rubric_name,
        "digest": judge_rubric_digest(rubric_name),
        "text": text,
        "schema": rubric_json_schema(metrics),
        "metrics": list(metrics),
        "reason_chars": SPJ2_REASON_CHARS,
        **({"reward": spec} if spec else {}),
    }
    assert k.selfplay_scenarios is not None and k.quality_judge, "self-play GRPO needs scenarios and the judge"
    assert k.judge_rubric in SPJ2_RUBRICS, k.judge_rubric
    assert k.selfplay_policy in ("shared", "two_lora"), k.selfplay_policy
    if k.segment_source == "selfplay":
        assert k.grad_accum % 2 == 0, "self-play: grad_accum counts (scenario, side) groups"
        assert k.convs_per_call % k.num_samples == 0, (k.convs_per_call, k.num_samples)
    assert k.init_lora is None or k.selfplay_policy == "shared", "init_lora with two_lora"
    return payload


def _check_selfplay_partner(selfplay_partner: dict | None, segment_source: str):
    """``selfplay_partner``: self-play / multi-task only, known keys, augment only with the Mimi round trip."""
    if selfplay_partner is None:
        return
    # moshi_family.rl.rollouts.partner_channel.DEFAULT_SPEC (validated in full by the launcher); noise_pool = a
    # DnsNoisePool output (tk.Path: a dependency of this job)
    assert segment_source in ("selfplay", "multitask"), "selfplay_partner: self-play or multi-task"
    unknown = set(selfplay_partner) - {
        "mimi_roundtrip",
        "augment",
        "noise_pool",
        "noise_ref_dbfs",
        "seed",
        "span_mask",
    }
    assert not unknown, f"selfplay_partner: unknown keys {sorted(unknown)}"
    assert selfplay_partner.get("mimi_roundtrip") or not selfplay_partner.get("augment"), "augment needs roundtrip"


def _check_multitask(k: _SelfplayKnobs):
    """``multitask`` (``segment_source="multitask"`` only): known keys, the axis cycle and the batch geometry."""
    if k.segment_source == "multitask":
        assert set(k.multitask or {}) <= {
            "axis_cycle",
            "selfplay",
            "selfplay_judge",
            "selfplay_judge_max_model_len",
            "scorer_threads",
            "max_staleness",
        }, sorted(k.multitask)
        sp = k.multitask["selfplay"]
        assert set(sp) - {"asr"} == {"num_samples", "probe_samples", "reward_transcript"}, sorted(sp)
        assert not sp.get("asr") or (
            sp["asr"].get("backend") == "faster_whisper"
            and set(sp["asr"]) <= {"backend", "model", "vad_threshold", "addon_python"}
            and sp["reward_transcript"] == "asr"
        ), sp["asr"]
        cyc = list(k.multitask["axis_cycle"])
        n_sp = cyc.count("selfplay")
        assert len(cyc) == k.grad_accum and n_sp % 2 == 0 and cyc.count("knowledge") + n_sp == len(cyc), cyc
        assert k.convs_per_call % sp["num_samples"] == 0, (k.convs_per_call, sp)
        # one model, one batch: the two generators must step the same number of rows (moshi_family.rl.multitask)
        assert 2 * k.convs_per_call == k.rows_per_call, (k.convs_per_call, k.rows_per_call)
        assert k.multitask["selfplay_judge"] and k.selfplay_policy == "shared" and k.init_lora is None, k.multitask
    else:
        assert k.multitask is None, "multitask: segment_source='multitask' only"


# The steps of ``RLFinetune.__init__``: functions of ``job``, not methods,
# because ``RLFinetuneV2`` runs that ``__init__`` on a shadow object that is not an ``RLFinetune``.
def _init_selfplay(job, k: _SelfplayKnobs):
    """Self-play and multi-task knobs (checked; ``judge_rubric_payload`` built here, in the manager)."""
    job.judge_rubric_payload = _selfplay_rubric_payload(k)
    job.selfplay_scenarios = k.selfplay_scenarios
    job.selfplay_policy = k.selfplay_policy
    job.conversation_s = k.conversation_s
    job.conversation_s_start = k.conversation_s_start
    job.convs_per_call = k.convs_per_call
    job.judge_rubric = k.judge_rubric
    job.selfplay_reward = k.selfplay_reward
    assert not k.selfplay_stop_silent_s or k.segment_source in ("selfplay", "multitask"), "selfplay_stop_silent_s"
    job.selfplay_stop_silent_s = float(k.selfplay_stop_silent_s)
    assert not k.selfplay_stop_min_s or k.selfplay_stop_silent_s, "selfplay_stop_min_s needs selfplay_stop_silent_s"
    job.selfplay_stop_min_s = float(k.selfplay_stop_min_s)
    # the constant loss normaliser's length (launcher loss_norm_len): None = conversation_s; pin it when the
    # conversation length changes so the per-token weight does not (2026-10-26, MT-1k v2: 120 s at 60 s's weight)
    assert k.selfplay_loss_norm_s is None or k.segment_source in ("selfplay", "multitask"), "selfplay_loss_norm_s"
    job.selfplay_loss_norm_s = None if k.selfplay_loss_norm_s is None else float(k.selfplay_loss_norm_s)
    _check_selfplay_partner(k.selfplay_partner, k.segment_source)
    job.selfplay_partner = k.selfplay_partner
    job.n_probe_scenarios = k.n_probe_scenarios
    _check_multitask(k)
    job.multitask = k.multitask


def _init_knowledge(job, k: _KnowledgeKnobs):
    """Knowledge GRPO knobs: the question pool, probe, rollout batching and the reward / advantage shape."""
    if k.segment_source in ("knowledge", "multitask"):
        assert k.knowledge_questions is not None and k.knowledge_audio is not None and k.quality_judge, (
            "knowledge GRPO needs questions, their audio and the judge"
        )
    job.family = k.family
    job.knowledge_questions = k.knowledge_questions
    job.knowledge_audio = k.knowledge_audio
    job.knowledge_exclude = k.knowledge_exclude
    job.n_probe = k.n_probe
    job.reward_transcript = k.reward_transcript
    job.rows_per_call = k.rows_per_call
    job.context_frames = k.context_frames
    job.probe_every = k.probe_every
    job.probe_samples = k.probe_samples
    job.log_every = k.log_every
    job.skip_zero_signal = k.skip_zero_signal
    job.judge_max_model_len = k.judge_max_model_len
    # knowledge GRPO: split advantage (correct z-scored + brevity mean-centred x 0.25) and Dr. GRPO's constant
    # per-sequence loss normaliser ("constant"; "tokens" = the paper's 1/N)
    job.advantage_split = k.advantage_split
    assert k.loss_norm in ("tokens", "constant"), k.loss_norm
    job.loss_norm = k.loss_norm
    # knowledge reward: weight of the brevity component (-min(words, 40) / 40 on correct rollouts);
    # 0 = correctness only
    job.brevity_weight = k.brevity_weight
    # after the warmup: "cosine" (to 0, as SFT) or "constant"
    assert k.lr_schedule in ("cosine", "constant"), k.lr_schedule
    job.lr_schedule = k.lr_schedule
    # knowledge reward: weight of the garbled-reply penalty component (-1 per token-soup rollout); 0 = off
    job.garbled_weight = k.garbled_weight
    # knowledge reward: weight of the ramble penalty (-1 per rollout the judge flags as off-topic or looping);
    # 0 = off
    job.ramble_weight = k.ramble_weight
    # knowledge GRPO: every long_capture_every-th step samples a long_capture_s reply window (0 = off). The KV
    # context must hold lead-in + question (<= 20 s) + that window, or the long rollouts run on a sliding window.
    assert (k.long_capture_s > 0) == (k.long_capture_every > 0), (k.long_capture_s, k.long_capture_every)
    assert k.long_capture_s == 0 or k.context_frames >= (k.long_capture_s + 20.0) * 12.5, (
        k.long_capture_s,
        k.context_frames,
    )
    job.long_capture_s = k.long_capture_s
    job.long_capture_every = k.long_capture_every
    # knowledge GRPO: False = Dr. GRPO's unscaled advantage (correct only mean-centred,
    # not divided by the group std)
    assert k.scale_std or k.advantage_split, "scale_std=False needs advantage_split"
    job.scale_std = k.scale_std
    # knowledge GRPO from an SFT adapter: a consolidated lora.safetensors (same rank/scaling), merged into the
    # frozen base (= pi_ref); checkpoints then hold the combined adapter at rank 2 x lora_rank
    assert k.init_lora is None or k.family == "personaplex", "init_lora: PersonaPlex only"
    job.init_lora = k.init_lora
    job.overlay_lora_rank = k.lora_rank * (2 if k.init_lora is not None else 1)
    # knowledge GRPO: questions per rollout (multi-question episodes; > 1 needs advantage_split, monologue,
    # brevity 0) and the text silence that ends a reply
    assert k.questions_per_episode == 1 or (k.advantage_split and k.reward_transcript == "monologue"), "episodes"
    job.questions_per_episode = k.questions_per_episode
    # the judge of the question->reply rollouts: "knowledge" (exact answer, TriviaQA) or "instruct" (1-5 rubric
    # against a reference reply; the prompts are spoken requests, speech_llm.instruct_prompts)
    # "instruct_mt" (2026-10-11): multi-turn instruct threads
    # (instruct_prompts.InstructThreadPrep rows) as episodes,
    # the last reply judged in context (moshi_family.rl.rewards.instruct_reward.InstructThreadReward)
    assert k.knowledge_reward in ("knowledge", "instruct", "instruct_mt"), k.knowledge_reward
    assert k.knowledge_reward != "instruct_mt" or (k.segment_source == "knowledge" and k.questions_per_episode == 1), (
        "instruct_mt: the threads set the turns"
    )
    job.knowledge_reward = k.knowledge_reward
    job.answer_end_pad_s = k.answer_end_pad_s


def _init_knowledge_pools(job, k: _KnowledgePoolKnobs):
    """Broad-spectrum knowledge pools and the correctness judge's version (checked)."""
    # broad-spectrum pools (moshi_family.rl.data.knowledge_segments):
    # further (category, questions, audio) sets next to
    # knowledge_questions/_audio (labelled knowledge_base_category), category-balanced draws, a fixed probe shard of
    # n_probe_per_category per category, and the correctness judge's prompt version (knowledge_reward.JUDGE_SYSTEMS)
    sources = None if k.knowledge_sources is None else tuple(dict(x) for x in k.knowledge_sources)
    if sources is not None:
        for x in sources:
            assert set(x) == {"category", "questions", "audio"}, sorted(x)
        assert k.knowledge_base_category, "knowledge_sources: name the main pool's category (knowledge_base_category)"
        assert len({x["category"] for x in sources} | {k.knowledge_base_category}) == len(sources) + 1
    assert not (k.knowledge_balance or k.n_probe_per_category) or sources, "balance/probe shard: broad pools only"
    assert k.knowledge_judge_version in ("v1", "v2_broad"), k.knowledge_judge_version
    assert k.knowledge_judge_version == "v1" or k.knowledge_reward == "knowledge", k.knowledge_judge_version
    job.knowledge_sources = sources
    job.knowledge_base_category = k.knowledge_base_category
    job.knowledge_balance = bool(k.knowledge_balance)
    job.n_probe_per_category = int(k.n_probe_per_category)
    job.knowledge_judge_version = k.knowledge_judge_version
    assert k.knowledge_judge_reasoning_tokens >= 0, k.knowledge_judge_reasoning_tokens
    assert not k.knowledge_judge_reasoning_tokens or k.knowledge_reward == "knowledge", k.knowledge_reward
    job.knowledge_judge_reasoning_tokens = int(k.knowledge_judge_reasoning_tokens)


def _init_text_teacher(job, k: _TextTeacherKnobs):
    """Text-mode on-policy distillation knobs (checked)."""
    # text-mode OPD (moshi_family.rl.rewards.text_teacher), ``text_teacher``:
    #   "base_text": the frozen base LM in text-only mode, a per-token teacher on the reply's content tokens
    #     (reverse KL x text_teacher_weight next to the GRPO loss);
    #   "qctx_speech": the frozen init with the question in its system prompt, on every reply frame;
    #   "qctx_traj": that teacher ROLLS OUT and the student learns its correct rollouts (forward KL on content /
    #     control frames + the depformer-input hidden state).
    # content / control frames + the depformer-input hidden state; Kim et al. 2026, arXiv 2610.34991)
    assert k.text_teacher in (None, "base_text", "qctx_speech", "qctx_traj"), k.text_teacher
    assert (k.text_teacher is None) == (float(k.text_teacher_weight) == 0.0), (k.text_teacher, k.text_teacher_weight)
    assert k.text_teacher is None or (
        k.family == "personaplex" and k.segment_source == "knowledge" and k.questions_per_episode == 1
    ), "text_teacher: PersonaPlex single-question knowledge GRPO only"
    job.text_teacher = k.text_teacher
    job.text_teacher_weight = float(k.text_teacher_weight)
    # ``text_teacher_gate``: a graded teacher pass's ``out_teacher_grades`` -- on a question the teacher got wrong
    # only the PAD/EPAD frames are distilled (the judge reward is the only content signal there)
    assert k.text_teacher_gate is None or k.text_teacher == "qctx_speech", "text_teacher_gate: qctx_speech only"
    job.text_teacher_gate = k.text_teacher_gate
    # ``teacher_grade_questions`` = N: no training; ONE rollout of released PersonaPlex with the question in the
    # system prompt on each of the first N training draws, graded by this job's reward -> out_teacher_grades
    assert not k.teacher_grade_questions or (
        k.family == "personaplex" and k.segment_source == "knowledge" and k.questions_per_episode == 1
        and k.text_teacher is None and k.init_lora is None and k.rollout_text_sampler == "released"
        and k.reward_transcript == "asr"
    ), (
        "teacher_grade_questions: released PersonaPlex, single-question knowledge, ASR transcripts, released "
        "sampler"
    )  # fmt: skip
    job.teacher_grade_questions = int(k.teacher_grade_questions)
    # ``opd_only``: the GRPO advantage is zeroed, every group takes the distillation-only update (rollouts still
    # judged and logged; moshi_family.rl.trainer.RLTrainerConfig.opd_only)
    assert not k.opd_only or (k.text_teacher is not None and k.skip_zero_signal), (
        "opd_only: needs text_teacher + skip_zero_signal"
    )
    job.opd_only = bool(k.opd_only)
    assert k.text_teacher != "qctx_traj" or k.opd_only, "qctx_traj: distillation only (opd_only)"
    assert k.text_teacher == "qctx_traj" or not (k.text_teacher_control_weight or k.text_teacher_hidden_weight), (
        "text_teacher_control_weight / _hidden_weight: qctx_traj only"
    )
    job.text_teacher_control_weight = float(k.text_teacher_control_weight)
    job.text_teacher_hidden_weight = float(k.text_teacher_hidden_weight)


def _init_aux_tasks(job, k: _AuxTaskKnobs):
    """Overfit cycle, auxiliary prompt tasks and the rollout text sampler (checked)."""
    # ``knowledge_train_cycle`` = N: train on the first N pool questions, repeated (overfit diagnostics: does the
    # loss fit questions it sees again?); the probe set stays held out
    assert not k.knowledge_train_cycle or (k.segment_source == "knowledge" and k.questions_per_episode == 1), (
        "knowledge_train_cycle: single-question knowledge GRPO only"
    )
    job.knowledge_train_cycle = int(k.knowledge_train_cycle)
    # auxiliary prompt tasks (moshi_family.rl.data.aux_tasks): ``{"knowledge": w, "sysq": w, "echo":
    # w}`` per-draw task
    # weights; ``question_draw_offset``: training draws start at that pool index (continuing from an RL init)
    assert k.aux_tasks is None or (
        set(k.aux_tasks) <= {"knowledge", "sysq", "echo"} and sum(float(v) for v in k.aux_tasks.values()) > 0
    ), k.aux_tasks
    assert k.aux_tasks is None or (
        k.family == "personaplex" and k.segment_source == "knowledge" and k.questions_per_episode == 1
    ), "aux_tasks: PersonaPlex single-question knowledge GRPO only"
    assert k.aux_tasks is not None or (k.question_draw_offset == 0 and k.aux_seed == 0), (
        "draw offset / seed: aux_tasks only"
    )
    assert k.text_teacher is None or k.aux_tasks is None, "aux_tasks with text_teacher: not implemented"
    job.aux_tasks = dict(sorted(k.aux_tasks.items())) if k.aux_tasks else None
    job.question_draw_offset = int(k.question_draw_offset)
    job.aux_seed = int(k.aux_seed)
    # "fixed" = the probes' own wordings; "varied" = 10 training paraphrases per task (rl.data.aux_tasks,
    # 2026-10-12)
    assert k.aux_prompt_set in ("fixed", "varied") and (k.aux_prompt_set == "fixed" or k.aux_tasks), k.aux_prompt_set
    job.aux_prompt_set = k.aux_prompt_set
    # the echo reward: 1 - min(1, WER) ("wer", every run before 2026-10-16) or 1 - min(1, CER) ("cer"; from
    # 2026-10-16: echo is rewarded with CER, not WER). Only meaningful with an echo task.
    assert k.aux_echo_metric in ("wer", "cer") and (
        k.aux_echo_metric == "wer" or float((k.aux_tasks or {}).get("echo", 0)) > 0
    ), f"aux_echo_metric {k.aux_echo_metric!r}: 'cer' needs an echo task in aux_tasks"
    job.aux_echo_metric = k.aux_echo_metric
    # the rollout TEXT sampler: "released" = the model's own (T 0.7 / top-k 25), "t1" = T 1 without top-k / top-p,
    # i.e. the pi GRPO trains (on-policy; Kolibri tech report). Rollouts and in-loop probes; audio unchanged.
    assert k.rollout_text_sampler in ("released", "t1"), k.rollout_text_sampler
    job.rollout_text_sampler = k.rollout_text_sampler


class RLFinetune(Job):
    """GRPO post-training of a moshi_family model (LoRA policy over a frozen base).

    The adapter is fixed (``RL_LIB_ADAPTER``) and set inside ``__init__`` so it never enters the hash;
    the run is identified by its GRPO knobs. ``segment_source="synthetic"`` + ``vad_backend="energy"``
    is the dependency-free smoke configuration (no real training signal, no ``silero-vad``)."""

    __sis_hash_exclude__: ClassVar[dict] = {
        "warmup_steps": 100,
        "grad_accum": 2,
        "group_micro_batch": 4,
        "capture_s": 12.0,
        "context_max_s": 30.0,
        "kl_beta": 0.01,
        "lora_rank": 128,
        "train_data": None,
        "quality_judge": None,
        "quality_asr": "whisper",
        "quality_asr_model": None,
        # reward-side Whisper beam width (2026-10-11;
        # moshi_family.rl.rewards.quality.ASR_NUM_BEAMS): excluded at 5 = every
        # earlier ASR arm; 1 = greedy (asr_bench 2026-10-05)
        "quality_asr_num_beams": 5,
        # the NeMo venv's python for quality_asr="parakeet" (2026-10-28;
        # moshi_family.rl.asr.parakeet_worker): excluded at
        # None = every earlier arm (none used parakeet: it needed NeMo in moshi_family_venv)
        "quality_asr_python": None,
        "rqmt": None,
        # Launcher setup fixes (finetune.LAUNCHER_FIX_PRESETS["rl_grpo"]; runs.launcher_fix_hparams):
        # excluded at None so every existing job keeps its hash; new runs pass the policy's dict.
        "launcher_fixes": None,
        # Training-speed switches (finetune.RL_FAST_TRAIN_PERF; runs.fast_train_hparams): excluded at
        # None so every existing job keeps its hash; new runs pass the policy's dict.
        "train_perf": None,
        # PersonaPlex knowledge GRPO (2026-09-29): excluded at their defaults, so
        # every existing (base-Moshi interactivity) job keeps its hash.
        "family": "moshi",
        "knowledge_questions": None,
        "knowledge_audio": None,
        "knowledge_exclude": None,
        "n_probe": 64,
        "reward_transcript": "monologue",
        "rows_per_call": 32,
        "context_frames": 750,
        "probe_every": 0,
        "probe_samples": 4,
        "log_every": 10,
        "skip_zero_signal": False,
        "judge_max_model_len": None,
        "advantage_split": False,
        "loss_norm": "tokens",
        "brevity_weight": 0.25,
        "lr_schedule": "cosine",
        "garbled_weight": 0.0,
        # ramble penalty + long reply windows (2026-10-02): excluded at their defaults (off)
        "ramble_weight": 0.0,
        "long_capture_s": 0.0,
        "long_capture_every": 0,
        "scale_std": True,
        "init_lora": None,
        "questions_per_episode": 1,
        # instruction-following GRPO (2026-10-03, moshi_family.rl.rewards.instruct_reward): excluded at the default
        "knowledge_reward": "knowledge",
        "answer_end_pad_s": 1.0,
        # broad-spectrum knowledge pools (2026-10-11): excluded at their defaults (TriviaQA only)
        "knowledge_sources": None,
        "knowledge_base_category": None,
        "knowledge_balance": False,
        "n_probe_per_category": 0,
        "knowledge_judge_version": "v1",
        # extra max_tokens per knowledge-judge call for a judge that reasons first (gpt-oss; 2026-10-18): excluded at 0
        "knowledge_judge_reasoning_tokens": 0,
        # text-mode on-policy distillation (2026-10-11, moshi_family.rl.rewards.text_teacher):
        # excluded at their defaults (off)
        "text_teacher": None,
        "text_teacher_weight": 0.0,
        # question-in-prompt OPD (2026-10-16): the teacher gate (a graded teacher pass's teacher_grades.jsonl) and the
        # grading pass itself; excluded at their defaults (off)
        "text_teacher_gate": None,
        "teacher_grade_questions": 0,
        "opd_only": False,
        # trajectory distillation (2026-10-30, text_teacher "qctx_traj"): its control / hidden-state weights;
        # excluded at 0
        "text_teacher_control_weight": 0.0,
        "text_teacher_hidden_weight": 0.0,
        # overfit diagnostics (2026-10-18): the first N training questions repeated; excluded at 0 (off)
        "knowledge_train_cycle": 0,
        # auxiliary prompt tasks (2026-10-12, moshi_family.rl.data.aux_tasks): excluded at their defaults (off)
        "aux_tasks": None,
        "question_draw_offset": 0,
        "aux_seed": 0,
        "aux_prompt_set": "fixed",
        # the echo reward's error rate (2026-10-16, rl.data.aux_tasks.ECHO_METRICS):
        # excluded at "wer" (every run before)
        "aux_echo_metric": "wer",
        # PersonaPlex self-play GRPO (2026-10-01): excluded at their defaults
        "selfplay_scenarios": None,
        "selfplay_policy": "shared",
        "conversation_s": 30.0,
        "conversation_s_start": None,
        "convs_per_call": 16,
        "judge_rubric": "spj2_judge_v1",
        "n_probe_scenarios": 16,
        # recipe-controlled self-play reward (2026-10-02): excluded at None = the spj2_judge_v1 reward of ppx_rl_sp_mono
        "selfplay_reward": None,
        # what each self-play side hears of its partner (2026-10-02): excluded at None = the sampled codes directly
        "selfplay_partner": None,
        # self-play early stop once every conversation of a call is silent this long (2026-10-26): excluded at 0 (off)
        "selfplay_stop_silent_s": 0.0,
        # ...but never before this many seconds of the conversation (2026-10-27): excluded at 0 (every run before)
        "selfplay_stop_min_s": 0.0,
        # self-play loss normaliser length in seconds (2026-10-26): excluded at None = conversation_s (every run before)
        "selfplay_loss_norm_s": None,
        # multi-task GRPO (2026-10-03): excluded at None
        "multitask": None,
        # rollout text sampler (2026-10-12, moshi_family.rl.rollouts.ppx_rollout.set_text_sampler):
        # excluded at "released"
        "rollout_text_sampler": "released",
    }

    @classmethod
    def hash(cls, parsed_args):
        """A self-play run's judge rubric TEXT is part of its hash (as ``selfplay_bench.SelfPlayJudgeV2``); every other
        job hashes exactly as before. The experiment ``card`` is never hashed."""
        parsed_args = {k: v for k, v in parsed_args.items() if k != "card"}
        if parsed_args.get("segment_source") not in ("selfplay", "multitask"):
            return super(RLFinetune, cls).hash(parsed_args)
        from .selfplay_bench import judge_rubric_digest

        rubric = (parsed_args.get("selfplay_reward") or {}).get("rubric", parsed_args["judge_rubric"])
        return super(RLFinetune, cls).hash({**parsed_args, "judge_rubric_digest": judge_rubric_digest(rubric)})

    def __init__(
        self,
        *,
        venv_python_path,
        hf_repo_id: str = "kyutai/moshiko-pytorch-bf16",
        segment_source: str = "synthetic",
        train_data=None,
        vad_backend: str = "silero",
        quality_judge: str | None = None,
        quality_asr: str = "whisper",
        quality_asr_model: str | None = None,
        quality_asr_num_beams: int = 5,
        quality_asr_python: tk.Path | None = None,
        max_steps: int = 3200,
        grad_accum: int = 2,
        num_samples: int = 16,
        group_micro_batch: int = 4,
        capture_s: float = 12.0,
        lora_rank: int = 128,
        lr: float = 2e-7,
        warmup_steps: int = 100,
        context_max_s: float = 30.0,
        kl_beta: float = 0.01,
        save_every: int = 800,
        seed: int = 0,
        rqmt: dict | None = None,
        launcher_fixes: dict | None = None,
        train_perf: dict | None = None,
        family: str = "moshi",
        knowledge_questions=None,
        knowledge_audio=None,
        knowledge_exclude=None,
        n_probe: int = 64,
        reward_transcript: str = "monologue",
        rows_per_call: int = 32,
        context_frames: int = 750,
        probe_every: int = 0,
        probe_samples: int = 4,
        log_every: int = 10,
        skip_zero_signal: bool = False,
        judge_max_model_len: int | None = None,
        advantage_split: bool = False,
        loss_norm: str = "tokens",
        brevity_weight: float = 0.25,
        lr_schedule: str = "cosine",
        garbled_weight: float = 0.0,
        ramble_weight: float = 0.0,
        long_capture_s: float = 0.0,
        long_capture_every: int = 0,
        scale_std: bool = True,
        init_lora=None,
        questions_per_episode: int = 1,
        knowledge_reward: str = "knowledge",
        answer_end_pad_s: float = 1.0,
        knowledge_sources: tuple | None = None,
        knowledge_base_category: str | None = None,
        knowledge_balance: bool = False,
        n_probe_per_category: int = 0,
        knowledge_judge_version: str = "v1",
        knowledge_judge_reasoning_tokens: int = 0,
        text_teacher: str | None = None,
        text_teacher_weight: float = 0.0,
        text_teacher_gate=None,
        teacher_grade_questions: int = 0,
        opd_only: bool = False,
        knowledge_train_cycle: int = 0,
        text_teacher_control_weight: float = 0.0,
        text_teacher_hidden_weight: float = 0.0,
        aux_tasks: dict | None = None,
        question_draw_offset: int = 0,
        aux_seed: int = 0,
        aux_prompt_set: str = "fixed",
        aux_echo_metric: str = "wer",
        selfplay_scenarios=None,
        selfplay_policy: str = "shared",
        conversation_s: float = 30.0,
        conversation_s_start: float | None = None,
        convs_per_call: int = 16,
        judge_rubric: str = "spj2_judge_v1",
        n_probe_scenarios: int = 16,
        selfplay_reward: dict | None = None,
        selfplay_partner: dict | None = None,
        selfplay_stop_silent_s: float = 0.0,
        selfplay_stop_min_s: float = 0.0,
        selfplay_loss_norm_s: float | None = None,
        multitask: dict | None = None,
        rollout_text_sampler: str = "released",
        card: dict | None = None,
    ):
        """Knowledge GRPO (``segment_source="knowledge"``, PersonaPlex or base Moshi): ``knowledge_questions`` (an
        ``LLMPreprocess`` out_hf) + ``knowledge_audio`` (their TTS, storage hf) are the prompts, minus any question in
        ``knowledge_exclude`` (e.g. the benchmark's validation split); ``n_probe`` of them are the fixed held-out probe
        (``probe_samples`` rollouts each every ``probe_every`` steps). ``reward_transcript``: what the judge reads
        (``monologue`` / ``asr``). ``rows_per_call``: rollouts per engine call (several questions' groups);
        ``context_frames``: the PersonaPlex KV context (any value >= the frames a rollout steps gives identical
        outputs). ``judge_max_model_len``: the co-launched vLLM judge's context (short prompts).

        Self-play GRPO (``family="personaplex"``, ``segment_source="selfplay"``): ``selfplay_scenarios`` (a
        ``selfplay_bench.SelfPlayTrainScenarioSet`` dataset) are the prompts, ``n_probe_scenarios`` of them the fixed
        probe; conversations of ``conversation_s_start`` (default ``conversation_s``) growing linearly to
        ``conversation_s`` over the run (the probe always at ``conversation_s``), ``convs_per_call`` per engine call, G
        = ``num_samples`` per scenario; the reward is the ``judge_rubric`` (spj2) judge, ``quality_judge`` serving it.
        ``selfplay_policy``: ``"shared"`` (one LoRA plays both sides) or ``"two_lora"`` (one per side).
        ``selfplay_stop_silent_s``: end a conversation once both its sides have been silent this long (per conversation
        since 2026-10-27; 0 = off; ``selfplay_stop_min_s``: never before that much of the conversation;
        ``moshi_family.rl.rollouts.ppx_selfplay`` "Early stop"; the probe always runs the whole slot).

        Multi-task GRPO (``segment_source="multitask"``, 2026-10-03; ``moshi_family.rl.multitask``): every step rolls
        out knowledge AND self-play groups on one shared LoRA, in the order ``multitask["axis_cycle"]`` (len =
        ``grad_accum``). The knowledge part takes the knowledge args (``num_samples``, ``probe_samples``,
        ``reward_transcript``, ``quality_judge``); the self-play part the self-play args plus ``multitask["selfplay"]``
        = ``{"num_samples", "probe_samples", "reward_transcript"}`` and its own judge ``multitask["selfplay_judge"]``
        (``selfplay_judge_max_model_len``). run() serves the two judges on the first two GPUs, the trainer on the
        last: ``rqmt`` gpu >= 3."""
        from .lib.experiment_card import check_card

        # experiment card (speech_llm.lib.experiment_card): not hashed, written by write_config
        self.card = check_card(card)
        if self.card is not None:
            self.out_card = self.output_path("experiment_card.json")
            self.out_card_md = self.output_path("experiment_card.md")
        assert family in ("moshi", "personaplex"), family
        # PersonaPlex runs knowledge or self-play GRPO; base Moshi the interactivity GRPO or (2026-10-02) knowledge GRPO
        assert family == "moshi" or segment_source in ("knowledge", "selfplay", "multitask"), (family, segment_source)
        assert segment_source not in ("selfplay", "multitask") or family == "personaplex", (family, segment_source)
        _init_selfplay(
            self,
            _SelfplayKnobs(
                segment_source=segment_source,
                quality_judge=quality_judge,
                grad_accum=grad_accum,
                num_samples=num_samples,
                rows_per_call=rows_per_call,
                init_lora=init_lora,
                selfplay_scenarios=selfplay_scenarios,
                selfplay_policy=selfplay_policy,
                conversation_s=conversation_s,
                conversation_s_start=conversation_s_start,
                convs_per_call=convs_per_call,
                judge_rubric=judge_rubric,
                n_probe_scenarios=n_probe_scenarios,
                selfplay_reward=selfplay_reward,
                selfplay_partner=selfplay_partner,
                selfplay_stop_silent_s=selfplay_stop_silent_s,
                selfplay_stop_min_s=selfplay_stop_min_s,
                selfplay_loss_norm_s=selfplay_loss_norm_s,
                multitask=multitask,
            ),
        )
        _init_knowledge(
            self,
            _KnowledgeKnobs(
                segment_source=segment_source,
                quality_judge=quality_judge,
                lora_rank=lora_rank,
                family=family,
                knowledge_questions=knowledge_questions,
                knowledge_audio=knowledge_audio,
                knowledge_exclude=knowledge_exclude,
                n_probe=n_probe,
                reward_transcript=reward_transcript,
                rows_per_call=rows_per_call,
                context_frames=context_frames,
                probe_every=probe_every,
                probe_samples=probe_samples,
                log_every=log_every,
                skip_zero_signal=skip_zero_signal,
                judge_max_model_len=judge_max_model_len,
                advantage_split=advantage_split,
                loss_norm=loss_norm,
                brevity_weight=brevity_weight,
                lr_schedule=lr_schedule,
                garbled_weight=garbled_weight,
                ramble_weight=ramble_weight,
                long_capture_s=long_capture_s,
                long_capture_every=long_capture_every,
                scale_std=scale_std,
                init_lora=init_lora,
                questions_per_episode=questions_per_episode,
                knowledge_reward=knowledge_reward,
                answer_end_pad_s=answer_end_pad_s,
            ),
        )
        _init_knowledge_pools(
            self,
            _KnowledgePoolKnobs(
                knowledge_reward=knowledge_reward,
                knowledge_sources=knowledge_sources,
                knowledge_base_category=knowledge_base_category,
                knowledge_balance=knowledge_balance,
                n_probe_per_category=n_probe_per_category,
                knowledge_judge_version=knowledge_judge_version,
                knowledge_judge_reasoning_tokens=knowledge_judge_reasoning_tokens,
            ),
        )
        self.adapter = RL_LIB_ADAPTER
        self.launcher_fixes = launcher_fixes
        self.train_perf = train_perf
        self.venv_python_path = venv_python_path
        self.hf_repo_id = hf_repo_id
        self.segment_source = segment_source
        self.train_data = train_data
        self.vad_backend = vad_backend
        # Content-quality reward: when ``quality_judge`` is set, run() co-launches that vLLM judge on a
        # 2nd GPU and the trainer scores turn/interruption replies with ASR->LLM relevance (paper sec. 3).
        self.quality_judge = quality_judge
        self.quality_asr = quality_asr
        self.quality_asr_model = quality_asr_model
        assert int(quality_asr_num_beams) >= 1, quality_asr_num_beams
        self.quality_asr_num_beams = int(quality_asr_num_beams)
        if quality_asr == "parakeet" and quality_asr_python is None:
            from .fdb import fdb_asr_venv  # NeMo; the reward ASR worker runs under it

            quality_asr_python = fdb_asr_venv()
        self.quality_asr_python = quality_asr_python
        _init_text_teacher(
            self,
            _TextTeacherKnobs(
                segment_source=segment_source,
                family=family,
                reward_transcript=reward_transcript,
                skip_zero_signal=skip_zero_signal,
                init_lora=init_lora,
                questions_per_episode=questions_per_episode,
                text_teacher=text_teacher,
                text_teacher_weight=text_teacher_weight,
                text_teacher_gate=text_teacher_gate,
                teacher_grade_questions=teacher_grade_questions,
                opd_only=opd_only,
                text_teacher_control_weight=text_teacher_control_weight,
                text_teacher_hidden_weight=text_teacher_hidden_weight,
                rollout_text_sampler=rollout_text_sampler,
            ),
        )
        _init_aux_tasks(
            self,
            _AuxTaskKnobs(
                segment_source=segment_source,
                family=family,
                questions_per_episode=questions_per_episode,
                text_teacher=text_teacher,
                knowledge_train_cycle=knowledge_train_cycle,
                aux_tasks=aux_tasks,
                question_draw_offset=question_draw_offset,
                aux_seed=aux_seed,
                aux_prompt_set=aux_prompt_set,
                aux_echo_metric=aux_echo_metric,
                rollout_text_sampler=rollout_text_sampler,
            ),
        )
        self.max_steps = max_steps
        self.grad_accum = grad_accum
        self.num_samples = num_samples
        self.group_micro_batch = group_micro_batch
        self.capture_s = capture_s
        self.lora_rank = lora_rank
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.context_max_s = context_max_s
        self.kl_beta = kl_beta
        self.save_every = save_every
        self.seed = seed
        self.out_config = self.output_path("config.yaml")
        self.out_rundir = self.output_path("run_dir", directory=True)
        if self.teacher_grade_questions:  # the graded teacher pass (launcher.teacher_grade_pass)
            self.out_teacher_grades = self.out_rundir.join_right("teacher_grades.jsonl")
        if segment_source in ("knowledge", "multitask"):
            self.out_knowledge_manifest = self.output_path("knowledge_manifest.json")
        if segment_source in ("selfplay", "multitask"):
            self.out_selfplay_manifest = self.output_path("selfplay_manifest.json")
            self.out_judge_rubric = self.output_path("judge_rubric.json")
        # GRPO is heavier per step than SFT (G rollouts + 3 forwards); give it more memory/time. The
        # quality reward adds a co-launched vLLM judge -> a 2nd GPU + more CPU/mem for ASR + the client.
        if rqmt is not None:
            self.rqmt = rqmt
        elif quality_judge is not None:
            self.rqmt = {"gpu": 2, "cpu": 8, "mem": 80, "time": 23}
        else:
            self.rqmt = {"gpu": 1, "cpu": 6, "mem": 48, "time": 23}

    def tasks(self):
        yield Task("write_config", mini_task=True)
        # resume="run": a SLURM time-limit kill is rescheduled by the manager; the launcher resumes from the latest
        # complete checkpoint (rl/launcher.py resume_from_checkpoint). Tasks are not hashed.
        yield Task("run", resume="run", rqmt=self.rqmt)

    def completed_fraction(self):
        return finetune_completed_fraction(self, self.adapter)

    def write_config(self):
        prepare_run_dir(self.out_rundir.get())
        if getattr(self, "card", None) is not None:
            from .lib.experiment_card import write_card

            write_card(self, self.out_card.get_path(), self.out_card_md.get_path())
        if self.segment_source in ("knowledge", "multitask"):
            import json

            manifest = {
                "questions": self.knowledge_questions.get(),
                "audio": self.knowledge_audio.get(),
                "exclude_questions": self.knowledge_exclude.get() if self.knowledge_exclude is not None else None,
                "n_probe": self.n_probe,
                "seed": self.seed,
            }
            if getattr(self, "knowledge_sources", None):  # broad pools only: older manifests stay byte-identical
                manifest.update(
                    sources=[
                        {"category": x["category"], "questions": x["questions"].get(), "audio": x["audio"].get()}
                        for x in self.knowledge_sources
                    ],
                    base_category=self.knowledge_base_category,
                    balance=self.knowledge_balance,
                    probe_per_category=self.n_probe_per_category,
                )
            with open(self.out_knowledge_manifest, "w") as f:
                json.dump(manifest, f, indent=1)
        if self.segment_source in ("selfplay", "multitask"):
            import json

            manifest = {
                "scenarios": self.selfplay_scenarios.get(),
                "n_probe": self.n_probe_scenarios,
                "seed": self.seed,
            }
            with open(self.out_selfplay_manifest, "w") as f:
                json.dump(manifest, f, indent=1)
            with open(self.out_judge_rubric, "w") as f:
                json.dump(self.judge_rubric_payload, f, indent=1)
        text = _render_rl_config(self)
        check_knobs_rendered(self, text)  # every non-default hashed knob reaches the launcher
        with open(self.out_config, "w") as f:
            f.write(text)

    def _run_two_judges(self):
        """Multi-task GRPO: the knowledge judge (``quality_judge``) on the first visible GPU, the self-play judge on the
        second, the trainer on the last; the launcher reads RL_JUDGE_* and RL_SP_JUDGE_*."""
        import os

        from .common import vllm_server

        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2").split(",")
        assert len(visible) >= 3, f"multi-task GRPO needs 3 GPUs (two judges + the trainer), got {visible}"
        saved = os.environ.get("CUDA_VISIBLE_DEVICES")
        mt = self.multitask
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible[0]
            with vllm_server(self.quality_judge, max_model_len=self.judge_max_model_len) as k_url:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible[1]
                with vllm_server(mt["selfplay_judge"], max_model_len=mt.get("selfplay_judge_max_model_len")) as s_url:
                    os.environ.update(
                        CUDA_VISIBLE_DEVICES=visible[-1],
                        RL_JUDGE_BASE_URL=k_url,
                        RL_JUDGE_MODEL=self.quality_judge,
                        RL_SP_JUDGE_BASE_URL=s_url,
                        RL_SP_JUDGE_MODEL=mt["selfplay_judge"],
                    )
                    launch_training(self, self.adapter)
        finally:
            if saved is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved

    #: The shared judge's vLLM memory share (``_run_shared_judge``): the rest of its card holds the reward Whisper.
    SHARED_JUDGE_GPU_MEM = 0.85

    def _run_shared_judge(self):
        """Multi-task GRPO with ONE judge model for both rewards (``multitask["selfplay_judge"] == quality_judge``,
        2026-10-18: a second card for a second grader is wasted): one vLLM server on the first visible GPU
        (``max_model_len`` = the larger of the two judges'), serving both RL_JUDGE_* and RL_SP_JUDGE_*; the trainer on
        the last GPU; the reward Whisper on the JUDGE's card (``RL_ASR_DEVICE=cuda:1``: the trainer process sees
        ``<trainer>,<judge>``, so its own card stays cuda:0 and ``launch_training`` still runs one rank, RLFinetune
        declaring 1 training GPU), so Whisper no longer takes turns with the rollouts (the launcher turns
        ``serialize_asr`` off). Placement only: nothing hashed or rendered changes."""
        import os

        from .common import vllm_server

        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
        assert len(visible) >= 2, f"shared-judge multi-task GRPO needs 2 GPUs (the judge + the trainer), got {visible}"
        mt = self.multitask
        lens = [int(x) for x in (self.judge_max_model_len, mt.get("selfplay_judge_max_model_len")) if x]
        saved = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible[0]
            with vllm_server(
                self.quality_judge,
                max_model_len=max(lens) if lens else None,
                gpu_memory_utilization=self.SHARED_JUDGE_GPU_MEM,
            ) as url:
                os.environ.update(
                    CUDA_VISIBLE_DEVICES=f"{visible[-1]},{visible[0]}",
                    RL_JUDGE_BASE_URL=url,
                    RL_JUDGE_MODEL=self.quality_judge,
                    RL_SP_JUDGE_BASE_URL=url,
                    RL_SP_JUDGE_MODEL=mt["selfplay_judge"],
                    RL_ASR_DEVICE="cuda:1",
                )
                launch_training(self, self.adapter)
        finally:
            os.environ.pop("RL_ASR_DEVICE", None)
            if saved is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved

    def run(self):
        # Reduce CUDA fragmentation OOMs (LoRA forward hit 93/93GB); the torchrun subprocess inherits this.
        import os

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if not self.quality_judge:
            launch_training(self, self.adapter)
            return
        if getattr(self, "multitask", None):
            if self.multitask["selfplay_judge"] == self.quality_judge:
                self._run_shared_judge()
            else:
                self._run_two_judges()
            return
        # Quality reward ON: reuse the shared retrieval seam to co-launch the vLLM judge on GPU0 and pin
        # the trainer to GPU1; the judge url/model reach the launcher via RL_JUDGE_BASE_URL/RL_JUDGE_MODEL
        # (launch_training inherits os.environ for its torchrun subprocess).
        import os

        from .lib.inference_harness import run_with_optional_retrieval

        self.retrieval_llm = self.quality_judge  # keys the GPU split in run_with_optional_retrieval
        self.retrieval_llm_max_model_len = getattr(self, "judge_max_model_len", None)

        def _drive(extra_args, extra_env):
            if extra_env:
                os.environ.update(extra_env)
            a = list(extra_args)
            if "--llm_base_url" in a:
                os.environ["RL_JUDGE_BASE_URL"] = a[a.index("--llm_base_url") + 1]
                os.environ["RL_JUDGE_MODEL"] = a[a.index("--llm_model_name") + 1]
            launch_training(self, self.adapter)

        run_with_optional_retrieval(self, _drive)


class KnowledgeDrawSubsets(Job):
    """Seen vs unseen TRAINING questions of the knowledge RL arms, for a memorisation-vs-transfer eval. ``manifest``: an
    arm's ``out_knowledge_manifest`` (single pool). The draw order is rebuilt by the arms' own
    ``moshi_family.rl.data.knowledge_segments.KnowledgeQuestionSource``, so draw ``i`` here is draw ``i`` there.
    ``seen``: ``n`` questions sampled (``seed``) from draws ``[0, seen_draws)``; ``unseen``: ``n`` from draws
    ``[unseen_from, end)``, which no arm of ``unseen_from // questions per step`` steps or fewer reached. Both are row
    subsets of the manifest's ``questions`` (an ``LLMPreprocess`` out_hf, i.e. ``knowledge_benchmark_py(data=...)``'s
    format). ``stats.json``: pool
    sizes and the chosen question ids."""

    def __init__(self, *, manifest: tk.Path, seen_draws: int, unseen_from: int, n: int = 1000, seed: int = 0):
        assert 0 < seen_draws <= unseen_from, (seen_draws, unseen_from)
        self.manifest = manifest
        self.seen_draws = seen_draws
        self.unseen_from = unseen_from
        self.n = n
        self.seed = seed
        self.out_seen = self.output_path("seen", directory=True)
        self.out_unseen = self.output_path("unseen", directory=True)
        self.out_stats = self.output_path("stats.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import json
        import sys

        import numpy as np
        from datasets import load_from_disk

        from .common import speech_llm_src

        sys.path.insert(0, speech_llm_src())
        from speech_llm.full_duplex.moshi_family.rl.data.knowledge_segments import KnowledgeQuestionSource

        src = KnowledgeQuestionSource(self.manifest.get())
        assert src.categories is None, "single-pool manifests only"
        pools = {"seen": src.train_ids[: self.seen_draws], "unseen": src.train_ids[self.unseen_from :]}
        assert not set(pools["seen"]) & set(pools["unseen"]) and not set(src.probe_ids) & set(pools["unseen"])
        questions = load_from_disk(json.loads(Path(self.manifest.get()).read_text())["questions"])
        rng = np.random.default_rng(self.seed)
        stats = {"n_train_pool": len(src.train_ids), "n_probe": len(src.probe_ids)}
        for name, out in (("seen", self.out_seen), ("unseen", self.out_unseen)):
            pool = pools[name]
            assert len(pool) >= self.n, f"{name}: pool {len(pool)} < n {self.n}"
            ids = sorted(int(pool[i]) for i in rng.choice(len(pool), size=self.n, replace=False))
            questions.select(ids).save_to_disk(out.get_path())
            stats[name] = {"pool": len(pool), "question_ids": ids}
            print(f"[draw-subsets] {name}: {self.n} of {len(pool)} pool questions", flush=True)
        with open(self.out_stats.get_path(), "w") as f:
            json.dump(stats, f, indent=1)
