"""The finetune adapters: per-architecture config renderers, the ``FinetuneAdapter`` instances, the training-speed
and launcher-fix presets (split out of ``finetune.py``, which re-exports every name: job pickles and callers resolve
``finetune.<name>``). ``SpeechFinetune`` itself stays in ``finetune.py``: a Job's work-dir id carries its module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable


if TYPE_CHECKING:
    from ..finetune import SpeechFinetune

    # go-to-definition targets of each adapter's launcher_module (run as ``python -m``, never imported);
    # check_launcher_entries.py ties them to the strings
    from i6_experiments.users.dorian_koch.speech_llm.legacy_fork.moshi_finetune_launcher import (  # noqa: F401
        main as legacy_moshi_main,
    )
    from speech_llm.full_duplex.internal_models.haru.finetune_launcher import main as haru_main  # noqa: F401
    from speech_llm.full_duplex.internal_models.moshi.finetune_launcher import main as moshi_main  # noqa: F401
    from speech_llm.full_duplex.external_models.moshirag.finetune_launcher import main as moshirag_main  # noqa: F401
    from speech_llm.full_duplex.internal_models.personaplex.finetune_launcher import main as personaplex_main  # noqa: F401


# --------------------------------------------------------------------------- #
# Adapter: everything architecture-specific, bundled as data.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FinetuneAdapter:
    """Per-architecture training recipe consumed by :class:`SpeechFinetune`.

    Args:
        name: stable identifier; this is the *only* thing the adapter contributes
            to a job's Sisyphus hash (see ``SpeechFinetune.hash``), so refactoring
            the callables below never re-hashes existing runs.
        batch_size: training batch size (also used to size ``max_steps`` per epoch).
        render_config: ``(job, batch_size, max_steps) -> str`` returning the full
            ``config.yaml`` text for this architecture's trainer.
        launcher_module: dotted module run as ``python -m <module> <config.yaml>``.
        pythonpath_package: importable package whose dir + parent are prepended to the
            training subprocess's ``PYTHONPATH`` (e.g. ``"moshi_family"``, or a fork's
            ``"moshi_finetune"``); located lazily on the compute node -- in the JOB's venv,
            not the manager's -- so the manager env need not have it installed.
        progress: ``(metrics_file_relpath, json_field)`` tail-read for
            ``completed_fraction`` (defaults to moshi-finetune's metrics file).
    """

    name: str
    batch_size: int
    render_config: Callable[["SpeechFinetune", int, int], str]
    launcher_module: str
    pythonpath_package: str
    progress: tuple[str, str] = ("metrics.train.jsonl", "percent_done")

    # --- what DOWNSTREAM work needs to know about this architecture -------------------------
    # These were previously restated by hand at every consumer, or buried where nothing could read
    # them: `overlay_kind` was a string literal repeated at each ResolveOverlayCheckpoint call, and
    # `base_model` was trapped inside render_config's functools.partial, invisible to the recipe.
    # Declaring them on the adapter means a training run can describe itself (see
    # sis_recipe/doriank/runs.py) and a consumer never has to know which family it is holding.
    #
    # Safe to add: SpeechFinetune.hash() replaces the adapter with adapter.name, so extra fields
    # here cannot move any existing job's hash.
    #: Discriminator for ResolveOverlayCheckpoint: how the trained delta sits on the base model.
    overlay_kind: str = "lora"
    #: HF repo of the frozen base this architecture finetunes.
    base_model: str = ""
    #: Filename of the trained weights inside a checkpoint dir.
    weights_name: str = "lora.safetensors"


def train_data_specs(train_data) -> list[tuple[object, float]]:
    """Normalise ``SpeechFinetune.train_data`` to ``[(path, weight), ...]``.

    Accepts either a single ``tk.Path`` (weight 1.0) or a **list of ``(path, weight)`` tuples** for
    an on-the-fly weighted mix. Weights are relative; the loader normalises them.

    ⚠ Must be a list of tuples, NOT a ``{path: weight}`` dict. Sisyphus discovers a job's inputs by
    traversing its constructor arguments and does **not** walk dict *keys*, so a Path in key position
    creates no dependency edge: the job looks runnable immediately and starts before its training
    data exists (observed as `write_config` failing with "neither a `Dataset` directory nor a
    `DatasetDict` directory" while the corpus was still being written).
    """
    assert not hasattr(train_data, "items"), (
        "train_data must be a single Path or a list of (path, weight) tuples -- a dict keyed by "
        "Path silently loses the Sisyphus dependency edge (see docstring)"
    )
    if isinstance(train_data, (list, tuple)):
        # each entry is (path, weight) or (path, weight, window_sec); a set window_sec marks a
        # full-conversation corpus the loader slices to a random window_sec window per draw.
        specs = [(t[0], float(t[1]), (float(t[2]) if len(t) > 2 and t[2] else None)) for t in train_data]
        assert specs, "train_data mix is empty"
        assert all(w > 0 for _, w, _ in specs), f"train_data weights must be positive, got {[w for _, w, _ in specs]}"
        return specs
    return [(train_data, 1.0, None)]


# --------------------------------------------------------------------------- #
# Moshi adapter: byte-identical to the original MoshiFinetune config template.
# --------------------------------------------------------------------------- #
def _render_moshi_finetune_config(job: "SpeechFinetune", batch_size: int, max_steps: int, *, hf_repo_id: str) -> str:
    """Render a moshi-finetune ``config.yaml``. Architecture-agnostic except the base
    model repo, so Moshi and (scaffolded) PersonaPlex share it.

    Extra knobs come from ``job.hparams`` (a plain dict) so the job signature never grows: ``lr``
    (default 2e-6) and ``full_finetuning`` (default False -> LoRA; True -> full-FT: LoRA off +
    save the full model). Text-replay is NOT supported by the fork (owned-launcher feature)."""
    hp = getattr(job, "hparams", None) or {}
    full_ft = bool(hp.get("full_finetuning", False))
    run_dir = job.out_rundir.get()
    return f"""
# data
data:
  eval_data: '{job.eval_data.get() if job.eval_data is not None else ""}' # Fill
  shuffle: true
  train_data: '{_single_train_data_path(job)}' # single corpus only (fork schema has no mix key)

# model
moshi_paths:
  hf_repo_id: "{hf_repo_id}"

full_finetuning: {str(full_ft).lower()}
lora:
  enable: {str(not full_ft).lower()} # False when full_finetuning
  rank: {job.lora_rank}
  scaling: 2.
  ft_embed: false # Optional, set to True if you want to finetune the embedding layer

first_codebook_weight_multiplier: 100.
text_padding_weight: .5

# optim
duration_sec: {job.duration_sec}
batch_size: {batch_size}
max_steps: {max_steps}
gradient_checkpointing: true
optim:
  lr: {hp.get("lr", 2e-6)}
  weight_decay: 0.1
  pct_start: 0.05

# other
seed: {getattr(job, "seed", 0)}
log_freq: 1
eval_freq: 100
do_eval: {"true" if job.eval_data is not None else "false"}
do_ckpt: true
ckpt_freq: 100
overwrite_run_dir: true

save_adapters: {str(not full_ft).lower()} # False when full_finetuning

run_dir: "{run_dir}"  # Fill
"""


def _render_personaplex_config(job: "SpeechFinetune", batch_size: int, max_steps: int, *, hf_repo_id: str) -> str:
    """Render the PersonaPlex training config (consumed by internal_models.personaplex.finetune_launcher, NOT the
    moshi_finetune schema). Paper values (arXiv 2602.06053): Adam+cosine, depformer LR 4e-6 /
    temporal 2e-6, batch 32, 24,576 steps, 163.84 s seq, full finetune; loss down-weights + system
    -prompt masking live in the launcher's duplex_ce_loss. ``system_prompt_key`` lets service rows
    carry a per-row role prompt (column "context"); QA rows fall back to the default persona."""
    return f"""# PersonaPlex finetune config (personaplex_finetune_launcher schema)
hf_repo_id: "{hf_repo_id}"
{_train_data_yaml(job, supports_mix=False)}
out_dir: "{job.out_rundir.get()}"
max_steps: {max_steps}
duration_sec: {job.duration_sec}
# Single-GPU (this cluster, for now): freeze the backbone, full-FT the depformer + heads; small
# per-GPU batch + grad-accum (effective batch 8). For the paper recipe use train_scope=full +
# multi-GPU torchrun + grad_accum to effective batch 32.
train_scope: "heads"
per_gpu_batch: 1
grad_accum: 8
lr_temporal: 2e-6
lr_depformer: 4e-6
warmup_steps: 200
grad_clip: 1.0
save_every: 500
log_every: 5
seed: {getattr(job, "seed", 0)}
system_prompt_key: "context"
"""


MOSHI_ADAPTER = FinetuneAdapter(
    name="moshi",
    batch_size=16,
    overlay_kind="lora",
    base_model="kyutai/moshiko-pytorch-bf16",
    weights_name="lora.safetensors",
    render_config=partial(_render_moshi_finetune_config, hf_repo_id="kyutai/moshiko-pytorch-bf16"),
    launcher_module="i6_experiments.users.dorian_koch.speech_llm.legacy_fork.moshi_finetune_launcher",  # entry: main
    pythonpath_package="moshi_finetune",
)


# PersonaPlex on the OWNED moshi_family lib (Phase 5): same paper recipe + config schema, but the
# launcher builds on internal_models.personaplex (no fork) via the SHARED moshi_family.training.train_loop, and
# runs in moshi_family_venv. New ``name`` -> fresh hash (intended; this is the fork->lib migration).
# pythonpath_package="moshi_family" is located via the lib path launch_training now adds to PYTHONPATH.
PERSONAPLEX_LIB_ADAPTER = FinetuneAdapter(
    name="personaplex_lib",
    batch_size=32,
    overlay_kind="personaplex_heads",
    base_model="nvidia/personaplex-7b-v1",
    weights_name="trained_heads.safetensors",
    render_config=partial(_render_personaplex_config, hf_repo_id="nvidia/personaplex-7b-v1"),
    launcher_module="moshi_family.personaplex.finetune_launcher",  # entry: main
    pythonpath_package="moshi_family",
)


#: Every training-speed launcher key (``moshi_family.training.train_perf``)
#: and its YAML type, in render order. A launcher reads only the keys that apply to its model; each
#: renderer names the subset it supports and refuses the rest (see :func:`render_train_perf_keys`).
TRAIN_PERF_KEYS = {
    "contiguous_step_inputs": bool,
    "fused_causal_attention": bool,
    "fused_lora_add": bool,
    "depformer_skip_masked": bool,
    "sft_bmm_depformer": bool,
    "triton_stable_ce": bool,
    "prefetch_batches": int,
    "length_bucket_pool": int,
}


def render_train_perf_keys(hp: dict, supported, *, who: str, rendered_elsewhere=()) -> str:
    """YAML lines for the training-speed keys ``hp`` sets, in :data:`TRAIN_PERF_KEYS` order; "" when none.

    Rendered ONLY when set, so an arm without them renders a config byte-identical to before the keys
    existed (and its launcher falls back to the historical kernels). A key this launcher cannot act on
    raises instead of vanishing: it is in the hashed ``hparams``, so ignoring it would make a new job
    that trains exactly like the old one -- the "knob that does nothing" trap.
    ``rendered_elsewhere``: keys the template already renders itself (base Moshi's ``prefetch_batches``)."""
    unsupported = sorted(
        k for k in TRAIN_PERF_KEYS if k not in supported and k not in rendered_elsewhere and hp.get(k) is not None
    )
    if unsupported:
        raise ValueError(f"{who}: training-speed key(s) {unsupported} do not apply to this launcher")
    out = ""
    for k, typ in TRAIN_PERF_KEYS.items():
        if k in supported and hp.get(k) is not None:
            out += f"{k}: {str(bool(hp[k])).lower()}\n" if typ is bool else f"{k}: {int(hp[k])}\n"
    return out


def _render_personaplex_lora_config(
    job: "SpeechFinetune", batch_size: int, max_steps: int, *, hf_repo_id: str, train_scope: str = "lora"
) -> str:
    """Render a PersonaPlex LoRA config (``internal_models.personaplex.finetune_launcher``, train_scope=lora).

    ``train_scope="full"`` (``PERSONAPLEX_LIB_FULL_ADAPTER``, 2026-09-23): the same template for a FULL
    finetune -- no ``lora_*`` keys, and no ``fused_lora_add`` (refused). On more than one GPU the launcher
    shards it with FSDP2 and fp32 master weights. The LoRA output is byte-identical to before the kwarg.

    Unlike :func:`_render_personaplex_config` (which predates per-arm knobs and hardcodes everything),
    every training knob here comes from ``job.hparams``, with defaults equal to the base-Moshi A-arms
    so a PersonaPlex arm and its Moshi counterpart differ only where declared. Emits ONLY keys the
    launcher reads -- ``report_unread_config`` fails the run on anything else. The text-stream keys
    (``emit_epad``, ``onset_floor``, ``text_lead_frames``) render as ``null`` when unset, so the
    launcher falls back to ``interleave_text``'s defaults.

    ``system_prompt_key`` / ``voice_codes_key`` name the per-row prompt columns
    (``AttachPersonaPrompts`` writes ``context`` and ``voice_codes``)."""
    hp = getattr(job, "hparams", None) or {}
    _lr = hp.get("lr", 1e-6)

    def _opt_bool(k):
        return "null" if hp.get(k) is None else str(bool(hp[k])).lower()

    _tlf = "null" if hp.get("text_lead_frames") is None else int(hp["text_lead_frames"])
    assert train_scope in ("lora", "full"), train_scope
    full = train_scope == "full"
    who = "PersonaPlex full FT" if full else "PersonaPlex LoRA"
    # The optional blocks, each rendered ONLY when its knob is set: an arm without them gets a config
    # byte-identical to before they existed. Validated in this order; each block renders ABOVE the one before it.
    blocks = [
        # training-speed switches (PERSONAPLEX_FAST_HPARAMS); the launcher's defaults are the historical kernels
        render_train_perf_keys(hp, [k for k in TRAIN_PERF_KEYS if not (full and k == "fused_lora_add")], who=who),
        _ppx_loss_weight_yaml(hp, who),
        _ppx_user_text_yaml(hp, who, full=full),
        _ppx_optimizer_yaml(hp, who),
        _ppx_turn_tail_yaml(hp, who),
        _ppx_floor_yaml(hp, who),
        _ppx_knowledge_yaml(hp, who),
        _ppx_aux_yaml(hp, who),
        _ppx_row_selection_yaml(hp, who),
        _ppx_word_spans_yaml(hp, who),
        _ppx_eval_yaml(job, hp, who),
        _ppx_distill_yaml(hp, who, full=full),
        _ppx_speech_branch_yaml(hp, who, full=full),
        _ppx_lora_frozen_bottom_yaml(hp, who, full=full),
    ]
    perf = "".join(reversed(blocks))
    scope_block = (
        'train_scope: "full"\n' if full else f'train_scope: "lora"\nlora_rank: {job.lora_rank}\nlora_scaling: 2.0\n'
    )
    return (
        f"""# PersonaPlex {"full" if full else "LoRA"} finetune config (moshi_family.personaplex.finetune_launcher, \
train_scope={train_scope})
hf_repo_id: "{hf_repo_id}"
{_train_data_yaml(job, supports_mix=False)}
out_dir: "{job.out_rundir.get()}"
max_steps: {max_steps}
duration_sec: {job.duration_sec}
{scope_block}gradient_checkpointing: {str(bool(hp.get("gradient_checkpointing", True))).lower()}
per_gpu_batch: {hp.get("per_gpu_batch", 1)}
grad_accum: {hp.get("grad_accum", 4)}
lr_temporal: {_yaml_float(hp.get("temporal_lr", _lr))}
lr_depformer: {_yaml_float(hp.get("depth_lr", 2 * _lr))}
warmup_steps: {hp.get("warmup_steps", 500)}
grad_clip: {_yaml_float(hp.get("grad_clip", 1.0))}
save_every: {hp.get("save_every", 100)}
log_every: 10
seed: {getattr(job, "seed", 0)}
system_prompt_key: "{hp.get("system_prompt_key", "context")}"
voice_codes_key: "{hp.get("voice_codes_key") or ""}"
silence_frames: {int(hp.get("silence_frames", 6))}
swap_channels: {"true" if hp.get("swap_channels") else "false"}
stored_user_augment: {"true" if hp.get("stored_user_augment") else "false"}
emit_epad: {_opt_bool("emit_epad")}
onset_floor: {_opt_bool("onset_floor")}
text_lead_frames: {_tlf}
word_overlap: {"null" if hp.get("word_overlap") is None else chr(34) + hp["word_overlap"] + chr(34)}
loss_norm: "{hp.get("loss_norm", "weight")}"
"""
        + perf
        + render_launcher_fix_keys(
            hp,
            ("resume_data_position", "fp32_master_weights", "stable_softmax", "nonfinite_aux_check", "item_rng"),
            who=who,
            rendered_elsewhere=("loss_norm",),
        )
    )


# --- the optional blocks of _render_personaplex_lora_config: each validates its knobs (ValueError) and returns its
# YAML lines, "" when its knobs are unset. Path knobs are tk.Paths in hparams, so the run depends on them.


def _path_str(p) -> str:
    """A tk.Path (anything with ``.get()``) as its path, else ``str(p)``."""
    return p.get() if hasattr(p, "get") else str(p)


def _ppx_loss_weight_yaml(hp: dict, who: str) -> str:
    out = ""
    # EPAD's own text-loss weight (2026-09-23, ablation ab_epad1); absent = EPAD weighted as PAD.
    if hp.get("text_epad_weight") is not None:
        if not hp.get("emit_epad"):
            raise ValueError(f"{who}: text_epad_weight needs emit_epad=True")
        out = f"text_epad_weight: {_yaml_float(hp['text_epad_weight'])}\n" + out
    # Loss-weight overrides (2026-09-25, ablations ab2_pad05 / ab2_usersem):
    # absent = PAD at the paper's 0.3 and the user stream's semantic codebook weighted as acoustic.
    if hp.get("text_pad_weight") is not None:
        out = f"text_pad_weight: {_yaml_float(hp['text_pad_weight'])}\n" + out
    if hp.get("user_semantic_weight") is not None:
        out = f"user_semantic_weight: {_yaml_float(hp['user_semantic_weight'])}\n" + out
    # Each half's factor in the training objective (2026-12-23, the text-only / audio-only SFT arms); absent = 1.0.
    for key in ("text_loss_weight", "audio_loss_weight"):
        if hp.get(key) is not None:
            out = f"{key}: {_yaml_float(hp[key])}\n" + out
    return out


#: User-text knobs that only mean something together with ``user_text_loss_weight``.
_USER_TEXT_DEPENDENT_KEYS = (
    "user_text_delay_frames",
    "user_text_lr",
    "user_text_head_warmup_steps",
    "knowledge_user_text",
    "user_text_layer",
    "user_text_input_stream",
    "user_text_input_lr",
)
#: Of those, the ones whose 0 / 0.0 is a real value (layer 0, no delay, an LR of 0): set = not None. The rest are
#: switches whose falsy value means off.
_USER_TEXT_VALUE_KEYS = frozenset({"user_text_delay_frames", "user_text_lr", "user_text_layer", "user_text_input_lr"})


def _ppx_user_text_yaml(hp: dict, who: str, *, full: bool) -> str:
    """The user-text head + input-stream YAML; "" without ``user_text_loss_weight``, where any dependent knob is
    refused (a value knob also at 0: ``user_text_layer=0`` is layer 0, not unset)."""
    # The user-text head (2026-10-12, ablation ab2_usertext; ``train_data_common.user_text_loss``): its loss weight,
    # and optionally its target delay (frames) and LR. The launcher refuses the delay / LR without the weight.
    if hp.get("user_text_loss_weight") is None:
        orphans = [
            k for k in _USER_TEXT_DEPENDENT_KEYS if (hp.get(k) is not None if k in _USER_TEXT_VALUE_KEYS else hp.get(k))
        ]
        if hp.get("user_text_loss_kind") not in (None, "ce"):
            orphans.append("user_text_loss_kind")
        if orphans:
            raise ValueError(f"{who}: {', '.join(orphans)} without user_text_loss_weight")
        return ""
    if float(hp["user_text_loss_weight"]) <= 0:
        raise ValueError(f"{who}: user_text_loss_weight must be > 0, got {hp['user_text_loss_weight']!r}")
    if full or not hp.get("swap_channels"):
        raise ValueError(f"{who}: user_text_loss_weight needs LoRA and a two-sided (swap_channels) codes corpus")
    return _ppx_user_text_head_yaml(hp, who) + _ppx_user_text_input_yaml(hp, who)


def _ppx_user_text_head_yaml(hp: dict, who: str) -> str:
    ut = f"user_text_loss_weight: {_yaml_float(hp['user_text_loss_weight'])}\n"
    if hp.get("user_text_delay_frames") is not None:
        ut += f"user_text_delay_frames: {int(hp['user_text_delay_frames'])}\n"
    if hp.get("user_text_lr") is not None:
        ut += f"user_text_lr: {_yaml_float(hp['user_text_lr'])}\n"
    if hp.get("user_text_head_warmup_steps"):
        ut += f"user_text_head_warmup_steps: {int(hp['user_text_head_warmup_steps'])}\n"
    # the head's input layer (2026-10-13, ablation ab2_usertext_kn_w02_mid): rendered ONLY when not the default
    # "last" (= text_linear's input); an int = the residual stream after transformer layer k (0-based)
    if hp.get("user_text_layer") not in (None, "last"):
        ut += f"user_text_layer: {int(hp['user_text_layer'])}\n"
    # the head's loss (2026-10-13, ablation ab2_usertext_kn_w02_ctc): rendered ONLY when not the default "ce"
    # (framewise CE); "ctc" = CTC within each user turn span + PAD CE outside (train_data_common.user_text_ctc_loss)
    if hp.get("user_text_loss_kind") not in (None, "ce"):
        if hp["user_text_loss_kind"] != "ctc":
            raise ValueError(f"{who}: user_text_loss_kind must be 'ce' or 'ctc', got {hp['user_text_loss_kind']!r}")
        ut += f'user_text_loss_kind: "{hp["user_text_loss_kind"]}"\n'
    # the knowledge items' user words too (2026-10-12)
    if hp.get("knowledge_user_text"):
        if not hp.get("knowledge_data"):
            raise ValueError(f"{who}: knowledge_user_text needs knowledge_data")
        ut += "knowledge_user_text: true\n"
    return ut


def _ppx_user_text_input_yaml(hp: dict, who: str) -> str:
    # The user text fed back as an INPUT stream (2026-10-18; moshi_family.training.user_text_stream).
    # The stream feeds the CE head's argmax: CE, last layer only.
    if not hp.get("user_text_input_stream"):
        if hp.get("user_text_input_lr") is not None:
            raise ValueError(f"{who}: user_text_input_lr without user_text_input_stream")
        return ""
    if hp.get("user_text_loss_kind") not in (None, "ce") or hp.get("user_text_layer") not in (None, "last"):
        raise ValueError(f"{who}: user_text_input_stream needs the CE head on the last layer")
    if hp.get("user_text_input_lr") is None:
        raise ValueError(f"{who}: user_text_input_stream needs user_text_input_lr")
    if hp.get("knowledge_data") and not hp.get("knowledge_user_text"):
        raise ValueError(f"{who}: user_text_input_stream with knowledge_data needs knowledge_user_text")
    return f"user_text_input_stream: true\nuser_text_input_lr: {_yaml_float(hp['user_text_input_lr'])}\n"


def _ppx_optimizer_yaml(hp: dict, who: str) -> str:
    out = ""
    # AdamW decoupled weight decay (2026-09-25, ablation ab2_wd); absent = 0.0 in the launcher.
    if hp.get("weight_decay") is not None:
        out = f"weight_decay: {_yaml_float(hp['weight_decay'])}\n"
    # The LR schedule of every param group (2026-10-13, ablation ab2_constlr; train_loop.lr_scale):
    # rendered ONLY when not the default cosine.
    if hp.get("lr_schedule") not in (None, "cosine"):
        if hp["lr_schedule"] != "constant":
            raise ValueError(f"{who}: lr_schedule must be 'cosine' or 'constant', got {hp['lr_schedule']!r}")
        out = f'lr_schedule: "{hp["lr_schedule"]}"\n' + out
    return out


def _ppx_distill_yaml(hp: dict, who: str, *, full: bool) -> str:
    """``distill_alpha`` (SALAD-style distillation, ``moshi_family.training.salad_teacher``) as YAML, "" when unset or
    0; refused (ValueError) for a full finetune, the knowledge mix, length bucketing, the user-text head or any
    per-frame loss weight, none of which the teacher pass or the KL implements."""
    # SALAD-style distillation from a privileged-context speech teacher (2026-12-05;
    # moshi_family.training.salad_teacher): the
    # distilled content frames' text CE x (1 - alpha) + alpha x forward KL to the LoRA-off init with the heard user
    # words
    # in its system prompt. Rendered only when set and nonzero (absent = off, every config before).
    if not hp.get("distill_alpha"):
        return ""
    alpha = float(hp["distill_alpha"])
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"{who}: distill_alpha must be in (0, 1], got {alpha}")
    if full or hp.get("knowledge_data") or hp.get("length_bucket_pool") or hp.get("user_text_loss_weight") is not None:
        raise ValueError(f"{who}: distill_alpha needs LoRA, the plain loader (no knowledge mix, no length bucketing) "
                         "and "
                         "no user-text head")  # fmt: skip
    # the KL carries no per-frame weight, so none of the weights the CE it replaces could carry (review 2026-12-05)
    weighted = [k for k in ("floor_weight", "turn_tail_weight", "train_row_weights", "train_word_spans", "train_censor")
                if hp.get(k) is not None]  # fmt: skip
    if weighted:
        raise ValueError(f"{who}: distill_alpha with per-frame loss weights {weighted}: not built")
    return f"distill_alpha: {_yaml_float(alpha)}\n"


def _ppx_speech_branch_yaml(hp: dict, who: str, *, full: bool) -> str:
    """``speech_branch_layers`` (Lychee-FD-style speech branch over the top k temporal layers,
    ``moshi_family.modules.speech_branch``) as YAML, "" when unset or 0; LoRA only (the branch shares the frozen base
    weights and trains its own adapters)."""
    k = int(hp.get("speech_branch_layers") or 0)
    if not k:
        return ""
    if full or hp.get("user_text_loss_weight") is not None or hp.get("user_text_input_stream"):
        raise ValueError(f"{who}: speech_branch_layers needs LoRA and no user-text head / input stream")
    return f"speech_branch_layers: {k}\n"


def _ppx_lora_frozen_bottom_yaml(hp: dict, who: str, *, full: bool) -> str:
    """``lora_frozen_bottom_layers`` (the LoRA of the bottom k temporal layers stays at its zero init, so those layers
    are the released model's; ``finetune_launcher._set_trainable``) as YAML, "" when unset or 0; LoRA only."""
    k = int(hp.get("lora_frozen_bottom_layers") or 0)
    if not k:
        return ""
    if full:
        raise ValueError(f"{who}: lora_frozen_bottom_layers needs LoRA (train_scope lora)")
    return f"lora_frozen_bottom_layers: {k}\n"


def _ppx_turn_tail_yaml(hp: dict, who: str) -> str:
    # Assistant-side loss down-weight on long turns (2026-09-25, ablation ab2_turntail03): turn_tail_weight on the
    # assistant's text + audio targets more than turn_tail_s (default 10) into a continuous assistant turn.
    # turn_tail_s always renders with it, turn_tail_gap_s only when set (absent = the launcher's 1.0 s).
    if hp.get("turn_tail_weight") is None:
        if hp.get("turn_tail_s") is not None or hp.get("turn_tail_gap_s") is not None:
            raise ValueError(f"{who}: turn_tail_s / turn_tail_gap_s without turn_tail_weight")
        return ""
    if hp.get("floor_weight") is not None or hp.get("knowledge_data") is not None:
        raise ValueError(f"{who}: turn_tail_weight goes with neither floor_weight nor knowledge_data")
    gap = hp.get("turn_tail_gap_s")
    gap = "" if gap is None else f"turn_tail_gap_s: {_yaml_float(gap)}\n"
    return (
        f"turn_tail_weight: {_yaml_float(hp['turn_tail_weight'])}\n"
        f"turn_tail_s: {_yaml_float(hp.get('turn_tail_s', 10.0))}\n" + gap
    )


def _ppx_floor_yaml(hp: dict, who: str) -> str:
    # Context weight at floor-available frames (2026-09-24, ablation ab_epad1_floor).
    # The launcher asserts onset_floor and no text lead.
    if hp.get("floor_weight") is None:
        return ""
    if not hp.get("onset_floor") or hp.get("text_lead_frames"):
        raise ValueError(f"{who}: floor_weight needs onset_floor=True and no text_lead_frames")
    return (
        f"floor_weight: {_yaml_float(hp['floor_weight'])}\n"
        f"floor_quiet_ms: {_yaml_float(hp.get('floor_quiet_ms', 200.0))}\n"
    )


def _ppx_knowledge_yaml(hp: dict, who: str) -> str:
    """The knowledge-mix YAML block ("" without ``knowledge_data``); raises on orphan or clashing knobs."""
    # Synthetic knowledge dialogues at a stratified in-batch share (2026-09-25, ablation ab_epad1_know30).
    # ``knowledge_data`` is a ``KnowledgeDialogueCodes`` output;
    # the launcher refuses it together with floor_weight / length bucketing.
    if hp.get("knowledge_data") is None:
        if hp.get("knowledge_user_augment"):
            raise ValueError(f"{who}: knowledge_user_augment without knowledge_data")
        if hp.get("knowledge_train_rows") is not None:
            raise ValueError(f"{who}: knowledge_train_rows without knowledge_data")
        if hp.get("knowledge_share") is not None or hp.get("knowledge_meta") is not None:
            raise ValueError(f"{who}: knowledge_share / knowledge_meta without knowledge_data")
        return ""
    share = float(hp["knowledge_share"])
    # 1.0 = knowledge items only (ab2_knowonly_3p, 2026-09-29); the launcher refuses 1.0 together with aux_data.
    if not 0.0 < share <= 1.0:
        raise ValueError(f"{who}: knowledge_share must be in (0, 1], got {share}")
    if hp.get("floor_weight") is not None or hp.get("length_bucket_pool"):
        raise ValueError(f"{who}: the knowledge mix has no floor weight and no length bucketing")
    kd = _path_str(hp["knowledge_data"])
    concat = ""
    # ... each knowledge item = 2-4 dialogues back to back (2026-09-25, ablation ab_epad1_know30_concat):
    # ``knowledge_meta`` = ``KnowledgeConcatMeta.out_meta``,
    # ``knowledge_concat`` = the scheme's knobs (``moshi_family.corpora.knowledge_concat.ConcatCfg``), as one JSON line.
    if (hp.get("knowledge_meta") is None) != (hp.get("knowledge_concat") is None):
        raise ValueError(f"{who}: knowledge_meta and knowledge_concat go together")
    if hp.get("knowledge_meta") is not None:
        km = _path_str(hp["knowledge_meta"])
        kc = json.dumps(dict(hp["knowledge_concat"]), sort_keys=True)
        concat = f'knowledge_meta: "{km}"\nknowledge_concat: {kc}\n'
    # ... and the knowledge rows' user stream from their stored augmented variants (2026-09-28, knowledge corpus v7)
    if hp.get("knowledge_user_augment"):
        concat += "knowledge_user_augment: true\n"
    # ... and only these knowledge-corpus rows (2026-09-29, ablation ab2_know_known: ``KnowledgeKnownScore.out_rows``)
    if hp.get("knowledge_train_rows") is not None:
        concat += f'knowledge_train_rows: "{_path_str(hp["knowledge_train_rows"])}"\n'
    return f'knowledge_data: "{kd}"\nknowledge_share: {_yaml_float(share)}\n' + concat


def _ppx_aux_yaml(hp: dict, who: str) -> str:
    """The aux-corpus YAML block ("" without ``aux_data``); needs the knowledge mix, shares must sum < 1."""
    # A second conversational corpus in the knowledge mix at its own stratified share (2026-09-28, ablation
    # ab2_mix_jre_oy_know: JRE + Open Yap + knowledge; ``train_data.build_knowledge_mix_loader(aux_path=)``).
    if hp.get("aux_data") is None:
        if any(
            hp.get(k) is not None
            for k in ("aux_share", "aux_train_rows", "aux_train_row_weights", "aux_train_word_spans")
        ):
            raise ValueError(
                f"{who}: aux_share / aux_train_rows / aux_train_row_weights / aux_train_word_spans without aux_data"
            )
        return ""
    if hp.get("knowledge_data") is None:
        raise ValueError(f"{who}: aux_data rides on the knowledge mix: it needs knowledge_data")
    aux_share = float(hp["aux_share"])
    # the loader's own check (``build_knowledge_mix_loader``), here at graph time: a mix that leaves no primary item in
    # some batch of the run (it depends on the batch size) would otherwise fail only at training start
    from speech_llm.full_duplex.moshi_family.training.share_schedule import check_primary_item_room

    try:
        check_primary_item_room(float(hp["knowledge_share"]), aux_share, int(hp.get("per_gpu_batch", 1)))
    except ValueError as e:
        raise ValueError(f"{who}: {e}") from e
    aux = f'aux_data: "{_path_str(hp["aux_data"])}"\naux_share: {_yaml_float(aux_share)}\n'
    if hp.get("aux_train_rows") is not None:
        aux += f'aux_train_rows: "{_path_str(hp["aux_train_rows"])}"\n'
    # ... and the aux corpus's own row weights / flagged-word spans (POLICY_2026_09_29): each exactly when the primary
    # has the matching knob (the loader refuses a mismatch; refused here first, at render time).
    for key, primary in (
        ("aux_train_row_weights", "train_row_weights"),
        ("aux_train_word_spans", "train_word_spans"),
    ):
        if (hp.get(key) is None) != (hp.get(primary) is None):
            raise ValueError(f"{who}: {key} and {primary} go together (each corpus of the mix needs its own)")
        if hp.get(key) is not None:
            aux += f'{key}: "{_path_str(hp[key])}"\n'
    return aux


def _ppx_row_selection_yaml(hp: dict, who: str) -> str:
    out = ""
    # A row subset of train_data (2026-09-28, the episode-edge filter; ``persona_prompts.EpisodeEdgeRows.out_rows``).
    if hp.get("train_rows") is not None:
        out = f'train_rows: "{_path_str(hp["train_rows"])}"\n'
    # Per-row loss weights (2026-09-28, the monologue down-weight; ``row_filters.ThresholdRowWeights.out_weights``).
    if hp.get("train_row_weights") is not None:
        if hp.get("floor_weight") is not None or hp.get("turn_tail_weight") is not None:
            raise ValueError(f"{who}: train_row_weights goes with neither floor_weight nor turn_tail_weight")
        out = f'train_row_weights: "{_path_str(hp["train_row_weights"])}"\n' + out
    return out


def _ppx_word_spans_yaml(hp: dict, who: str) -> str:
    """Flagged-word / censor YAML lines; raises on half-set pairs or clashes with floor / turn-tail weights."""
    # Flagged-word loss weights / the censored-assistant sidecar (2026-09-28b, ablations ab2_wordmask / ab2_wordw01 /
    # ab2_beep; ``row_filters.FlaggedWordSpans.out_spans`` / ``CensorFlaggedWords.out_dir``).
    if (hp.get("train_word_spans") is None) != (hp.get("train_word_weight") is None):
        raise ValueError(f"{who}: train_word_spans and train_word_weight go together")
    if hp.get("train_word_spans") is not None or hp.get("train_censor") is not None:
        if hp.get("floor_weight") is not None or hp.get("turn_tail_weight") is not None:
            raise ValueError(
                f"{who}: train_word_spans / train_censor go with neither floor_weight nor turn_tail_weight"
            )
        if hp.get("aux_data") is not None and hp.get("train_censor") is not None:
            raise ValueError(f"{who}: train_censor is not implemented with aux_data")
    out = ""
    if hp.get("train_word_spans") is not None:
        ww = float(hp["train_word_weight"])
        if not 0.0 <= ww < 1.0:
            raise ValueError(f"{who}: train_word_weight must be in [0, 1), got {ww}")
        pad = ""
        # ... and each flagged word's AUDIO span widened by this many frames on both sides (POLICY_2026_09_29:
        # e.g. 1 = one frame in each direction). Rendered ONLY when set (> 0).
        if hp.get("train_word_pad_frames"):
            pf = hp["train_word_pad_frames"]
            if isinstance(pf, bool) or int(pf) != pf or int(pf) < 0:
                raise ValueError(f"{who}: train_word_pad_frames must be a non-negative int, got {pf!r}")
            pad = f"train_word_pad_frames: {int(pf)}\n"
        ws = _path_str(hp["train_word_spans"])
        out = f'train_word_spans: "{ws}"\ntrain_word_weight: {_yaml_float(ww)}\n' + pad
    elif hp.get("train_word_pad_frames"):
        raise ValueError(f"{who}: train_word_pad_frames needs train_word_spans")
    if hp.get("train_censor") is not None:
        out = f'train_censor: "{_path_str(hp["train_censor"])}"\n' + out
    return out


def _ppx_eval_yaml(job: "SpeechFinetune", hp: dict, who: str) -> str:
    """The held-out eval YAML block from ``job.eval_data`` (not an hparam); "" without it."""
    # Held-out validation loss (2026-09-25, p6). ``job.eval_data`` (the SpeechFinetune constructor argument, so the run
    # depends on it; never an hparam, check_hparams_destination) is a fixed ``heldout_set`` window set (e.g.
    # ``PersonaHeldoutSet`` "heldout"), ``eval_every`` the cadence in optimizer steps (the launcher also evaluates
    # step 0).
    eval_data = getattr(job, "eval_data", None)
    if eval_data is None:
        if any(hp.get(k) is not None for k in ("eval_every", "eval_subset", "eval_full_every")):
            raise ValueError(f"{who}: eval_every / eval_subset / eval_full_every without eval_data")
        return ""
    every = int(hp.get("eval_every") or 0)
    if every <= 0:
        raise ValueError(f"{who}: eval_data needs hparams eval_every > 0")
    ed = _path_str(eval_data)
    # The cheap cadence (2026-09-25): a fixed ``eval_subset``-window subset every ``eval_every`` steps, the whole
    # set every ``eval_full_every``; rendered ONLY when set (p6's first config stays byte-identical without it).
    sub = ""
    if (hp.get("eval_subset") is None) != (hp.get("eval_full_every") is None):
        raise ValueError(f"{who}: eval_subset and eval_full_every go together")
    if hp.get("eval_subset") is not None:
        n_sub, full_every = int(hp["eval_subset"]), int(hp["eval_full_every"])
        if n_sub <= 0 or full_every <= 0 or full_every % every:
            raise ValueError(f"{who}: eval_subset > 0 and eval_full_every a multiple of eval_every ({every})")
        sub = f"eval_subset: {n_sub}\neval_full_every: {full_every}\n"
    return f'eval_data: "{ed}"\neval_every: {every}\n' + sub


#: Training-speed preset for FUTURE PersonaPlex LoRA arms (2026-09-23).
#: Merge it into an arm's ``hparams`` -- that is a new hash, i.e. a new arm, so
#: it is never applied to a running or finished one (p2/p3 do not use it). Every entry computes the same
#: training step as without it, to bf16 rounding (guard ``check_train_perf.py``); prefetching yields the
#: same batches bit for bit. Not in here, because they change the EXPERIMENT and not just its speed:
#: ``length_bucket_pool`` (batch composition / data order), ``per_gpu_batch`` and ``gradient_checkpointing``.
PERSONAPLEX_FAST_HPARAMS = {
    "contiguous_step_inputs": True,
    "fused_causal_attention": True,
    "fused_lora_add": True,
    "depformer_skip_masked": True,
    "prefetch_batches": 2,
}

#: A PersonaPlex FULL finetune (2026-09-23, p5): the same switches minus the LoRA one.
PERSONAPLEX_FULL_FAST_HPARAMS = {k: v for k, v in PERSONAPLEX_FAST_HPARAMS.items() if k != "fused_lora_add"}

#: The same for every other family (2026-09-23), each restricted to what its launcher can act on
#: (``moshi_family.training.train_perf`` has the table). New arms get these from policy epoch POLICY_2026_09_23
#: (``runs.RULE_FAST_TRAIN`` / ``runs.fast_train_hparams``); never merge them into an existing arm.
#: base Moshi: prefetch is already on (``prefetch_batches`` renders 2 for every arm).
MOSHI_FAST_HPARAMS = {
    "contiguous_step_inputs": True,
    "fused_causal_attention": True,
    "fused_lora_add": True,
    "depformer_skip_masked": True,
}
#: A full finetune has no LoRA to fuse.
MOSHI_FULL_FAST_HPARAMS = {k: v for k, v in MOSHI_FAST_HPARAMS.items() if k != "fused_lora_add"}
#: batch 1 with an all-ones loss mask: no depformer row to skip; no prefetch (the batch builder runs the
#: model's ARC conditioner on the GPU).
MOSHIRAG_FAST_HPARAMS = {"contiguous_step_inputs": True, "fused_causal_attention": True, "fused_lora_add": True}
#: HF trunk (no fused causal attention); stage0 has no LoRA.
AUDEX_STAGE0_FAST_TRAIN_PERF = {"contiguous_step_inputs": True, "depformer_skip_masked": True, "prefetch_batches": 2}
AUDEX_STAGE1_FAST_TRAIN_PERF = {**AUDEX_STAGE0_FAST_TRAIN_PERF, "fused_lora_add": True}
#: depformer_skip_masked = text-only log-prob forwards (the GRPO loss reads text only); no loader.
RL_FAST_TRAIN_PERF = {
    "contiguous_step_inputs": True,
    "fused_causal_attention": True,
    "fused_lora_add": True,
    "depformer_skip_masked": True,
}
#: family -> preset. SpeechFinetune families are keyed by adapter name; Audex by stage.
FAST_TRAIN_PRESETS = {
    "moshi_lib": MOSHI_FAST_HPARAMS,
    "moshi_lib_full": MOSHI_FULL_FAST_HPARAMS,
    "moshirag_lib": MOSHIRAG_FAST_HPARAMS,
    "personaplex_lib_lora": PERSONAPLEX_FAST_HPARAMS,
    "personaplex_lib_full": PERSONAPLEX_FULL_FAST_HPARAMS,
    "audex_stage0": AUDEX_STAGE0_FAST_TRAIN_PERF,
    "audex_stage1": AUDEX_STAGE1_FAST_TRAIN_PERF,
    "rl_grpo": RL_FAST_TRAIN_PERF,
}

#: Launcher setup fixes from the 2026-09-23 code-sharing review, per family. Each launcher
#: reads its keys with a default that reproduces the old behaviour, and the renderers emit them ONLY
#: when set, so an existing arm renders the same config and keeps its hash. New arms get them from
#: policy epoch POLICY_2026_09_23 (``runs.RULE_LAUNCHER_FIXES`` / ``runs.launcher_fix_hparams``); never
#: merge them into an existing arm. Base Moshi has every piece already (fp32 masters from
#: RULE_FP32_MASTER_WEIGHTS, resume unconditionally since 2026-09-16) except one:
#:  * ``ddp_static_graph=False`` -- DDP(static_graph=True) never all-reduces a module returning the
#:    LMOutput dataclass, so every multi-GPU base-Moshi LoRA arm trained unsynchronised replicas
#:    (found 2026-09-23; a no-op on one GPU, and absent from full finetunes, which use FSDP);
#:  * ``fp32_master_weights`` -- AdamW on fp32 masters of the bf16 adapter (not for Audex stage0, which
#:    trains the embeddings + depformer outright, like a full finetune);
#:  * ``resume_data_position`` -- a preempted run continues its data stream instead of restarting it;
#:  * ``loss_norm="weight"`` -- MoshiRAG's loss at the paper's eq. 7 denominator, like every other family;
#:  * ``text_pad_weight_in_full_stage1`` -- Audex's replay/curriculum branch honours ``text_pad_weight``;
#:  * ``replay_loss_fp32`` -- Audex's replay text CE in float32, not bf16 (code review 2026-12-03, A14; no Audex arm
#:    had launcher fixes when it was added, so no declared job moves);
#:  * ``curriculum_optimizer_steps`` -- Audex's stage-1 duration curriculum spans ``max_steps`` optimizer steps, not
#:    ``max_steps`` micro-batches (``grad_accum`` x too fast; no Audex arm had launcher fixes when it was added, so no
#:    declared job moves).
LAUNCHER_FIX_PRESETS = {
    "moshi_lib": {"ddp_static_graph": False},
    "moshi_lib_full": {},
    "moshirag_lib": {"fp32_master_weights": True, "loss_norm": "weight", "resume_data_position": True},
    "personaplex_lib_lora": {"resume_data_position": True},
    "personaplex_lib_full": {"resume_data_position": True},
    "audex_stage0": {"resume_data_position": True},
    "audex_stage1": {
        "fp32_master_weights": True,
        "resume_data_position": True,
        "text_pad_weight_in_full_stage1": True,
        "replay_loss_fp32": True,
        "curriculum_optimizer_steps": True,
    },
    "rl_grpo": {"fp32_master_weights": True},
}

#: Every launcher-fix key and its YAML type, in render order (see :data:`LAUNCHER_FIX_PRESETS`).
LAUNCHER_FIX_KEYS = {
    "fp32_master_weights": bool,
    "resume_data_position": bool,
    "loss_norm": str,
    "text_pad_weight_in_full_stage1": bool,
    "replay_loss_fp32": bool,
    "curriculum_optimizer_steps": bool,
    "ddp_static_graph": bool,
    "eval_fixed_batches": bool,
    "stable_softmax": bool,
    "full_ft_sharded": bool,
    # RULE_NONFINITE_AUX_CHECK (added by launcher_fix_hparams, not a preset): the user-text head / KL term fail loud
    "nonfinite_aux_check": bool,
    # RULE_RANK_RNG (added by launcher_fix_hparams, base Moshi): each rank its own torch stream (corruption masks)
    "rank_rng": bool,
    # RULE_SFT_ITEM_RNG (added by launcher_fix_hparams): each training item's draws keyed by stream position and rank
    "item_rng": str,
    # RULE_MIX_STREAM_PER_CORPUS (added by launcher_fix_hparams, base Moshi): rank-consistent mixed-corpus row streams
    "mix_stream": str,
}


def render_launcher_fix_keys(hp: dict, supported, *, who: str, rendered_elsewhere=()) -> str:
    """YAML lines for the launcher-fix keys ``hp`` sets, in :data:`LAUNCHER_FIX_KEYS` order; "" when none.

    Rendered ONLY when set, as :func:`render_train_perf_keys`: an arm without them renders a config
    byte-identical to before the keys existed. A key this launcher does not read raises instead of
    vanishing (a hashed knob that does nothing). ``rendered_elsewhere``: keys the template already
    renders itself (PersonaPlex LoRA's ``loss_norm``)."""
    hp = hp or {}
    unsupported = sorted(
        k for k in LAUNCHER_FIX_KEYS if k not in supported and k not in rendered_elsewhere and hp.get(k) is not None
    )
    if unsupported:
        raise ValueError(f"{who}: launcher-fix key(s) {unsupported} do not apply to this launcher")
    out = ""
    for k, typ in LAUNCHER_FIX_KEYS.items():
        if k in supported and hp.get(k) is not None:
            if typ is bool:
                out += f"{k}: {str(bool(hp[k])).lower()}\n"
            else:
                out += f'{k}: "{hp[k]}"\n'
    return out


# PersonaPlex LoRA on the owned lib: the SAME uniform LoRA as base Moshi (moshi_family.build.apply_lora_to)
# and the base-Moshi checkpoint layout, so ResolveOverlayCheckpoint(overlay_kind="lora") resolves it and
# `personaplex_family_backend_spec(lora_rank=R)` re-wraps the layers at inference. New ``name`` -> the
# existing heads-only arms keep their hashes.
PERSONAPLEX_LIB_LORA_ADAPTER = FinetuneAdapter(
    name="personaplex_lib_lora",
    batch_size=32,
    overlay_kind="lora",
    base_model="nvidia/personaplex-7b-v1",
    weights_name="lora.safetensors",
    render_config=partial(_render_personaplex_lora_config, hf_repo_id="nvidia/personaplex-7b-v1"),
    launcher_module="moshi_family.personaplex.finetune_launcher",  # entry: main
    pythonpath_package="moshi_family",
)


# PersonaPlex FULL finetune on the owned lib (2026-09-23, p5; the paper's own recipe): every parameter
# trained, FSDP2 with fp32 master weights on more than one GPU (moshi_family.training.fsdp_full_ft). Checkpoints in
# the base-Moshi full-FT layout ``checkpoints/checkpoint_<step>/consolidated/model.safetensors`` (bf16), so
# ResolveOverlayCheckpoint(overlay_kind="full") resolves them and the PersonaPlex engine overlays the whole
# state dict with no LoRA. A new ``name`` -> no existing arm is touched.
PERSONAPLEX_LIB_FULL_ADAPTER = FinetuneAdapter(
    name="personaplex_lib_full",
    batch_size=32,
    overlay_kind="full",
    base_model="nvidia/personaplex-7b-v1",
    weights_name="model.safetensors",
    render_config=partial(_render_personaplex_lora_config, hf_repo_id="nvidia/personaplex-7b-v1", train_scope="full"),
    launcher_module="moshi_family.personaplex.finetune_launcher",  # entry: main
    pythonpath_package="moshi_family",
)


def _single_train_data_path(job: "SpeechFinetune") -> str:
    """The one training corpus path, asserting there is exactly one.

    For the moshi-finetune fork's YAML schema, which has no mixed-corpus key at all. Taking
    ``specs[0]`` silently would train on half the intended data.
    """
    specs = train_data_specs(job.train_data)
    assert len(specs) == 1, (
        f"the moshi-finetune fork schema has no mixed-corpus key, but train_data is a "
        f"{len(specs)}-corpus mix -- use MOSHI_LIB_ADAPTER for mixed corpora"
    )
    return specs[0][0].get()


def _train_data_yaml(job: "SpeechFinetune", *, supports_mix: bool) -> str:
    """Render the training-corpus YAML for a launcher config -- the ONE place that does this.

    Emits the plain ``train_data:`` scalar for a single corpus (so single-corpus configs stay
    byte-identical to those written before mixing existed) and a ``train_data_mix:`` list of
    ``{path, weight}`` rows otherwise.

    ``supports_mix`` says whether this adapter's *launcher* actually reads ``train_data_mix``.
    Only the base-Moshi lib launcher does; the others do ``cfg["train_data"]`` and would die with a
    KeyError once the GPU job is already running. Rendering happens in a login-node mini_task, so
    refusing here turns a wasted allocation into an instant, explanatory failure.
    """
    specs = train_data_specs(job.train_data)
    if len(specs) == 1:
        p, _w, window_sec = specs[0]
        line = f'train_data: "{p.get()}"'
        if window_sec:  # single full-conversation corpus -> loader windows it (top-level key)
            line += f"\nwindow_sec: {window_sec}"
        return line
    assert supports_mix, (
        f"train_data is a {len(specs)}-corpus mix, but this architecture's launcher only reads a "
        f"single `train_data` key -- it would fail at runtime. Use MOSHI_LIB_ADAPTER for mixed "
        f"corpora, or teach this launcher to read `train_data_mix` (see moshi_finetune_launcher)."
    )
    rows = "\n".join(
        f'  - {{path: "{p.get()}", weight: {w}' + (f", window_sec: {ws}" if ws else "") + "}" for p, w, ws in specs
    )
    return f"train_data_mix:\n{rows}"


def _yaml_float(x) -> str:
    """Format a number so YAML parses it as a float, not a string.

    YAML 1.1 only recognises a float in exponent form when it has both a decimal point and a signed
    exponent, so ``1e-06`` loads as the *string* ``"1e-06"`` while ``1.0e-06`` loads as a float. Our
    launcher wraps these in ``float()`` so the difference has been harmless, but anything reading the
    config without that coercion would silently get a string.
    """
    return f"{float(x):.10e}"


def _render_moshi_lib_config(job: "SpeechFinetune", batch_size: int, max_steps: int, *, hf_repo_id: str) -> str:
    """Render the base-Moshi LoRA config (consumed by ``internal_models.moshi.finetune_launcher``, NOT
    the moshi-finetune fork schema). LoRA over the whole trunk via the shared ``train_loop``; the
    fork's loss weighting is replicated in ``train_data_common.MOSHI_FORK_CE_WEIGHTS``. SINGLE-GPU: per-gpu batch
    1 x grad_accum 16 = effective batch 16 (matching the fork's ``batch_size=16``); gradient
    checkpointing on so LoRA-over-backbone fits one 24 GB GPU. lr 2e-6 = the fork's ``optim.lr``.

    Extra knobs (lr, sample_every, eval_batches, general_eval_data, knowledge_probe_*) come from
    ``job.hparams``; ``knowledge_probe_data`` (the held-out probe set) is a first-class job arg."""
    hp = getattr(job, "hparams", None) or {}
    _gen = hp.get("general_eval_data")
    _gen = _gen.get() if hasattr(_gen, "get") else (_gen or "")
    _data = _train_data_yaml(job, supports_mix=True)  # moshi_finetune_launcher reads train_data_mix
    _lr = hp.get("lr", 2e-6)
    return (
        f"""# base-Moshi LoRA finetune config (moshi_finetune_launcher schema)
hf_repo_id: "{hf_repo_id}"
{_data}
out_dir: "{job.out_rundir.get()}"
max_steps: {max_steps}
duration_sec: {job.duration_sec}
audio_jitter_sec: {getattr(job, "audio_jitter_sec", 0.0)}
emit_epad: {str(bool(hp.get("emit_epad", False))).lower()}
clamp_text_to_speech: {str(bool(hp.get("clamp_text_to_speech", False))).lower()}
onset_floor: {str(bool(hp.get("onset_floor", False))).lower()}
text_lead_frames: {int(hp.get("text_lead_frames", 0))}
word_overlap: "{hp.get("word_overlap", "overwrite")}"
aug_gain_prob: {float(hp.get("aug_gain_prob", 0.0))}
stored_user_augment: {"true" if hp.get("stored_user_augment") else "false"}
aug_noise_prob: {float(hp.get("aug_noise_prob", 0.0))}
aug_echo_reverb_prob: {float(hp.get("aug_echo_reverb_prob", 0.0))}
aug_telephone_prob: {float(hp.get("aug_telephone_prob", 0.0))}
aug_codec_prob: {float(hp.get("aug_codec_prob", 0.0))}
aug_clip_peak: {"null" if hp.get("aug_clip_peak") is None else hp["aug_clip_peak"]}
token_corrupt_audio_prob: {float(hp.get("token_corrupt_audio_prob", 0.0))}
text_pad_target_share: {hp.get("text_pad_target_share", "null")}
pack_to_window: {str(bool(hp.get("pack_to_window", False))).lower()}
pack_gap_min_sec: {float(hp.get("pack_gap_min_sec", 0.5))}
pack_gap_max_sec: {float(hp.get("pack_gap_max_sec", 3.0))}
lora_rank: {job.lora_rank}
lora_scaling: 2.0
full_finetuning: {str(job.adapter.overlay_kind == "full").lower()}
fp32_master_weights: {"true" if hp.get("fp32_master_weights") else "false"}
per_gpu_batch: {hp.get("per_gpu_batch", 1)}
grad_accum: {hp.get("grad_accum", 16)}
gradient_checkpointing: {str(bool(hp.get("gradient_checkpointing", True))).lower()}
prefetch_batches: {int(hp.get("prefetch_batches", 2))}
lr: {_yaml_float(_lr)}
depth_lr: {_yaml_float(hp.get("depth_lr", _lr))}
temporal_lr: {_yaml_float(hp.get("temporal_lr", _lr))}
audio_other_weight: {_yaml_float(hp.get("audio_other_weight", 0.01))}
text_pad_weight: {_yaml_float(hp.get("text_pad_weight", 0.5))}
text_loss_weight: {_yaml_float(hp.get("text_loss_weight", 1.0))}
loss_norm: {hp.get("loss_norm", "count")}
warmup_steps: {hp.get("warmup_steps", 200)}
grad_clip: {_yaml_float(hp.get("grad_clip", 1.0))}
kl_weight: {_yaml_float(hp.get("kl_weight", 0.0))}
kl_temperature: {_yaml_float(hp.get("kl_temperature", 1.0))}
l2sp_weight: {_yaml_float(hp.get("l2sp_weight", 0.0))}
text_lr_mult: {_yaml_float(hp.get("text_lr_mult", 1.0))}
save_every: {hp.get("save_every", 500)}
save_steps: {list(hp.get("save_steps") or [])}
log_every: 10
seed: {getattr(job, "seed", 0)}
sample_every: {hp.get("sample_every", 100)}
eval_batches: {hp.get("eval_batches", 8)}
holdout_every: {hp.get("holdout_every", 0)}
general_eval_data: "{_gen}"
do_eval: {str(getattr(job, "eval_data", None) is not None).lower()}
eval_data: "{job.eval_data.get() if getattr(job, "eval_data", None) is not None else ""}"
eval_freq: {hp.get("eval_freq", 100)}
knowledge_probe_data: \
"{job.knowledge_probe_data.get() if getattr(job, "knowledge_probe_data", None) is not None else ""}"
knowledge_probe_every: {hp.get("knowledge_probe_every", 100)}
knowledge_probe_batch_size: {hp.get("knowledge_probe_batch_size", 4)}
knowledge_probe_capture_s: {_yaml_float(hp.get("knowledge_probe_capture_s", 20.0))}
knowledge_probe_n: {hp.get("knowledge_probe_n", 0)}
knowledge_probe_transcripts: {str(bool(hp.get("knowledge_probe_transcripts", True))).lower()}
knowledge_probe_audio_n: {hp.get("knowledge_probe_audio_n", 0)}
"""
        + render_train_perf_keys(
            hp,
            # a full finetune has no LoRA linears to fuse: refuse the key, as the PersonaPlex renderer does
            [k for k in MOSHI_LIB_PERF_KEYS if not (job.adapter.overlay_kind == "full" and k == "fused_lora_add")],
            who="base-Moshi lib",
            rendered_elsewhere=("prefetch_batches",),
        )
        + render_launcher_fix_keys(
            hp,
            # full_ft_sharded (RULE_MOSHI_FULL_SHARDED): the full finetune's layout; a LoRA arm refuses it.
            # resume_data_position: rendered only when an arm sets it (false = restart the stream on a resume)
            ("ddp_static_graph", "eval_fixed_batches", "stable_softmax", "resume_data_position", "nonfinite_aux_check",
             "rank_rng", "item_rng", "mix_stream")
            + (("full_ft_sharded",) if job.adapter.overlay_kind == "full" else ()),
            who="base-Moshi lib",
            rendered_elsewhere=("fp32_master_weights", "loss_norm"),
        )
    )


#: Training-speed keys the base-Moshi launcher reads (``prefetch_batches`` is rendered above, default 2
#: since before these switches existed; the loader has no length bucketing).
MOSHI_LIB_PERF_KEYS = (
    "contiguous_step_inputs",
    "fused_causal_attention",
    "fused_lora_add",
    "depformer_skip_masked",
    "sft_bmm_depformer",
    "triton_stable_ce",
)


# Base Moshi on the OWNED moshi_family lib (Phase 5): fork-free LoRA finetune of moshiko via
# ``internal_models.moshi.finetune_launcher`` on the SHARED ``train_loop`` + uniform ``modules.lora``,
# in moshi_family_venv. New ``name`` -> fresh hash (intended fork->lib migration). Eval routes the
# saved adapter through ``moshi_family_backend_spec(lora_rank=...)`` (--overlay + --lora_rank/scaling).
MOSHI_LIB_ADAPTER = FinetuneAdapter(
    name="moshi_lib",
    batch_size=16,
    overlay_kind="lora",
    base_model="kyutai/moshiko-pytorch-bf16",
    weights_name="lora.safetensors",
    render_config=partial(_render_moshi_lib_config, hf_repo_id="kyutai/moshiko-pytorch-bf16"),
    launcher_module="moshi_family.moshi_finetune_launcher",  # entry: main
    pythonpath_package="moshi_family",
)


# Full-parameter finetune of the same base, through the SAME launcher and the same rendered config --
# the launcher branches on `full_finetuning`, which the renderer derives from `overlay_kind` above, so
# the adapter is the single place that decides and the two cannot drift apart. The checkpoint is a
# plain state dict over the base module names rather than a LoRA adapter, which is why the overlay
# kind and weights name differ; `overlay_state_dict` already applies a full state dict (its docstring
# names the case) and `moshi_family_backend_spec(lora_rank=None)` wraps no LoRA at inference, so the
# eval path needs no new branch either. Sharding is FSDP2 -- see moshi_family/training/fsdp_full_ft.py.
MOSHI_LIB_FULL_ADAPTER = FinetuneAdapter(
    name="moshi_lib_full",
    batch_size=16,
    overlay_kind="full",
    base_model="kyutai/moshiko-pytorch-bf16",
    weights_name="model.safetensors",
    render_config=partial(_render_moshi_lib_config, hf_repo_id="kyutai/moshiko-pytorch-bf16"),
    launcher_module="moshi_family.moshi_finetune_launcher",  # entry: main
    pythonpath_package="moshi_family",
)


def _render_moshirag_lib_config(job: "SpeechFinetune", batch_size: int, max_steps: int, *, hf_repo_id: str) -> str:
    """Render the MoshiRAG LoRA config (consumed by ``external_models.moshirag.finetune_launcher``). Same
    single-GPU LoRA recipe as base Moshi (eff batch 16, grad-ckpt on, lr 2e-6), plus the RAG-only knobs
    the reference path needs: ``ref_dropout`` 0.2 (paper) and ``reference_key`` (the arrow column with
    the retrieved passage; ``ragify_dialogue`` writes ``reference_text``). The launcher builds the
    released moshika-rag (LoRA fused) + a fresh trainable LoRA over the trunk and injects the reference
    as a per-frame ``ref_schedule`` (the training mirror of inference streaming-sum conditioning).
    ``job.hparams`` is read ONLY for the training-speed keys (rendered when set, MOSHIRAG_FAST_HPARAMS)."""
    hp = getattr(job, "hparams", None) or {}
    return (
        f"""# MoshiRAG LoRA finetune config (moshirag_finetune_launcher schema)
hf_repo_id: "{hf_repo_id}"
{_train_data_yaml(job, supports_mix=False)}
out_dir: "{job.out_rundir.get()}"
max_steps: {max_steps}
duration_sec: {job.duration_sec}
lora_rank: {job.lora_rank}
lora_scaling: 2.0
ref_dropout: 0.2
reference_key: "reference_text"
per_gpu_batch: 1
grad_accum: 16
lr: 2e-6
warmup_steps: 200
grad_clip: 1.0
gradient_checkpointing: true
save_every: 500
log_every: 10
seed: {getattr(job, "seed", 0)}
"""
        + render_train_perf_keys(
            hp,
            (
                "contiguous_step_inputs",
                "fused_causal_attention",
                "fused_lora_add",
                "sft_bmm_depformer",
                "triton_stable_ce",
            ),
            who="MoshiRAG lib",
        )
        + render_launcher_fix_keys(
            hp,
            ("fp32_master_weights", "loss_norm", "resume_data_position", "stable_softmax", "item_rng"),
            who="MoshiRAG lib",
        )
    )


# MoshiRAG on the OWNED moshi_family lib (Phase 5): fork-free LoRA finetune of the released moshika-rag
# via ``external_models.moshirag.finetune_launcher`` on the SHARED ``train_loop``. The reference is injected
# as a per-frame ``ref_schedule`` (see moshirag_train_data.py). New ``name`` -> fresh hash. Needs RAG
# training data (a ``reference_text`` column); smokes on plain QA data run ungrounded (mechanism only).
MOSHIRAG_LIB_ADAPTER = FinetuneAdapter(
    name="moshirag_lib",
    batch_size=16,
    overlay_kind="lora",
    base_model="kyutai/moshika-rag-pytorch-bf16",
    weights_name="lora.safetensors",
    render_config=partial(_render_moshirag_lib_config, hf_repo_id="kyutai/moshika-rag-pytorch-bf16"),
    launcher_module="moshi_family.moshirag_finetune_launcher",  # entry: main
    pythonpath_package="moshi_family",
)


def _render_haru_lib_config(job: "SpeechFinetune", batch_size: int, max_steps: int, *, hf_repo_id: str) -> str:
    """Render the Haru-4B instruction-SFT config (``internal_models.haru.finetune_launcher``): a rank ``job.lora_rank``
    LoRA on the released backbone, Haru's reader of the SFT dialogue corpus (``train_data``: the corpus mix of
    ``sft_pipeline.mix_train_data``) and the Haru SFT anchor's loss. Upstream released no training recipe, so every
    knob comes from ``job.hparams`` and the required ones have no default here: ``voice_dir`` (the voice pool, a
    ``tk.Path``), ``lr``, ``warmup_steps``, ``grad_accum``, ``audio_weight``, ``text_pad_weight``, the text layout
    (``text_segment_gap`` / ``text_at`` / ``text_offset``: ``rl_spec.components.HARU_TEXT_LAYOUT``), ``lead_in_frames``,
    ``max_s``, ``save_every``; optional ``micro_batch``, ``lr_schedule``, ``weight_decay``, ``grad_clip``,
    ``lora_scaling``, ``word_overlap``, ``eval_every``, ``heldout_every``, ``heldout_max``, ``heldout_seed``, the
    user-stream augmentation (``aug_{gain,noise,echo_reverb,telephone,codec}_prob``, ``aug_clip_peak``,
    ``aug_noise_dir`` a ``tk.Path``), ``item_rng`` (``"stream"`` / ``"per_item"`` / ``"per_item_rank"``:
    ``row_item_stream``; absent = ``"stream"``,
    written only when set, so arms without it keep their hash), ``resume_failed_rows`` (``row_item_stream``'s
    ``failed_rows_log``; absent = off), ``ddp_no_sync`` (one gradient all-reduce per step: ``TrainConfig.ddp_no_sync``;
    absent = off), ``fp32_master_keep_dtype`` (the fp32 master step through separate master params, so DDP keeps
    all-reducing the LoRA: ``TrainConfig.fp32_master_keep_dtype``; absent = off), ``user_web`` (the user track through
    ``rl.rollouts.web_channel``, a spec dict rendered as JSON; instead of ``aug_*``), ``item_workers`` (the CPU half of
    the reads in a process pool: an int or ``"auto"``; needs a per-item ``item_rng``), ``stop_at_step`` (stop there, the
    LR schedule still over ``max_steps``; absent = run to ``max_steps``), the user-text channel (``user_text_channel`` +
    ``user_text_{delay_frames,loss_weight,pad_weight,eop,in_init_scale,out_init_scale,detach_steps,lr}``:
    ``moshi_family.training.user_text_channel``; absent = off) and the run-side
    ``gradient_checkpointing`` / ``log_every``. Every optional knob is written only when set, so arms without it keep
    their hash."""
    hp = getattr(job, "hparams", None) or {}  # not a copy: unread_hparams tracks the reads on the job's dict
    need = ("voice_dir", "lr", "warmup_steps", "grad_accum", "audio_weight", "text_pad_weight", "text_segment_gap",
            "text_at", "text_offset", "lead_in_frames", "max_s", "save_every")  # fmt: skip
    missing = [k for k in need if k not in hp]
    assert not missing, f"Haru lib: hparams lacks {missing}"
    known = set(need) | {
        "micro_batch",
        "lr_schedule",
        "weight_decay",
        "grad_clip",
        "lora_scaling",
        "word_overlap",
        "eval_every",
        "heldout_every",
        "heldout_max",
        "heldout_seed",
        "aug_gain_prob",
        "aug_noise_prob",
        "aug_echo_reverb_prob",
        "aug_telephone_prob",
        "aug_codec_prob",
        "aug_clip_peak",
        "aug_noise_dir",
        "gradient_checkpointing",
        "log_every",
        "item_rng",
        "resume_failed_rows",
        "ddp_no_sync",
        "fp32_master_keep_dtype",
        "stop_at_step",
        "user_text_channel",
        "user_text_delay_frames",
        "user_text_loss_weight",
        "user_text_pad_weight",
        "user_text_eop",
        "user_text_in_init_scale",
        "user_text_lr",
        "user_web",
        "user_text_out_init_scale",
        "user_text_detach_steps",
        "item_workers",
    }
    unknown = sorted(set(hp) - known)
    assert not unknown, f"Haru lib: unknown hparams {unknown}"
    assert (hp.get("aug_noise_prob") or 0) == 0 or hp.get("aug_noise_dir") is not None, (
        "aug_noise_prob needs aug_noise_dir"
    )
    assert hp.get("item_rng", "stream") in ("stream", "per_item", "per_item_rank"), (
        f"Haru lib: item_rng {hp.get('item_rng')!r}"
    )
    assert hp.get("user_web") is None or not any((hp.get(f"aug_{a}_prob") or 0) > 0 for a in
                                                  ("gain", "noise", "echo_reverb", "telephone", "codec")), (
        "Haru lib: user_web replaces the aug_* user augmentation")  # fmt: skip
    assert not hp.get("item_workers") or hp.get("item_rng") in ("per_item", "per_item_rank"), (
        "Haru lib: item_workers needs a per-item item_rng")
    stray = sorted(k for k in hp if k.startswith("user_text_") and k != "user_text_channel")
    assert hp.get("user_text_channel") or not stray, f"Haru lib: {stray} without user_text_channel"
    # > 0 only: the launcher stops at min(stop_at_step, max_steps), and guards render with a stand-in max_steps
    assert hp.get("stop_at_step") is None or int(hp["stop_at_step"]) > 0, f"Haru lib: stop_at_step {hp['stop_at_step']}"

    def plain(v):  # a nested spec (user_web) as JSON: paths resolved
        if hasattr(v, "get_path"):
            return v.get_path()
        if isinstance(v, dict):
            return {str(a): plain(b) for a, b in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(b) for b in v]
        return v

    def val(k):
        v = hp[k]
        if isinstance(v, dict):  # JSON is YAML (a flow mapping)
            return json.dumps(plain(v), sort_keys=True)
        if hasattr(v, "get_path"):
            return f'"{v.get_path()}"'
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        if v is None:
            return "null"
        return _yaml_float(v) if isinstance(v, float) else str(v)

    lines = [
        f'hf_repo_id: "{hf_repo_id}"',
        _train_data_yaml(job, supports_mix=True),
        f'out_dir: "{job.out_rundir.get()}"',
        f"max_steps: {max_steps}",
        f"lora_rank: {job.lora_rank}",
        f"seed: {getattr(job, 'seed', 0)}",
        "fp32_master_weights: true",
        "resume_data_position: true",
        "stable_softmax: true",
    ]
    lines += [f"{k}: {val(k)}" for k in sorted(hp)]
    return "# Haru-4B instruction SFT config (moshi_family.haru.finetune_launcher schema)\n" + "\n".join(lines) + "\n"


# Haru-4B on the OWNED moshi_family lib: instruction SFT of the released checkpoint (a LoRA on the Qwen3.5 backbone,
# head and codec frozen) via ``internal_models.haru.finetune_launcher`` on the shared ``train_loop``. Saves
# ``HaruDuplex.save_checkpoint``'s layout, which the Haru eval backend (``haru_family_backend_spec(lora_rank=...)``)
# overlays. New ``name`` -> fresh hash.
HARU_LIB_ADAPTER = FinetuneAdapter(
    name="haru_lib",
    batch_size=8,
    overlay_kind="lora",
    base_model="higurashi-ai/Haru-4B",
    weights_name="lora.safetensors",
    render_config=partial(_render_haru_lib_config, hf_repo_id="higurashi-ai/Haru-4B"),
    launcher_module="moshi_family.haru.finetune_launcher",  # entry: main
    pythonpath_package="moshi_family",
)


# MoshiRAG finetuning lives on MOSHIRAG_LIB_ADAPTER above (the vendored external_models.moshirag
# stack). A second, fork-based MOSHIRAG_ADAPTER used to sit here pointing at a launcher stub that
# only raised: the released moshi-rag fork is inference-only, so its training seams (the ARC-Encoder
# reference conditioner's forward/collate, the <ret> trigger supervision, reference dropout and the
# retrieval-delay simulation) were never wired, and its venv was retired in the 2026-07-31 dedup. It
# was constructible but could not run, so it is gone. The remaining RAG-training
# seams apply to the lib adapter now.
