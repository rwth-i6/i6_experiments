"""Pluggable speech-LLM backends for the benchmarks.

Both benchmarks (knowledge + Full-Duplex-Bench) operate at one clean boundary:
**input question wav -> spoken reply wav**. A backend bundles the callables needed
to drive one speech LLM across that boundary, in one of two modalities:

* **offline batched** (fast; for *causal, end-to-end* models like Moshi / PersonaPlex)
  -- a subprocess driver script that maps a dir (or manifest) of question wavs to
  reply wavs as-fast-as-the-GPU. Set ``offline_script`` (+ optional
  ``offline_extra_args`` / ``inference_venv``).
* **streaming server** (realtime; for *cascaded / served* models like Unmute, and the
  legacy Moshi websocket) -- a ``server`` context manager that brings the model up
  and yields a connection *handle*, plus a ``file_client`` class
  ``FileClient(url, inp, out, *, lead_in_s, capture_s)`` whose ``.run()`` streams one
  question wav through the handle and writes the reply, and ``ws_url`` mapping a handle
  to the client url.

A backend with ``offline_script`` set runs offline (knowledge *and* FDB); otherwise it
runs the streaming server path. The benchmark jobs take these callables **directly as
arguments** (not a string key), with Moshi's as the defaults, so a backend is just
data: pass ``MOSHI_BACKEND`` / ``unmute_backend_spec()`` / ``personaplex_backend_spec()``
into ``fdb_benchmark_py`` / ``knowledge_benchmark_py`` and the exact same job code runs
it. Adding a backend means writing its driver (offline) or server+FileClient (streaming)
and one ``BackendSpec`` here -- no job changes.

``server`` takes a *uniform* keyword signature
``(*, lora_weights, lora_config, python_exe, unmute_llm)``; each backend uses only the
kwargs it needs and ignores the rest, so ``run()`` calls every backend identically.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from sisyphus import tk

from .hashing.legacy_path_hash import legacy_str_hashed
from .moshi_client import MoshiFileClient, _ws_url, moshi_server


@dataclass(frozen=True)
class BackendSpec:
    name: str

    # --- streaming-server modality (Moshi server, Unmute, ...) ----------------
    # (*, lora_weights, lora_config, python_exe, unmute_llm) -> ctx-mgr yielding a handle.
    server: Callable = moshi_server
    # FileClient(url, inp, out, *, lead_in_s, capture_s); ``.run()`` writes the reply wav.
    file_client: type = MoshiFileClient
    # handle (``host:port``) -> client connection url.
    ws_url: Callable[[str], str] = _ws_url
    # Override the HF repo the streaming Moshi server loads (e.g. a released RL checkpoint like
    # kyutai/moshika-rl-seamless); None -> the server default (base Moshi). Threaded to SpeechInference.
    server_hf_repo: str | None = None

    # --- offline-batched modality (Moshi, PersonaPlex, ...) -------------------
    # Driver script filename under ``dorian_koch/`` (e.g. ``moshi_offline_inference.py``);
    # ``None`` => this backend has no offline path and uses the streaming server above.
    offline_script: str | None = None
    # Alternative to ``offline_script``: run the driver as ``python -m <module>`` (the
    # ``moshi_family`` library drivers import the top-level ``moshi_family`` package and are
    # run with PYTHONPATH set by the harness). Mutually exclusive with ``offline_script``.
    offline_module: str | None = None
    # Extra CLI args appended to the offline driver (e.g. ``("--voice", "NATM1")``). A ``tk.Variable`` item (e.g. a
    # venv's python) is resolved to its value when the job runs (``inference_harness.resolve_args``).
    offline_extra_args: tuple = ()
    # Job outputs (``tk.Path``) that ``offline_extra_args`` names as strings; forwarded to
    # ``SpeechInference(extra_inputs=)`` so the dependency is recorded. Never hashed.
    extra_inputs: tuple = ()
    # Lazy ``() -> tk.Path`` for the interpreter the offline driver runs under; ``None``
    # => the knowledge pipeline falls back to ``moshi_venv()``. (FDB passes its own.)
    inference_venv: Callable | None = None
    # OpenAI-compatible LLM model name to serve (via common.vllm_server) as the RAG
    # *retrieval* backend (MoshiRAG). ``None`` => no retrieval server (plain offline). When
    # set, the inference job brings up vLLM and passes its url to the offline driver.
    retrieval_llm: str | None = None
    # Optional override of the inference job's ``rqmt`` (e.g. ``{"gpu": 2, ...}`` so a
    # retrieval-LLM-backed run gets a second GPU for the vLLM server). ``None`` => default.
    rqmt_override: dict | None = None

    # --- cloud realtime API modality ------------------------------------------
    # True => the model is remote (no GPU, but needs outbound internet). The benchmark
    # jobs then run inference as a login-node mini_task (compute nodes are air-gapped).
    # Uses the streaming-server fields above with a no-op local ``server``. No backend sets it since the
    # Gemini Live / OpenAI Realtime specs were removed (2026-12-04, never run); hash-excluded in the jobs.
    cloud_api: bool = False

    # --- KAME oracle modality -------------------------------------------------
    # True => the offline driver needs the sampled dataset for the per-clip oracle answer/question;
    # the knowledge pipeline threads ``data`` in as ``--oracle_dataset`` (KAME).
    needs_oracle_dataset: bool = False

    @property
    def single_shard(self) -> bool:
        """One inference shard at batch 1: a cloud realtime API (one login-node mini_task), a RAG backend (one shared
        vLLM retrieval server; the MoshiRAG worker asserts batch 1) or a KAME oracle backend have no sharded / batched
        path. The ONE copy of this rule (knowledge, VoiceBench, MRQA read it). A property, not a field: not hashed."""
        return self.cloud_api or self.retrieval_llm is not None or self.needs_oracle_dataset


# The default backend. Its callables double as the jobs' default arguments, so existing
# Moshi runs keep their exact Sisyphus hash (these defaults are hash-excluded; only a
# non-Moshi backend's callables/script enter the hash).
MOSHI_BACKEND = BackendSpec(
    name="moshi",
    server=moshi_server,
    file_client=MoshiFileClient,
    ws_url=_ws_url,
    offline_script="moshi_offline_inference.py",
)


def offline_routing_kwargs(spec: BackendSpec) -> dict:
    """The offline/server routing kwargs a knowledge-mode SpeechInference gets from ``spec``.

    A spec with ``server_hf_repo`` streams through the server with that repo: the offline drivers do not take the
    repo, so routing it offline would silently run base Moshi under the spec's name.
    """
    offline = bool(spec.offline_script or spec.offline_module) and spec.server_hf_repo is None
    kw = {
        "offline_script": (spec.offline_script or "moshi_offline_inference.py") if offline else None,
        "offline_module": spec.offline_module if offline else None,
    }
    if spec.server_hf_repo is not None:
        kw["hf_repo"] = spec.server_hf_repo
    return kw


def moshi_hf_repo_backend_spec(hf_repo: str) -> BackendSpec:
    """MOSHI_BACKEND (streaming server) but loading a specific HF repo instead of base Moshi.

    Use to benchmark a released full checkpoint -- e.g. the paper's RL-tuned
    ``kyutai/moshika-rl-seamless`` -- alongside our own trained adapters. The moshi server pulls
    the repo via its ``--hf-repo`` flag (needs HF_TOKEN for gated repos; the job env has it).
    """
    import dataclasses

    return dataclasses.replace(MOSHI_BACKEND, name=f"moshi:{hf_repo}", server_hf_repo=hf_repo)


def unmute_backend_spec() -> BackendSpec:
    """Build the Unmute backend spec (imported lazily -- optional/heavy deps).

    Streaming-only (cascaded STT->LLM->TTS): no ``offline_script``.
    """
    from .unmute_backend import UnmuteFileClient, unmute_servers, unmute_ws_url

    return BackendSpec(
        name="unmute",
        server=unmute_servers,
        file_client=UnmuteFileClient,
        ws_url=unmute_ws_url,
    )


def personaplex_backend_spec() -> BackendSpec:
    """Build the PersonaPlex backend spec.

    End-to-end + causal, so it runs through the **offline** driver
    (``personaplex_offline_inference.py``) for both benchmarks -- no websocket server.
    The model download is gated on an HF token; the spec itself
    builds without it. ``inference_venv`` is resolved lazily to avoid an import cycle
    with the recipe that defines ``personaplex_venv``.
    """

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import (
            personaplex_venv,
        )

        return personaplex_venv()

    return BackendSpec(
        name="personaplex",
        server=None,  # end-to-end + causal: no websocket server, offline path only
        offline_script="personaplex_offline_inference.py",
        inference_venv=_venv,
    )


def moshi_family_backend_spec(
    lora_rank: int | None = None,
    lora_scaling: float = 2.0,
    max_truncated_frac: float | None = None,
    eval_perf: str | None = None,
    temp_text: float | None = None,
    top_k_text: int | None = None,
) -> BackendSpec:
    """Base Moshi via the local ``moshi_family`` library (latest torch, owned code).

    Runs the offline driver ``python -m speech_llm.full_duplex.internal_models.moshi.offline_inference`` (no external
    moshi fork). Used to validate base-Moshi fidelity through the unified library before retiring
    ``moshi_venv``. ``inference_venv`` is the one-venv
    ``moshi_family_venv`` (torch 2.12.1+cu130), resolved lazily to dodge an import cycle.

    ``lora_rank``: when evaluating a Moshi LoRA finetune (``MOSHI_LIB_ADAPTER``), pass the trained
    rank so the driver wraps the linears with ``LoraConfig(rank, scaling)`` BEFORE loading the
    ``--overlay`` adapter (else the adapter keys land on non-existent LoRALinears). Must match the
    rank the launcher trained with. ``None`` (base / partial-state overlay) wraps nothing.

    ``max_truncated_frac``: knowledge mode's truncation ceiling (``run_pairs``); ``None`` = the driver default (0.75),
    no extra arg. 1.0 records the rate without failing -- for a model that keeps talking after its answer, where a
    longer window would capture more rambling and break the paired protocol.

    ``temp_text`` / ``top_k_text``: the text sampler (None = the checkpoint's ``lm_gen_config``, moshiko: T 0.7 /
    top-k 25; passed only when set, so no existing eval re-hashes; ``temp_text`` 0 = greedy).
    """

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import (
            moshi_family_venv,
        )

        return moshi_family_venv()

    extra: tuple[str, ...] = ()
    if lora_rank is not None:
        extra = ("--lora_rank", str(lora_rank), "--lora_scaling", str(lora_scaling))
    if max_truncated_frac is not None:
        extra += ("--max_truncated_frac", str(max_truncated_frac))
    if eval_perf is not None:
        assert eval_perf in ("off", "fast"), eval_perf
        extra += ("--eval_perf", eval_perf)
    if temp_text is not None:
        extra += ("--temp_text", str(temp_text))
    if top_k_text is not None:
        extra += ("--top_k_text", str(top_k_text))

    return BackendSpec(
        name="moshi_family" if lora_rank is None else f"moshi_family_lora{lora_rank}",
        server=None,  # end-to-end + causal: offline driver, no websocket server
        offline_module="moshi_family.offline_inference",
        offline_extra_args=extra,
        inference_venv=_venv,
    )


def audex_duplex_backend_spec() -> BackendSpec:
    """AudexDuplex: Moshi full-duplex machinery grafted onto the Audex-2B knowledge backbone
    (``internal_models.audex``). Runs the offline driver
    ``python -m speech_llm.full_duplex.internal_models.audex.offline_inference`` through the same
    ``offline_module`` seam as base Moshi. The ``--overlay`` is a Stage-0/finetune
    checkpoint (partial state_dict of the trained Mimi audio emb + depformer) -- there is NO LoRA. Mimi +
    sampling config come from moshiko (``--hf_repo``); the Audex-2B trunk downloads lazily. ``inference_venv``
    is the shared ``moshi_family_venv`` (Audex loads via trust_remote_code; no dedicated venv).
    """

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import (
            moshi_family_venv,
        )

        return moshi_family_venv()

    return BackendSpec(
        name="audex_duplex",
        server=None,  # end-to-end + causal: offline driver, no websocket server
        offline_module="moshi_family.audex.offline_inference",
        inference_venv=_venv,
    )


def personaplex_family_backend_spec(
    lora_rank: int | None = None,
    lora_scaling: float = 2.0,
    temp_text: float | None = None,
    top_k_text: int | None = None,
    voice: str | None = None,
    voice_prompt_dir=None,
    extra_inputs: tuple = (),
    eval_perf: str | None = None,
) -> BackendSpec:
    """PersonaPlex via the local ``internal_models.personaplex`` sub-package (latest torch, owned code).

    Runs ``python -m speech_llm.full_duplex.internal_models.personaplex.offline_inference`` through the same
    ``offline_module`` seam as base-Moshi (no external personaplex fork). Used to validate PersonaPlex fidelity
    (21.2%/1.66 + FDB 4.42) through the unified library before retiring ``personaplex_venv``.
    ``inference_venv`` is the one-venv ``moshi_family_venv`` (torch 2.12.1+cu130),
    resolved lazily to dodge an import cycle.
    """

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import (
            moshi_family_venv,
        )

        return moshi_family_venv()

    # A LoRA finetune (PERSONAPLEX_LIB_LORA_ADAPTER) passes its rank so the driver wraps the linears
    # before loading the --overlay adapter. None (the default) = heads overlay or the released model;
    # the name and args are then exactly what they always were, so no existing eval re-hashes.
    extra = ("--lora_rank", str(lora_rank), "--lora_scaling", str(lora_scaling)) if lora_rank is not None else ()
    # ``temp_text`` (None = the driver default 0.7, args unchanged so no eval re-hashes): text sampling temperature
    if temp_text is not None:
        extra = (*extra, "--temp_text", str(temp_text))
    # ``top_k_text`` (None = the driver default 25, args unchanged so no eval re-hashes;
    # 0 = no top-k, the RL "t1" sampler)
    if top_k_text is not None:
        extra = (*extra, "--top_k_text", str(top_k_text))
    # ``voice`` (None = the driver default NATM1.pt, args unchanged so no eval re-hashes): the agent voice prompt, a
    # ``.pt`` in the model's voices.tgz or a wav basename in ``voice_prompt_dir`` (the voice study,
    # track_persona_voice).
    # A dir a job made is passed as that job's tk.Path, never as a path string (legacy_path_hash.py); a str is only for
    # a fixed absolute dir outside work/.
    if voice is not None:
        extra = (*extra, "--voice", voice)
    if voice_prompt_dir is not None:
        is_job_output = getattr(voice_prompt_dir, "creator", None) is not None
        assert voice is not None and (
            is_job_output or (os.path.isabs(voice_prompt_dir) and "/work/" not in voice_prompt_dir)
        ), (voice, voice_prompt_dir)
        extra = (*extra, "--voice_prompt_dir", voice_prompt_dir)
    # ``eval_perf`` (None = the driver default "fast"; args unchanged so no eval re-hashes): "fast" =
    # ``common.training.train_perf.EvalPerf``'s preset (merged LoRA, compiled / fused decode, prompt prefill,
    # length-sorted batches), "off" = the stepped decode path; the output's ``eval_perf.json`` records the preset.
    if eval_perf is not None:
        assert eval_perf in ("off", "fast"), eval_perf
        extra = (*extra, "--eval_perf", eval_perf)
    return BackendSpec(
        name="personaplex_family" if lora_rank is None else f"personaplex_family_lora{lora_rank}",
        server=None,  # end-to-end + causal: offline driver, no websocket server
        offline_module="moshi_family.personaplex.offline_inference",
        offline_extra_args=extra,
        extra_inputs=tuple(extra_inputs),
        inference_venv=_venv,
        # rqmt is not hashed. 16 GB (the SpeechInference default) is below what io_prefetch needs to read the
        # 16.7 GB checkpoint into the page cache, so every PersonaPlex FDB job page-faulted it in instead: 18-895 s
        # (895 s for three jobs loading together on one node, 2026-09-25) vs 5 s prefetched.
        rqmt_override={"mem": 48},
    )


def moshirag_family_backend_spec(
    retrieval_llm: str = "google/gemma-4-31B-it", lora_rank: int | None = None, lora_scaling: float = 2.0
) -> BackendSpec:
    """MoshiRAG via the local ``external_models.moshirag`` sub-package (latest torch, owned code).

    Runs ``python -m speech_llm.full_duplex.external_models.moshirag.offline_inference`` through the ``offline_module``
    seam (no external moshi-rag fork). The driver co-launches the ARC reference-encoder server; the job
    brings up our vLLM ``retrieval_llm`` (2 GPUs). Fidelity confirmed (50.5%/2.715 vs fork
    48.0%/2.645) and the moshirag fork venv is retired. ``inference_venv``
    is the one-venv ``moshi_family_venv`` (torch 2.12.1+cu130 + xformers), resolved lazily to dodge
    an import cycle.
    """

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import (
            moshi_family_venv,
        )

        return moshi_family_venv()

    # When evaluating a MoshiRAG LoRA finetune (MOSHIRAG_LIB_ADAPTER), pass the trained rank so the
    # driver wraps the trunk with a matching LoRA before loading the --overlay adapter (else the keys
    # land on non-existent LoRALinears). None = base released model.
    extra = ("--lora_rank", str(lora_rank), "--lora_scaling", str(lora_scaling)) if lora_rank is not None else ()
    return BackendSpec(
        name="moshirag_family" if lora_rank is None else f"moshirag_family_lora{lora_rank}",
        server=None,  # end-to-end + causal: offline driver + co-launched retrieval, no websocket
        offline_module="moshi_family.moshirag.offline_inference",
        offline_extra_args=extra,
        inference_venv=_venv,
        retrieval_llm=retrieval_llm,
        # ~14s/clip * 1000 clips ~= 4h; serial retrieval pump cannot resume, so a 3h cap (the old
        # deadlock-era guard, task #2) timed out + looped forever. The deadlock is fixed (task #3).
        rqmt_override={"gpu": 2, "cpu": 6, "mem": 48, "time": 8},
    )


def kame_family_backend_spec(hf_repo: str = "SakanaAI/kame", inject_at_s: float | None = None) -> BackendSpec:
    """KAME via the local moshi_family lib (oracle text stream; see internal_models/kame/engine.py).

    Runs ``python -m speech_llm.full_duplex.internal_models.kame.offline_inference``; single-shard B=1 (oracle is
    per-clip). The driver reads the sampled dataset (``--oracle_dataset``, threaded by the knowledge pipeline) for the
    gt answer injected into the oracle stream -- the KAME oracle ceiling, no backend LLM."""

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_family_venv

        return moshi_family_venv()

    extra: tuple[str, ...] = ("--hf_repo", hf_repo)
    if inject_at_s is not None:
        extra += ("--inject_at_s", str(inject_at_s))
    return BackendSpec(
        name="kame_family",
        server=None,
        offline_module="moshi_family.kame_offline_inference",
        offline_extra_args=extra,
        inference_venv=_venv,
        needs_oracle_dataset=True,
        rqmt_override={"gpu": 1, "cpu": 6, "mem": 48, "time": 8},
    )


#: The reference voice of the Haru evaluations: the voice bank's ``jre00`` prompt (4 s) as audio. A file, so the
#: driver needs no Mimi. A ``tk.Path`` in the hashed driver arguments (and ``HaruModel.voice``), hashed as the plain
#: string it was declared with before 2026-11-30 (``legacy_path_hash``, frozen site): moving the file re-hashes them.
# hash pinned to its pre-2026-11-30 value (a raw str hash: no hash_overwrite can give it, a Path hashes as "(Path, ...")
HARU_EVAL_VOICE = legacy_str_hashed(tk.Path("/hpcwork/p0023999/tt201262/talk/voice_bank/previews/jre00.wav"))
#: PersonaPlex's default role (``internal_models.personaplex.engine.DEFAULT_SYSTEM_PROMPT``), as Haru's persona.
TEACHER_PERSONA = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."


def haru_family_backend_spec(
    system_prompt: str = TEACHER_PERSONA,
    voice: str | tk.Path = HARU_EVAL_VOICE,
    max_truncated_frac: float | None = None,
    lora_rank: int | None = None,
    lora_scaling: float = 2.0,
    temp_text: float | None = None,
    top_k_text: int | None = None,
    dry: bool | None = None,
    eval_perf: str | None = None,
) -> BackendSpec:
    """Haru-4B (``higurashi-ai/Haru-4B``) via ``internal_models.haru`` and the architecture-neutral reply driver
    (``common.duplex.reply``): ``python -m speech_llm.full_duplex.internal_models.haru.offline_inference``.

    ``system_prompt``: the persona of Haru's character card (``card:<preset>`` = an upstream preset card);
    ``voice``: the reference clip. Both are the same for every clip and both are hashed driver arguments.
    ``max_truncated_frac``: knowledge mode's truncation ceiling (``duplex.reply.run_pairs``); ``None`` = the driver
    default (0.75), passed only when set. ``lora_rank``: evaluating a LoRA finetune (``HaruDuplex.save_checkpoint``
    layout; the harness passes ``--overlay``). ``temp_text`` / ``top_k_text`` / ``dry``: the text sampler (None = the
    driver's defaults: upstream's demo, T 0.7 / top-k 25 / DRY on); each passed only when set."""

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_family_venv

        return moshi_family_venv()

    extra = () if max_truncated_frac is None else ("--max_truncated_frac", str(max_truncated_frac))
    if lora_rank is not None:
        extra += ("--lora_rank", str(lora_rank), "--lora_scaling", str(lora_scaling))
    if temp_text is not None:
        extra += ("--temp_text", str(temp_text))
    if top_k_text is not None:
        extra += ("--top_k_text", str(top_k_text))
    if dry is not None:
        extra += ("--dry", "on" if dry else "off")
    if eval_perf is not None:
        assert eval_perf in ("off", "fast"), eval_perf
        extra += ("--eval_perf", eval_perf)
    return BackendSpec(
        name="haru_family" if lora_rank is None else f"haru_family_lora{lora_rank}",
        server=None,  # end-to-end + causal: offline driver, no websocket server
        offline_module="moshi_family.haru.offline_inference",
        offline_extra_args=("--voice", voice, "--system_prompt", system_prompt, *extra),
        inference_venv=_venv,
        rqmt_override={"mem": 32},
    )


def bayling_family_backend_spec(
    user_tokens: str = "stream",
    max_epad_count: int = 1,
    temperature: float | None = None,
    max_truncated_frac: float | None = None,
) -> BackendSpec:
    """BayLing-Duplex (``BayLing-Models/BayLing-Duplex``, GLM-4-Voice based) via ``external_models.bayling`` and the
    architecture-neutral reply driver: ``python -m speech_llm.full_duplex.external_models.bayling.offline_inference``.

    ``user_tokens``: ``stream`` = causal (each 0.8-s block tokenized from the audio heard so far); ``window`` =
    upstream's offline tokenisation of the whole input, which hears the future (label it; never rank it against a
    causal model). ``max_epad_count``: upstream's default 1 ends the conversation after the first reply (knowledge);
    0 = never (multi-turn: MFDB). ``temperature``: None = the driver's (upstream's 0.8). The released model has no
    system prompt and one voice. The decoder's dependencies come from :func:`duplex_vocoder_addon_venv`."""
    assert user_tokens in ("stream", "window"), user_tokens

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_family_venv

        return moshi_family_venv()

    from speech_llm.full_duplex.sis_recipe.doriank.venvs import duplex_vocoder_addon_venv

    addon = duplex_vocoder_addon_venv()
    extra = ("--user_tokens", user_tokens, "--max_epad_count", str(max_epad_count), "--addon_python", addon)
    if temperature is not None:
        extra += ("--temperature", str(temperature))
    if max_truncated_frac is not None:
        extra += ("--max_truncated_frac", str(max_truncated_frac))
    return BackendSpec(
        name=f"bayling_family_{user_tokens}",
        server=None,  # end-to-end: offline driver, no websocket server
        offline_module="moshi_family.bayling.offline_inference",
        offline_extra_args=extra,
        extra_inputs=(addon,),
        inference_venv=_venv,
        # time (2026-11-26, wall): a 500-clip knowledge shard 1.3 h, an FDB task 1.4 h before ASR; 2 h timed out
        rqmt_override={"mem": 48, "time": 8},
    )


def lychee_family_backend_spec(greedy: bool = False, max_truncated_frac: float | None = None) -> BackendSpec:
    """Lychee-FD (``HIT-TMG/Lychee-FD``, StepAudio-2-mini based) via ``external_models.lychee`` and the
    architecture-neutral reply driver: ``python -m speech_llm.full_duplex.external_models.lychee.offline_inference``.
    Decoding = the released realtime app's (text and control argmax, speech tokens at temperature 0.7); ``greedy`` =
    speech tokens argmax too (the paper's decoding). Fixed system prompt, Token2Wav speaker prompt = upstream's
    ``default_female.wav``. Token2Wav's dependencies come from :func:`duplex_vocoder_addon_venv`."""

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_family_venv

        return moshi_family_venv()

    from speech_llm.full_duplex.sis_recipe.doriank.venvs import duplex_vocoder_addon_venv

    addon = duplex_vocoder_addon_venv()
    extra = ("--addon_python", addon) + (("--greedy",) if greedy else ())
    if max_truncated_frac is not None:
        extra += ("--max_truncated_frac", str(max_truncated_frac))
    return BackendSpec(
        name="lychee_family_greedy" if greedy else "lychee_family",
        server=None,  # end-to-end: offline driver, no websocket server
        offline_module="moshi_family.lychee.offline_inference",
        offline_extra_args=extra,
        extra_inputs=(addon,),
        inference_venv=_venv,
        # time (2026-11-26, wall): a 500-clip knowledge shard 1.5 h; FDB tasks ran past the 2-h default (TIMEOUT)
        rqmt_override={"mem": 64, "time": 8},
    )


def minicpm_o_backend_spec() -> BackendSpec:
    """MiniCPM-o 4.5 (``openbmb/MiniCPM-o-4_5`` at ``minicpm_o.duplex.MINICPM_O_REVISION``) via
    ``python -m speech_llm.full_duplex.external_models.minicpm_o.offline_inference``: upstream's ``MiniCPMODuplex``
    unmodified behind the
    architecture-neutral reply driver, one conversation at a time, upstream's duplex sampling defaults and its own
    benchmark configuration (prompt "Streaming Omni Conversation.", English reference voice). Runs in
    :func:`minicpm_o_venv` (upstream pins transformers 4.51). Truncation is recorded, never failed on."""

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import minicpm_o_venv

        return minicpm_o_venv()

    return BackendSpec(
        name="minicpm_o_4_5",
        server=None,  # end-to-end: offline driver, no websocket server
        offline_module="moshi_family.minicpm_o.offline_inference",
        offline_extra_args=("--max_truncated_frac", "1.0"),
        inference_venv=_venv,
        # one lane at ~8 s per 30-s knowledge clip (2026-11-27, login25-g-1, 10 clips in 82 s): ~1.2 h per 500-clip
        # shard; peak 24 GB GPU
        rqmt_override={"mem": 64, "time": 6},
    )


def flm_audio_backend_spec(hf_repo: str = "CofeAI/FLM-Audio") -> BackendSpec:
    """FLM-Audio (arXiv 2509.02521): a native full-duplex ~7B speech chatbot with its own FLM
    backbone over the Mimi codec, vendored at ``speech_llm.full_duplex.external_models.flmaudio`` for *inference
    only*.

    Runs ``python -m speech_llm.full_duplex.external_models.flmaudio.offline_inference`` through the ``offline_module``
    seam -- a B=1 synchronous step loop (Mimi.encode -> LMGen.step -> Mimi.decode), like base Moshi. It is a
    FOREIGN backbone (NOT a moshi_family member): its modeling pins ``transformers==4.51.3``, so
    it runs in its own isolated ``flm_audio_venv`` instead of the moshi_family venv. End-to-end +
    causal -> offline driver, no websocket server. ``inference_venv`` is resolved lazily to dodge
    an import cycle with the recipe that defines ``flm_audio_venv``.
    """

    def _venv():
        from speech_llm.full_duplex.sis_recipe.doriank.venvs import flm_audio_venv

        return flm_audio_venv()

    return BackendSpec(
        name="flm_audio",
        server=None,  # end-to-end + causal: offline driver, no websocket server
        offline_module="flmaudio.offline_inference",
        offline_extra_args=("--hf_repo", hf_repo),
        inference_venv=_venv,
        rqmt_override={"gpu": 1, "cpu": 6, "mem": 48, "time": 8},
    )
