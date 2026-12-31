import logging
import json
from pathlib import Path
from sisyphus import Job, Task, tk
from i6_experiments.users.dorian_koch.misc.fused_jobs import exclude_from_fusion
from .lib.fused_evals import fusable_eval as _fusable_eval
import os
import sys
import subprocess
from .common import run_task, vllm_gpu_mem_gb, vllm_server, worker_env
from .lib.file_tree_store import tree_root
from .speech_inference import SpeechInference, fdb_dataset
from .lib.inference_harness import FDB_TASK_MAP, FDB_V15_SCENARIOS, FDB_V15_TASKS
from typing import NamedTuple
from i6_experiments.users.dorian_koch.jobs.venv import CreateVenv, arch_packages
from functools import lru_cache

from .speech_backends import MOSHI_BACKEND
from .workers.eval.fdb_upstream_run import Tee

# `moshified_fdb_v1_v15` lives at recipe/moshified_fdb_v1_v15 (a sibling of i6_experiments).
# Sisyphus's RecipeFinder resolves recipe imports relative to the cwd, but a worker's cwd can
# change during run() (e.g. the moshi server block below), which breaks the lazy imports of
# moshified_fdb_v1_v15. Pin the recipe dir on sys.path so those imports work regardless of cwd.
import i6_experiments as _i6_experiments

_recipe_dir = os.path.dirname(os.path.dirname(_i6_experiments.__file__))
if _recipe_dir not in sys.path:  # noqa: TID251  recipe/ by absolute path: a Sisyphus task after its chdir
    sys.path.insert(0, _recipe_dir)  # noqa: TID251

# {tag -> {task -> eval_job}}, populated as a side effect of every fdb_benchmark_py call so a
# late aggregation (fdb_latency_histograms_from_registry) can wire a cross-model comparison
# job without threading eval-job handles through each scattered call site.
_FDB_REGISTRY: dict = {}

# Model provenance for every FDB-derived visualization (always show what WE trained
# vs. a released checkpoint we only ran inference on). "ours" = weights/adapter we trained
# (finetune / LoRA / RL); "hf" = a released HuggingFace checkpoint. Single source of truth --
# extend when a new tag is benchmarked. Second field = the base the weights sit on, for captions.
#: Canonical provenance map: benchmark tag -> ("ours" | "hf", base model).
#:
#: "ours" = a checkpoint WE trained (finetune / LoRA / RL adapter); "hf" = a released checkpoint we
#: only ran inference on. Every visualization must render the two differently, so a reader can never
#: mistake a baseline for our contribution.
#:
#: **Add an entry whenever you add a benchmark tag.** `_origin_map` raises on an unknown tag rather
#: than silently omitting it -- an omitted tag used to render with no provenance marker at all,
#: which is exactly the mislabelling this map exists to prevent.
FDB_MODEL_ORIGIN = {
    # --- released HuggingFace checkpoints (baselines) ---------------------------------------
    "moshi_base": ("hf", "kyutai/moshiko"),
    "moshi_family": ("hf", "kyutai/moshiko (our lib)"),
    "moshirag": ("hf", "kyutai/moshika-rag"),
    "moshirag_family": ("hf", "kyutai/moshika-rag (our lib)"),
    "moshirag_g3": ("hf", "kyutai/moshika-rag (our lib), gemma-3-27b-it retrieval (MRQA)"),
    "moshika_rl_seamless_hf": ("hf", "kyutai/moshika-rl-seamless"),
    "personaplex": ("hf", "nvidia/personaplex-7b-v1"),
    "personaplex_family": ("hf", "nvidia/personaplex-7b-v1 (our lib)"),
    # The same released weights re-run on the post-port lib engine (ring-KV + reset fixes), as the matched control
    # for the PersonaPlex finetunes, which all run on that engine (2026-09-25).
    "personaplex_family_postport": ("hf", "nvidia/personaplex-7b-v1 (our lib, post-port engine)"),
    "personaplex_b1": ("hf", "nvidia/personaplex-7b-v1"),
    "personaplex_b8": ("hf", "nvidia/personaplex-7b-v1"),
    "unmute": ("hf", "kyutai Unmute"),
    "kame_family": ("hf", "KAME (our lib)"),
    "flm_audio": ("hf", "FLM-Audio"),
    # Cloud APIs. The "hf" bucket really means "external baseline, not trained by us" -- these are
    # not HuggingFace checkpoints, but they belong on the same side of the ours/theirs split.
    "gemini": ("hf", "Google Gemini (cloud API)"),
    "openai": ("hf", "OpenAI Realtime (cloud API)"),
    # --- checkpoints we trained --------------------------------------------------------------
    # TriviaQA-synthetic LoRA finetunes of moshiko (the knowledge-degradation investigation).
    "moshi_ft": ("ours", "LoRA on kyutai/moshiko"),
    "moshi_ft_v2": ("ours", "LoRA on kyutai/moshiko"),
    "moshi_ft_v3": ("ours", "LoRA on kyutai/moshiko"),
    "moshi_ft_v3_r16": ("ours", "LoRA r16 on kyutai/moshiko"),
    "moshi_ft_v3_r8": ("ours", "LoRA r8 on kyutai/moshiko"),
    "moshi_ft_a2_lowlr": ("ours", "LoRA on kyutai/moshiko (lr 1e-6)"),
    # A0-null is the pipeline control: 0 training steps, so the adapter is an identity and this
    # should reproduce moshi_base exactly. Marked "ours" because it goes through our train/save/load
    # path -- it is a check on our tooling, not a released checkpoint.
    "moshi_ft_a0_null": ("ours", "identity LoRA on kyutai/moshiko (0-step control)"),
    # A4: same hyper-params as A2, but trained on real Fisher conversations instead of
    # TriviaQA-synthetic -- the corpus is the only variable between the two.
    "moshi_ft_a4_fisher": ("ours", "LoRA on kyutai/moshiko (Fisher)"),
    # A6: same hparams as A2, TriviaQA reshaped for turn count / answer length -- the corpus-shape arm.
    "moshi_ft_a6_mix": ("ours", "LoRA on kyutai/moshiko (reshaped TriviaQA mix)"),
    # A7: PersonaPlex-style recipe minus the architecture -- 50/50 Fisher+QA mix, their loss weights
    # and depth:temporal LR ratio, 160 s context, effective batch 32.
    "moshi_ft_a7_mix": ("ours", "LoRA on kyutai/moshiko (Fisher+QA mix, PersonaPlex recipe)"),
    "moshi_ft_a8_warmup": ("ours", "LoRA on kyutai/moshiko (A7-mix recipe, gentler warmup 500)"),
    "moshi_ft_a8_fast": ("ours", "LoRA on kyutai/moshiko (Fisher60s+QA mix, ga4, 3000 steps, warmup 500)"),
    "moshi_ft_a8_long": ("ours", "LoRA on kyutai/moshiko (A8-fast recipe, 6000 steps)"),
    "moshi_lib_ft": ("ours", "LoRA on kyutai/moshiko (our lib)"),
    "moshi_lib_smoke": ("ours", "LoRA on kyutai/moshiko (smoke test)"),
    "moshirag_lib_ft": ("ours", "LoRA on kyutai/moshika-rag (our lib)"),
    # RL-finetuned adapters.
    "moshi_rl": ("ours", "RL LoRA on kyutai/moshiko"),
    "moshi_rl_seamless": ("ours", "RL LoRA on kyutai/moshiko"),
    "moshi_rl_seamless_ckpt1400": ("ours", "RL LoRA on kyutai/moshiko"),
    # PersonaPlex finetunes.
    "personaplex_ft": ("ours", "finetune of nvidia/personaplex-7b-v1"),
    "personaplex_lib_ft": ("ours", "finetune of nvidia/personaplex-7b-v1 (our lib)"),
    "ppx_ft_p4_fulljre": ("ours", "LoRA r128 on nvidia/personaplex-7b-v1 (all JRE, one pass, EPAD 1.0)"),
}


def _origin_map(labels):
    """``{label -> "ours" | "hf"}`` for the given benchmark tags.

    Raises on an unknown tag instead of dropping it: a missing entry would render that model with no
    provenance marker, letting a checkpoint we trained pass for a released baseline (or vice versa).
    Fix by adding the tag to :data:`FDB_MODEL_ORIGIN`, not by loosening this check.
    """
    unknown = sorted(set(labels) - set(FDB_MODEL_ORIGIN))
    assert not unknown, (
        f"no provenance entry for benchmark tag(s) {unknown} -- add them to FDB_MODEL_ORIGIN "
        f"in fdb.py ('ours' for a checkpoint we trained, 'hf' for a released one) so they are "
        f"marked correctly in plots/tables"
    )
    return {lab: FDB_MODEL_ORIGIN[lab][0] for lab in labels}


def _aarch64_constraints(name: str) -> str:
    """``venv_pins/<name>.aarch64.constraints.txt``: the aarch64 (JUPITER) variant for ``arch_packages``."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv_pins", f"{name}.aarch64.constraints.txt")


@lru_cache
def fdb_asr_venv():
    """Dedicated venv for the Full-Duplex-Bench NeMo ASR scoring (asr.py).

    The manager .venv pins NeMo 2.0.0 (forced by transformers>=5.5.0), which lacks
    transcribe(timestamps=True). This isolated venv installs NeMo >=2.2 so asr.py
    runs unmodified (upstream-style), invoked as a subprocess.
    """
    venv = CreateVenv(
        packages=arch_packages(
            [
                [
                    "torch",
                    "torchaudio",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu128",
                ],
                ["nemo_toolkit[asr]>=2.2", "soundfile"],
            ],
            _aarch64_constraints("fdb_asr_venv"),
        ),
        hash_overwrite="fdb_asr_venv_v1",
    )
    tk.register_output("venv/fdb_asr", venv.out_env_path)
    return venv.out_python_path


@lru_cache
def fdb_eval_venv():
    """Dedicated venv for the Full-Duplex-Bench non-LLM scoring (the fork's evaluate.py).

    The fork eval scripts (backchannel / pause / turn-taking) need silero-vad + scipy +
    tqdm on top of torch/torchaudio/soundfile, and load wavs via soundfile (no torchcodec).
    Kept separate from the manager .venv so its torch/torchaudio churn (which made
    torchaudio.load hard-require torchcodec) can't break scoring. Versions are pinned to
    the manager .venv at port time so metrics stay identical; CPU wheels suffice since the
    eval runs as a login-node mini_task. Invoked as a subprocess via out_python_path.
    """
    venv = CreateVenv(
        packages=arch_packages(
            [
                [
                    "torch==2.11.0",
                    "torchaudio==2.11.0",
                    "--index-url",
                    "https://download.pytorch.org/whl/cpu",
                ],
                ["silero-vad==6.2.1", "scipy==1.17.1", "numpy==2.2.6", "tqdm==4.67.3", "soundfile"],
            ],
            _aarch64_constraints("fdb_eval_venv"),
        ),
        hash_overwrite="fdb_eval_venv_v1",
    )
    tk.register_output("venv/fdb_eval", venv.out_env_path)
    return venv.out_python_path


class FullDuplexBenchEval_Evaluation(Job):
    """The fork's ``evaluate.py`` on one FDB task's inference output.

    :param metric: None = the task's own metric (``FDB_TASK_MAP``); "timing" = the v1.5 stop / response latency.
    ``out_items`` (v1.5 only): the per-item results."""

    def __init__(
        self,
        *,
        fdb_task: str,
        in_audios: tk.Path,
        hf_model: str = "openai/gpt-oss-120b",
        eval_venv_python: tk.AbstractPath | None = None,
        metric: str | None = None,
    ):
        assert metric in (None, "timing"), metric
        # v1.5 is scored by upstream's code (fdb_upstream); here only our overlap-event timing
        assert (fdb_task in FDB_V15_TASKS) == (metric == "timing"), (fdb_task, metric)
        self.fdb_task = fdb_task
        self.metric = metric

        self.in_audios = in_audios
        # Venv python used to run the fork's evaluate.py as a subprocess for the non-LLM
        # tasks (hash-excluded: only affects how scoring runs, not the produced result).
        self.eval_venv_python = eval_venv_python
        self.out_log = self.output_path("evaluation_output.txt")
        self.out_eval = self.output_path("eval.json")
        if metric == "timing":
            self.out_items = self.output_path("items.json")
        if fdb_task in FDB_V15_TASKS:
            self.fdb_data = fdb_dataset(fdb_task)
        self.needs_llm_inference = self._mapped_task() in [
            "user_interruption",
            "behavior",
            "general_before_after",
        ]
        if self.needs_llm_inference:
            self.rqmt = {
                "gpu": 1,
                "cpu": 2,
                "mem": 16,
                "time": 0.5,  # p95 6.8m, max 7.5m (n=80)
                "gpu_mem_gb": vllm_gpu_mem_gb(hf_model),
            }
            self.hf_model = hf_model
        else:
            self.rqmt = None

    @classmethod
    def hash(cls, parsed_args):
        d = dict(**parsed_args)
        # Hash the eval venv only when it is actually used (non-LLM tasks); excluding it
        # when None keeps the expensive LLM (user_interruption) eval job hashes stable.
        if d.get("eval_venv_python") is None:
            d.pop("eval_venv_python", None)
        if d.get("metric") is None:
            d.pop("metric", None)
        d["__version"] = 5
        if d["fdb_task"] in FDB_V15_TASKS:  # our overlap-event timing
            d["__v15_version"] = 1
        # 2026-11-04: user_interruption counted a clip's TOR once more per judge-parse retry (38 of 126 scores
        # inflated); its fixed scores get new hashes, the other tasks' scorers are unchanged.
        if FDB_TASK_MAP.get(d["fdb_task"], d["fdb_task"]) == "user_interruption":
            d["__ui_version"] = 2
        return super().hash(d)

    def _mapped_task(self) -> str:
        """The ``--task`` of ``evaluate.py``."""
        # getattr: a job pickled before the argument existed
        return getattr(self, "metric", None) or FDB_TASK_MAP.get(self.fdb_task, self.fdb_task)

    def _v15_args(self) -> list[str]:
        """``evaluate.py`` arguments of the v1.5 metrics only."""
        args = []
        if getattr(self, "metric", None) == "timing":
            args += ["--items-json", self.out_items.get_path()]
            args += ["--input_dir", os.path.join(self.fdb_data.get_path(), self.fdb_task)]
        return args

    def tasks(self):
        yield run_task(self.rqmt)

    def run(self):
        # The inference output is a packed tree since 2026-10-14 (file_tree_store); the evaluator walks files, so it
        # runs on a temporary unpack (or the plain tree of an older job). Anything it writes into the tree
        # (eval_user_interruption: <item>/rating.json) stays in the temp dir and never mutates the upstream output;
        # writable=True copies an older plain tree too.
        with tree_root(self.in_audios.get_path(), writable=True) as root:
            self._run(root)

    def _run(self, root: str):
        import moshified_fdb_v1_v15

        mapped_task = self._mapped_task()

        if not self.needs_llm_inference:
            # Non-LLM scoring: run the fork's evaluate.py as a subprocess in a venv with a
            # working audio stack (fdb_asr_venv). Avoids importing the fork into the manager
            # .venv, whose torchaudio now hard-requires torchcodec (absent here and on the
            # login node). The fork loads wavs via soundfile, so no torchcodec is needed.
            assert self.eval_venv_python is not None, "eval_venv_python required for non-LLM scoring"
            evaluate_py = os.path.join(os.path.dirname(moshified_fdb_v1_v15.__file__), "evaluation", "evaluate.py")
            cmd = [
                self.eval_venv_python.get(),
                evaluate_py,
                "--task",
                mapped_task,
                "--root_dir",
                root,
                "--out-json",
                self.out_eval.get_path(),
                *self._v15_args(),
            ]
            env = worker_env(offline=False, pythonpath=None)
            with open(self.out_log, "w", encoding="utf-8") as f:
                subprocess.run(cmd, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
            return

        # LLM-judged task (user_interruption): needs the vLLM server, so run in-process in
        # the manager .venv. eval_user_interruption does not load audio via torchaudio, so
        # torchcodec is not involved on this path.
        import moshified_fdb_v1_v15.evaluation.evaluate as moshified_fdb_v1_v15_evaluate
        from moshified_fdb_v1_v15.evaluation.evaluate import main as evaluate_main

        sys.argv = [
            "evaluate.py",
            "--task",
            mapped_task,
            "--root_dir",
            root,
            *self._v15_args(),
        ]
        with open(self.out_log, "w", encoding="utf-8") as f:
            tee = Tee(sys.stdout, f)
            sys.stdout = tee
            try:
                # TID251: the upstream FDB scripts import their siblings flat
                sys.path.append(str(Path(moshified_fdb_v1_v15_evaluate.__file__).parent))  # noqa: TID251
                with vllm_server(self.hf_model) as llm_url:
                    sys.argv += ["--llm-api-url", llm_url, "--llm-model", self.hf_model]
                    os.environ["OPENAI_API_KEY"] = "fake_key_for_vllm"
                    res = evaluate_main()
                with open(self.out_eval, "w", encoding="utf-8") as f_eval:
                    json.dump(res, f_eval, indent=4)
            finally:
                sys.stdout = sys.__stdout__  # a raise must not leave stdout on the closed log file


class FDBTurnTakingRescore(Job):
    """Re-scores a finished ``candor_turn_taking`` inference with MFDB turn-taking metric v2 (2026-09-28).

    v1 (the fork's eval_smooth_turn_taking.py, run by FullDuplexBenchEval_Evaluation) takes the first non-greeting
    model speech anywhere in the clip as the response onset, so an opener ("Let me know.") or a mid-turn "Yeah." sets
    the latency. v2 (``fdb_turn_taking_v2.py``) takes the first worded speech still going at or after the user's turn
    end and reports earlier speech separately (``pre_turn_rate``). Reads the SpeechInference output only (no inference,
    no GPU); the v1 job is untouched, so old numbers stay reproducible. Bump ``metric_version`` on any scoring change
    (the script is not hashed).
    """

    def __init__(self, *, in_audios: tk.Path, eval_venv_python: tk.AbstractPath, metric_version: int = 2):
        assert metric_version == 2, metric_version
        self.in_audios = in_audios
        self.eval_venv_python = eval_venv_python
        self.metric_version = metric_version
        self.out_log = self.output_path("evaluation_output.txt")
        self.out_eval = self.output_path("eval.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import moshified_fdb_v1_v15

        fork_eval_dir = os.path.join(os.path.dirname(moshified_fdb_v1_v15.__file__), "evaluation")
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workers", "eval", "fdb_turn_taking_v2.py")
        with tree_root(self.in_audios.get_path()) as root:  # packed tree (file_tree_store) or a plain one
            self._score(script, fork_eval_dir, root)

    def _score(self, script: str, fork_eval_dir: str, root: str):
        cmd = [
            self.eval_venv_python.get(),
            script,
            "--root_dir",
            root,
            "--fork_eval_dir",
            fork_eval_dir,
            "--out-json",
            self.out_eval.get_path(),
        ]
        env = worker_env(offline=False, pythonpath=None)
        with open(self.out_log, "w", encoding="utf-8") as f:
            subprocess.run(cmd, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)


def fdb_inference(
    fdb_task: str,
    backend=MOSHI_BACKEND,
    lora_weights=None,
    lora_config=None,
    asr_venv_python=None,
    server_venv_python=None,
    unmute_llm=None,
    code_version=1,
    seed=None,
    batch_size=None,
):
    """One FDB task's inference job for a backend (served backends via the realtime path, server-less ones via the
    offline driver), with the benchmark's NeMo ASR."""
    # no batched path (MoshiRAG's serial retrieval pump): the driver's own default (batch 1), never --batch_size
    assert not (backend.single_shard and batch_size is not None), f"{backend.name}: no batching ({batch_size})"
    # A backend with cloud_api=True (a remote model) would run as a login-node mini_task; none sets it now (the
    # Gemini/OpenAI specs were removed), so every inference here is a GPU task, or the served backend's own server.
    infer = SpeechInference(
        mode="fdb",
        fdb_task=fdb_task,
        code_version=code_version,
        server=backend.server,
        hf_repo=backend.server_hf_repo,
        seed=seed,
        file_client=backend.file_client,
        ws_url=backend.ws_url,
        # FDB uses the offline driver only for server-less (end-to-end) backends; Moshi &
        # Unmute (both have a server) stay on the realtime streaming path. SpeechInference
        # infers offline-vs-server from offline_script/module presence, so leave them None
        # for served backends.
        offline_script=backend.offline_script if backend.server is None else None,
        offline_module=backend.offline_module if backend.server is None else None,
        # The seed reaches the two inference paths differently: served backends (Moshi/Unmute)
        # take it via SpeechInference(seed=) -> moshi_server; the offline driver takes it as a CLI
        # arg. Inject --seed into the offline args here so one fdb_benchmark_py(seed=) knob covers both.
        offline_extra_args=(
            (*backend.offline_extra_args, "--seed", str(int(seed)))
            if (backend.server is None and seed is not None)
            else (backend.offline_extra_args if backend.server is None else ())
        )
        # Intra-GPU batch (offline lib drivers; PersonaPlex's _run_pairs_batched): B clips per forward. Part of
        # the hashed args (the per-row random draws differ from B=1); None = the serial B=1 path, no hash change.
        + (("--batch_size", str(int(batch_size))) if (backend.server is None and batch_size) else ()),
        extra_inputs=backend.extra_inputs if backend.server is None else (),
        # RAG retrieval (MoshiRAG) only applies to the offline/server-less path.
        retrieval_llm=backend.retrieval_llm if backend.server is None else None,
        lora_weights=lora_weights,
        lora_config=lora_config,
        asr_venv_python=asr_venv_python,
        venv_python_path=server_venv_python,
        unmute_llm=unmute_llm,
        cloud_api=backend.cloud_api,
    )
    # rqmt is not hashed: apply the backend resource override by mutating the built job
    # (server-less/offline backends only; served backends keep the default rqmt).
    if backend.server is None and backend.rqmt_override is not None:
        infer.rqmt = {**infer.rqmt, **backend.rqmt_override}
    return infer


def fdb_task_eval(fdb_task: str, infer: SpeechInference) -> FullDuplexBenchEval_Evaluation:
    """MFDB's evaluation of one v1.0 task's inference: the LLM judge in-process, the others in ``fdb_eval_venv``."""
    needs_llm = FDB_TASK_MAP.get(fdb_task, fdb_task) in [
        "user_interruption",
        "behavior",
        "general_before_after",
    ]
    return FullDuplexBenchEval_Evaluation(
        fdb_task=fdb_task,
        in_audios=infer.out_dir,
        eval_venv_python=None if needs_llm else fdb_eval_venv(),
    )


FDB_TASKS = [
    "icc_backchannel",
    "candor_turn_taking",
    "candor_pause_handling",
    "synthetic_pause_handling",
    "synthetic_user_interruption",
]


def fdb_benchmark_py(
    tag: str = "moshi_base",
    moshi_checkpoint: tk.Path | None = None,
    checkpoint_step: int | None = None,
    #: Overlay layout of ``moshi_checkpoint``: "lora" (adapter) or "full" (whole state dict).
    #: Must match the ARM; see resolve_lora. Default keeps existing LoRA hashes.
    moshi_overlay_kind: str = "lora",
    pplex_checkpoint: tk.Path | None = None,
    pplex_step: int | None = None,
    server_venv_python: tk.AbstractPath | None = None,
    backend=MOSHI_BACKEND,
    unmute_llm: str | None = None,
    code_version: int = 1,
    seed: int | None = None,
    tasks=None,
    batch_size: int | None = None,
):
    """Full Duplex Bench eval over all tasks for one model, namespaced by ``tag``.

    ``moshi_checkpoint`` is a ``MoshiFinetune.out_rundir`` to eval a fine-tuned (LoRA)
    model via the moshi server; ``None`` evals the base ``kyutai/moshiko``. Registered
    under ``fdb/<tag>/<task>/...`` so base and finetuned runs coexist.
    """
    # ``tasks`` lets a caller (e.g. the seed-variance sweep) run a subset -- e.g. only
    # candor_turn_taking, the one task that logs per-turn latencies -- to bound GPU cost.
    inference = fdb_inferences(
        FDB_TASKS if tasks is None else tasks,
        tag=tag,
        moshi_checkpoint=moshi_checkpoint,
        checkpoint_step=checkpoint_step,
        moshi_overlay_kind=moshi_overlay_kind,
        pplex_checkpoint=pplex_checkpoint,
        pplex_step=pplex_step,
        server_venv_python=server_venv_python,
        backend=backend,
        unmute_llm=unmute_llm,
        code_version=code_version,
        seed=seed,
        batch_size=batch_size,
    )
    eval_jobs: dict = {}
    for t, infer in inference.items():
        bench = fdb_task_eval(t, infer)
        tk.register_output(f"fdb/{tag}/{t}/eval", bench.out_eval)
        tk.register_output(f"fdb/{tag}/{t}/audio", bench.in_audios)
        bench.add_alias(f"fdb/{tag}/{t}")
        eval_jobs[t] = bench
    # MFDB turn-taking metric v2 (2026-09-28): a login-node re-score of the same inference output, next to v1.
    if "candor_turn_taking" in eval_jobs:
        tt2 = FDBTurnTakingRescore(
            in_audios=eval_jobs["candor_turn_taking"].in_audios, eval_venv_python=fdb_eval_venv()
        )
        tk.register_output(f"fdb/{tag}/candor_turn_taking/eval_tt2", tt2.out_eval)
        tk.register_output(f"fdb/{tag}/candor_turn_taking/eval_tt2_log", tt2.out_log)
    # Return {task -> FullDuplexBenchEval_Evaluation} so callers can wire follow-on jobs
    # (e.g. fdb_latency_histograms_py) onto each task's out_log. Was None before; additive.
    _FDB_REGISTRY[tag] = eval_jobs
    return eval_jobs


def fdb_inferences(
    tasks,
    *,
    tag: str,
    moshi_checkpoint: tk.Path | None = None,
    checkpoint_step: int | None = None,
    moshi_overlay_kind: str = "lora",
    pplex_checkpoint: tk.Path | None = None,
    pplex_step: int | None = None,
    server_venv_python: tk.AbstractPath | None = None,
    backend=MOSHI_BACKEND,
    unmute_llm: str | None = None,
    code_version: int = 1,
    seed: int | None = None,
    batch_size: int | None = None,
) -> dict[str, SpeechInference]:
    """``{task: inference job}`` of one model (the arguments of :func:`fdb_benchmark_py`; ``tag`` names it in errors).

    ``moshi_overlay_kind``: the layout of ``moshi_checkpoint``, "lora" (adapter) or "full" (whole state dict)."""
    # Local import avoids a module-load cycle (knowledge_benchmark imports fdb-side helpers).
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import (
        resolve_lora,
        resolve_personaplex_weights,
    )

    # PersonaPlex finetune = a partial state_dict overlay (trained_heads.safetensors, no config);
    # Moshi finetune = a LoRA adapter. Both ride the same per-run lora_weights/lora_config seam.
    if pplex_checkpoint is not None:
        lora_weights, lora_config = resolve_personaplex_weights(pplex_checkpoint, pplex_step), None
    else:
        lora_weights, lora_config = resolve_lora(moshi_checkpoint, checkpoint_step, moshi_overlay_kind)

    # The offline path gets "--seed" in its driver args (fdb_inference);
    # a fork driver (offline_script, own argparse)
    # would exit(2) on it after the GPU is allocated -- refuse it at graph build instead.
    assert seed is None or backend.server is not None or backend.offline_module or not backend.offline_script, (
        f"{tag}: seed={seed} on fork-driver backend {backend.name!r} (offline_script={backend.offline_script!r}); "
        f"only lib (offline_module) and served backends take a seed"
    )
    asr_venv_python = fdb_asr_venv()
    return {
        t: fdb_inference(
            fdb_task=t,
            code_version=code_version,
            backend=backend,
            lora_weights=lora_weights,
            lora_config=lora_config,
            asr_venv_python=asr_venv_python,
            server_venv_python=server_venv_python,
            unmute_llm=unmute_llm,
            seed=seed,
            batch_size=batch_size,
        )
        for t in tasks
    }


class FdbV15Run(NamedTuple):
    """One model's Full-Duplex-Bench v1.5."""

    #: {fdb task: inference job}
    inference: dict
    #: {label: eval json}: upstream's numbers (``fdb_upstream``) and ours beside them (``ours_event_timing``)
    results: dict


@_fusable_eval(lambda a: f"fdb_v15_{a['tag']}")
def fdb_v15_benchmark_py(tag: str, *, scenarios: tuple[str, ...] = FDB_V15_SCENARIOS, **fdb_kw) -> FdbV15Run:
    """Full-Duplex-Bench v1.5 (overlap handling) for one model, under ``fdb/<tag>/v1.5/<scenario>/``.

    Per scenario one inference on the inputs with and without the overlap (``audio``), upstream's scoring of it
    (``upstream/``: judged behavior, stop / response latency) and our overlap-event timing (``ours/event_timing``:
    the overlap's own latencies, ``speaking_at_onset``, ``continued``).

    :param scenarios: a subset of ``FDB_V15_SCENARIOS``
    :param fdb_kw: the model and run arguments of :func:`fdb_inferences` but ``tag``
    """
    from .fdb_upstream.jobs import fdb_upstream_py

    assert set(scenarios) <= set(FDB_V15_SCENARIOS), scenarios
    inference = fdb_inferences([f"v1.5/{s}" for s in scenarios], tag=tag, **fdb_kw)
    results = fdb_upstream_py(tag, {t: j.out_dir for t, j in inference.items()})
    for task, infer in inference.items():
        with exclude_from_fusion():
            eval_py = fdb_eval_venv()
        timing = FullDuplexBenchEval_Evaluation(
            fdb_task=task, in_audios=infer.out_dir, eval_venv_python=eval_py, metric="timing"
        )
        tk.register_output(f"fdb/{tag}/{task}/audio", infer.out_dir)
        tk.register_output(f"fdb/{tag}/{task}/ours/event_timing", timing.out_eval)
        tk.register_output(f"fdb/{tag}/{task}/ours/event_timing_items", timing.out_items)
        timing.add_alias(f"fdb/{tag}/{task}_event_timing")
        results[f"{task}/ours_event_timing"] = timing.out_eval
    return FdbV15Run(inference, results)


class FDBLatencyHistogram(Job):
    """Overlaid histogram of Full-Duplex-Bench take-turn *latencies* across one or more runs.

    Parses the per-turn ``the latency is <float|None>`` lines the fork's turn-taking evaluator
    prints into each ``FullDuplexBenchEval_Evaluation`` log (``out_log``). Negative latency =
    the model starts its turn BEFORE the reference speaker finishes (early / interrupting);
    positive = it waits after. ``None`` = the model did not take the turn (TOR=0): counted for
    the take-turn rate, excluded from the latency distribution.

    Only ``candor_turn_taking`` emits these lines today (other tasks log TOR only); an empty
    series is rendered as an empty labelled bar rather than crashing, so the job is safe to
    point at any task. Reads existing logs only -> a cheap login-node mini_task that never
    re-runs the (expensive, GPU) eval it summarizes.
    """

    def __init__(self, *, eval_logs: dict, task: str, origin: dict | None = None, clip_s: float = 15.0, bins: int = 48):
        # eval_logs: {label -> evaluation_output.txt Path}. Insertion order = legend order + hash.
        # origin: {label -> "ours"|"hf"} provenance, surfaced in every plot + the stats json so a
        # reader always sees what we trained vs. a released checkpoint (see FDB_MODEL_ORIGIN).
        self.eval_logs = eval_logs
        self.task = task
        self.origin = origin or {}
        self.clip_s = clip_s
        self.bins = bins
        self.out_png = self.output_path("latency_hist.png")
        self.out_stats = self.output_path("latency_stats.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def _parse(self, path: str):
        import re

        pat = re.compile(r"the latency is (None|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
        lat: list = []
        n_none = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = pat.search(line)
                if not m:
                    continue
                if m.group(1) == "None":
                    n_none += 1
                else:
                    lat.append(float(m.group(1)))
        return lat, n_none

    def _prov(self, label):
        """(marker, is_ours, short_text) for a label's provenance; neutral dot if unknown."""
        o = self.origin.get(label)
        if o == "ours":
            return "●", True, "ours"
        if o == "hf":
            return "○", False, "HF"
        return "·", False, ""

    def run(self):
        """Each run's latencies from its log -> ``out_stats`` and one plot (overlay up to 3 runs, else ridgeline)."""
        import numpy as np
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        series: dict = {}
        stats: dict = {}
        for label, log in self.eval_logs.items():
            lat, n_none = self._parse(log.get_path())
            series[label] = lat
            n_total = len(lat) + n_none
            core = [v for v in lat if abs(v) <= self.clip_s]
            stats[label] = {
                "n_rounds": n_total,
                "n_took_turn": len(lat),
                "n_no_turn": n_none,
                "take_turn_rate": (len(lat) / n_total) if n_total else 0.0,
                "latency_mean": float(np.mean(lat)) if lat else None,
                "latency_median": float(np.median(lat)) if lat else None,
                "latency_std": float(np.std(lat)) if lat else None,
                "latency_min": min(lat) if lat else None,
                "latency_max": max(lat) if lat else None,
                "frac_early_lt0": (sum(v < 0 for v in lat) / len(lat)) if lat else None,
                "n_outliers_gt_clip_s": len(lat) - len(core),
                "origin": self.origin.get(label),
            }
        # Guard (the seed-plumbing bug): >=2 runs whose latency series are byte-identical is
        # the tell-tale of a seeding failure -- e.g. a wrapper monkeypatch that never applied, so every
        # "seed" ran the same fixed RNG. Distinct runs/seeds of a sampled model must not collapse to
        # identical numbers. Warn loudly so it can never ship silently again (not a hard raise: a truly
        # greedy/deterministic backend legitimately produces identical series across seeds).
        if len(series) >= 2 and len({tuple(v) for v in series.values()}) == 1:
            print(
                "\n" + "!" * 78 + "\n"
                f"!! FDBLatencyHistogram[{self.task}]: all {len(series)} runs "
                f"({', '.join(series)}) produced\n"
                "!! BIT-IDENTICAL latency series -- seeding almost certainly NOT applied\n"
                "!! (unless this backend is intentionally greedy/deterministic). Check the seed path.\n"
                + "!" * 78
                + "\n",
                flush=True,
            )

        with open(self.out_stats.get_path(), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        # Pick the readable view for the model count: overlaid histograms for a small A/B/C
        # comparison, a sorted ridgeline once there are enough models that overlaid bars muddy.
        if len(series) <= 3:
            self._plot_overlay(series, stats, plt, np)
        else:
            self._plot_ridgeline(series, stats, plt, np)

    def _plot_overlay(self, series, stats, plt, np):
        edges = np.linspace(-self.clip_s, self.clip_s, self.bins + 1)
        colors = plt.get_cmap("tab10").colors
        fig, ax = plt.subplots(figsize=(11, 6))
        for i, (label, lat) in enumerate(series.items()):
            core = [v for v in lat if abs(v) <= self.clip_s]
            s = stats[label]
            n_out = s["n_outliers_gt_clip_s"]
            med = s["latency_median"]
            mark, _is_ours, ptxt = self._prov(label)
            tag = f" [{ptxt}]" if ptxt else ""
            leg = f"{mark} {label}{tag}  (n={s['n_took_turn']}, take={s['take_turn_rate']:.0%}"
            leg += f", med={med:.2f}s" if med is not None else ", med=n/a"
            leg += f", +{n_out} |lat|>{self.clip_s:g}s)" if n_out else ")"
            c = colors[i % len(colors)]
            ax.hist(core, bins=edges, alpha=0.5, color=c, edgecolor="black", linewidth=0.4, label=leg)
            if med is not None:
                ax.axvline(max(-self.clip_s, min(self.clip_s, med)), color=c, linestyle="--", linewidth=1.6)
        ax.axvline(0, color="black", linewidth=1.0)
        ax.set_xlabel("take-turn latency (s)    [<0 = model starts before ref speaker ends; >0 = waits]")
        ax.set_ylabel("count")
        ax.set_title(
            f"FDB {self.task}: take-turn latency distribution  (|lat| <= {self.clip_s:g}s shown; dashed = median)"
            f"\n● trained by us   ·   ○ HuggingFace checkpoint",
            fontsize=11,
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.out_png.get_path(), dpi=130)
        plt.close(fig)

    def _plot_ridgeline(self, series, stats, plt, np):
        """One KDE ridge per model, sorted by median latency."""
        # Stacked per-model KDE densities, sorted by median (eager/interrupting at top -> patient at
        # bottom); each ridge scaled to its own peak so the SHAPE compares regardless of how many
        # turns the model took. Fill colour is diverging on the median (red=eager, blue=patient).
        grid = np.linspace(-self.clip_s, self.clip_s, 240)
        bw = 0.6
        order = sorted(
            series,
            key=lambda k: (stats[k]["latency_median"] is None, stats[k]["latency_median"] or 0.0),
        )
        cmap = plt.get_cmap("coolwarm_r")
        fig, ax = plt.subplots(figsize=(11, 0.62 * len(order) + 2.4))
        for row, label in enumerate(order):
            base = len(order) - row  # top row highest
            lat = np.array([v for v in series[label] if abs(v) <= self.clip_s], float)
            if len(lat):
                dens = np.zeros_like(grid)
                for x in lat:
                    dens += np.exp(-0.5 * ((grid - x) / bw) ** 2)
                dens /= dens.max() if dens.max() > 0 else 1.0
            else:
                dens = np.zeros_like(grid)
            s = stats[label]
            med = s["latency_median"]
            col = cmap((np.clip(med if med is not None else 0.0, -3.0, 3.0) + 3.0) / 6.0)
            ax.fill_between(grid, base, base + dens * 1.7, color=col, alpha=0.8, linewidth=0.6, edgecolor="black")
            mark, is_ours, _ptxt = self._prov(label)
            ax.annotate(
                f"{mark} {label}",
                (-self.clip_s - 0.3, base + 0.12),
                ha="right",
                va="bottom",
                fontsize=9,
                family="monospace",
                fontweight="bold" if is_ours else "normal",
                color="black" if is_ours else "0.45",
                annotation_clip=False,
            )
            rail = f"n={s['n_took_turn']}  {s['take_turn_rate']:.0%}"
            rail += f"  med={med:+.2f}s" if med is not None else ""
            ax.annotate(
                rail,
                (self.clip_s + 0.3, base + 0.12),
                ha="left",
                va="bottom",
                fontsize=8,
                family="monospace",
                color="0.35",
                annotation_clip=False,
            )
            if med is not None:
                ax.plot([max(-self.clip_s, min(self.clip_s, med))], [base], "o", color="black", ms=3.2)
        ax.axvline(0, color="black", linewidth=1.1)
        ax.set_yticks([])
        ax.set_xlim(-self.clip_s, self.clip_s)
        ax.set_ylim(0.4, len(order) + 2.2)
        ax.set_xlabel("take-turn latency (s)    [<0 = starts before ref speaker ends; >0 = waits]")
        ax.set_title(
            f"FDB {self.task}: take-turn latency distributions (per model, sorted by median)"
            f"\n● trained by us   ·   ○ HuggingFace checkpoint",
            fontsize=11,
        )
        ax.grid(True, axis="x", alpha=0.3)
        for sp in ("left", "right", "top"):
            ax.spines[sp].set_visible(False)
        fig.savefig(self.out_png.get_path(), dpi=130, bbox_inches="tight")
        plt.close(fig)


def fdb_latency_histograms_py(tag, runs, tasks=("candor_turn_taking",), origin=None, clip_s=15.0):
    """Wire an FDBLatencyHistogram comparing take-turn latency across runs.

    ``runs``: ``{label -> fdb_benchmark_py(...) return value}`` (each a ``{task -> eval_job}``
    dict). For each task in ``tasks`` shared by the runs, register an overlaid histogram under
    ``fdb_latency/<tag>/<task>/``. Cheap mini_task -- parses already-produced eval logs, so it
    re-runs only when the label set / clip changes, never the eval itself.
    """
    for task in tasks:
        logs = {label: jobs[task].out_log for label, jobs in runs.items() if task in jobs}
        if not logs:
            continue
        hist = FDBLatencyHistogram(eval_logs=logs, task=task, origin=origin or _origin_map(logs), clip_s=clip_s)
        tk.register_output(f"fdb_latency/{tag}/{task}/hist.png", hist.out_png)
        tk.register_output(f"fdb_latency/{tag}/{task}/stats.json", hist.out_stats)
        hist.add_alias(f"fdb_latency/{tag}/{task}")


def seed_variance_py(
    label,
    *,
    seeds=(1, 2, 3),
    tasks=("candor_turn_taking",),
    origin="ours",
    **backend_kw,
):
    """Run one model at several RNG seeds and overlay the resulting latency distributions.

    Every take-turn metric comes from temperature-sampled generation, so a single seed is one draw
    from a distribution, not a measurement. This re-runs the SAME model across ``seeds`` and plots
    the spread, which is what makes a cross-model gap readable: a difference smaller than one
    model's own seed band is not a difference.

    ``backend_kw`` is forwarded verbatim to :func:`fdb_benchmark_py` (``backend``,
    ``server_venv_python``, ``moshi_checkpoint``, ...), so this stays a *mechanism*: the caller
    supplies which model to sweep and nothing about how the sweep works.

    Registers under ``fdb_latency/seedvar_<label>/`` and returns ``{seed_label -> run}``.

    ⚠ ``tasks`` defaults to candor_turn_taking alone to bound GPU cost -- it is the only FDB task
    the fork logs per-turn latencies for, so it is also the only one the histogram can read.

    Seeding reaches BOTH inference paths as of 2026-08-03: the pip ``moshi.server`` was
    always pinned at 42424242, while the ``moshi_family`` offline drivers were unseeded until
    ``run_offline_driver`` learned to forward ``--seed``. Numbers produced before that carry
    unmeasured seed variance, so a sweep is not comparable with a run of the same model from before 2026-08-03.
    """
    runs = {
        f"seed{s}": fdb_benchmark_py(tag=f"seedvar/{label}/seed{s}", seed=s, tasks=tasks, **backend_kw) for s in seeds
    }
    fdb_latency_histograms_py(
        tag=f"seedvar_{label}",
        runs=runs,
        tasks=tasks,
        origin={lab: origin for lab in runs},
    )
    return runs


def fdb_latency_histograms_from_registry(hist_tag, model_tags, tasks=("candor_turn_taking",), clip_s=15.0):
    """Wire a cross-model FDBLatencyHistogram from tags already benchmarked via fdb_benchmark_py.

    Reads ``_FDB_REGISTRY`` (populated as a side effect of each ``fdb_benchmark_py`` call), so it
    needs no handles threaded through the call sites -- just list the model tags to compare, in the
    order you want them labelled. Tags absent from the registry (never wired, or gated off this
    run) are skipped, so a blocked/missing model can never block the histogram. Call it AFTER the
    fdb_benchmark_py calls it references (registry is populated at config-load time).
    """
    runs = {tag: _FDB_REGISTRY[tag] for tag in model_tags if tag in _FDB_REGISTRY}
    skipped = [tag for tag in model_tags if tag not in _FDB_REGISTRY]
    if skipped:
        logging.warning("fdb_latency %s: not (yet) registered, left out: %s", hist_tag, skipped)
    for task in tasks:
        logs = {tag: jobs[task].out_log for tag, jobs in runs.items() if task in jobs}
        if len(logs) < 2:
            continue
        hist = FDBLatencyHistogram(eval_logs=logs, task=task, origin=_origin_map(logs), clip_s=clip_s)
        tk.register_output(f"fdb_latency/{hist_tag}/{task}/hist.png", hist.out_png)
        tk.register_output(f"fdb_latency/{hist_tag}/{task}/stats.json", hist.out_stats)
        hist.add_alias(f"fdb_latency/{hist_tag}/{task}")
