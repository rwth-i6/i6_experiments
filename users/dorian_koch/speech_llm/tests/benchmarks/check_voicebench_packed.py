"""Guard: packed multi-subset VoiceBench mode (``VoiceBenchPacked*`` + ``packed=True``).

Proves:
1. Packed ``responses.jsonl`` (both ASR via ``voicebench_responses.py --packed`` with 1-GPU and 2-GPU fan-out, and
   inner monologue via ``VoiceBenchPackedMonologueResponses``) is byte-identical per subset to unpacked per-subset
   assembly, with no cross-subset schema leakage or offset drift.
2. ``VoiceBenchPackedScore`` boots ``vllm_server`` ONCE across multiple judged subsets, skips GPU/vLLM when all
   subsets are rule-based, and produces identical per-subset ``summary.json`` outputs.
3. ``ALL_SUBSETS`` covers all 8 standard subsets; ``packed=False`` remains the default and preserves unpacked wiring;
   ``packed=True`` wires 1 data + 1 inference (``num_shards=1``, ``storage="hf"``, ``time >= 4``) + 1 ASR + 1 score.
4. Judge provenance: a local judge (Gemma) enters the ``VoiceBenchScore`` hash while no judge keeps the old hash;
   a rule-based subset's score job is one job whichever judge the call names; its judged summaries register under
   ``voicebench-judge_<model>/`` (``/`` as ``%2F``, case kept; rule-based ones and upstream's
   gpt-4o-mini under ``voicebench/``); an external
   ``judge_base_url`` without ``judge_model`` is refused, with one its summaries register and record that model;
   the real ``voicebench_score_runner.py`` (fake upstream repo) writes the grading model as ``judge_model``; one tag
   run packed and unpacked, with Gemma, an external judge and upstream's, never registers one name for two paths.
5. Source mutants (``--mutant``): ``boot_per_subset``, ``gpu_on_rule_only``, ``wrong_slice_offset``,
   ``drop_packed_flag``, ``packed_default_true``, ``judge_root_dropped``, ``summary_no_judge``,
   ``packed_shared_names``, ``endpoint_as_upstream``, ``rule_hash_judged``, ``packed_rule_root``,
   ``judge_root_collision``, ``upstream_env_leak``, ``classifier_unpinned``, ``classifier_outside_package``,
   ``qa_on_plain_venv`` all fail.
6. qa scoring (sd-qa, packed too) runs in ``voicebench_qa_venv`` (``voicebench_venv`` unchanged): its build fetches
   PEDANT's four classifier files at the pinned pedant_models commit into ``qa_metrics/classifier/`` and runs
   ``PEDANT()`` once on them read-only, as in the image. The real build runs upstream's PEDANT (and the pinned
   scikit-learn unpickling) itself; this guard checks the wiring with a fake qa_metrics.

Run from the setup root (or worktree view), setup venv, CPU-only (~2 s):
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_voicebench_packed.py \\
        [--mutant NAME | --selftest]
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus"), str(Path(__file__).absolute().parent.parent)]
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
from datasets import Dataset  # noqa: E402
from sisyphus import tk  # noqa: E402

from _guardlib import patched, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import voicebench as vb  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.clip_store import write_clips  # noqa: E402

MUTANTS = (
    "boot_per_subset",
    "gpu_on_rule_only",
    "wrong_slice_offset",
    "drop_packed_flag",
    "packed_default_true",
    "judge_root_dropped",
    "summary_no_judge",
    "packed_shared_names",
    "endpoint_as_upstream",
    "rule_hash_judged",
    "packed_rule_root",
    "judge_root_collision",
    "upstream_env_leak",
    "classifier_unpinned",
    "classifier_outside_package",
    "qa_on_plain_venv",
)
#: An external OpenAI-compatible judge endpoint and the model it serves.
EXT_URL, EXT_MODEL = "http://judge.example:8000/v1", "Qwen/Qwen3-32B"
SR = 16000
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class _Var:
    """Minimal tk.Path stand-in for invoking Job.run() directly."""

    def __init__(self, path: str | Path):
        self._p = str(path)

    def get(self) -> str:
        return self._p

    def get_path(self) -> str:
        return self._p


def _make_fake_whisper_modules():
    """Fake ``faster_whisper`` + ``torch``/``torchaudio`` stubs so ``voicebench_responses.main()`` runs on CPU."""

    class _Seg:
        def __init__(self, text: str):
            self.text = text

    class _WhisperModel:
        def __init__(self, model_size, device=None, compute_type=None):
            self.model_size = model_size

    class _Batched:
        def __init__(self, model):
            self.model = model

        def transcribe(self, audio, **_kw):
            # Deterministic digest of samples -> distinguishes every clip unambiguously.
            digest = hashlib.sha1(np.asarray(audio, dtype=np.float32).tobytes()).hexdigest()[:10]
            return [_Seg(f"transcript_{digest}")], None

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = _WhisperModel
    fw.BatchedInferencePipeline = _Batched

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.from_numpy = lambda arr: arr

    fake_ta = types.ModuleType("torchaudio")
    fake_ta.functional = types.SimpleNamespace(resample=lambda arr, sr, target: arr)
    return fw, fake_torch, fake_ta


def _run_vb_responses_in_process(argv: list[str]) -> None:
    """Run ``workers/eval/voicebench_responses.py:main()`` in-process with fake Whisper."""
    fw, fake_torch, fake_ta = _make_fake_whisper_modules()
    saved_modules = {k: sys.modules.get(k) for k in ("faster_whisper", "torch", "torchaudio")}
    saved_argv = sys.argv
    try:
        sys.modules["faster_whisper"] = fw
        sys.modules["torch"] = fake_torch
        sys.modules["torchaudio"] = fake_ta
        from i6_experiments.users.dorian_koch.speech_llm.workers.eval import voicebench_responses as vbr

        sys.argv = ["voicebench_responses.py", *argv]
        vbr.main()
    finally:
        sys.argv = saved_argv
        for k, v in saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _build_fixture(root: Path):
    """Create two VoiceBench subsets with distinct schemas in both unpacked and packed layouts."""
    obqa_rows = [
        {"prompt": "What orbits Earth?", "reference": "A", "options": ["Moon", "Mars"]},
        {"prompt": "Boiling point of water?", "reference": "B", "options": ["50C", "100C"]},
        {"prompt": "Silent reply test?", "reference": "C", "options": ["X", "Y", "Z"]},
    ]
    ifeval_rows = [
        {"key": 101, "prompt": "Write two words.", "instruction_id_list": ["length:words"], "kwargs": [{"n": 2}]},
        {"key": 102, "prompt": "Use lowercase.", "instruction_id_list": ["case:lower"], "kwargs": [{}]},
    ]
    subsets_data = [("openbookqa", obqa_rows), ("ifeval", ifeval_rows)]

    # Deterministic distinct audio per item (item 2 is silent to exercise the < TARGET_SR // 100 guard).
    def _audio(seed: int, silent: bool = False) -> np.ndarray:
        if silent:
            return np.zeros(SR // 200, dtype=np.float32)
        rng = np.random.default_rng(seed)
        return rng.uniform(-0.25, 0.25, size=SR // 4).astype(np.float32)

    unpacked = {}
    packed_ref = root / "packed_ref"
    packed_ref.mkdir(parents=True)
    packed_clips_dir = root / "packed_replies"
    all_clips = []
    all_monos = {}
    slices = []
    offset = 0

    for sub_idx, (subset, rows) in enumerate(subsets_data):
        sub_ref = root / f"unpacked_ref_{subset}"
        Dataset.from_list(rows).save_to_disk(str(sub_ref))
        Dataset.from_list(rows).save_to_disk(str(packed_ref / subset))

        sub_clips_dir = root / f"unpacked_replies_{subset}"
        sub_clips = []
        sub_monos = {}
        for local_i in range(len(rows)):
            g_i = offset + local_i
            audio = _audio(1000 * sub_idx + local_i, silent=(subset == "openbookqa" and local_i == 2))
            mono = f"mono_{subset}_{local_i}"
            sub_clips.append((local_i, audio, SR))
            sub_monos[local_i] = mono
            all_clips.append((g_i, audio, SR))
            all_monos[g_i] = mono
        write_clips(str(sub_clips_dir), sub_clips, monologues=sub_monos)
        unpacked[subset] = (sub_ref, sub_clips_dir)
        slices.append({"subset": subset, "split": "test", "start": offset, "count": len(rows)})
        offset += len(rows)

    write_clips(str(packed_clips_dir), all_clips, monologues=all_monos)
    (packed_ref / "manifest.json").write_text(json.dumps({"subsets": slices, "total": offset}, indent=2))
    return unpacked, packed_ref, packed_clips_dir


def check_responses_and_monologue(root: Path, mutant: str | None) -> None:
    """[1] Packed ASR (1-GPU and 2-GPU) and monologue JSONLs are byte-identical to unpacked."""
    unpacked, packed_ref, packed_replies = _build_fixture(root)
    subsets = ("openbookqa", "ifeval")

    # Unpacked reference outputs
    expected_asr = {}
    expected_mono = {}
    for subset in subsets:
        sub_ref, sub_replies = unpacked[subset]
        out_asr = root / f"unpacked_asr_{subset}.jsonl"
        _run_vb_responses_in_process(
            ["--in_dir", str(sub_replies), "--ref_ds", str(sub_ref), "--out_jsonl", str(out_asr)]
        )
        expected_asr[subset] = out_asr.read_text()

        out_mono = root / f"unpacked_mono_{subset}.jsonl"
        job = object.__new__(vb.VoiceBenchMonologueResponses)
        job.in_dir, job.ref_ds, job.model_tag, job.subset = _Var(sub_replies), _Var(sub_ref), "m", subset
        job.out_jsonl = _Var(out_mono)
        job.run()
        expected_mono[subset] = out_mono.read_text()

    # Packed ASR for both 1-GPU and 2-GPU fan-out
    for n_gpus in (1, 2):

        def _fake_per_gpu(_py, _script, args_for, **_kw):
            for k in range(n_gpus):
                argv = [str(a) for a in args_for(k, n_gpus)]
                _run_vb_responses_in_process(argv)
            return n_gpus

        job = object.__new__(vb.VoiceBenchPackedResponses)
        job.venv_python_path = _Var("/fake/python")
        job.in_dir = _Var(packed_replies)
        job.ref_ds = _Var(packed_ref)
        job.subsets = subsets
        job.whisper_model = "large-v3-turbo"
        job.model_tag = "test_model"
        job.out_jsonls = {s: _Var(root / f"packed_asr_g{n_gpus}_{s}.jsonl") for s in subsets}

        old_cwd = os.getcwd()
        os.chdir(root)
        try:
            with contextlib.ExitStack() as st:
                st.enter_context(patched(vb, "run_worker_script_per_gpu", _fake_per_gpu))
                if mutant == "drop_packed_flag":
                    st.enter_context(
                        source_mutant(
                            vb.VoiceBenchPackedResponses, "run", 'extra_args=("--packed",),', "extra_args=(),"
                        )
                    )
                try:
                    job.run()
                    ran_ok = True
                except Exception:
                    ran_ok = False
        finally:
            os.chdir(old_cwd)

        if not ran_ok:
            check(False, f"[1] packed ASR ({n_gpus} GPU) ran cleanly")
            continue
        for subset in subsets:
            got = Path(job.out_jsonls[subset].get()).read_text()
            check(
                got == expected_asr[subset],
                f"[1] packed ASR ({n_gpus} GPU) byte-identical to unpacked for {subset}",
            )

    # Packed monologue
    mjob = object.__new__(vb.VoiceBenchPackedMonologueResponses)
    mjob.in_dir = _Var(packed_replies)
    mjob.ref_ds = _Var(packed_ref)
    mjob.subsets = subsets
    mjob.model_tag = "test_model"
    mjob.out_jsonls = {s: _Var(root / f"packed_mono_{s}.jsonl") for s in subsets}

    with contextlib.ExitStack() as st:
        if mutant == "wrong_slice_offset":
            st.enter_context(
                source_mutant(
                    vb.VoiceBenchPackedMonologueResponses,
                    "run",
                    'clips.sidecar(start + local_i, "monologue")',
                    'clips.sidecar(local_i, "monologue")',
                )
            )
        mjob.run()

    for subset in subsets:
        got = Path(mjob.out_jsonls[subset].get()).read_text()
        check(
            got == expected_mono[subset],
            f"[1] packed monologue byte-identical to unpacked for {subset}",
        )


def check_packed_score(root: Path, mutant: str | None) -> None:
    """[2] VoiceBenchPackedScore boots vLLM once for multiple judged subsets and skips GPU on rule-only."""
    with contextlib.ExitStack() as st:
        if mutant == "gpu_on_rule_only":
            st.enter_context(
                source_mutant(
                    vb.VoiceBenchPackedScore,
                    "__init__",
                    "self.any_needs_judge = any(SUBSET_SPEC[s][1] for s in self.responses_by_subset)",
                    "self.any_needs_judge = True",
                )
            )
        if mutant == "boot_per_subset":
            st.enter_context(
                source_mutant(
                    vb.VoiceBenchPackedScore,
                    "run",
                    "        with endpoint as url:\n"
                    "            for subset in judged_subsets:\n"
                    "                self._score_subset(subset, url)",
                    "        for subset in judged_subsets:\n"
                    "            with _judge_endpoint(\n"
                    "                self.judge_base_url, self.local_judge_model, self.judge_model\n"
                    "            ) as url:\n"
                    "                self._score_subset(subset, url)",
                )
            )

        # Case A: mixed judged + rule-based subsets -> 1 vLLM boot, GPU rqmt with gpu_mem_gb=80
        mixed_subsets = ("alpacaeval", "sd-qa", "openbookqa")
        resp_paths = {}
        for s in mixed_subsets:
            p = root / f"score_resp_{s}.jsonl"
            p.write_text(json.dumps({"prompt": s, "response": f"ans_{s}"}) + "\n")
            resp_paths[s] = tk.Path(str(p))

        score_job = vb.VoiceBenchPackedScore(
            venv_python_path=tk.Path("/fake/vb_py"),
            repo=tk.Path("/fake/repo"),
            responses_by_subset=resp_paths,
            local_judge_model="openai/gpt-oss-120b",
        )
        check(
            score_job.rqmt.get("gpu") == 1 and score_job.rqmt.get("gpu_mem_gb") == 80,
            f"[2] mixed packed score requests 1 GPU with gpu_mem_gb=80 ({score_job.rqmt})",
        )

        # Redirect outputs into temp dir and run with stubbed vllm_server + run_worker_script
        score_job.out_summaries = {s: _Var(root / f"packed_sum_{s}.json") for s in mixed_subsets}
        vllm_boots = []
        worker_calls = []

        @contextlib.contextmanager
        def _fake_vllm(model, **kw):
            vllm_boots.append((model, kw))
            yield "http://127.0.0.1:9999/v1"

        def _fake_worker(_py, _script, args, **_kw):
            args = [str(a) for a in args]
            worker_calls.append(args)
            ev = args[args.index("--evaluator") + 1]
            out_path = args[args.index("--out_summary") + 1]
            judged = "--run_judge" in args
            url = args[args.index("--judge_base_url") + 1] if "--judge_base_url" in args else None
            Path(out_path).write_text(json.dumps({"evaluator": ev, "judged": judged, "url": url}))

        with patched(vb, "vllm_server", _fake_vllm), patched(vb, "run_worker_script", _fake_worker):
            score_job.run()

        check(len(vllm_boots) == 1, f"[2] vllm_server booted ONCE for 2 judged subsets (got {len(vllm_boots)})")
        check(len(worker_calls) == 3, f"[2] score runner invoked for all 3 subsets (got {len(worker_calls)})")
        for s in mixed_subsets:
            ev, needs_j, _ = vb.SUBSET_SPEC[s]
            got = json.loads(Path(score_job.out_summaries[s].get()).read_text())
            want = {"evaluator": ev, "judged": needs_j, "url": "http://127.0.0.1:9999/v1" if needs_j else None}
            check(got == want, f"[2] packed summary matches unpacked contract for {s}: {got}")

        # Case B: rule-based-only subsets with local_judge_model set -> NO GPU, 0 vLLM boots
        rule_subsets = ("openbookqa", "mmsu", "bbh", "ifeval")
        rule_resps = {s: tk.Path(str(root / f"rule_{s}.jsonl")) for s in rule_subsets}
        rule_job = vb.VoiceBenchPackedScore(
            venv_python_path=tk.Path("/fake/vb_py"),
            repo=tk.Path("/fake/repo"),
            responses_by_subset=rule_resps,
            local_judge_model="openai/gpt-oss-120b",
        )
        check("gpu" not in rule_job.rqmt, f"[2] rule-only packed score requests no GPU ({rule_job.rqmt})")
        check(rule_job.local_judge_model is None, "[2] rule-only packed score normalizes local_judge_model=None")

        rule_job.out_summaries = {s: _Var(root / f"rule_sum_{s}.json") for s in rule_subsets}
        vllm_boots.clear()
        worker_calls.clear()
        with patched(vb, "vllm_server", _fake_vllm), patched(vb, "run_worker_script", _fake_worker):
            rule_job.run()
        check(len(vllm_boots) == 0, f"[2] rule-only packed score boots vLLM 0 times (got {len(vllm_boots)})")
        check(len(worker_calls) == 4, f"[2] rule-only packed score ran all 4 subsets (got {len(worker_calls)})")


def check_graph_wiring(mutant: str | None) -> None:
    """[3] ALL_SUBSETS, default packed=False, packed=True 3-job wiring, and tag-free hash."""
    check(
        vb.ALL_SUBSETS == (*vb.OPEN_SUBSETS, *vb.KNOWLEDGE_SUBSETS)
        and len(vb.ALL_SUBSETS) == 8
        and len(set(vb.ALL_SUBSETS)) == 8
        and all(s in vb.SUBSET_SPEC for s in vb.ALL_SUBSETS),
        f"[3] ALL_SUBSETS covers all 8 unique standard subsets: {vb.ALL_SUBSETS}",
    )

    # Tag changes on VoiceBenchPackedResponses do not move the hash
    r1 = vb.VoiceBenchPackedResponses(
        venv_python_path=tk.Path("/guard/py"),
        in_dir=tk.Path("/guard/replies"),
        ref_ds=tk.Path("/guard/ref"),
        subsets=("openbookqa", "ifeval"),
    )
    r1.model_tag = "tag_a"
    r2 = vb.VoiceBenchPackedResponses(
        venv_python_path=tk.Path("/guard/py"),
        in_dir=tk.Path("/guard/replies"),
        ref_ds=tk.Path("/guard/ref"),
        subsets=("openbookqa", "ifeval"),
    )
    r2.model_tag = "tag_b"
    check(r1._sis_id() == r2._sis_id(), "[3] VoiceBenchPackedResponses hash is tag-free")

    # Default packed=False vs packed=True wiring (with stubbed venvs + register_output)
    import speech_llm.full_duplex.sis_recipe.doriank.synthetic_train_data as std

    registered = {}
    inf_calls = []

    def _fake_inf(**kw):
        inf_calls.append(kw)
        return tk.Path(f"/guard/inf_{len(inf_calls)}")

    with contextlib.ExitStack() as st:
        st.enter_context(patched(std, "whisper_venv", lambda: tk.Path("/guard/wpy")))
        st.enter_context(patched(std, "voicebench_venv", lambda: tk.Path("/guard/vpy")))
        st.enter_context(patched(tk, "register_output", registered.__setitem__))
        st.enter_context(patched(vb, "_inference_out_dir", _fake_inf))
        if mutant == "packed_default_true":
            st.enter_context(
                source_mutant(vb, "voicebench_columns_py", "packed: bool = False,", "packed: bool = True,")
            )

        unpacked_out = _first_column(tag="m_unpacked", subsets=("openbookqa", "ifeval"))
        check(
            all(isinstance(p.creator, vb.VoiceBenchScore) for p in unpacked_out.values()) and len(inf_calls) == 2,
            "[3] default packed=False builds unpacked per-subset VoiceBenchScore + 2 inference calls",
        )

        inf_calls.clear()
        packed_out = _first_column(tag="m_packed", subsets=("openbookqa", "ifeval"), packed=True)
        check(
            set(packed_out) == {"openbookqa", "ifeval"}
            and len({p.creator for p in packed_out.values()}) == 1
            and isinstance(next(iter(packed_out.values())).creator, vb.VoiceBenchPackedScore),
            "[3] packed=True returns {subset: summary_path} backed by ONE VoiceBenchPackedScore",
        )
        check(
            len(inf_calls) == 1
            and inf_calls[0]["num_shards"] == 1
            and inf_calls[0]["storage"] == "hf"
            and inf_calls[0]["min_time_h"] >= 4,
            f"[3] packed=True runs 1 inference (num_shards=1, storage='hf', min_time_h>=4): {inf_calls}",
        )


GEMMA = "google/gemma-4-31B-it"


def _first_column(**kw) -> dict:
    """``voicebench_columns_py``'s first column (ASR, the call's judge): ``{subset: summary}``."""
    return vb.voicebench_columns_py(**kw)[0].summaries

#: Fake upstream repo: ``api_judge.py`` copies the responses with a score, the evaluator counts rows.
_FAKE_API_JUDGE = """import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--src_file"); a = p.parse_args()
rows = [json.loads(x) for x in open(a.src_file)]
if "VB_GUARD_ENV_OUT" in os.environ:
    open(os.environ["VB_GUARD_ENV_OUT"], "w").write(os.environ.get("OPENAI_BASE_URL", "<unset>"))
with open("result-" + a.src_file, "w") as f:
    for r in rows:
        f.write(json.dumps({**r, "score": ["5"]}) + "\\n")
"""
_FAKE_EVALUATOR = """class _Ev:
    def evaluate(self, data):
        return {"rows": len(data)}
evaluator_mapping = {"open": _Ev, "mcq": _Ev}
"""


def _run_real_runner(
    root: Path, mutant: str | None, *, evaluator: str, judge: str | None, upstream: bool = False
) -> dict:
    """``voicebench_score_runner.main()`` in-process on a fake upstream repo -> the summary it wrote."""
    from i6_experiments.users.dorian_koch.speech_llm.workers.eval import voicebench_score_runner as runner

    repo = root / "fake_vb_repo"
    (repo / "src" / "evaluator").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "__init__.py").write_text("")
    (repo / "src" / "evaluator" / "__init__.py").write_text(_FAKE_EVALUATOR)
    (repo / "src" / "api").mkdir(exist_ok=True)  # the judge launcher wraps upstream's src.api.generate_text_chat
    (repo / "src" / "api" / "__init__.py").write_text("def generate_text_chat(client, *a, **kw):\n    pass\n")
    (repo / "api_judge.py").write_text(_FAKE_API_JUDGE)
    resp = root / f"runner_resp_{evaluator}.jsonl"
    resp.write_text(json.dumps({"prompt": "p", "response": "r"}) + "\n")
    out = root / f"runner_sum_{evaluator}.json"
    argv = [
        "runner",
        "--repo",
        str(repo),
        "--responses",
        str(resp),
        "--evaluator",
        evaluator,
        "--out_summary",
        str(out),
    ]
    if judge:
        argv += ["--run_judge", "--judge_model", judge, "--judge_base_url", "http://127.0.0.1:9/v1"]
    if upstream:
        argv += ["--run_judge"]
    saved_argv, saved_cwd, saved_path = sys.argv, os.getcwd(), list(sys.path)
    with contextlib.ExitStack() as st:
        if mutant == "summary_no_judge":
            st.enter_context(source_mutant(runner, "main", 'summary["judge_model"] = args.judge_model', "pass"))
        if mutant == "upstream_env_leak":
            st.enter_context(source_mutant(runner, "main", "env.pop(var, None)", "pass"))
        try:
            sys.argv = argv
            os.chdir(root)
            runner.main()
        finally:
            sys.argv, sys.path[:] = saved_argv, saved_path
            os.chdir(saved_cwd)
            for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
                del sys.modules[k]
    return json.loads(out.read_text())


def check_judge_provenance(root: Path, mutant: str | None) -> None:
    """[4] The real judge is in the hash, the registered name and summary.json; packed/unpacked names are disjoint."""
    import speech_llm.full_duplex.sis_recipe.doriank.synthetic_train_data as std

    def score(**kw):
        return vb.VoiceBenchScore(
            venv_python_path=tk.Path("/guard/vpy"), repo=tk.Path("/guard/repo"), responses=tk.Path("/guard/r"), **kw
        )

    with contextlib.ExitStack() as st:
        if mutant == "rule_hash_judged":
            st.enter_context(source_mutant(vb.VoiceBenchScore, "hash", "d.update(_NO_JUDGE)", "pass"))
        base = score(subset="alpacaeval")._sis_id()
        check(
            score(subset="alpacaeval", local_judge_model=None)._sis_id() == base, "[4] no local judge: hash unchanged"
        )
        check(
            score(subset="alpacaeval", local_judge_model=GEMMA)._sis_id() != base, "[4] a local judge enters the hash"
        )
        ext = score(subset="alpacaeval", judge_base_url=EXT_URL, endpoint_model=EXT_MODEL)._sis_id()
        check(
            ext not in (base, score(subset="alpacaeval", local_judge_model=GEMMA)._sis_id()), "[4] external judge hash"
        )
        rule_ids = {
            score(subset="openbookqa")._sis_id(),
            score(subset="openbookqa", local_judge_model=GEMMA)._sis_id(),
            score(subset="openbookqa", judge_base_url=EXT_URL, endpoint_model=EXT_MODEL)._sis_id(),
        }
        check(len(rule_ids) == 1, f"[4] a rule-based score job is one job for every judge: {sorted(rule_ids)}")

    # the real runner on a fake upstream repo: judged summary names the grading model, rule-based has no judge
    judged = _run_real_runner(root, mutant, evaluator="open", judge=GEMMA)
    check(judged.get("judge_model") == GEMMA and judged["n"] == 1, f"[4] judged summary records judge_model: {judged}")
    rule = _run_real_runner(root, mutant, evaluator="mcq", judge=None)
    check("judge_model" not in rule, f"[4] rule-based summary has no judge_model: {rule}")

    # upstream mode grades at OpenAI whatever endpoint the caller's environment names; external mode at its own
    seen_file = root / "env_seen.txt"
    saved_env = {k: os.environ.get(k) for k in ("OPENAI_BASE_URL", "VB_GUARD_ENV_OUT")}
    os.environ["OPENAI_BASE_URL"], os.environ["VB_GUARD_ENV_OUT"] = "http://leak.example/v1", str(seen_file)
    try:
        _run_real_runner(root, mutant, evaluator="open", judge=None, upstream=True)
        seen_upstream = seen_file.read_text()
        _run_real_runner(root, mutant, evaluator="open", judge=GEMMA)
        seen_external = seen_file.read_text()
    finally:
        for k, val in saved_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
    check(seen_upstream == "<unset>", f"[4] upstream-mode judge does not inherit OPENAI_BASE_URL: {seen_upstream}")
    check(seen_external == "http://127.0.0.1:9/v1", f"[4] external-mode judge uses its own URL: {seen_external}")

    registered: dict = {}
    worker_args: list = []
    dup: list = []

    def _register(name, path):
        if name in registered and str(registered[name]) != str(path):  # re-registering one path is fine
            dup.append(name)
        registered.setdefault(name, path)

    with contextlib.ExitStack() as st:
        st.enter_context(patched(std, "whisper_venv", lambda: tk.Path("/guard/wpy")))
        st.enter_context(patched(std, "voicebench_venv", lambda: tk.Path("/guard/vpy")))
        st.enter_context(patched(tk, "register_output", _register))
        inf = lambda **kw: tk.Path(f"/guard/inf_{kw['tag']}_{kw['prompts_dir']}")  # noqa: E731
        st.enter_context(patched(vb, "_inference_out_dir", inf))
        if mutant == "judge_root_dropped":
            st.enter_context(
                source_mutant(
                    vb, "output_name", 'if kind == "summary" and judged and judge != UPSTREAM_JUDGE:', "if False:"
                )
            )
        if mutant == "judge_root_collision":
            st.enter_context(
                source_mutant(vb, "_judge_dirname", 'return quote(judge, safe="")', "return judge.replace('/', '--')")
            )
        if mutant == "endpoint_as_upstream":
            st.enter_context(source_mutant(vb, "judge_name", "if judge_base_url:", "if False:"))
        if mutant == "rule_hash_judged":
            st.enter_context(source_mutant(vb.VoiceBenchScore, "hash", "d.update(_NO_JUDGE)", "pass"))
        if mutant == "packed_rule_root":
            old = "judged = SUBSET_SPEC[subset][1] if judged is None else judged"
            st.enter_context(source_mutant(vb, "output_name", old, "judged = SUBSET_SPEC[subset][1]"))
        if mutant == "packed_shared_names":
            st.enter_context(
                source_mutant(vb, "output_name", 'level = f"/packed_{packed_key}" if packed_key else ""', 'level = ""')
            )
        subsets = ("alpacaeval", "openbookqa")
        gem = _first_column(tag="g", subsets=subsets, local_judge_model=GEMMA)
        upstream = _first_column(tag="u", subsets=subsets)
        _first_column(tag="g", subsets=subsets, local_judge_model=GEMMA, packed=True)
        # the same tag under upstream's and an external judge, both modes: no name may get a second path
        _first_column(tag="g", subsets=subsets)
        _first_column(tag="g", subsets=subsets, packed=True)
        ext = _first_column(tag="g", subsets=subsets, judge_base_url=EXT_URL, judge_model=EXT_MODEL)
        _first_column(tag="g", subsets=subsets, judge_base_url=EXT_URL, judge_model=EXT_MODEL, packed=True)
        refused = []
        for model in (None, vb.UPSTREAM_JUDGE):
            try:
                _first_column(tag="x", subsets=subsets, judge_base_url=EXT_URL, judge_model=model)
            except ValueError:
                refused.append(model)
        check(
            refused == [None, vb.UPSTREAM_JUDGE],
            f"[4] an external judge_base_url without its real model (or named gpt-4o-mini) is refused: {refused}",
        )

        def name_of(path):
            return next((n for n, p in registered.items() if str(p) == str(path)), None)

        check(
            name_of(gem["alpacaeval"]) == "voicebench-judge_google%2Fgemma-4-31B-it/g/alpacaeval/summary"
            and name_of(gem["openbookqa"]) == "voicebench/g/openbookqa/summary",
            f"[4] Gemma-judged summary under voicebench-judge_*, rule-based under voicebench/: "
            f"{name_of(gem['alpacaeval'])}, {name_of(gem['openbookqa'])}",
        )
        check(
            name_of(upstream["alpacaeval"]) == "voicebench/u/alpacaeval/summary",
            f"[4] upstream gpt-4o-mini summary keeps voicebench/: {name_of(upstream['alpacaeval'])}",
        )
        check(
            name_of(ext["alpacaeval"]) == "voicebench-judge_Qwen%2FQwen3-32B/g/alpacaeval/summary"
            and ext["openbookqa"] is gem["openbookqa"],
            f"[4] external judge's summary under its model, rule-based shared: {name_of(ext['alpacaeval'])}",
        )
        cs = (
            _first_column(tag="c", subsets=("alpacaeval",), judge_base_url=EXT_URL, judge_model=m)
            for m in (
                "organization-a/model",
                "organization-b/model",
                "org-/model",
                "org/-model",
                "Organization-A/Model",
            )
        )
        cnames = [name_of(x["alpacaeval"]) for x in cs]
        check(
            len(set(cnames)) == 5 and all(n and n.startswith("voicebench-judge_") for n in cnames),
            f"[4] endpoint models differing in namespace or case get distinct output roots: {cnames}",
        )
        check(not dup, f"[4] one tag, three judges, packed + unpacked: no name registered for two paths ({dup})")

        # the score job passes the grading model to the runner
        @contextlib.contextmanager
        def _fake_vllm(model, **kw):
            yield "http://127.0.0.1:9999/v1"

        with (
            patched(vb, "vllm_server", _fake_vllm),
            patched(vb, "run_worker_script", lambda _p, _s, a, **k: worker_args.append(a)),
        ):
            for summary, model in ((gem["alpacaeval"], GEMMA), (ext["alpacaeval"], EXT_MODEL)):
                summary.creator.run()
                a = worker_args[-1] if worker_args else []
                check(
                    "--judge_model" in a and a[a.index("--judge_model") + 1] == model,
                    f"[4] VoiceBenchScore passes --judge_model {model} to the runner: {a}",
                )


def check_pedant_classifier_baked(root: Path, mutant: str | None) -> None:
    """[6] qa scoring runs in ``voicebench_qa_venv``, whose build puts PEDANT's pinned classifier where it loads."""
    from speech_llm.full_duplex.sis_recipe.doriank import venvs

    built: dict = {}
    with contextlib.ExitStack() as st:
        st.enter_context(patched(venvs, "_register_venv", lambda name, **kw: built.setdefault(name, kw)))
        st.enter_context(patched(venvs, "_register_venv_py", lambda name, **kw: built.setdefault(name, kw)))
        venvs.voicebench_venv.__wrapped__()
        venvs.voicebench_qa_venv.__wrapped__()
    plain, qa = built["voicebench"], built["voicebench_qa"]
    check(
        plain["hash_overwrite"] == "voicebench_venv_v1" and "post_install" not in plain,
        f"[6] voicebench_venv is unchanged: {plain['hash_overwrite']}",
    )
    check(
        qa["hash_overwrite"] == "voicebench_qa_venv_v1" and qa["packages"] == plain["packages"],
        "[6] voicebench_qa_venv is its own job over the same packages",
    )

    with contextlib.ExitStack() as st:
        st.enter_context(patched(venvs, "voicebench_venv", lambda: "plain"))
        st.enter_context(patched(venvs, "voicebench_qa_venv", lambda: "qa"))
        if mutant == "qa_on_plain_venv":
            st.enter_context(source_mutant(vb, "_score_venv", '== "qa"', '== "never"'))
        got = {k: vb._score_venv(k) for k in (("sd-qa",), ("openbookqa",), ("alpacaeval", "sd-qa"), ("bbh", "ifeval"))}
    want = {("sd-qa",): "qa", ("openbookqa",): "plain", ("alpacaeval", "sd-qa"): "qa", ("bbh", "ifeval"): "plain"}
    check(got == want, f"[6] a score job with a qa subset (packed too) runs in voicebench_qa_venv: {got}")

    (snippet,) = [c[1] for c in qa["post_install"] if c[0] == "-c"]
    if mutant == "classifier_unpinned":
        snippet = snippet.replace("03519c72bb8cf87520dc741554ab3dd68958716d", "refs/heads/main")
    if mutant == "classifier_outside_package":
        snippet = snippet.replace("os.path.dirname(qa_metrics.__file__)", "os.getcwd()")
    # fake qa_metrics: PEDANT() loads the four files from its own classifier/ and records whether it could write there
    site = root / "pedant_site"
    (site / "qa_metrics").mkdir(parents=True)
    (site / "qa_metrics" / "__init__.py").write_text("")
    (site / "qa_metrics" / "pedant.py").write_text(
        """import os
SEEN = []
class PEDANT:
    def __init__(self):
        d = os.path.join(os.path.dirname(__file__), "classifier")
        SEEN.append((sorted(os.listdir(d)), os.access(d, os.W_OK)))
    def evaluate(self, refs, response, prompt):
        return True
"""
    )
    fetched: list = []

    def _retrieve(url, path):
        fetched.append(url)
        Path(path).write_text(url)

    import urllib.request

    saved_path, saved_cwd = list(sys.path), os.getcwd()
    with contextlib.ExitStack() as st:
        st.enter_context(patched(urllib.request, "urlretrieve", _retrieve))
        try:
            sys.path.insert(0, str(site))
            os.chdir(root)
            exec(snippet, {})
            seen = list(sys.modules["qa_metrics.pedant"].SEEN)
        except Exception as e:  # noqa: BLE001 -- a mutant's failure is a FAIL line, not a crash
            seen = [repr(e)]
        finally:
            sys.path[:] = saved_path
            os.chdir(saved_cwd)
            for k in [k for k in sys.modules if k.split(".")[0] == "qa_metrics"]:
                del sys.modules[k]
    files = ["lr_classifier.pkl", "rule_classifier.pkl", "tf-idf_vectorizer.pkl", "type_classifier.pkl"]
    check(seen == [(files, False)], f"[6] PEDANT() runs once on the four files in a read-only classifier/: {seen}")
    check(
        len(fetched) == 4 and all("/pedant_models/03519c72bb8cf87520dc741554ab3dd68958716d/" in u for u in fetched),
        f"[6] every classifier file is fetched at the pinned commit: {fetched}",
    )
    clf = site / "qa_metrics" / "classifier"
    check(clf.is_dir() and os.access(clf, os.W_OK), "[6] the build tree stays deletable")


def run_selftest() -> int:
    """Verify the baseline passes and every mutant fails."""
    script = str(Path(__file__).resolve())
    for label, extra in [("baseline", []), *[(f"mutant:{m}", ["--mutant", m]) for m in MUTANTS]]:
        r = subprocess.run([sys.executable, script, *extra], capture_output=True, text=True, check=False)
        want_ok = label == "baseline"
        ok = (r.returncode == 0) == want_ok
        print(f"{'PASS' if ok else 'FAIL'} selftest {label} (rc={r.returncode})", flush=True)
        if not ok:
            print(r.stdout[-600:], r.stderr[-400:], flush=True)
            return 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=MUTANTS, default=None)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        return run_selftest()
    with tempfile.TemporaryDirectory(prefix="vb_packed_guard_") as td:
        root = Path(td)
        check_responses_and_monologue(root, args.mutant)
        check_packed_score(root, args.mutant)
        check_graph_wiring(args.mutant)
        check_judge_provenance(root, args.mutant)
        check_pedant_classifier_baked(root, args.mutant)
    if FAILS:
        print(f"\nFAILED ({len(FAILS)}): {FAILS}", flush=True)
        return 1
    print("\nALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
