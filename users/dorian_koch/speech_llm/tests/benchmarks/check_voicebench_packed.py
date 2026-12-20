"""Guard: packed multi-subset VoiceBench mode (``VoiceBenchPacked*`` + ``packed=True``).

Proves:
1. Packed ``responses.jsonl`` (both ASR via ``voicebench_responses.py --packed`` with 1-GPU and 2-GPU fan-out, and
   inner monologue via ``VoiceBenchPackedMonologueResponses``) is byte-identical per subset to unpacked per-subset
   assembly, with no cross-subset schema leakage or offset drift.
2. ``VoiceBenchPackedScore`` boots ``vllm_server`` ONCE across multiple judged subsets, skips GPU/vLLM when all
   subsets are rule-based, and produces identical per-subset ``summary.json`` outputs.
3. ``ALL_SUBSETS`` covers all 8 standard subsets; ``packed=False`` remains the default and preserves unpacked wiring;
   ``packed=True`` wires 1 data + 1 inference (``num_shards=1``, ``storage="hf"``, ``time >= 4``) + 1 ASR + 1 score.
4. Source mutants (``--mutant``): ``boot_per_subset``, ``gpu_on_rule_only``, ``wrong_slice_offset``,
   ``drop_packed_flag``, ``packed_default_true`` all fail.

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
)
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
                    "        if not self.judge_base_url and self.local_judge_model:\n"
                    "            with vllm_server(\n"
                    "                self.local_judge_model,\n"
                    "                max_model_len=8192,\n"
                    '                extra_args=["--served-model-name", self.judge_model],\n'
                    "            ) as base_url:\n"
                    "                for subset in judged_subsets:\n"
                    "                    self._score_subset(script_path, subset, base_url)\n"
                    "            return",
                    "        if not self.judge_base_url and self.local_judge_model:\n"
                    "            for subset in judged_subsets:\n"
                    "                with vllm_server(\n"
                    "                    self.local_judge_model,\n"
                    "                    max_model_len=8192,\n"
                    '                    extra_args=["--served-model-name", self.judge_model],\n'
                    "                ) as base_url:\n"
                    "                    self._score_subset(script_path, subset, base_url)\n"
                    "            return",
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
                source_mutant(vb, "voicebench_benchmark_py", "packed: bool = False,", "packed: bool = True,")
            )

        unpacked_out = vb.voicebench_benchmark_py(tag="m_unpacked", subsets=("openbookqa", "ifeval"))
        check(
            all(isinstance(p.creator, vb.VoiceBenchScore) for p in unpacked_out.values()) and len(inf_calls) == 2,
            "[3] default packed=False builds unpacked per-subset VoiceBenchScore + 2 inference calls",
        )

        inf_calls.clear()
        packed_out = vb.voicebench_benchmark_py(tag="m_packed", subsets=("openbookqa", "ifeval"), packed=True)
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
    if FAILS:
        print(f"\nFAILED ({len(FAILS)}): {FAILS}", flush=True)
        return 1
    print("\nALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
