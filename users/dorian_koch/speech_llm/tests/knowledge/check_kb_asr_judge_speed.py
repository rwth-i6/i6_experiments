"""Guard: fast bit-exact Parakeet benchmark ASR and fast ``LLMGrading`` boot / shared HTTP client.

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_kb_asr_judge_speed.py [--mutant NAME]

Drives the real ``parakeet_benchmark_inference.main`` / ``configure_decoding`` / ``_transcribe_chunk``,
``common.vllm_server`` and ``knowledge_benchmark.LLMGrading.run`` on CPU (< 3 s):
  [1a] ``parakeet_benchmark_inference.main`` probes FLAC Arrow and WAV lengths via metadata only (``load_audio``
       called at most once per valid >= 10 ms clip, zero on sub-10 ms), sorts longest-first in fp32 direct
       batches, and writes ``out_json`` in exact reference order.
  [1b] ``configure_decoding`` pins ``CudaGraphsMode.NO_WHILE_LOOPS`` (refuses ``FULL_GRAPH``), disables CUDA
       graphs when ``fast=False`` (``KB_FAST_PARAKEET=0``), and ``_transcribe_chunk`` resets CUDA graphs + halves
       batch cap on OOM.
  [2a] ``LLMGrading.run`` passes ``--limit-mm-per-prompt``, capped ``max_cudagraph_capture_size``, and
       ``VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`` (honoring ``KB_FAST_JUDGE_BOOT=0``) while keeping
       ``JUDGE_MAX_MODEL_LEN >= 5120``; ``common.vllm_server`` forwards ``extra_env`` to the server subprocess.
  [2b] ``LLMGrading.run`` builds ONE shared ``OpenAI`` client across concurrent worker threads (with fallback if
       a mock refuses ``http_client``), preserves exact row order, ``progress.ticks``, ``JUDGE_SAMPLING``, and the
       error-rate gate.

Mutants: ``double_decode`` [1a], ``skip_length_sort`` [1a], ``skip_no_while_loops`` [1b], ``no_oom_reset`` [1b],
``skip_fast_boot`` [2a], ``per_row_client`` [2b].
"""

from __future__ import annotations

import argparse
import contextlib
import enum
import io
import json
import os
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.chdir(SETUP)
os.environ.setdefault("CUDA_HOME", "/usr")

import openai  # noqa: E402
from datasets import Dataset  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as kb  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.workers.eval import parakeet_benchmark_inference as PK  # noqa: E402

sys.path.insert(0, str(Path(__file__).absolute().parent.parent))
from _guardlib import source_mutant  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


class _CudaGraphsMode(enum.Enum):
    FULL_GRAPH = "full_graph"
    NO_WHILE_LOOPS = "no_while_loops"
    NO_GRAPHS = "no_graphs"


class _FakeDC:
    CudaGraphsMode = _CudaGraphsMode

    def __init__(self, use_cg: bool, broken_force: bool = False):
        self.cuda_graphs_mode = _CudaGraphsMode.FULL_GRAPH if use_cg else None
        self.broken_force = broken_force
        self.resets = 0

    def force_cuda_graphs_mode(self, mode) -> None:
        if not self.broken_force:
            self.cuda_graphs_mode = mode

    def reset_cuda_graphs_state(self) -> None:
        self.resets += 1


class _Cfg(dict):
    def __getattr__(self, k: str):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k: str, v) -> None:
        self[k] = v


class _FakeParakeet:
    """In-memory fp32 NeMo Parakeet stub recording batch shapes, dtypes, and CUDA graph resets."""

    def __init__(self, *, broken_force: bool = False, oom_above: int = 999):
        self.cfg = _Cfg(decoding=_Cfg(greedy=_Cfg(use_cuda_graph_decoder=True)))
        self.broken_force = broken_force
        self.oom_above = oom_above
        self.batch_shapes: list[tuple[int, int]] = []
        self.dtypes: list[torch.dtype] = []
        self.dc = _FakeDC(use_cg=True, broken_force=broken_force)
        self.decoding = self._make_dec(self.dc)

    def _make_dec(self, dc: _FakeDC):
        class _Dec:
            decoding = types.SimpleNamespace(decoding_computer=dc)

            def rnnt_decoder_predictions_tensor(self, encoded, encoded_len, return_hypotheses=True):
                hyps = []
                for row, ln in zip(encoded, encoded_len):
                    nz = row[row != 0]
                    # midpoint avoids edge ringing from 24k -> 16k sinc resampling
                    tag = round(float(nz[nz.numel() // 2].item()) * 100.0) if nz.numel() else -1
                    hyps.append(types.SimpleNamespace(text=f"clip{tag}_len{int(ln.item())}"))
                return hyps

        return _Dec()

    def change_decoding_strategy(self, dec, verbose: bool = False) -> None:
        self.dc = _FakeDC(bool(dec.greedy.use_cuda_graph_decoder), broken_force=self.broken_force)
        self.decoding = self._make_dec(self.dc)

    def preprocessor(self, input_signal, length):
        self.batch_shapes.append(tuple(input_signal.shape))
        self.dtypes.append(input_signal.dtype)
        return input_signal, length

    def encoder(self, audio_signal, length):
        if audio_signal.shape[0] > self.oom_above:
            raise torch.OutOfMemoryError("fake OOM")
        return audio_signal, length


def _flac_bytes(samples: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def check_parakeet_fast_asr() -> None:
    """Verify [1a] single-decode metadata probe, longest-first fp32 batching, and exact reference output order."""
    sr = 24000
    # 5 clips: 3.0s, 0.5s (<1s symmetric pad), 0.004s (<10ms skipped), 6.0s, 1.5s
    durs = [3.0, 0.5, 0.004, 6.0, 1.5]
    raws = [np.full(int(sr * d), (i + 1) / 100.0, dtype=np.float32) for i, d in enumerate(durs)]
    with tempfile.TemporaryDirectory(prefix="kb_pk_") as td:
        ref_dir = os.path.join(td, "ref")
        Dataset.from_dict(
            {
                "question": [f"q{i}" for i in range(len(durs))],
                "answer": ["a"] * len(durs),
                "aliases": [["a"]] * len(durs),
                "category": ["c"] * len(durs),
            }
        ).save_to_disk(ref_dir)

        arrow_dir = os.path.join(td, "arrow")
        Dataset.from_dict(
            {
                "index": list(range(len(durs))),
                "audio_flac": [_flac_bytes(x, sr) for x in raws],
                "sampling_rate": [sr] * len(durs),
            }
        ).save_to_disk(arrow_dir)

        wav_dir = os.path.join(td, "wav")
        os.makedirs(wav_dir)
        for i, x in enumerate(raws):
            sf.write(os.path.join(wav_dir, f"{i}.wav"), x, sr, subtype="PCM_16")

        for layout, in_dir in (("flac_arrow", arrow_dir), ("wav_dir", wav_dir)):
            fm = _FakeParakeet()
            load_calls = 0
            orig_load = PK.load_audio

            def _spy_load(entry):
                nonlocal load_calls
                load_calls += 1
                return orig_load(entry)

            out_json = os.path.join(td, f"out_{layout}.jsonl")
            argv = ["x", "--in_dir", in_dir, "--reference_data", ref_dir, "--out_json", out_json, "--batch_size", "2"]
            cwd = os.getcwd()
            os.chdir(td)
            try:
                with (
                    mock.patch.object(PK, "load_model", return_value=fm),
                    mock.patch.object(PK, "load_audio", side_effect=_spy_load),
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.dict(os.environ, {"KB_FAST_PARAKEET": "1"}, clear=False),
                ):
                    PK.main()
            finally:
                os.chdir(cwd)

            rows = [json.loads(ln) for ln in Path(out_json).read_text().splitlines()]
            # Longest-first batch_size=2: batch 0 = [6.0s=96000, 3.0s=48000] -> (2, 96000);
            # batch 1 = [1.5s=24000, 0.5s->16000] -> (2, 24000).
            want_shapes = [(2, 96000), (2, 24000)]
            want_texts = ["clip1_len48000", "clip2_len16000", "", "clip4_len96000", "clip5_len24000"]
            check(
                f"1a {layout}: single load_audio per valid clip, longest-first fp32 batches, exact order",
                load_calls == 4
                and fm.batch_shapes == want_shapes
                and fm.dtypes == [torch.float32, torch.float32]
                and [r["index"] for r in rows] == [0, 1, 2, 3, 4]
                and [r["transcription"] for r in rows] == want_texts,
                f"loads={load_calls}, shapes={fm.batch_shapes}, "
                f"dtypes={fm.dtypes}, texts={[r['transcription'] for r in rows]}",
            )


def check_parakeet_cg_and_oom() -> None:
    """Verify [1b] NO_WHILE_LOOPS enforcement (refuses FULL_GRAPH), fast=False opt-out, and OOM halving."""
    oc_mod = types.ModuleType("omegaconf")
    oc_mod.open_dict = lambda _d: contextlib.nullcontext()
    with mock.patch.dict(sys.modules, {"omegaconf": oc_mod}):
        fm = _FakeParakeet()
        PK.configure_decoding(fm, fast=True)
        ok_fast = fm.dc.cuda_graphs_mode == _CudaGraphsMode.NO_WHILE_LOOPS

        fm_bad = _FakeParakeet(broken_force=True)
        refused = False
        try:
            PK.configure_decoding(fm_bad, fast=True)
        except AssertionError:
            refused = True

        fm_off = _FakeParakeet()
        PK.configure_decoding(fm_off, fast=False)
        ok_off = fm_off.cfg.decoding.greedy.use_cuda_graph_decoder is False and fm_off.dc.cuda_graphs_mode is None

    check(
        "1b configure_decoding pins NO_WHILE_LOOPS, refuses FULL_GRAPH, and respects fast=False",
        ok_fast and refused and ok_off,
        f"ok_fast={ok_fast}, refused={refused}, ok_off={ok_off}",
    )

    fm_oom = _FakeParakeet(oom_above=2)
    bs_state = {"cap": 4}
    audios = [np.full(16000, (k + 1) / 100.0, dtype=np.float32) for k in range(4)]
    got = PK._transcribe_chunk(fm_oom, audios, "cpu", bs_state, use_direct=True)
    check(
        "1b _transcribe_chunk resets CUDA graphs and halves batch cap on OOM",
        got == [f"clip{k + 1}_len16000" for k in range(4)] and bs_state["cap"] == 2 and fm_oom.dc.resets >= 1,
        f"cap={bs_state['cap']}, resets={fm_oom.dc.resets}, got={got}",
    )


def check_judge_boot_and_shared_client() -> None:
    """Verify [2a] fast vLLM boot args/env (+ opt-out) and [2b] single shared OpenAI client + order/ticks/gate."""
    seen_server_calls: list[dict] = []

    @contextlib.contextmanager
    def _spy_vllm_server(hf_model, **kw):
        seen_server_calls.append({"model": hf_model, **kw})
        yield "http://127.0.0.1:9/v1"

    # Also test real common.vllm_server forwards extra_env to managed_subprocess_server
    captured_env: list[dict] = []

    @contextlib.contextmanager
    def _spy_managed(_cmd, **kw):
        captured_env.append(dict(kw.get("env") or {}))
        yield

    with (
        mock.patch.object(common, "managed_subprocess_server", side_effect=_spy_managed),
        mock.patch.object(common, "vllm_python", return_value=sys.executable),
        mock.patch.object(common, "pick_free_port", return_value=19999),
        mock.patch.object(common, "visible_gpus", return_value=[0]),
        mock.patch.object(common, "_hf_model_cached", return_value=False),
        common.vllm_server(
            "google/gemma-4-31B-it",
            max_model_len=kb.JUDGE_MAX_MODEL_LEN,
            extra_env={"VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0"},
        ),
    ):
        pass

    check(
        "2a common.vllm_server forwards extra_env into server_env",
        len(captured_env) == 1 and captured_env[0].get("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS") == "0",
        f"env={captured_env}",
    )

    # Now drive real LLMGrading.run() with a SpyOpenAI counting client instantiations and checking concurrency
    n_rows = 40
    barrier = threading.Barrier(2, timeout=2.0)
    barrier_hit = False
    mu = threading.Lock()
    client_inits = 0
    seen_sampling: list[dict] = []

    class _SpyOpenAI:
        def __init__(self, *a, **k):
            nonlocal client_inits
            with mu:
                client_inits += 1
            self.models = types.SimpleNamespace(list=lambda: [])
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

        def _create(self, *, messages, **kw):
            nonlocal barrier_hit
            try:
                barrier.wait()
                with mu:
                    barrier_hit = True
            except threading.BrokenBarrierError:
                pass
            with mu:
                if len(seen_sampling) < 2:
                    seen_sampling.append({k: kw.get(k) for k in kb.JUDGE_SAMPLING})
            text = messages[-1]["content"]
            # Extract row number from "Question: q<N>"
            q_line = next(ln for ln in text.splitlines() if ln.startswith("Question: "))
            idx = int(q_line.split("q", 1)[1].strip())
            verdict = json.dumps({"binary": idx % 2, "quality": 3 + (idx % 3), "reasoning": f"r{idx}"})
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=verdict))]
            )

    with tempfile.TemporaryDirectory(prefix="kb_judge_") as td:
        src = Path(td, "in.jsonl")
        rows = [
            {
                "index": i,
                "question": f"q{i}",
                "answer": f"a{i}",
                "aliases": [f"a{i}"],
                "transcription": f"t{i}",
                "category": "c",
            }
            for i in range(n_rows)
        ]
        src.write_text("".join(json.dumps(r) + "\n" for r in rows))
        job = kb.LLMGrading(in_json=tk.Path(str(src)))
        job.out_eval = tk.Path(str(Path(td, "eval.jsonl")))
        job.out_summary = tk.Path(str(Path(td, "summary.json")))

        cwd = os.getcwd()
        os.chdir(td)
        try:
            with (
                mock.patch.object(common, "vllm_server", side_effect=_spy_vllm_server),
                mock.patch.object(openai, "OpenAI", _SpyOpenAI),
                mock.patch.object(kb, "JUDGE_RETRY_BACKOFF_S", 0.0),
                mock.patch.dict(os.environ, {"KB_FAST_JUDGE_BOOT": "1"}, clear=False),
            ):
                job.run()
        finally:
            os.chdir(cwd)

        call = seen_server_calls[0]
        ea = call.get("extra_args") or []
        ee = call.get("extra_env") or {}
        boot_ok = (
            call["max_model_len"] >= 5120
            and "--limit-mm-per-prompt" in ea
            and '{"image": 0, "video": 0}' in ea
            and "--compilation-config" in ea
            and f'{{"max_cudagraph_capture_size": {kb.JUDGE_CONCURRENCY}}}' in ea
            and ee.get("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS") == "0"
        )
        # Verify KB_FAST_JUDGE_BOOT=0 opt-out
        with mock.patch.dict(os.environ, {"KB_FAST_JUDGE_BOOT": "0"}, clear=False):
            opt_args, opt_env = kb._judge_fast_boot_options("google/gemma-4-31B-it")
        check(
            "2a LLMGrading passes text-only mm limit, capped cudagraph size, no mem-prof capture, max_model_len>=5120",
            boot_ok and opt_args is None and opt_env is None,
            f"call={call}, opt_out=({opt_args}, {opt_env})",
        )

        ev = [json.loads(ln) for ln in Path(td, "eval.jsonl").read_text().splitlines()]
        ticks_len = len(Path(td, "progress.ticks").read_bytes())
        order_ok = [e["index"] for e in ev] == list(range(n_rows)) and all(
            e["binary_correct"] == e["index"] % 2 and e["reasoning"] == f"r{e['index']}" for e in ev
        )
        check(
            "2b LLMGrading creates ONE shared OpenAI client, runs concurrently, keeps order/ticks/sampling",
            client_inits == 1
            and barrier_hit
            and order_ok
            and ticks_len == n_rows
            and seen_sampling
            and all(s == kb.JUDGE_SAMPLING for s in seen_sampling),
            f"inits={client_inits}, barrier={barrier_hit}, order_ok={order_ok}, ticks={ticks_len}",
        )

        # Fallback if OpenAI mock doesn't accept http_client
        class _StrictOpenAI:
            def __init__(self, api_key, base_url):
                self.api_key, self.base_url = api_key, base_url

        cli, hc = kb._make_judge_client(_StrictOpenAI, "http://127.0.0.1:9/v1")
        check(
            "2b _make_judge_client falls back cleanly when OpenAI mock rejects http_client",
            hc is None and cli.api_key == "EMPTY",
        )

        # Error-rate gate still raises when judge fails every row
        class _BadOpenAI:
            def __init__(self, *a, **k):
                self.models = types.SimpleNamespace(list=lambda: [])
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=lambda **_kw: (_ for _ in ()).throw(RuntimeError("down")))
                )

        gate_raised = False
        os.chdir(td)
        try:
            with (
                mock.patch.object(common, "vllm_server", side_effect=_spy_vllm_server),
                mock.patch.object(openai, "OpenAI", _BadOpenAI),
                mock.patch.object(kb, "JUDGE_RETRY_BACKOFF_S", 0.0),
            ):
                job.run()
        except RuntimeError as e:
            gate_raised = "judge" in str(e).lower() or "error" in str(e).lower()
        finally:
            os.chdir(cwd)
        check("2b LLMGrading error-rate gate still raises on high judge failure rate", gate_raised)


def run() -> None:
    check_parakeet_fast_asr()
    check_parakeet_cg_and_oom()
    check_judge_boot_and_shared_client()


MUTANTS = {
    "double_decode": (
        PK,
        "main",
        "(probe_clip_size_16k(clips, i) if fast else load_audio(clips[i]).size)",
        "load_audio(clips[i]).size",
    ),
    "skip_length_sort": (PK, "main", "todo.sort(key=lambda i: sizes[i], reverse=True)", "pass"),
    "skip_no_while_loops": (PK, "configure_decoding", "dc.force_cuda_graphs_mode(mode)", "pass"),
    "no_oom_reset": (PK, "_transcribe_chunk", "_reset_cuda_graphs(model)", "pass"),
    "skip_fast_boot": (
        kb,
        "_judge_fast_boot_options",
        'return extra_args or None, {"VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0"}',
        "return None, None",
    ),
    "per_row_client": (
        kb.LLMGrading,
        "run",
        "resp = client.chat.completions.create(",
        'resp = OpenAI(api_key="EMPTY", base_url=llm_url).chat.completions.create(',
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    a = ap.parse_args()
    with source_mutant(*MUTANTS[a.mutant]) if a.mutant else contextlib.nullcontext():
        run()
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
