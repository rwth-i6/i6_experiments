"""Guard: pre-existing defects found by the post-hoc review of i6 ``83cc8bd87`` (2026-12-06), each fixed and driven
through its real code. Each case also runs against a mutant that restores the old behaviour and must fail
(``--mutant M``).

  1. ZERO TAIL. ``duplex.reply.run_pairs`` (via ``moshi_engine.run_pairs``, fake model) with a ``tail_check_s`` under
     one sample raises (``pcm[-0:]`` checked the whole reply: a reply speaking early and ending in silence counted as
     truncated). Mutant ``zero_tail``.
  2. TIMING WINDOW. ``SelfPlayJudgeReward.__call__`` with a word budget that cuts at 1.0 s and a kept word spanning
     0.0-1.2 s: ``cut_to_word_budget`` ends that word at the cut, so the transcript and the timing facts agree (last
     speech 1.0 s, no 1.2 anywhere in the judge's message, speech share <= 1). Mutant ``timing_unclipped``.
  3. DUPLICATE REFERENCE IDS. ``SelfPlayCoherenceJudge._items`` with real data holding window A twice and B not at
     all (row count matches) raises; A and B once each passes. Mutant ``dup_ids``.
  4. FRACTIONAL / BOOL SCORE. ``SelfPlayCoherenceJudge.run`` (stub vLLM + OpenAI client) with a judge whose first
     reply is ``score 3.9`` (one conversation) or ``true`` (the other): retried, the rows record the retry's 4, not 3 or
     1. Mutants ``frac_score``, ``bool_score``.
  5. ARROW CACHE. ``chatterbox_v2_inference.build_and_save`` whose ``save_to_disk`` raises leaves the scratch dir
     empty (and a good save too). Mutant ``cache_leak``.

  6. OFFLINE TAIL. ``moshi_offline_inference.tail_window`` with a ``tail_check_s`` under one sample raises (same
     ``pcm[-0:]`` defect as case 1, in the offline script). Mutant ``offline_tail``.
  7. T5 DIMS. MoshiRAG's ``T5Conditioner.__init__`` (stub tokenizer/encoder) builds for every name in ``MODELS``, its
     projection taking the model's HF ``d_model`` (flan-t5-xl 2048, -xxl 4096; the table had keys flan-t5-3b/-11b, a
     KeyError, inherited from audiocraft). Mutant ``t5_dims``.
  8. TENSOR ATTRIBUTES. ``ConditionAttributes.tensor_attributes`` lists the tensor conditions, not the text ones
     (inherited from Kyutai moshi). Mutant ``tensor_attrs``.
  9. PAD EMPTY. The canonical ``BaseConditioner.forward`` (via ``TensorConditioner``) pads a 0-length condition to
     length 1, masked, the learnt padding (it built a 0-length tensor; inherited from Kyutai moshi). MoshiRAG's own
     ``forward`` keeps length 0 on purpose (``check_moshirag_dedup_parity``). Mutant ``pad_len``.

(``check_ppx_selfplay_rl``'s NaN-swallowing running max: its own ``worse`` check line in ``check_logprob``;
``check_moshi_rl_logprob`` and ``check_ppx_rl_logprob`` share the same ``worse``.)

Setup venv, CPU, ~30 s, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_posthoc_review_fixes.py [--mutant M]
"""

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent
SPEECH_LLM = TESTS.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, source_mutant  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


# ---------------------------------------------------------------------------------------------------- 1. zero tail
def check_zero_tail(mutant: str | None) -> None:
    from speech_llm.full_duplex.internal_models.moshi import engine as moshi_engine
    from speech_llm.full_duplex.common.duplex import reply

    probe_dir = TESTS.parents[4] / "speech_llm/full_duplex/tests/common/training/knowledge_probe"
    path = probe_dir / "check_knowledge_probe_inmemory.py"
    spec = importlib.util.spec_from_file_location("probe_guard", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)  # its fake Moshi model and input wavs
    with tempfile.TemporaryDirectory() as d:
        ins = probe._inputs(Path(d))[:2]
        res = moshi_engine.run_pairs(probe._FakeModel(), [(p, None) for p in ins], capture_s=0.1, tail_check_s=0.01,
                                     max_truncated_frac=1.0, progress_every=0)  # fmt: skip
        check(res.count == 2, "1 zero tail: a tail of 0.01 s still runs")
        err = None
        with mutant_if(mutant == "zero_tail", reply, "run_pairs", "tail_n < 1", "tail_n < 0"):
            try:
                moshi_engine.run_pairs(probe._FakeModel(), [(p, None) for p in ins], capture_s=0.1, tail_check_s=0.0,
                                       max_truncated_frac=1.0, progress_every=0)  # fmt: skip
            except ValueError as e:
                err = str(e)
    check(err is not None and "tail_check_s" in err, f"1 zero tail: tail_check_s=0 raises ({err})")


# ---------------------------------------------------------------------------------------------------- 2. timing window
class _Client:
    """A judge giving every metric 5; keeps the messages."""

    def __init__(self, metrics):
        self.metrics, self.msgs = metrics, []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, *, messages, **_):
        self.msgs.append(messages[-1]["content"])
        reply = {m: {"score": 5, "reason": "r"} for m in self.metrics}
        msg = types.SimpleNamespace(content=json.dumps(reply))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")], usage=None)


def check_timing_window(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.rl.rewards.selfplay import reward as sp_reward

    metrics = ["adherence_a", "adherence_b", "understanding_a", "understanding_b", "coherence", "responsiveness"]
    text = "Duration: {duration} s.\nTRANSCRIPT:\n{transcript}\n\nTIMING:\n{timing}\n\nRate."
    rubric = {"text": text, "schema": {}, "metrics": metrics, "reason_chars": 240, "reward": {"word_budget_wps": 0.2}}
    r = sp_reward.SelfPlayJudgeReward(judge_model="x", judge_base_url="u", rubric=rubric)
    r._client = _Client(metrics)
    wa = [{"text": "sooooo", "start": 0.0, "end": 1.2}, {"text": "later", "start": 2.0, "end": 2.2}]
    wb = [{"text": "hi", "start": 0.5, "end": 0.7}, {"text": "there", "start": 1.0, "end": 1.3}]
    # budget int(10 s x 0.2) = 2 words: the cut falls at B's "there" (1.0 s); A's first word runs to 1.2 s
    conv = {"judged": None, "words": [wa, wb], "dur": 10.0, "prompts": ("p", "q")}
    ro = [types.SimpleNamespace(conv=conv, info={})]
    old = 'kept = [end_by([w for w in words if float(w["start"]) < cut_s], cut_s)'
    new = 'kept = [([w for w in words if float(w["start"]) < cut_s])'
    with mutant_if(mutant == "timing_unclipped", sp_reward, "cut_to_word_budget", old, new):
        r(types.SimpleNamespace(meta={"side": 0}), ro)
    t, msg = ro[0].info["timing"], r._client.msgs[-1]
    ok = t["judged_s"] == 1.0 and t["last_speech_s"] <= 1.0 and t["speech_share"] <= 1.0
    got = f"last {t['last_speech_s']}, share {t['speech_share']}"
    ok = ok and "Last speech ends at 1.0 s." in msg and "1.2" not in msg  # transcript and timing agree
    check(ok, f"2 timing window: transcript and facts inside the judged 1.0 s ({got})")


# ---------------------------------------------------------------------------------------------------- 3./4. judge
def _save(rows: list[dict], path: str) -> str:
    from datasets import Dataset

    Dataset.from_list(rows).save_to_disk(path)
    return path


def _run_rows(ids: list[str]) -> list[dict]:
    def w(i):  # one transcript per id: the stub counts calls per message
        return json.dumps([{"text": f"hi{i}", "start": 0.5, "end": 0.8}])

    return [{"id": i, "n_frames": 125, "frame_rate": 12.5, "words_a": w(i), "words_b": w(i)} for i in ids]


def _real_rows(ids: list[str]) -> list[dict]:
    w = [{"text": "yo", "start": 0.2, "end": 0.4}]
    return [{"id": i, "duration": 10.0, "alignments": w, "alignments_other": w} for i in ids]


def check_duplicate_ids(mutant: str | None) -> None:
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import selfplay_judge as sj

    new = "if len(keep) != len(jre_ids) or {ids[i] for i in keep} != jre_ids:"
    with tempfile.TemporaryDirectory() as d:
        runs = tk.Path(_save(_run_rows(["A", "B"]), f"{d}/runs"))
        real = tk.Path(_save(_real_rows(["A", "B", "C"]), f"{d}/r1"))
        good = sj.SelfPlayCoherenceJudge(runs={"m": runs}, real_data=real)
        check(len(good._items()) == 4, "3 duplicate ids: A and B once each -> 2 runs + 2 real items")
        real = tk.Path(_save(_real_rows(["A", "A", "C"]), f"{d}/r2"))
        bad = sj.SelfPlayCoherenceJudge(runs={"m": runs}, real_data=real)
        err = None
        with mutant_if(mutant == "dup_ids", sj.SelfPlayCoherenceJudge, "_items", new, "if len(keep) != len(jre_ids):"):
            try:
                bad._items()
            except RuntimeError as e:
                err = str(e)
    check(err is not None and "each must appear once" in err, f"3 duplicate ids: A twice, B missing raises ({err})")


def check_fractional_score(mutant: str | None) -> None:
    import openai
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import selfplay_judge as sj

    calls: dict[str, int] = {}

    class Stub:
        def __init__(self, **_):
            self.chat = self.completions = self

        def create(self, *, messages, **_):
            k = messages[0]["content"]
            calls[k] = calls.get(k, 0) + 1
            score = 4 if calls[k] > 1 else 3.9 if "hiA" in k else True
            msg = types.SimpleNamespace(content=json.dumps({"score": score, "reason": "fine"}))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    @contextlib.contextmanager
    def server(_name):
        yield "http://stub"

    with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as st:
        job = sj.SelfPlayCoherenceJudge(runs={"m": tk.Path(_save(_run_rows(["A", "B"]), f"{d}/runs"))})
        job.out_rows, job.out_summary = tk.Path(f"{d}/rows.jsonl"), tk.Path(f"{d}/summary.json")
        st.enter_context(patched(sj, "vllm_server", server))
        st.enter_context(patched(openai, "OpenAI", Stub))
        frac, bool_ = " or (isinstance(v, float) and v != score)", "isinstance(v, bool) or "
        st.enter_context(mutant_if(mutant == "frac_score", sj.SelfPlayCoherenceJudge, "run", frac, ""))
        st.enter_context(mutant_if(mutant == "bool_score", sj.SelfPlayCoherenceJudge, "run", bool_, ""))
        cwd = os.getcwd()
        os.chdir(d)
        try:
            job.run()
        finally:
            os.chdir(cwd)
        with open(f"{d}/rows.jsonl") as f:
            rows = [json.loads(x) for x in f]
    scores = [r["score"] for r in rows]
    n = sorted(calls.values())
    check(scores == [4, 4] and n == [2, 2], f"4 score: 3.9 and true retried, 4 recorded ({scores}, calls {n})")


# ---------------------------------------------------------------------------------------------------- 5. arrow cache
def check_arrow_cache(mutant: str | None) -> None:
    sys.path[:0] = [str(SPEECH_LLM / "workers"), str(SPEECH_LLM / "workers" / "tts")]
    for name in ("chatterbox_fast", "chatterbox_fast_mtl", "chatterbox", "chatterbox.tts_turbo"):
        m = types.ModuleType(name)
        m.ChatterboxTurboTTS = None
        sys.modules.setdefault(name, m)
    try:
        importlib.import_module("torchaudio")
    except ImportError:
        sys.modules["torchaudio"] = types.ModuleType("torchaudio")
    import chatterbox_v2_inference as inf
    from datasets import Features, Value, load_from_disk

    feats = Features({"x": Value("int32")})

    def gen():
        yield from ({"x": i} for i in range(3))

    def broken(self, *_a, **_k):
        raise OSError("disk full")

    rm = "shutil.rmtree(cache, ignore_errors=True)"
    old = f"        del out\n        return time.time() - t0\n    finally:\n        {rm}"
    new = f"        del out\n        {rm}\n        return time.time() - t0\n    finally:\n        pass"
    with tempfile.TemporaryDirectory() as d:
        scratch = f"{d}/scratch"
        inf.build_and_save(gen, feats, scratch, f"{d}/good", 3)
        ok = os.listdir(scratch) == [] and len(load_from_disk(f"{d}/good")) == 3
        check(ok, "5 arrow cache: a good save cleans up")
        err = None
        with contextlib.ExitStack() as st:
            st.enter_context(patched(inf.Dataset, "save_to_disk", broken))
            st.enter_context(mutant_if(mutant == "cache_leak", inf, "build_and_save", old, new))
            try:
                inf.build_and_save(gen, feats, scratch, f"{d}/bad", 3)
            except OSError as e:
                err = str(e)
        left = os.listdir(scratch)
    check(err == "disk full" and left == [], f"5 arrow cache: a failed save raises and leaves no cache ({left})")


# ---------------------------------------------------------------------------------------------------- 6. offline tail
def check_offline_tail(mutant: str | None) -> None:
    sys.path.insert(0, str(SPEECH_LLM.parent))  # users/dorian_koch/, where the script lives
    import moshi_offline_inference as mo

    check(mo.tail_window(0.01, 24000) == 240, "6 offline tail: a tail of 0.01 s is 240 samples")
    err = None
    with mutant_if(mutant == "offline_tail", mo, "tail_window", "n < 1", "n < 0"):
        try:
            mo.tail_window(0.0, 24000)
        except ValueError as e:
            err = str(e)
    check(err is not None and "tail_check_s" in err, f"6 offline tail: tail_check_s=0 raises ({err})")


# --------------------------------------------------------------------------------------------------- 7.-9. conditioners
def check_t5_dims(mutant: str | None) -> None:
    import torch

    from speech_llm.full_duplex.external_models.moshirag.conditioners import text

    class _Stub:  # stands in for the HF tokenizer and encoder: no download
        @classmethod
        def from_pretrained(cls, _name):
            return torch.nn.Linear(1, 1)

    class T5(text.T5Conditioner):
        ENCODER_CLS = TOKENIZER_CLS = _Stub

    small = {"t5-small": 512, "t5-base": 768, "t5-large": 1024}  # d_model, HF config.json
    d_model = {**small, "t5-3b": 1024, "t5-11b": 1024, **{f"google/flan-{k}": v for k, v in small.items()}}
    old = {**d_model, "google/flan-t5-3b": 1024, "google/flan-t5-11b": 1024}
    d_model.update({"google/flan-t5-xl": 2048, "google/flan-t5-xxl": 4096})
    got = {}
    off = contextlib.nullcontext()
    with patched(text.T5Conditioner, "MODELS_DIMS", old) if mutant == "t5_dims" else off:
        for name in T5.MODELS:
            try:
                got[name] = T5(name, output_dim=8, device="cpu").output_proj.in_features
            except KeyError as e:
                got[name] = f"KeyError {e}"
    bad = {k: v for k, v in got.items() if v != d_model.get(k)}
    check(set(got) == set(d_model) and not bad, f"7 t5 dims: every MODELS name builds with its d_model (wrong: {bad})")


def check_tensor_attributes(mutant: str | None) -> None:
    import torch

    from speech_llm.full_duplex.common.moshi_lib.conditioners import base

    t = base.TensorCondition.from_tensor(torch.zeros(1, 2, 3))
    old = property(lambda self: self.text.keys())
    off = contextlib.nullcontext()
    with patched(base.ConditionAttributes, "tensor_attributes", old) if mutant == "tensor_attrs" else off:
        got = list(base.ConditionAttributes(text={"desc": "x"}, tensor={"voice": t}).tensor_attributes)
    check(got == ["voice"], f"8 tensor attributes: the tensor conditions ({got})")


def check_pad_empty(mutant: str | None) -> None:
    import torch

    from speech_llm.full_duplex.common.moshi_lib.conditioners import base
    from speech_llm.full_duplex.common.moshi_lib.conditioners.tensors import TensorConditioner

    c = TensorConditioner(dim=3, output_dim=4, device="cpu")
    empty = base.TensorCondition(torch.zeros(2, 0, 3), torch.zeros(2, 0, dtype=torch.bool))
    with mutant_if(mutant == "pad_len", base.BaseConditioner, "forward", "torch.zeros(B, 1, C", "torch.zeros(B, T, C"):
        cond, mask = c(c.prepare(empty))
    ok = tuple(cond.shape) == (2, 1, 4) and not mask.any()
    ok = ok and torch.equal(cond, c.learnt_padding.expand(2, 1, 4))
    check(ok, f"9 pad empty: a 0-length condition becomes 1 masked padding step ({tuple(cond.shape)})")


CASES = {
    check_zero_tail: ["zero_tail"], check_timing_window: ["timing_unclipped"], check_duplicate_ids: ["dup_ids"],
    check_fractional_score: ["frac_score", "bool_score"], check_arrow_cache: ["cache_leak"],
    check_offline_tail: ["offline_tail"], check_t5_dims: ["t5_dims"], check_tensor_attributes: ["tensor_attrs"],
    check_pad_empty: ["pad_len"],
}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(m for ms in CASES.values() for m in ms))
    mutant = ap.parse_args().mutant
    for fn in CASES:
        try:
            fn(mutant)
        except Exception as e:  # a crash in one case is that case's failure
            check(False, f"{fn.__name__} raised {type(e).__name__}: {e}")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
