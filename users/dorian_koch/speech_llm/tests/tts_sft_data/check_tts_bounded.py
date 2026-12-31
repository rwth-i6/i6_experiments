"""Guard: ChatterboxInferenceV2's memory stays bounded in the number of dialogues, and a grouped job's audio does not
depend on its group (``chatterbox_v2_inference``, ``tts``), against the real modules:

  * the annotator calls (``Annotators.check`` / ``words``) send at most ``ANN_CALL`` transcribable clips per worker call
    (the SFT trial's English TTS job sent ~2,600 in one Parakeet call and was OOM-killed at 32 GB), and the sliced
    calls give the same results as one call: a stand-in worker that batches like the real ones (transcribable clips
    only, ``ASR_BATCH`` at a time, in order) and answers with each clip's batch, so a shifted batch boundary shows;
    clips at the 100 ms edge after Parakeet's resampling included;
  * ``seed_by_part``: a shard's dialogues get the same seeds alone and inside a group (``concat_group_inputs`` ->
    ``iter_chunks`` -> ``plan_dialogue``); without it the old seeds (the row index) stay; the job hashes as before
    when it is off;
  * ``plan_dialogue`` refuses a ``<cut/>`` before a turn's first word (``render`` would keep the whole audio under an
    empty ``turns.text``) and plans a cut after words (E501 review, 2026-12-06).

Each block is also run against a mutation that must make it fail (``MUTANTS``).

Run from the setup root (~5 s):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/tts_sft_data/check_tts_bounded.py
"""

import importlib
import json
import math
import os
import random
import sys
import tempfile
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
HERE = Path(__file__).absolute().parent.parent.parent  # speech_llm/
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
for name in (
    "i6_experiments.users.dorian_koch.speech_llm.workers.tts.chatterbox_fast",
    "i6_experiments.users.dorian_koch.speech_llm.workers.tts.chatterbox_fast_mtl",
    "chatterbox",
    "chatterbox.tts_turbo",
):
    m = types.ModuleType(name)
    m.ChatterboxTurboTTS = None
    sys.modules.setdefault(name, m)
try:
    importlib.import_module("torchaudio")  # probe: stubbed when missing
except ImportError:
    sys.modules["torchaudio"] = types.ModuleType("torchaudio")

import numpy as np  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import tts  # noqa: E402

# call_slices lives in asr_worker_client (chatterbox_v2_inference imports it)
from i6_experiments.users.dorian_koch.speech_llm.workers import asr_worker_client as awc  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.workers.tts import chatterbox_v2_inference as inf  # noqa: E402

SR = 24000


class _Worker:
    """Batches like ``parakeet_worker`` / ``speech_annotate_worker``: only transcribable clips, ``ASR_BATCH`` at a
    time, in order; each clip's answer names the clips of its batch (a moved batch boundary changes it)."""

    def __init__(self, min_len):
        self.min_len, self.calls = min_len, []

    def call_split(self, method, lists, **kw):
        pcms = kw["pcms"]
        idx = [i for i, p in enumerate(pcms) if self.min_len(len(p))]
        self.calls.append(len(idx))
        out = [[] if method != "transcribe_many" else "" for _ in pcms]
        for a in range(0, len(idx), inf.ASR_BATCH):
            part = idx[a : a + inf.ASR_BATCH]
            sig = "+".join(str(len(pcms[i])) for i in part)
            for i in part:
                out[i] = [{"text": f"{len(pcms[i])}@{sig}", "start": 0.0, "end": 1.0}] if method != "transcribe_many" \
                    else f"{len(pcms[i])}@{sig}"  # fmt: skip
        return out

    def call(self, method, **kw):  # score_many
        return [{"cer": 0.0, "wer": 0.0, "n_ref": 5} for _ in kw["refs"]]


def _parakeet_len(n):  # the worker's own rule: resampled to 16 kHz with torchaudio, >= 100 ms
    try:
        import torch
        import torchaudio.functional as F

        m = F.resample(torch.zeros(n), SR, inf.PARAKEET_SR).numel() if n else 0
    except Exception:
        m = math.ceil(n * inf.PARAKEET_SR / SR)
    return m >= int(0.1 * inf.PARAKEET_SR)


def _annotators(backend):
    a = inf.Annotators.__new__(inf.Annotators)
    a.cfg, a.metric = {"*": {"check": backend, "words": backend}}, "cer"
    a.parakeet = _Worker(_parakeet_len)
    a.annotate = _Worker(lambda n: n >= int(0.1 * SR))
    return a


def check_sliced_calls() -> list[str]:
    bad = []
    rng = random.Random(3)
    lens = [rng.choice([2398, 2399, 2400, 100, 0, 30000, 60000, 5000]) for _ in range(1300)]
    wavs = [np.zeros(n, np.float32) for n in lens]
    refs = ["x y z"] * len(wavs)
    for backend, lang, worker in (("parakeet", "en", "parakeet"), ("qwen3", "zh", "annotate")):
        a = _annotators(backend)
        got = a.check(wavs, SR, refs, lang)
        sliced_calls = list(getattr(a, worker).calls)
        b = _annotators(backend)
        # the reference is ONE call: patch the slicer itself (assigning ``ANN_CALL`` cannot change ``call_slices``'
        # default, bound at definition, so the old reference was sliced as well; review 2026-11-30)
        old = awc.call_slices
        try:
            awc.call_slices = lambda valid, per_call=None: [(0, len(valid))]
            ref = b.check(wavs, SR, refs, lang)
        finally:
            awc.call_slices = old
        if [g["asr_text"] for g in got] != [r["asr_text"] for r in ref]:
            bad.append(f"{backend}: sliced annotator calls give other results than one call")
        if max(sliced_calls) > inf.ANN_CALL or len(sliced_calls) < 2:
            bad.append(f"{backend}: a worker call got {max(sliced_calls)} clips (limit {inf.ANN_CALL})")
    a = _annotators("parakeet")
    if (
        a.words(wavs, SR, refs, "en", [None] * len(wavs))
        != _annotators("parakeet").words(wavs, SR, refs, "en", [None] * len(wavs))
        or max(a.parakeet.calls) > inf.ANN_CALL
    ):
        bad.append("words: unbounded or unstable Parakeet calls")
    return bad


def _dlg(k):
    return {"lang": "de", "voices": {"user": "de/user/rng_v", "assistant": "de/assistant/rng_v"},
            "turns": [{"speaker": "user", "text": f"Hallo, Frage Nummer {k}?"},
                      {"speaker": "assistant", "text": "Gern, das erkläre ich."}]}  # fmt: skip


def _seeds(plan):
    return [it["seed"] for it in plan["items"]] + [round(g, 6) for g in plan["gaps"]] + sorted(plan["voices"].values())


PLAN_CFG = {"default_lang": "de", "english_model": "turbo", "code_switch": "segments", "tts_model": "qwen3"}


def _voice_dir(tmp) -> Path:
    """Six empty voice files per role under ``tmp/voices/de/<role>/`` (``plan_dialogue`` only draws their paths)."""
    vd = Path(tmp) / "voices"
    for role in ("user", "assistant"):
        (vd / "de" / role).mkdir(parents=True)
        for v in range(6):
            (vd / "de" / role / f"v{v}.wav").write_bytes(b"")
    return vd


def check_cut_before_first_word() -> list[str]:
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        vd = str(_voice_dir(tmp))
        for text, refused in (("Gern, das <cut/> erkläre ich.", False), ("<cut/> Gern, das erkläre ich.", True)):
            d = _dlg(1)
            d["turns"][1]["text"] = text
            try:
                inf.plan_dialogue(d, 0, PLAN_CFG, vd)
                got = False
            except AssertionError as e:
                got = "a cut before the first word" in str(e)
            if got != refused:
                bad.append(f"cut: {text!r} {'planned' if refused else 'refused'}")
    return bad


def check_seed_by_part() -> list[str]:
    from datasets import Dataset, load_from_disk
    from sisyphus import job as sis_job
    from sisyphus import tk

    bad, cfg = [], PLAN_CFG
    with tempfile.TemporaryDirectory() as tmp:
        vd = _voice_dir(tmp)
        A = Dataset.from_list([{"dialogue": json.dumps(_dlg(k))} for k in range(5)])
        B = Dataset.from_list([{"dialogue": json.dumps(_dlg(100 + k))} for k in range(7)])
        A.save_to_disk(f"{tmp}/A")
        B.save_to_disk(f"{tmp}/B")

        def plans(paths, part):
            g = tts.concat_group_inputs([f"{tmp}/{p}" for p in paths], f"{tmp}/g_{''.join(paths)}")
            ds = load_from_disk(g)
            out = []
            for ch in inf.iter_chunks(ds, 0, [tts.GROUP_PART], 4, tts.GROUP_INDEX):
                for i, d, pt, key in ch:
                    if pt[tts.GROUP_PART] == str(part):
                        out.append(_seeds(inf.plan_dialogue(d, i, cfg, str(vd), key)))
            return out

        alone, grouped = plans(["A"], 0), plans(["B", "A"], 1)
        if alone != grouped or len(alone) != 5:
            bad.append("seed_by_part: a shard's seeds differ alone vs inside a group")
        ds = load_from_disk(f"{tmp}/A")
        old = [
            _seeds(inf.plan_dialogue(d, i, cfg, str(vd))) for ch in inf.iter_chunks(ds, 3, [], 4) for i, d, _, _ in ch
        ]
        want = [_seeds(inf.plan_dialogue(json.loads(ds[k]["dialogue"]), 3 + k, cfg, str(vd))) for k in range(5)]
        if old != want:
            bad.append("without a seed key the seeds are no longer the row index's")
    sis_job.created_jobs.clear()
    kw = {
        "venv_python_path": tk.Path("/x/py"),
        "annotate_python_path": tk.Path("/x/an"),
        "speaker_dir": tk.Path("/x/v"),
        "parakeet_python_path": tk.Path("/x/pk"),
        "in_hfs": [tk.Path("/x/a")],
        "in_prefixes": ["a_"],
    }
    h0 = tts.ChatterboxInferenceV2(**kw)._sis_id()
    sis_job.created_jobs.clear()
    h1 = tts.ChatterboxInferenceV2(**kw, seed_by_part=False)._sis_id()
    sis_job.created_jobs.clear()
    h2 = tts.ChatterboxInferenceV2(**kw, seed_by_part=True)._sis_id()
    if h0 != h1 or h1 == h2:
        bad.append(f"job hash: off {h0}/{h1} (must match), on {h2} (must differ)")
    return bad


class _Patch:
    def __init__(self, obj, **over):
        self.obj, self.over, self.old = obj, over, {}

    def __enter__(self):
        for k, v in self.over.items():
            self.old[k] = getattr(self.obj, k)
            setattr(self.obj, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(self.obj, k, v)


_slices = inf.call_slices
_concat = tts.concat_group_inputs


def _concat_global(paths, out):  # mutant: the index over the whole group
    from datasets import concatenate_datasets, load_from_disk

    parts, n = [], 0
    for i, p in enumerate(paths):
        ds = load_from_disk(p)
        ds = ds.add_column(tts.GROUP_PART, [str(i)] * len(ds))
        parts.append(ds.add_column(tts.GROUP_INDEX, [str(n + k) for k in range(len(ds))]))
        n += len(ds)
    concatenate_datasets(parts).save_to_disk(out)
    return out


def _slices_every(valid, n):
    """``call_slices`` with a slice boundary every ``n`` transcribable clips (``n`` not a multiple of ``ASR_BATCH``)."""
    out, a, k = [], 0, 0
    for i, v in enumerate(valid):
        k += bool(v)
        if k == n:
            out.append((a, i + 1))
            a, k = i + 1, 0
    return out + ([(a, len(valid))] if a < len(valid) else [])


MUTANTS = {
    "one call per chunk": (check_sliced_calls, awc, {"call_slices": lambda valid, per_call=0: [(0, len(valid))]}),
    "slices by clip count, not transcribable clips": (
        check_sliced_calls,
        awc,
        {
            "call_slices": lambda valid, per_call=None: [
                (a, min(a + inf.ANN_CALL, len(valid))) for a in range(0, len(valid), inf.ANN_CALL)
            ]
        },
    ),
    "slices of 255 transcribable clips (a forward batch split across calls)": (
        check_sliced_calls,
        awc,
        {"call_slices": lambda valid, per_call=255: _slices_every(valid, 255)},
    ),
    "parakeet edge from the input rate": (
        check_sliced_calls,
        inf,
        {"parakeet_valid": lambda pcms, sr: [len(p) >= int(0.1 * sr) for p in pcms]},
    ),
    "seed key = index in the whole group": (check_seed_by_part, tts, {"concat_group_inputs": _concat_global}),
    "no cut check at planning": (check_cut_before_first_word, inf.core, {"turn_cut_units": lambda turn, lang: None}),
}

if __name__ == "__main__":
    fails = check_sliced_calls() + check_seed_by_part() + check_cut_before_first_word()
    for f in fails:
        print("FAIL", f)
    for name, (fn, obj, over) in MUTANTS.items():
        with _Patch(obj, **over):
            try:
                caught = bool(fn())
            except Exception as e:  # a mutant that crashes the check is caught too
                caught = True
                print(f"   ({name}: {type(e).__name__}: {e})")
        if not caught:
            fails.append(f"mutant {name!r} was not caught")
            print("FAIL", fails[-1])
        else:
            print(f"ok: mutant {name!r} caught")
    print(f"check_tts_bounded: {'FAIL' if fails else 'ok'}")
    sys.exit(1 if fails else 0)
