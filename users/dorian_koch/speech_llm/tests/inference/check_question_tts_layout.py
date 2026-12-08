"""Guard: a new question set's TTS is one arrow clip store; only the finished wav TTS jobs keep loose ``<i>.wav``.

``ChatterboxSingleSpeakerInference(storage="wav")`` spends an inode per question. The jobs that wrote wavs are
legacy pins; a new question set asked for as ``"wav"`` gets ``storage="hf_pcm16"`` (the job's default): one arrow
store of exactly the samples the wav layout holds (each clip read back from the wav save). Consumers read both
through ``clip_store.open_clips`` / ``worker_io.open_clips``.
  [1] the real callers: ``knowledge_benchmark_py(storage="wav")`` on the finished n=1000 set and
      ``knowledge_probe_set_py()`` (the quick-eval set) keep their pinned wav TTS; the same callers on a new question
      set build ``hf_pcm16``; no job copies the legacy pin.
  [2] the real writer (``chatterbox_benchmark_inference.main`` with a stub Chatterbox model, both storages): the arrow
      store is a handful of files, the wav dir one file per question.
  [3] the real readers on both layouts return bit-identical samples: ``clip_store.open_clips``,
      ``worker_io.open_clips`` and ``BuildKnowledgeProbeSet.run`` (same probe rows, same audio).
  [4] CAN FAIL: the pin always applied (a new set gets wavs), ``knowledge_benchmark_py`` skipping the pin, a reader
      that no longer sees the wav layout, probe wavs written at the 32767 scale (one step off above 0.5: the stub's
      loud and edge samples are what make it visible), a writer that drops a clip, one that packs the float samples
      (not the wav's).

From the setup root, CPU (~2 min):
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_question_tts_layout.py
"""

import hashlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus"]
os.environ.setdefault("CUDA_HOME", "/usr")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import patched, source_mutant  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402


#: Loud and full-scale samples and values on 16-bit rounding edges: the int16 range is where a PCM_16 scale slip
#: (32767 vs 32768) moves a sample by one step, which quiet audio never reaches.
_EDGES = [0.6, -0.6, 0.99, -0.99, 1.0, -1.0, 0.5, -0.5, 19661 / 32768, -19661 / 32768, 32767 / 32768]
EDGE_SAMPLES = torch.tensor(
    [_EDGES + [x + 0.5 / 32768 for x in _EDGES[:4]] + [(k + 0.5) / 32768 for k in range(-6, 6)]]
)


class _StubTurbo:
    """Stands in for ``ChatterboxTurboTTS``: a seeded, text-dependent float32 waveform per call (the worker seeds
    torch per clip, so the samples also prove the seed reached ``generate``)."""

    sr = 24000

    def __init__(self):
        self.t3 = types.SimpleNamespace(inference_turbo=lambda *a, **k: None)

    @classmethod
    def from_pretrained(cls, device):
        return cls()

    def prepare_conditionals(self, path, **_kw):
        assert os.path.exists(path), path

    def generate(self, text, audio_prompt_path=None):
        noise = (0.6 * torch.randn(1, 2400 + 97 * len(text))).clamp(-1.0, 1.0)  # ~40% of samples above 0.5
        return torch.cat([EDGE_SAMPLES, noise], dim=1).float()


sys.modules["chatterbox"] = types.ModuleType("chatterbox")
sys.modules["chatterbox.tts_turbo"] = types.SimpleNamespace(ChatterboxTurboTTS=_StubTurbo)

from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as KB  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import quick_knowledge_eval as QKE  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.hashing import legacy_pins as LP  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib import clip_store  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.workers import worker_io  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.workers.tts import chatterbox_benchmark_inference as W  # noqa: E402

FAILS: list[str] = []
N_Q = 7


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def _save_pcm16_wav(path, wav, sr):
    """The worker's ``torchaudio.save`` (torchcodec is not in this venv): a PCM_16 WAV, as it writes one (measured on
    the finished question TTS)."""
    sf.write(path, wav.numpy().T, sr, subtype="PCM_16")


def tts_of_benchmark(**kw):
    """The question TTS job ``knowledge_benchmark_py(**kw)`` builds."""
    with patched(KB, "KNOWLEDGE_QUESTION_SETS", {}):
        KB.knowledge_benchmark_py(**kw)
        ((_data, tts),) = KB.KNOWLEDGE_QUESTION_SETS.values()
    return tts


def callers() -> dict:
    """{label: TTS job} of the real callers (``storage="wav"`` / the default) on the finished sets and on new ones."""
    return {
        "benchmark n1000 (finished)": tts_of_benchmark(storage="wav", max_examples=1000, tag="moshi_base"),
        "benchmark new set": tts_of_benchmark(storage="wav", max_examples=997, tag="guard_new"),
        "quick probe set (finished)": QKE.knowledge_probe_set_py().creator.tts_dir.creator,
        "quick probe set new": QKE.knowledge_probe_set_py(n=13, seed=777, tag="guard_new").creator.tts_dir.creator,
    }


def graph_ok(jobs: dict) -> str | None:
    """None if the finished sets keep their pinned wav TTS and the new sets get ``hf_pcm16``, else why not."""
    _why, ids = LP.LEGACY_PINS[("ChatterboxSingleSpeakerInference", "storage", "wav")]
    for label, job in jobs.items():
        jid = job._sis_id().rsplit(".", 1)[1]
        want = "wav" if "finished" in label else "hf_pcm16"
        if job.storage != want or (want == "wav") != (jid in ids):
            return f"{label}: storage {job.storage} ({jid}, pinned: {jid in ids}), want {want}"
    bad = LP.violations(list(jobs.values()))
    return f"legacy pin copied: {bad[0][:2]}" if bad else None


def write(root: Path, storage: str) -> Path:
    """Run the real worker's main() on the question set under ``root``; returns its tts_output."""
    out = root / f"tts_{storage}"
    argv = ["w", "--in_hf", str(root / "q"), "--speaker_dir", str(root / "spk"), "--out_dir", str(out),
            "--storage", storage]  # fmt: skip
    old, cwd = sys.argv, os.getcwd()
    sys.argv = argv
    os.chdir(root)
    try:
        with patched(W.torchaudio, "save", _save_pcm16_wav):
            W.main()
    finally:
        sys.argv = old
        os.chdir(cwd)
    return out


def read_all(out: Path, root: Path) -> dict:
    """What each real reader returns for the tts_output ``out``."""
    got = {"clip_store": {i: a for i, (a, _sr) in clip_store.open_clips(str(out)).items()}}
    wio = {}
    clips = worker_io.open_clips(str(out))  # a dict (wav layout) or a LazyArrowClips (keys() + lookup, no iteration)
    for i in sorted(clips.keys()):
        v = clips[i]
        wio[i] = sf.read(v, dtype="float32")[0] if isinstance(v, str) else v[0]
    got["worker_io"] = wio
    job = object.__new__(QKE.BuildKnowledgeProbeSet)
    probe = root / f"probe_{out.name}" / "probe.jsonl"
    probe.parent.mkdir()
    job.__dict__.update(tts_dir=_Var(out), dataset=_Var(root / "q"), out_jsonl=_Var(probe))
    job.run()
    rows = [json.loads(ln) for ln in probe.read_text().splitlines()]
    got["probe_rows"] = [{k: v for k, v in r.items() if k != "wav"} for r in rows]
    got["probe_audio"] = {r["i"]: sf.read(r["wav"], dtype="float32")[0] for r in rows}
    return got


class _Var:
    def __init__(self, p):
        self.p = str(p)

    def get(self):
        return self.p


def same(a: dict, b: dict) -> bool:
    def norm(x):
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items()}
        if isinstance(x, np.ndarray):
            return hashlib.sha1(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()
        return x

    return norm(a) == norm(b) and all(len(a[k]) == N_Q for k in a)


def layouts(root: Path) -> tuple:
    """(readers agree on wav and hf_pcm16, files in the wav dir, files in the arrow store), fresh under ``root``."""
    root.mkdir()
    Dataset.from_dict(
        {
            "question": [f"question number {i}?" * (1 + i % 3) for i in range(N_Q)],
            "answer": [f"a{i}" for i in range(N_Q)],
            "aliases": [[f"a{i}"] for i in range(N_Q)],
            "category": ["c"] * N_Q,
        }
    ).save_to_disk(str(root / "q"))
    (root / "spk" / "user_voices").mkdir(parents=True)
    voice = root / "spk" / "user_voices" / W.PINNED_RNG_SPEAKERS["user_voices/rng_a"]
    _save_pcm16_wav(str(voice), torch.zeros(1, 10), 24000)
    try:
        wav, hf = write(root, "wav"), write(root, "hf_pcm16")
        ok = same(read_all(wav, root), read_all(hf, root)) and clip_store.is_clip_dataset(hf)
    except (OSError, KeyError, ValueError, AssertionError, RuntimeError) as e:
        print(f"    ({type(e).__name__}: {str(e)[:120]})")
        return False, -1, -1
    return ok, len(list(wav.iterdir())), len(list(hf.iterdir()))


def main():
    print("[1] the real callers")
    why = graph_ok(callers())
    check(why is None, f"finished sets keep their pinned wav TTS, new sets get hf_pcm16 ({why})")

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        print("[2]+[3] the real writer and readers, both layouts")
        ok, n_wav, n_hf = layouts(Path(tmp) / "base")
        check(n_wav == N_Q and 0 < n_hf <= 5, f"{N_Q} questions: {n_wav} files as wavs, {n_hf} as the arrow store")
        check(ok, "clip_store / worker_io / BuildKnowledgeProbeSet read the same clips and rows from both layouts")

        print("[4] CAN FAIL")
        with source_mutant(LP, "pinned_or_default", "if legacy._sis_id()", "if True or legacy._sis_id()"):
            why = graph_ok(callers())
        check(why is not None, f"mutant 'pin always applied' is caught ({why})")
        with source_mutant(KB, "knowledge_benchmark_py", 'if storage == "wav"', "if False"):
            why = graph_ok(callers())
        check(why is not None, f"mutant 'knowledge_benchmark_py skips the pin' is caught ({why})")
        wav_marker = 'return (p / "dataset_info.json").is_file() or (p / "state.json").is_file()'
        for k, (label, owner, name, old, new) in enumerate((
            ("a reader no longer sees the wav layout", clip_store, "is_clip_dataset", wav_marker, "return True"),
            ("the writer drops a clip", W, "write_clips", "for i in sorted(spans):", "for i in sorted(spans)[1:]:"),
            ("probe wavs written at the 32767 scale", clip_store, "materialise_clips",
             'sf.write(out_dir / f"{i}.wav", decode_row(row), int(row[COL_SR]))',
             'sf.write(out_dir / f"{i}.wav", decode_row(row) * (32767 / 32768), int(row[COL_SR]))'),
            ("hf_pcm16 packs the float samples", W.Pcm16StoreWriter, "add",
             'self.spool.append(i, sf.read(self.clip_wav, dtype="float32")[0])',
             "self.spool.append(i, wav.numpy().reshape(-1))"),
        )):  # fmt: skip
            with source_mutant(owner, name, old, new):
                if owner is clip_store:  # quick_knowledge_eval imported both by name
                    with (
                        patched(QKE, "is_clip_dataset", clip_store.is_clip_dataset),
                        patched(QKE, "materialise_clips", clip_store.materialise_clips),
                    ):
                        ok, _w, _h = layouts(Path(tmp) / f"mutant{k}")
                else:
                    ok, _w, _h = layouts(Path(tmp) / f"mutant{k}")
            check(not ok, f"mutant '{label}' is caught")

    print("\nFAILURES: " + ("; ".join(FAILS) if FAILS else "none"))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
