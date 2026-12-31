"""Guard: the MCIF duplex glue (``speech_llm/mcif_duplex.py``) and the drivers' ``--clip_prompts``.

Setup ``.venv`` as a module guard (``PYTHONPATH=recipe``), CPU, ~1 min (the driver checks
start three driver processes that exit before any model loads).

[1] ``build_items``: an MCIF row belongs to a language iff its prompt there is non-empty (an ASR row carries only
    ``prompt_en``, a TRANS row with the same id only de/it/zh); prompted = one clip per item, unprompted = one per
    audio; a sample id twice in one language is refused.
[2] the trace text stream (``stream_texts`` -> ``text_trace.trace_text``): the monologue specials dropped, ``▁`` =
space, SentencePiece byte pieces joined into UTF-8 (Chinese spelled
    as ``<0xE4>``... comes back as characters; ``text_trace.decode_monologue`` leaves them literal).
[3] hypothesis files round-trip through the prefix-LM ``McifEvalJob``'s own reader (``_load_text_dict``) and id parse,
    with quotes, newlines and Chinese in the text.
[4] ``build_hyps``: text = the clip's stream, speech = the transcript of the language's ASR (zh: Qwen3-ASR).
[5] ``offline_cli.load_clip_prompts``: stem -> prompt; a clip without (or with an empty) prompt is refused.
[6] ``personaplex.engine.run_pairs(role_provider=...)`` hands the provider to the reply driver as the per-clip role.
[7] the real drivers: base Moshi refuses ``--clip_prompts`` (no text-prompt channel: argparse exit 2); PersonaPlex and
    Haru accept it and fail on a clip without a prompt BEFORE loading a model.
[8] a worker error during transcription, or a failed start handshake, is raised and the worker process is shut down
(never left on the GPU). [11] ``canonical_hyp``: QE items get ``[ANSWER: X]`` from spoken replies (both sources), MCIF's
tasks pass through. [9] ``mcif_score`` builds the real ``McifEvalJob`` whose scorer (``<dir of python_exe>/mcif_eval``,
as its ``run``
    derives it) is an executable file: passing the venv's Variable put it at ``output/mcif_eval`` and every eval
    failed with FileNotFoundError (2026-12-01). Needs the built ``mcif_eval_venv``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent  # not resolved: recipe/* are symlinks into the repos
RECIPE = HERE.parents[5]
sys.path[:0] = [str(RECIPE / "sisyphus"), str(RECIPE / "speech_llm" / "full_duplex"), str(RECIPE)]

from i6_experiments.users.dorian_koch.speech_llm import mcif_duplex as md  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def _row(id_, task, audio, **prompts):
    return {"id": id_, "task": task, "audio_name": audio,
            **{f"prompt_{lang}": prompts.get(lang, "") for lang in md.MCIF_LANGS}}  # fmt: skip


ROWS = [
    _row("0", "QA", "q.wav", en="Q en?", de="Q de?", it="Q it?", zh="问题？"),
    _row("2", "ASR", "a.wav", en="Transcribe."),
    _row("2", "TRANS", "a.wav", de="Übersetze.", it="Traduci.", zh="翻译。"),
    _row("3", "ASR", "b.wav", en="Write it down."),
    _row("3", "TRANS", "b.wav", de="Auf Deutsch.", it="In italiano.", zh="中文。"),
]


def c1():
    items = md.build_items(ROWS, prompted=True)
    per = {}
    for it in items:
        per.setdefault(it["lang"], []).append((it["id"], it["task"]))
    check(
        per
        == {
            "en": [("0", "QA"), ("2", "ASR"), ("3", "ASR")],
            "de": [("0", "QA"), ("2", "TRANS"), ("3", "TRANS")],
            "it": [("0", "QA"), ("2", "TRANS"), ("3", "TRANS")],
            "zh": [("0", "QA"), ("2", "TRANS"), ("3", "TRANS")],
        },
        f"[1] items per language by non-empty prompt: {per}",
    )
    check([it["clip"] for it in items] == list(range(12)), "[1] prompted: one clip per item")
    by_audio = {}
    for it in md.build_items(ROWS, prompted=False):
        by_audio.setdefault(it["audio_name"], set()).add(it["clip"])
    check(sorted(len(v) for v in by_audio.values()) == [1, 1, 1] and len({min(v) for v in by_audio.values()}) == 3,
          f"[1] unprompted: one clip per audio {by_audio}")  # fmt: skip
    small = md.build_items(ROWS, prompted=True, limit_per_task=1)
    kept = sorted((it["lang"], it["id"]) for it in small if it["task"] != "QA")
    check(
        kept == [("de", "2"), ("en", "2"), ("it", "2"), ("zh", "2")],
        f"[1] limit_per_task: first per (lang, task) {kept}",
    )
    try:
        md.build_items([*ROWS, _row("2", "ASR", "c.wav", en="again")], prompted=True)
        check(False, "[1] a duplicate id in one language is refused")
    except RuntimeError:
        check(True, "[1] a duplicate id in one language is refused")


class _Clips:
    """``clip_store``'s mapping as ``stream_texts`` reads it: per clip a ``--text_trace`` sidecar."""

    def __init__(self, traces):
        self.traces = traces

    def sidecar(self, key, kind):
        assert kind == "trace", kind
        return json.dumps({"model_text": self.traces[key]})


def _stream(pieces) -> str:
    """The text stream ``McifDuplexHyps`` scores for one clip's trace pieces (the real caller, ``stream_texts``)."""
    return md.stream_texts(_Clips({0: pieces}), [{"clip": 0}], "trace")[0]


def c2():
    import glob

    from speech_llm.full_duplex.common.text_trace import decode_monologue, text_pieces

    zh = [f"<0x{b:02X}>" for b in "中文".encode()]
    got = _stream(["<pad>", "▁Hello", ",", "<pad>", "▁world", "▁", *zh, "<pad>", "▁ok"])
    check(got == "Hello, world 中文 ok", f"[2] trace pieces -> {got!r}")
    check(_stream(["<pad>", "<pad>"]) == "", "[2] all-pad trace -> empty")
    check(_stream([*zh[:2]]) == "\ufffd", "[2] a truncated UTF-8 byte run decodes to U+FFFD, not a crash")
    got = _stream(["▁a", "<0xE2>", "<0x96>", "<0x81>", "b"])
    check(got == "a\u2581b", f"[2] a byte-spelled U+2581 stays a character, not a space: {got!r}")
    got = _stream(["<s>", "▁hello", "</s>", "<pad>", "<unk>"])
    check(got == "hello", f"[2] the monologue decoder's specials (<unk> <s> </s> <pad>) are dropped: {got!r}")
    # the real Moshi / PersonaPlex SentencePiece model: a trace written by text_pieces reads back as decode_monologue
    # (ids outside the byte pieces 4-259, which decode_monologue keeps literal by design)
    import random

    import sentencepiece as spm

    hub = os.environ["SPEECH_LLM_HF_HOME"] + "/hub"
    model = glob.glob(f"{hub}/models--kyutai--moshiko-pytorch-bf16/snapshots/*/tokenizer_spm_32k_3.model")
    tok = spm.SentencePieceProcessor(model_file=model[0])
    rng = random.Random(1)
    bad = 0
    for _ in range(200):
        ids = [rng.choice([0, 1, 2, 3, *range(260, 32000)]) for _ in range(rng.randint(1, 40))]
        bad += _stream(text_pieces(tok, ids)) != decode_monologue(tok, ids)
    check(bad == 0, f"[2] real tokenizer: trace text == decode_monologue on 200 random id runs ({bad} differ)")


def c3():
    from speech_llm.prefix_lm.sis_recipe.exp2026_09_09_iwslt26_if.eval import _load_text_dict

    items = [{"lang": "zh", "id": "17", "task": "TRANS"}, {"lang": "zh", "id": "3", "task": "QA"}]
    texts = ['他说 "你好"\n第二行', "it's \\ fine"]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h.py")
        md.write_hyp_dict(p, {md.hyp_tag(it): t for it, t in zip(items, texts)})
        back = _load_text_dict(p)
    ids = {tag.split("/")[1]: v for tag, v in back.items()}  # McifEvalJob: <sample id="tag.split('/')[1]">
    check(ids == {"17": texts[0], "3": texts[1]}, f"[3] McifEvalJob reads the hypotheses back: {ids}")
    check(
        sorted(back, key=lambda t: int(t.split("/")[1])) == ["mcif/3/QA-zh", "mcif/17/TRANS-zh"], "[3] tags sort by id"
    )


def c4():
    items = md.build_items(ROWS, prompted=False)
    clips = sorted({it["clip"] for it in items})
    text = {c: f"stream {c}" for c in clips}
    trans = {str(c): {"parakeet": f"pk {c}", "qwen3": f"qw {c}"} for c in clips}
    hyps, stats = md.build_hyps(items, text, trans)
    zh = hyps[("speech", "zh")]
    en = hyps[("speech", "en")]
    check(len(zh) == 3 and len(en) == 3, f"[4] speech hypotheses for every item: zh {len(zh)}, en {len(en)}")
    check(all(v.startswith("qw ") for v in zh.values()) and all(v.startswith("pk ") for v in en.values()),
          "[4] speech: zh from Qwen3-ASR, en from Parakeet")  # fmt: skip
    check(all(v.startswith("stream ") for v in hyps[("text", "de")].values()), "[4] text: the clip's stream")
    check(stats["en"]["text"] == {"n": 3, "empty": 0}, f"[4] stats {stats['en']}")


def c5():
    from speech_llm.full_duplex.common.offline_cli import load_clip_prompts

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "p.json")
        Path(p).write_text(json.dumps({"0": "Transcribe.", "1": " ", "3": None}))
        f = load_clip_prompts(p, [(f"{d}/0.wav", "x")])
        check(f("0") == "Transcribe.", "[5] stem -> prompt")
        for pairs, what in (([(f"{d}/1.wav", "x")], "empty"), ([(f"{d}/2.wav", "x")], "missing"),
                            ([(f"{d}/3.wav", "x")], "null")):  # fmt: skip
            try:
                load_clip_prompts(p, pairs)
                check(False, f"[5] a clip with an {what} prompt is refused")
            except RuntimeError:
                check(True, f"[5] a clip with an {what} prompt is refused")


def c6():
    import speech_llm.full_duplex.common.duplex.reply as reply
    import speech_llm.full_duplex.internal_models.personaplex.duplex as ppd
    import speech_llm.full_duplex.internal_models.personaplex.engine as eng

    seen = {}
    orig = reply.run_pairs, ppd.PersonaPlexDuplex
    reply.run_pairs = lambda adapter, pairs, **kw: seen.update(kw)
    ppd.PersonaPlexDuplex = lambda *a, **kw: object()
    try:
        prov = {"0": "Translate."}.__getitem__
        eng.run_pairs(None, [("0.wav", "o.wav")], hf_repo="x", role_provider=prov)
        check(seen.get("role") is prov, "[6] PersonaPlex: role_provider is the per-clip role")
        eng.run_pairs(None, [("0.wav", "o.wav")], hf_repo="x", system_prompt="Be brief.")
        check(seen.get("role") == "Be brief.", "[6] PersonaPlex: without it the one system prompt (unchanged)")
    finally:
        reply.run_pairs, ppd.PersonaPlexDuplex = orig


def c7():
    import numpy as np
    import soundfile as sf

    # C locale, no UTF-8 mode: the prompt file (Chinese) must still be read as UTF-8
    env = {**os.environ, "PYTHONPATH": str((RECIPE / "speech_llm").resolve().parent), "CUDA_VISIBLE_DEVICES": "",
           "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0"}  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/in")
        for i in range(2):
            sf.write(f"{d}/in/{i}.wav", np.zeros(1600, np.float32), 16000)
        Path(f"{d}/p.json").write_text(json.dumps({"0": "翻译成中文。"}, ensure_ascii=False), encoding="utf-8")
        Path(f"{d}/card.json").write_text(json.dumps({"0": "Transcribe.", "1": "card: chat"}))
        base = ["--in_dir", f"{d}/in", "--out_dir", f"{d}/out", "--clip_prompts", f"{d}/p.json"]
        for mod, want in (("speech_llm.full_duplex.internal_models.moshi.offline_inference", "argparse"),
                          ("speech_llm.full_duplex.internal_models.personaplex.offline_inference", "refused"),
                          ("speech_llm.full_duplex.internal_models.haru.offline_inference", "refused")):  # fmt: skip
            r = subprocess.run([sys.executable, "-m", mod, *base], env=env, cwd=d, capture_output=True, text=True,
                               timeout=600, check=False)  # fmt: skip
            err = r.stderr[-2000:]
            if want == "argparse":
                ok = r.returncode == 2 and "unrecognized arguments: --clip_prompts" in err
            else:
                ok = r.returncode != 0 and "no prompt for 1 clips" in err and "loading" not in r.stdout
            check(
                ok,
                f"[7] {mod}: {want} (rc {r.returncode}, {err.strip().splitlines()[-1][:160] if err.strip() else ''})",
            )
        haru = [
            sys.executable,
            "-m",
            "speech_llm.full_duplex.internal_models.haru.offline_inference",
            *base[:4],
            "--clip_prompts",
            f"{d}/card.json",
        ]
        r = subprocess.run(haru, env=env, cwd=d, capture_output=True, text=True, timeout=600, check=False)
        check(r.returncode != 0 and "would select a preset card" in r.stderr and "loading" not in r.stdout,
              "[7] Haru refuses a per-clip prompt starting with card: before loading a model")  # fmt: skip


FAKE_NOT_READY = """import os, pickle, struct, sys
open(os.environ["MCIF_FAKE_PID"], "w").write(str(os.getpid()))
b = pickle.dumps({"ready": False}); sys.stdout.buffer.write(struct.pack("<Q", len(b)) + b); sys.stdout.buffer.flush()
sys.stdin.buffer.read()
"""

FAKE_WORKER = """import os, pickle, struct, sys
open(os.environ["MCIF_FAKE_PID"], "w").write(str(os.getpid()))

def w(o):
    b = pickle.dumps(o); sys.stdout.buffer.write(struct.pack("<Q", len(b)) + b); sys.stdout.buffer.flush()
w({"ready": True})
while (h := sys.stdin.buffer.read(8)):
    pickle.loads(sys.stdin.buffer.read(struct.unpack("<Q", h)[0]))
    w({"error": "RuntimeError: boom"})
"""


def c8():
    """A worker that answers every call with an error, and one that fails its start handshake: ``transcribe_replies``
    raises AND the worker process is gone."""
    import numpy as np

    for src, want, what in ((FAKE_WORKER, "boom", "a call error"), (FAKE_NOT_READY, "did not start", "a failed start")):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "fake_python"
            exe.write_text(f"#!/bin/sh\nexec {sys.executable} {d}/w.py\n")
            exe.chmod(0o755)
            Path(d, "w.py").write_text(src)
            os.environ["MCIF_FAKE_PID"] = f"{d}/pid"
            clips = {0: (np.zeros(24000, np.float32), 24000)}
            try:
                md.transcribe_replies(clips, [{"lang": "en", "task": "ASR", "clip": 0}], str(exe), str(exe))
                check(False, f"[8] {what} is raised")
            except RuntimeError as e:
                pid = int(Path(d, "pid").read_text())
                try:
                    os.kill(pid, 0)
                    alive = Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
                except ProcessLookupError:
                    alive = False
                check(want in str(e) and not alive, f"[8] {what} raised ({e}) and the worker shut down: alive={alive}")


def c9():
    from sisyphus import tk

    from speech_llm.full_duplex.sis_recipe.doriank.tracks.benchmarks.track_mcif import use_cluster_ffmpeg

    use_cluster_ffmpeg()  # the MCIF data job reads ffmpeg at construction
    rep = md.mcif_score({"de": tk.Path("/dev/null")}, prefix="probe/check_mcif_duplex")["de"]
    job = rep.creator
    scorer = os.path.join(os.path.dirname(job.python_exe.get_path()), "mcif_eval")
    venv = md.mcif_eval_venv().creator
    want = os.path.join(venv.out_env_path.get_path(), "bin", "mcif_eval")
    check(scorer == want, f"[9] McifEvalJob's scorer is the venv's bin/mcif_eval: {scorer}")
    if venv._sis_finished():
        check(os.access(scorer, os.X_OK), f"[9] the built venv's scorer is an executable: {scorer}")
    else:
        print(f"SKIP [9] executable check: mcif_eval_venv not built yet ({venv._sis_path()})", flush=True)


#: a Sisyphus task's view: the recipe finder only (no ``recipe`` on ``sys.path``), mcif_duplex imported from the setup
#: root (the worker unpickling the job), the task run inside its job's work dir (argv[1])
_TASK_CWD_PROBE = """
import os, sys
sys.path.insert(0, "recipe/sisyphus")
from sisyphus.loader import RecipeFinder
sys.meta_path.append(RecipeFinder)
from i6_experiments.users.dorian_koch.speech_llm import mcif_duplex
os.chdir(sys.argv[1])
from i6_experiments.users.dorian_koch.speech_llm.tts import parakeet_worker_path
print(parakeet_worker_path())
"""


def c10():
    """McifDuplexTranscribe finds the Parakeet worker from inside its work dir (moshi_family_suite transcribe died on
    "speech_llm was not importable when tts was imported", 2026-12-02)."""
    with tempfile.TemporaryDirectory() as d:
        # -E: an inherited PYTHONPATH (the documented recipe) is made absolute at
        # startup and would find speech_llm from any cwd, hiding the failure this probe exists to catch
        r = subprocess.run([sys.executable, "-E", "-c", _TASK_CWD_PROBE, d], cwd=RECIPE.parent, capture_output=True,
                           text=True, timeout=120, check=False)
    out = r.stdout.strip().splitlines()
    check(r.returncode == 0 and out and os.path.exists(out[-1]),
          "[10] the Parakeet worker is found from a job's work dir: "
          f"{(r.stderr.strip().splitlines() or out or ['?'])[-1]}")


def c11():
    """QE items (an IWSLT27 set) are canonicalised to ``[ANSWER: X]``; MCIF's own tasks pass through untouched."""
    from types import SimpleNamespace

    qe = {"lang": "de", "id": "9", "task": "QE", "clip": 0}
    replies = ("The answer is B.", "Translation B is better.", "I'd say B.", "A or B", "no idea", "[ANSWER: B]")
    got = [md.canonical_hyp(qe, r, "text") for r in replies]
    want = ["[ANSWER: B]"] * 3 + ["A or B", "no idea", "[ANSWER: B]"]
    check(got == want, f"[11] QE text stream canonicalised: {got}")
    check(md.canonical_hyp(qe, "B.", "speech") == "[ANSWER: B]" and md.canonical_hyp(qe, "B.", "text") == "B.",
          "[11] the bare letter counts for the transcript only")  # fmt: skip
    for task in ("ASR", "TRANS", "QA"):
        txt = "The answer is B. Option A is better, I'd say A."
        check(md.canonical_hyp({**qe, "task": task}, txt, "text") == txt, f"[11] {task}: untouched")
    items = [qe, {**qe, "id": "10", "task": "QA"}]
    hyps, _ = md.build_hyps(items, {0: "Option B."}, {"0": {"parakeet": "Answer B."}}, langs=("de",))
    check(hyps[("text", "de")] == {"mcif/9/QE-de": "[ANSWER: B]", "mcif/10/QA-de": "Option B."}
          and hyps[("speech", "de")]["mcif/9/QE-de"] == "[ANSWER: B]",
          f"[11] build_hyps applies the hook per task: {hyps}")  # fmt: skip
    zq = {**qe, "lang": "zh"}  # QE replies are English whatever the pair language: Parakeet, not Qwen3-ASR
    h, _ = md.build_hyps([zq], {0: "x"}, {"0": {"parakeet": "The answer is B."}}, langs=("zh",))
    check(h[("speech", "zh")] == {"mcif/9/QE-zh": "[ANSWER: B]"}, f"[11] zh-pair QE uses the English ASR: {h}")
    # mutant: the old bracket-only parser behind the same hook must fail the spoken replies above
    import re

    old = SimpleNamespace(
        qe_canonical=lambda t, alone=True: (
            f"[ANSWER: {m.group(1).upper()}]"
            if (m := re.search(r"\[\s*ANSWER\s*:\s*([AB])\s*\]", t or "", re.I))
            else None
        )
    )
    from speech_llm.full_duplex.common.tasks.iwslt import tasks as iwslt_tasks  # canonical_hyp imports from it

    real = iwslt_tasks.qe_canonical
    iwslt_tasks.qe_canonical = old.qe_canonical
    try:
        mut = [md.canonical_hyp(qe, r, "text") for r in replies]
    finally:
        iwslt_tasks.qe_canonical = real
    check(mut != want, f"[11] mutant (old bracket-only parser) is caught: {mut}")


if __name__ == "__main__":
    checks = (c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11)
    only = sys.argv[1:]  # e.g. ``c9``: run just these checks
    unknown = set(only) - {c.__name__ for c in checks}
    if unknown:
        sys.exit(f"unknown checks {sorted(unknown)}; known: {[c.__name__ for c in checks]}")
    for c in checks:
        if not only or c.__name__ in only:
            c()
    print(f"\n{len(FAILS)} FAIL" if FAILS else "\nALL PASS")
    sys.exit(1 if FAILS else 0)
