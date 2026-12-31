"""Guard: the window-likelihood training data chain (``window_likelihood.interjections``), fake LLM and TTS, no GPU.

Checks 1-5: requests, texts, cast, data, worker; the mutants are listed in ``guards_manifest.json``.
Run from the setup root: CUDA_HOME=/usr .venv/bin/python <this file> [--mutant M]
"""

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import tempfile
import types
from collections import Counter

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
import openai  # noqa: E402
import soundfile as sf  # noqa: E402
from datasets import Dataset, Features, Value, load_from_disk  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import FakePath, expect_fail, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.window_likelihood import interjections as wi  # noqa: E402
from speech_llm.full_duplex.data.corpora.tts_turn_clips import EDGE_S  # noqa: E402
from speech_llm.full_duplex.data.sft_row_schema import sft_row_columns  # noqa: E402

MUTANTS = {
    "short_answers": (wi, "select_requests", 'len(r["answer"].split()) >= min_answer_words', "True"),
    "ack_question": (wi, "written_fault", '"?" in reply["acknowledge"]', "False"),
    "shift_any_split": (wi.WlInterjectionTexts, "run", "(rows[: self.n_train], rows[self.n_train :])", "(rows,)"),
    "one_pool": (wi.WlCastUtterances, "run", 'names[r["split"]]', "names[SPLITS[0]]"),
    "no_error_gate": (wi, "drop_reason", 'parts["request"]["err"] > max_err', "False"),
}
#: not a source mutant: the worker check also drops ``speech_llm`` itself, which the package init binds in a real task
UNBOUND = "unbound_package"
SR = 24000
N_TRAIN, N_DEV = 14, 6
#: request numbers with a special fake-LLM behaviour (set by check_texts from the selected requests)
SPECIAL = {"asks_once": -1, "always_bad": -1, "call_fails": -1}
CALLS: Counter = Counter()
PROMPTS: dict[int, str] = {}


def _requests() -> list[dict]:
    """30 requests: 0-23 usable, 24-27 with a short reference answer, 28 a copy of 0, 29 too long itself."""
    rows = []
    for i in range(30):
        q = f"Please explain topic number {i} in detail"
        if i == 28:
            q = "please explain  topic number 0 in detail"
        if i == 29:
            q = " ".join(["word"] * 50) + f" number {i}"
        rows.append({"id": f"r{i:02d}", "question": q, "answer": " ".join(["answer"] * (12 if 24 <= i < 28 else 45)),
                     "source": "fake", "category": "open_qa"})  # fmt: skip
    return rows


def _number(text: str) -> int:
    return int(text.split("number ")[1].split()[0])


class _Client:
    """The OpenAI client: replies written for the request's number, with the three special behaviours."""

    def __init__(self, **_):
        self.chat = types.SimpleNamespace(completions=self)

    def create(self, *, messages, **_):
        i = _number(messages[0]["content"].split("\n")[0])
        CALLS[i] += 1
        PROMPTS[i] = messages[0]["content"]
        if i == SPECIAL["call_fails"]:
            raise RuntimeError("server down")
        reply = {"ask": f"what about item {i} then", "deny": f"no not item {i}", "shift": f"now another thing than {i}",
                 "acknowledge": f"okay item {i} makes sense"}  # fmt: skip
        if i == SPECIAL["asks_once"] and CALLS[i] == 1:
            reply["acknowledge"] = f"is item {i} right?"
        if i == SPECIAL["always_bad"]:
            reply["deny"] = ""
        message = types.SimpleNamespace(content=json.dumps(reply))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


@contextlib.contextmanager
def _in(tmp: str):
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        yield
    finally:
        os.chdir(cwd)


def _json(path: str):
    with open(path) as f:
        return json.load(f)


def check_requests() -> None:
    rows = _requests()
    got = wi.select_requests(rows, 20, 40, 40, seed=0)
    ids = [r["id"] for r in got]
    assert len(set(ids)) == 20 and all(int(i[1:]) < 24 for i in ids), f"a short-answer, copied or long request: {ids}"
    assert ids == [r["id"] for r in wi.select_requests(list(reversed(rows)), 20, 40, 40, seed=0)], "order-dependent"
    assert ids != [r["id"] for r in wi.select_requests(rows, 20, 40, 40, seed=1)], "the seed changes nothing"
    expect_fail(lambda: wi.select_requests(rows, 25, 40, 40, seed=0), "24 requests pass")
    print("[1] requests ok")


def _texts_job(tmp: str, name: str, **kw):
    job = wi.WlInterjectionTexts(in_hf=tk.Path(os.path.join(tmp, "requests")), n_train=N_TRAIN, n_dev=N_DEV, **kw)
    job.in_hf = FakePath(os.path.join(tmp, "requests"))
    job.out_hf = FakePath(os.path.join(tmp, name))
    job.out_stats = FakePath(os.path.join(tmp, name + ".stats.json"))
    job.out_examples = FakePath(os.path.join(tmp, name + ".examples.jsonl"))
    return job


def check_texts(tmp: str) -> str:
    """``WlInterjectionTexts`` against a stub LLM: the written texts, the splits and the drops -> its output."""
    Dataset.from_list(_requests()).save_to_disk(os.path.join(tmp, "requests"))
    wi.vllm_server = lambda _name, **_kw: contextlib.nullcontext("http://stub")
    openai.OpenAI = _Client
    CALLS.clear()
    order = [_number(r["question"]) for r in wi.select_requests(_requests(), N_TRAIN + N_DEV, 40, 40, seed=0)]
    SPECIAL.update(asks_once=order[0], always_bad=order[1], call_fails=order[N_TRAIN])
    with _in(tmp):
        _texts_job(tmp, "texts", max_llm_fail_share=0.2).run()
    rows = list(load_from_disk(os.path.join(tmp, "texts")))
    dropped = (SPECIAL["always_bad"], SPECIAL["call_fails"])
    want = {i: wi.SPLITS[k >= N_TRAIN] for k, i in enumerate(order) if i not in dropped}
    assert {_number(r["request"]): r["split"] for r in rows} == want, "kept requests or their splits"
    asked = CALLS[SPECIAL["asks_once"]]
    assert asked == 2, f"an acknowledgment that asks was accepted ({asked} call)"
    split_of = {i: wi.SPLITS[k >= N_TRAIN] for k, i in enumerate(order)}
    for i, prompt in PROMPTS.items():
        other = _number(prompt.split('New request for "shift": ')[1])
        assert other != i and split_of[other] == split_of[i], f"request {i} ({split_of[i]}) shifts to {other}"
    openers = {tuple(ln.split('beginning with "')[1].split('"')[0] for ln in p.split("\n") if 'beginning with "' in ln)
               for p in PROMPTS.values()}  # fmt: skip
    assert len(openers) > len(PROMPTS) // 2 and all(len(o) == 4 for o in openers), f"openers {openers}"
    for split in wi.SPLITS:
        part = [r for r in rows if r["split"] == split]
        labels = Counter(r["label"] for r in part)
        assert abs(labels[wi.STOP] - labels[wi.CONTINUE]) <= 1, (split, labels)
        kinds = Counter(r["kind"] for r in part if r["label"] == wi.STOP)
        assert max(kinds.values()) - min(kinds.get(k, 0) for k in wi.STOP_KINDS) <= 1, (split, kinds)
        rest = Counter(r["kind"] for r in part if r["label"] == wi.CONTINUE)
        assert abs(rest["acknowledge"] - 0.3 * labels[wi.CONTINUE]) <= 1, (split, rest)
    lists = {"repeat": wi.REPEAT, "wait": wi.WAIT, "backchannel": wi.BACKCHANNEL}
    for r in rows:
        i = _number(r["request"])
        if r["kind"] in lists:
            assert r["interjection"] in lists[r["kind"]], r
        else:
            assert r["interjection"] == r[r["kind"]] and str(i) in r["interjection"].split(), r
        assert "?" not in r["acknowledge"], r
    written = {"ask": "a", "deny": "d", "shift": "s", "acknowledge": "k"}
    draws = Counter(wi.draw_interjection(i, f"x{i}", written, 0)[1] for i in range(1000))
    assert all(draws[k] == 100 for k in wi.STOP_KINDS) and draws["acknowledge"] == 150, draws
    stats = _json(os.path.join(tmp, "texts.stats.json"))
    assert (stats["requests"], stats["kept"], stats["llm_fail"], stats["faults"]) == (20, 18, 1, {"bad_deny": 1}), stats
    with _in(tmp):
        _texts_job(tmp, "texts_again", max_llm_fail_share=0.2).run()
        expect_fail(_texts_job(tmp, "texts_gate").run, "LLM calls failed")
    assert rows == list(load_from_disk(os.path.join(tmp, "texts_again"))), "two runs differ"
    print("[2] texts ok")
    return os.path.join(tmp, "texts")


def _flac(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _pool(path: str, tag: str, n: int) -> None:
    rng = np.random.default_rng(0)
    rows = [{"label": f"{tag}:voice:{k}", "gender": ("female", "male")[k % 2], "text": f"transcript of {tag} {k}",
             "full_flac": _flac((rng.standard_normal(SR // 2) * 3000).astype(np.int16))} for k in range(n)]  # fmt: skip
    Dataset.from_list(rows).save_to_disk(path)


def check_cast(tmp: str, texts: str) -> str:
    """``WlCastUtterances`` on those texts: each utterance and its voice -> the TTS rows."""
    _pool(os.path.join(tmp, "pool_train"), "tr", 6)
    _pool(os.path.join(tmp, "pool_dev"), "dv", 4)
    paths = {k: tk.Path(os.path.join(tmp, v)) for k, v in
             (("texts", "texts"), ("train_voices", "pool_train"), ("dev_voices", "pool_dev"))}  # fmt: skip
    job = wi.WlCastUtterances(**paths)
    for k, p in paths.items():
        setattr(job, k, FakePath(p.get_path()))
    job.out_voices, job.out_hf = FakePath(os.path.join(tmp, "voices")), FakePath(os.path.join(tmp, "cast"))
    job.run()
    cast = list(load_from_disk(os.path.join(tmp, "cast")))
    split = {r["id"]: r for r in load_from_disk(texts)}
    assert Counter(c["item"] for c in cast) == dict.fromkeys(split, 2), "not two utterances per item"
    voices = {}
    for c in cast:
        d = json.loads(c["dialogue"])
        (turn,), voice = d["turns"], d["voices"]["user"]
        assert turn == {"speaker": "user", "text": split[c["item"]][c["part"]]}, c
        assert voices.setdefault(c["item"], voice) == voice, f"{c['item']}: its two utterances have two voices"
        pool = "tr" if split[c["item"]]["split"] == "train" else "dv"
        assert os.path.basename(voice).startswith(pool + "_"), f"a {split[c['item']]['split']} item speaks as {voice}"
        assert voice.split("/")[:2] == ["en", "user"], voice
        for ext in (".wav", ".txt"):  # chatterbox_inference.speaker_name_to_path: <speaker_dir>/<name>.wav
            assert os.path.isfile(os.path.join(tmp, "voices", voice + ext)), voice + ext
    assert len(set(voices.values())) > 2, "every item has the same voice"
    wavs = [f for _d, _s, files in os.walk(os.path.join(tmp, "voices")) for f in files if f.endswith(".wav")]
    assert len(wavs) == len(set(voices.values())), f"{len(wavs)} clips written for {len(set(voices.values()))} voices"
    print("[3] cast ok")
    return os.path.join(tmp, "cast")


def _utterance(c: dict, seconds: float, err: float) -> dict:
    """A ``ChatterboxInferenceV2`` row: 0.5 s of silence, a tone of ``seconds``, 0.3 s of silence."""
    t = np.arange(int(seconds * SR)) / SR
    y = np.concatenate([np.zeros(SR // 2), 8000 * np.sin(2 * np.pi * 220 * t), np.zeros(3 * SR // 10)])
    d = json.loads(c["dialogue"])
    return {
        "id": f"dialogue_{c['item']}_{c['part']}",
        "speaker_audio": {"speaker": ["user"], "audio": [{"bytes": _flac(y.astype(np.int16)), "path": "user.wav"}]},
        "turns": {"speaker": ["user"], "start_time": [0.5], "end_time": [0.5 + seconds],
                  "text": [d["turns"][0]["text"]], "lang": ["en"], "interrupted": [False]},
        "segments": {"turn": [0], "lang": ["en"], "text": [d["turns"][0]["text"]], "start": [0.5],
                     "end": [0.5 + seconds], "err": [err], "wer": [err], "cer": [err], "attempts": [1],
                     "asr_text": ["heard text"], "rate": [3.0]},
        "words": {"turn": [], "segment": [], "speaker": [], "lang": [], "text": [], "start": [], "end": []},
        "voices": {"speaker": ["user"], "voice": [d["voices"]["user"] + ".wav"], "exaggeration": [0.5]},
        "tts_model": "fake", "item": c["item"], "part": c["part"],
    }  # fmt: skip


def check_data(tmp: str, texts: str, cast: str) -> None:
    """``WlInterjectionData`` on stub speech: the cuts, the drops and the kept items."""
    items = sorted({c["item"] for c in load_from_disk(cast)})
    missing, bad_request, long_interjection = items[:3]
    rows = []
    for c in load_from_disk(cast):
        if c["item"] == missing and c["part"] == "interjection":
            continue
        err = 0.5 if (c["item"], c["part"]) == (bad_request, "request") else 0.0
        seconds = (
            9.0 if (c["item"], c["part"]) == (long_interjection, "interjection") else 2.0 - (c["part"] != "request")
        )
        rows.append(_utterance(c, seconds, err))
    # as the TTS worker stores it: an Audio column (built from the bytes struct: this venv cannot encode Audio)
    feats = Features({"id": Value("string"), **sft_row_columns(bytes_audio=True), "item": Value("string"),
                      "part": Value("string")})  # fmt: skip
    speech = Dataset.from_list(rows, features=feats).cast_column("speaker_audio", sft_row_columns()["speaker_audio"])
    speech.save_to_disk(os.path.join(tmp, "speech"))

    def job(name: str, **kw):
        j = wi.WlInterjectionData(texts=tk.Path(texts), speech=tk.Path(os.path.join(tmp, "speech")), **kw)
        j.texts, j.speech = FakePath(texts), FakePath(os.path.join(tmp, "speech"))
        j.out_hf, j.out_summary = FakePath(os.path.join(tmp, name)), FakePath(os.path.join(tmp, name + ".json"))
        return j

    job("data", max_drop_share=0.5).run()
    data = list(load_from_disk(os.path.join(tmp, "data")))
    summary = _json(os.path.join(tmp, "data.json"))
    want_drops = {"missing_part": 1, "request_asr_error": 1, "interjection_duration": 1}
    assert summary["drops"] == want_drops, f"drops {summary['drops']}"
    assert {d["id"] for d in data} == set(items[3:]) and summary["kept"] == len(items) - 3, summary
    text = {r["id"]: r for r in load_from_disk(texts)}
    for d in data:
        assert (d["label"], d["kind"], d["request"]) == tuple(text[d["id"]][k] for k in ("label", "kind", "request"))
        for part, seconds in (("request", 2.0), ("interjection", 1.0)):
            y, sr = sf.read(io.BytesIO(d[part + "_flac"]), dtype="int16")
            assert sr == d["sr"] == SR and abs(len(y) / sr - (seconds + sum(EDGE_S))) < 0.01, (part, len(y) / sr)
            assert abs(d[part + "_s"] - len(y) / sr) < 1e-6
            lead = int(EDGE_S[0] * sr)
            assert not y[: lead - 2].any() and np.abs(y[lead + 50 : lead + 2000]).max() > 4000, f"{part}: cut misplaced"
    assert sum(sum(c.values()) for c in summary["by_split"].values()) == len(data), summary["by_split"]
    expect_fail(job("data_gate").run, "items dropped")
    print("[4] data ok")


def _ours(name: str, unbound: bool = False) -> bool:
    """``speech_llm``'s submodules; with ``unbound`` the package too (``i6_experiments...speech_llm.__init__`` binds it
    while the cwd is the setup root, so a real task has it)."""
    return (unbound and name == "speech_llm") or name.startswith("speech_llm.")


def check_worker(tmp: str, unbound: bool = False) -> None:
    speech = load_from_disk(os.path.join(tmp, "speech"))
    cwd, path = os.getcwd(), list(sys.path)
    loaded = {k: sys.modules.pop(k) for k in list(sys.modules) if _ours(k, unbound)}
    sys.path[:] = [p for p in path if os.path.basename(os.path.normpath(p)) != "recipe"]
    os.chdir(tmp)  # the worker's chdir into the job's work dir
    try:
        parts = wi.cut_utterances(speech)
    except ModuleNotFoundError as e:
        raise AssertionError(f"the worker cannot import its own code from the job's work dir: {e}") from e
    finally:
        os.chdir(cwd)
        sys.path[:] = path
        for k in [k for k in sys.modules if _ours(k, True)]:
            del sys.modules[k]
        sys.modules.update(loaded)
    assert parts, "no utterance cut"
    print("[5] worker ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted([*MUTANTS, UNBOUND]))
    mutant = ap.parse_args().mutant
    patch = source_mutant(*MUTANTS[mutant]) if mutant in MUTANTS else contextlib.nullcontext()
    with tempfile.TemporaryDirectory() as tmp, patch:
        check_requests()
        texts = check_texts(tmp)
        cast = check_cast(tmp, texts)
        check_data(tmp, texts, cast)
        check_worker(tmp, unbound=mutant == UNBOUND)
    print("check_wl_interjections: all ok")


if __name__ == "__main__":
    main()
