"""Guard (GPU, moshi_family venv): the IWSLT SFT speech worker (``common/tasks/iwslt/sft_speak.py``, ``run_speak``)
takes the batched path and keeps its output contract, on real pilot items (2 per cell), the real Seamless model,
voices and source audio.

* [faithful] ``SeamlessSpeech.speak`` at batch 1 == a forced ``SeamlessM4Tv2Model.generate`` (the call the batched
  path replaced) on a de, it and zh reply: same length, waveform within 2e-3.
* [fast] ``run_speak`` with ``generate`` raising: it never takes the generate path.
* [rows] every kept row: the spoken text is the reply's tokens; word times present, inside the assistant turn,
  starts non-decreasing, start <= end; read-back CER <= ``max_err`` with a read-back text; the user turn's text ==
  the item's ``user_text``, non-empty, in turns and segments; the source row id in the seed and the user voice.
* [retry] with ``max_err`` -1 (every read-back fails): each item spoken ``max_attempts`` times, each time by a voice
  it has not had, then dropped as ``tts_cer`` (nothing kept).

``--mutant <name>`` must fail: ``generate`` (the units through ``generate``), ``vocoder_lang`` (the vocoder told
English), ``dur_ceil`` (unit durations rounded up), ``same_voice`` (a retry reuses a tried voice), ``one_try``,
``no_cer`` (kept whatever the read-back), ``user_text`` (the user turn's text dropped), ``spans_reversed``.

    <moshi_family venv python>
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/iwslt/check_iwslt_sft_speak_fast.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))  # as the job runs the worker
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))  # the tests/ root: _guardlib
if "HF_HOME" not in os.environ:  # settings.py's shared HF home unless the caller set one
    os.environ["HF_HOME"] = os.environ["SPEECH_LLM_HF_HOME"]
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
from _guardlib import patched, source_mutant  # noqa: E402

from speech_llm.full_duplex.data import seamless_text  # noqa: E402
from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W  # noqa: E402

JOBS = SETUP / "work/speech_llm/full_duplex/iwslt/sft_jobs"
ITEMS = JOBS / "IwsltSftItems.9XYzXPtZ6yp0/output"  # the pilot's items (11 cells)
VOICES = JOBS / "IwsltSeamlessVoices.PCN02ryuNjTd/output/index.json"
DATASETS = {
    "covost2": SETUP / "alias/datasets/iwslt_if_rl/covost2_en_asr-st_de-zh/output/dataset",
    "europarl": SETUP / "alias/datasets/iwslt26_if/europarl_st_en_asr-st_de-it/output/dataset",
    "librisqa": SETUP / "alias/datasets/iwslt_if_rl/librisqa_partI_sqa/output/dataset",
}


def forced_generate(tts, text: str, lang: str, speaker: int) -> np.ndarray:
    """The reference: Seamless T2ST with the text decoder forced to the text's tokens through ``generate``."""
    code = W.S.SEAMLESS[lang]
    tg = tts.targets(text, lang)
    inputs = tts.proc(text=[seamless_text.tts_text(text)], src_lang=code, return_tensors="pt").to(tts.device)
    start: dict = {}

    def allowed(b, ids):
        pos = int(ids.shape[-1]) - start.setdefault(b, int(ids.shape[-1]))
        return [tg[pos]] if pos < len(tg) else [tts.eos]

    with tts.torch.inference_mode():
        out = tts.model.generate(**inputs, tgt_lang=code, speaker_id=speaker, generate_speech=True,
                                 return_intermediate_token_ids=True, text_num_beams=1, text_do_sample=False,
                                 text_prefix_allowed_tokens_fn=allowed, text_max_new_tokens=len(tg) + 4,
                                 speech_do_sample=False)  # fmt: skip
    n = int(out.waveform_lengths.reshape(-1)[0])
    return out.waveform[0, :n].float().cpu().numpy()


def check_faithful(tts, items, fails):
    for it in [next(x for x in items if x["reply_lang"] == lg) for lg in ("de", "it", "zh")]:
        text, lang = it["reply"]["spoken"], it["reply_lang"]
        ref = forced_generate(tts, text, lang, 7)
        try:
            got = tts.speak([text], lang, 7, batch=1)[0]["wav"]
        except Exception as e:  # noqa: BLE001 (a broken path is a failure to report)
            fails.append(f"[faithful] {it['id']}: {e!r}"[:300])
            continue
        if len(got) != len(ref) or float(np.max(np.abs(got - ref))) > 2e-3:
            d = float(np.max(np.abs(got[: len(ref)] - ref[: len(got)])))
            fails.append(f"[faithful] {it['id']}: {len(got)} vs generate's {len(ref)} samples, max |diff| {d:.4f}")
    print("[faithful] done")


def run(tmp, items, max_err, tag):
    """``run_speak`` on ``items`` (one part); the kept rows and the stats."""
    from datasets import load_from_disk

    path = os.path.join(tmp, f"items_{tag}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    part = {"items": path, "out_hf": os.path.join(tmp, f"hf_{tag}"), "stats": os.path.join(tmp, f"stats_{tag}.json")}
    W.run_speak({"datasets": {k: str(v) for k, v in DATASETS.items()}, "voices_index": str(VOICES), "seed": 0,
                 "max_err": max_err, "max_attempts": 3, "batch": 16, "parts": [part]})  # fmt: skip
    with open(part["stats"]) as f:
        return list(load_from_disk(part["out_hf"])), json.load(f)


def check_rows(rows, stats, items, fails):
    by_id = {it["id"]: it for it in items}
    if len(rows) < len(items) // 2:
        fails.append(f"[rows] only {len(rows)} of {len(items)} kept")
    for r in rows:
        it, seed = by_id[r["id"]], json.loads(r["seed"])
        if W.S.squash(seed["spoken"]) != W.S.squash(it["reply"]["spoken"]):
            fails.append(f"[rows] {r['id']}: spoke {seed['spoken']!r} for {it['reply']['spoken']!r}")
        w, t = r["words"], r["turns"]
        if not w["text"]:
            fails.append(f"[rows] {r['id']}: no word times")
        if any(b < a for a, b in zip(w["start"], w["start"][1:])) or any(e < s for s, e in zip(w["start"], w["end"])):
            fails.append(f"[rows] {r['id']}: word times not in order")
        if w["start"] and (w["start"][0] < t["start_time"][1] - 1e-3 or w["end"][-1] > t["end_time"][1] + 1e-3):
            fails.append(f"[rows] {r['id']}: words outside the assistant turn")
        if not r["segments"]["cer"][1] <= stats["max_err"] or not r["segments"]["asr_text"][1]:
            fails.append(f"[rows] {r['id']}: kept at CER {r['segments']['cer'][1]} ({r['segments']['asr_text'][1]!r})")
        if not (t["text"][0] == r["segments"]["text"][0] == it["user_text"] and it["user_text"].strip()):
            fails.append(f"[rows] {r['id']}: user text {t['text'][0]!r} for {it['user_text']!r}")
        if seed.get("row_id") != it["row_id"] or r["voices"]["voice"][0] != f"real/{it['row_id']}":
            fails.append(f"[rows] {r['id']}: source row id {seed.get('row_id')!r} for {it['row_id']!r}")
    print(f"[rows] {len(rows)} rows checked")


def check_retry(tmp, tts, items, fails):
    seen: dict = {}
    vocode = type(tts).vocode  # W.SeamlessSpeech is the loaded-model factory here

    def spy(self, units, speakers, batch=16):
        for u, s in zip(units, speakers):
            seen.setdefault(u.text, []).append(s)
        return vocode(self, units, speakers, batch)

    with patched(type(tts), "vocode", spy):
        rows, stats = run(tmp, items, -1.0, "retry")
    if rows or stats["drops"].get("tts_cer") != len(items):
        fails.append(f"[retry] kept {len(rows)}, drops {stats['drops']} with every read-back failing")
    for it in items:
        got = seen.get(tts.units([it["reply"]["spoken"]], [it["reply_lang"]])[0].text, [])
        if len(got) != 3 or len(set(got)) != 3:
            fails.append(f"[retry] {it['id']}: voices {got} over 3 attempts")
    print("[retry] done")


MUTANTS = {
    "generate": lambda: source_mutant(W.SeamlessSpeech, "_units_batch", "torch, m = self.torch, self.model",
                                      "torch, m = self.torch, self.model; m.generate(input_ids=None)"),
    "vocoder_lang": lambda: source_mutant(W.SeamlessSpeech, "vocode", "lang_ids[T.SEAMLESS_LANG[units[i].lang]]",
                                          'lang_ids["eng"]'),
    "dur_ceil": lambda: source_mutant(W.SeamlessSpeech, "vocode", "torch.round(torch.expm1(voc.dur_predictor",
                                      "torch.ceil(torch.expm1(voc.dur_predictor"),
    "same_voice": lambda: source_mutant(W, "_voice_groups", 'if v not in tried[it["id"]]]', 'if v in tried[it["id"]]]'),
    "one_try": lambda: source_mutant(W, "speak_items", 'range(int(cfg["max_attempts"]))', "range(1)"),
    "no_cer": lambda: source_mutant(W, "speak_items", 'elif b[3] > cfg["max_err"]:', "elif False:"),
    "user_text": lambda: source_mutant(
        W, "assemble", '"text": [item["user_text"], text], "lang"', '"text": ["", text], "lang"'
    ),
    "spans_reversed": lambda: source_mutant(W.SeamlessSpeech, "_timed", "for c in range(len(u.chars))]",
                                            "for c in reversed(range(len(u.chars)))]"),
}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    args = ap.parse_args()
    import speech_llm.full_duplex.moshi_family.rl.asr.seamless_asr as sa

    items = []
    for k in range(11):
        with open(ITEMS / f"items_{k}.jsonl", encoding="utf-8") as f:
            items += [json.loads(x) for x in f][:2]
    tts, asr = W.SeamlessSpeech(), sa.SeamlessAsr()
    fails: list = []

    def raising(*a, **k):
        raise RuntimeError("SeamlessM4Tv2Model.generate called")

    import contextlib

    with tempfile.TemporaryDirectory() as tmp, MUTANTS[args.mutant]() if args.mutant else contextlib.nullcontext():
        check_faithful(tts, items, fails)
        # one loaded model for every run_speak below
        with patched(W, "SeamlessSpeech", lambda *a, **k: tts), patched(sa, "SeamlessAsr", lambda *a, **k: asr), \
                patched(type(tts.model), "generate", raising):  # fmt: skip
            try:
                rows, stats = run(tmp, items, 0.1, "main")
                stats["max_err"] = 0.1
                check_rows(rows, stats, items, fails)
            except RuntimeError as e:
                fails.append(f"[fast] {e}")
            try:
                check_retry(tmp, tts, items[::4], fails)
            except RuntimeError as e:
                fails.append(f"[retry] {e}")
    for f in fails:
        print("FAIL", f)
    print("check_iwslt_sft_speak_fast: PASS" if not fails else f"{len(fails)} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
