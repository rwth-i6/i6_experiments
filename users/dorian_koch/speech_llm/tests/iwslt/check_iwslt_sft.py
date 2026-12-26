"""Guard: the IWSLT SFT cells (``common/tasks/iwslt/``: ``sft.py``, ``sft_jobs.py``, ``sft_speak.py``).

Checks, each through the real code:
* [qe_reply] every spoken QE answer (``QE_REPLIES``) is read as its letter by the RL reward's speech parser
  (``iwslt.tasks.qe_choice_speech``); the bracket form's text stream by ``qe_choice_text``, its speech by the speech
  one.
* [rl_probe] ``iwslt.sft.rl_probe_rows`` == the RL source's probe rows
  (``moshi_family.rl.data.iwslt_source.IwsltItemSource``) on tiny instruct tables, for asr / s2tt / qe / sqa;
  ``iwslt.sft_jobs.RL_PROBE`` == the RL task set's own ``IwsltItems`` settings (``rl_spec.iwslt.iwslt_if_tasks``).
* [items] ``build_items`` on tiny tables with a fake LLM: no item's segment is an RL probe segment; every cell
  replies in its language (QE in English); SQA prompts end with the (translated) question; the QE letter points at
  the reference, both letters occur, both candidates are in the prompt; LLM outputs in the wrong language, unchanged
  or not JSON are dropped with their reason; a shard's items are the same built alone or with others.
* [assemble] one corpus row from a synthetic reply: ``sft_dialogue_corpus.decode_tracks`` / ``assistant_words`` read
  it; every word lies inside the assistant's voiced audio; the bracket form's text stream is ``[ANSWER: X]`` on the
  spoken words' times; ``words_from_chars`` for Chinese gives one word per Han character.
* [items] also: another question on an RL-probed LibriSQA recording is excluded (``probe_segments`` by
  ``segment_key``); every item lies on its recording's side of the reader's held-out split
  (``sft_dialogue_corpus.heldout``); a QE pair the judge scores as not worse is dropped; an SQA answer left in English
  under a translated question is dropped; numbers are spelled in the spoken reply only.
* [cell_order] no row twice in a cell; a source used up raises.
* [cer] the CER check: punctuation / case free, capped at 1; a Chinese reference's Latin run is free only in its
  place (an added negation counts); English titles and spelled numbers read back as digits are free.
* [speech] the read-back check refuses the opposite QE letter; ``SeamlessSpeech.targets`` refuses a reply whose
  unknown token held a letter; written words map onto spoken numbers.
* [empty] ``run_speak`` with every reply dropped writes an empty dataset; a part with stats but no dataset is redone.
* [llm] a vLLM request failing 3 times raises (never a data drop).
* [fixes after the pilot] no QE reply says "Option X." (Seamless never spoke "Option B." so that it read back as B);
  Europarl-ST's quote tokens are joined in every item text (``source_text``: "l ’ Unione" -> "l’Unione", the
  tables carry them); LibriSQA answers that are a question or over 30 words are dropped; the reply's first word
  starts exactly ``USER_TAIL_S`` + the drawn gap after the user's speech end (the TTS's lead silence and a segment
  cut right after its speech used to shift it); ``IwsltSftFilter`` (driven with a fake Seamless ASR) drops
  a row whose user segment does not read back as its transcript, keeps one without a transcript, reads the USER
  track up to the segment's length, writes an empty shard as a loadable dataset; the cells merge the filtered
  shards.
* [groups] ``sft_pipeline.job_groups``: ``"all"`` one job, ``"cell"`` never mixes cells. [rl_probe] also pins the
  shared ``iwslt.tasks.probe_rows`` split.

``--mutant <name>`` must fail: ``qe_template`` (a spoken form the parser misses), ``probe_seed`` (the probe split
with another seed), ``no_exclude`` (RL probe segments not held out), ``pair_letter`` (the letter on the worse
translation), ``words_unshifted`` (word times not moved to the reply's start), ``probe_by_question`` (LibriSQA
recordings keyed with ``#k``), ``id_split`` (item ids ignore the recording), ``cycle`` (a used-up source starts again),
``zh_free_insert`` (extra Han characters free), ``no_titles``, ``no_respell``, ``qe_letter`` (the read-back's letter
unchecked), ``unk_dropped`` (lost letters ignored), ``empty_bare`` (an empty shard as a bare directory),
``resume_stats_only``, ``llm_none`` (an exhausted request returns None), ``judge_off``, ``qa_combined`` (one language
check over question + answer), ``zh_empty_name`` (a Latin run may be read as nothing), ``percent`` ("%" not spelled
back), ``untranslated`` (the English answer kept), ``voice_abort`` (an unspeakable voice text aborts the voices job),
``resume_no_arrow`` (a shard counted done without its Arrow file), ``option_reply`` ("Option X." back among the QE
replies), ``quotes_spaced`` (``source_text`` without the quote join), ``sqa_answer_unchecked``, ``gap_clamped`` (a
segment ending within ``USER_TAIL_S`` of its speech: the gap counted from its end, up to 0.15 s early),
``lead_ignored`` (the TTS's silence before its first word added to the gap), ``user_unchecked``, ``user_track`` (the
assistant track read back as the user's), ``merge_unfiltered`` (the cells merge the speech shards),
``no_transcript_dropped`` (an item without a transcript dropped as misaligned),
``apostrophe_both`` (every separated ’ joins both
words: "States’obligations", "po’di"), ``probe_lang_index`` (SFT's probe rows of a
language drawn with another language's index), ``groups_all`` (the pilot's ``"all"`` grouping not one job).

Setup venv from the setup root (or a worktree view), CPU, ~20 s:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/iwslt/check_iwslt_sft.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import tempfile

ROOT = os.path.abspath(__file__).rsplit("/recipe/", 1)[0]
sys.path[:0] = [f"{ROOT}/recipe/sisyphus", f"{ROOT}/recipe", f"{ROOT}/recipe"]

import numpy as np  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib, _launcher_readers, _loss_fixture
from _guardlib import patched, source_mutant  # noqa: E402

LANGS = ("de", "it", "zh")
SENT = {
    "en": "the committee approved the new budget for the next three years after a long debate",
    "de": "der Ausschuss hat den neuen Haushalt für die nächsten drei Jahre nach einer langen Debatte gebilligt",
    "it": "la commissione ha approvato il nuovo bilancio per i prossimi tre anni dopo un lungo dibattito",
    "zh": "委员会经过长时间辩论后批准了未来三年的新预算",
}


def _ogg(seconds: float = 1.0) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(np.arange(int(16000 * seconds)) / 10)).astype(np.float32), 16000, format="OGG")
    return buf.getvalue()


def _sqa_answer(k: int) -> str:
    """LibriSQA answers, some no answer: a question (k = 3 mod 8), one over 30 words (k = 6 mod 8)."""
    if k % 8 == 3:
        return f"Did the committee approve the budget {k}?"
    if k % 8 == 6:
        return "The committee approved the budget " + "and the plan " * 12 + f"{k}."
    return f"The committee approved the budget {k}."


def tiny_tables(tmp: str) -> dict:
    """Instruct-schema tables (``covost2`` en asr + st de/zh, ``europarl`` en asr + st de/it, ``librisqa`` sqa) of 40
    segments each, 1-20 s, saved as a DatasetDict with a ``train`` split; plus the LibriSQA join."""
    from datasets import Dataset, DatasetDict

    audio = {"bytes": _ogg(), "path": None}
    out = {}
    for name, langs in (("covost2", ("de", "zh")), ("europarl", ("de", "it"))):
        rows = []
        for k in range(40):
            base = f"{name}/seg{k}"
            dur = 1.0 + (k * 7) % 19
            rows.append(
                {
                    "id": f"{base}/asr-en",
                    "audio": audio,
                    "duration": dur,
                    "task": "asr",
                    "src_lang": "en",
                    "tgt_lang": "en",
                    "prompt": "",
                    "content": "",
                    # Europarl-ST writes quotation marks and apostrophes as tokens of their own
                    "text": f"{SENT['en']} {k}" if name == "covost2" else f"Europe ’ s {SENT['en']} {k}",
                }
            )
            rows.extend(
                {
                    "id": f"{base}/st-{lg}",
                    "audio": audio,
                    "duration": dur,
                    "task": "st",
                    "src_lang": "en",
                    "tgt_lang": lg,
                    "prompt": "",
                    "content": "",
                    "text": f"l ’ Unione {SENT[lg]} {k}" if lg == "it" else f"{SENT[lg]} {k}",
                }
                for lg in langs
            )
        out[name] = rows
    out["librisqa"] = [
        {
            "id": f"librisqaI/1-2-{k}#0/sqa-en",
            "audio": audio,
            "duration": 1.0 + (k * 5) % 19,
            "task": "sqa",
            "src_lang": "en",
            "tgt_lang": "en",
            "prompt": "",
            "content": f"What did the committee approve {k}?",
            "text": _sqa_answer(k),
        }
        for k in range(40)
    ]
    # a second question on every other recording (same audio)
    out["librisqa"] += [
        {
            "id": f"librisqaI/1-2-{k}#1/sqa-en",
            "audio": audio,
            "duration": 1.0 + (k * 5) % 19,
            "task": "sqa",
            "src_lang": "en",
            "tgt_lang": "en",
            "prompt": "",
            "content": f"What did the committee approve {k + 100}?",
            "text": f"The committee approved the budget {k}.",
        }
        for k in range(0, 40, 2)
    ]
    dirs = {}
    for name, rows in out.items():
        d = os.path.join(tmp, name)
        DatasetDict({"train": Dataset.from_list(rows)}).save_to_disk(d)
        dirs[name] = d
    join = [
        {"id": f"1-2-{k}#{q}", "text": f"the committee approved the budget {k} after a debate"}
        for k in range(40)
        for q in (0, 1)
    ]
    dirs["join"] = os.path.join(tmp, "join")
    DatasetDict({"train": Dataset.from_list(join)}).save_to_disk(dirs["join"])
    return dirs


def fake_llm(reqs):
    """Deterministic stand-in for Qwen3.5-4B: verify says yes (no for row numbers divisible by 5), translations into
    the asked language (Italian ones of row numbers divisible by 3 in English = wrong language), worse = the reference
    with two words (Chinese: characters) dropped (unchanged for row numbers ending in 7 or 4); German answers of row
    numbers 1 mod 4 left in English under a German question; the QE judge scores 4 (not worse) for references ending
    in 2, else 1."""
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S

    out = []
    for prompt, schema, *_ in reqs:
        if schema is S.QE_JUDGE_SCHEMA:
            ref = prompt.split("Reference: ")[1].split("\n")[0].strip()
            out.append(json.dumps({"errors": "x", "score": 4 if ref.rstrip("。.").endswith("2") else 1}))
        elif schema is S.VERIFY_SCHEMA:
            k = int(prompt.split("approve ")[1].split("?")[0])
            out.append(json.dumps({"verdict": "no" if k % 5 == 0 else "yes"}))
        elif schema is S.TRANSLATE_QA_SCHEMA:
            lang = next(lg for lg, n in S.LLM_LANG.items() if f"into {n}." in prompt)
            k = prompt.split("approve ")[1].split("?")[0]
            q = {"de": f"Was hat der Ausschuss genehmigt {k}? Die Frage ist das", "it": f"Che cosa ha approvato {k}? è "
                "la domanda",
                 "zh": f"委员会批准了什么{k}？"}[lang]  # fmt: skip
            a = {"de": f"Der Ausschuss hat den Haushalt {k} genehmigt.", "it": "La commissione ha approvato il "
                f"bilancio {k}.",
                 "zh": f"委员会批准了预算{k}。"}[lang]  # fmt: skip
            if lang == "it" and int(k) % 3 == 0:
                a = "The committee approved the budget and the plan for the year."
            if lang == "de" and int(k) % 4 == 1:
                q, a = f"Was hat der Ausschuss für den Haushalt und die Schulen beschlossen {k}?", "The budget."
            out.append(json.dumps({"question": q, "answer": a}))
        else:
            ref = prompt.split("Correct translation: ")[1].strip()
            if ref.endswith(("7", "4")):
                worse = ref
            elif "委" in ref:
                worse = ref[2:]
            else:
                worse = " ".join(ref.split()[2:])
            out.append(json.dumps({"error": "x", "worse": worse}))
    return out


def check_qe_reply():
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S
    from speech_llm.full_duplex.common.tasks.iwslt import tasks as it

    for x in "AB":
        for t in S.QE_REPLIES:
            got = it.qe_choice_speech(t.format(x=x))
            assert got == x, f"qe_reply: {t.format(x=x)!r} parsed as {got}"
        r = S.qe_reply(x, random.Random(0), bracket_share=1.0)
        assert it.qe_choice_text(r["text"]) == x and it.qe_choice_speech(r["spoken"]) == x, r
        assert len(r["words"]) == len(r["spoken"].split()), r
    for lang in LANGS:  # the SFT QE wordings ask for the spoken answer, never the bracket form
        ws = S.cell_wordings("qe", lang, {})
        assert sorted(ws) == sorted({f"{lang}:en", f"{lang}:{lang}"}), ws
        for w in (x for v in ws.values() for x in v):
            assert "[ANSWER" not in w and "A" in w and "B" in w and "{a}" in w and "{b}" in w, w
    print("[qe_reply] ok")


def _cols(dirs):
    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J

    return {k: J.load_columns(dirs[k]) for k in ("covost2", "europarl", "librisqa")}


def check_rl_probe(dirs):
    from types import SimpleNamespace

    from speech_llm.full_duplex.moshi_family.rl.data.iwslt_source import IwsltItemSource
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S
    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J
    from speech_llm.full_duplex.common.rl_spec.iwslt import iwslt_if_tasks
    from speech_llm.full_duplex.common.rl_spec.policy import RL2_POLICY_LATEST

    rp = J.RL_PROBE
    cols = _cols(dirs)
    # both probe splits (row: the finished Haru arm; recording: RL2_POLICY_2026_12_07) hold out the same probe rows
    for task, names, by_rec in [(t, n, b) for t, n in rp["tables"].items() for b in (False, True)]:
        spec = SimpleNamespace(task=task, datasets=[dirs[n] for n in names], split="train",
                               tgt_langs=tuple(rp["langs"][task]), n_probe=rp["n_probe"], seed=rp["seed"],
                               min_audio_s=rp["min_s"], max_audio_s=rp["max_s"], instructions={},
                               probe_by_recording=by_rec, clean_references=False, anchors=None)  # fmt: skip
        src = IwsltItemSource(spec, sr=16000, log=lambda *a: None)
        want = {r for lang in spec.tgt_langs for r in src.probe[lang]}
        got = S.rl_probe_rows([cols[n] for n in names], task, spec.tgt_langs, n_probe=rp["n_probe"], seed=rp["seed"],
                              min_s=rp["min_s"], max_s=rp["max_s"])  # fmt: skip
        # qe: the source drops undamageable rows after the split; ours holds the whole split out
        assert (want <= got if task == "qe" else want == got) and len(got) == rp["n_probe"] * len(spec.tgt_langs), (
            task, sorted(want), sorted(got))  # fmt: skip
    # the one probe split both sides call is pinned: 20 rows, the second language, 4 probe rows, seed 0 (the RL arm's
    # split: ``np.random.default_rng([seed, 11, language index])``); a moved split would put RL probe items into SFT
    from speech_llm.full_duplex.common.tasks.iwslt import tasks as it

    rows = [(0, j) for j in range(20)]
    probe, train = it.probe_rows(rows, 1, n_probe=4, seed=0)
    assert [j for _, j in probe] == [17, 19, 0, 10] and len(train) == 16 and not set(probe) & set(train), probe
    data = {"asr": ("c", "e"), "s2tt": ("c", "e"), "sqa": ("l",), "qe": ("c", "e")}
    words = {"asr": {"en": ("x",)}, "s2tt": {f"{lg}:en": ("x",) for lg in LANGS}, "sqa": {"en": ("x",)},
             "qe": {f"{lg}:en": ("{a}{b}",) for lg in LANGS}}  # fmt: skip
    for t in iwslt_if_tasks(data, words, policy=RL2_POLICY_LATEST):
        s = t.source
        task = s.task
        assert (s.n_probe, s.seed, s.min_audio_s, s.max_audio_s) == (
            rp["n_probe"],
            rp["seed"],
            rp["min_s"],
            rp["max_s"],
        ), (task, s)
        assert list(s.tgt_langs) == rp["langs"][task] and len(s.datasets) == len(rp["tables"][task]), (task, s)
    print("[rl_probe] ok")


def build(dirs, shards, cols=None):
    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl.track_rl_iwslt import iwslt_instructions

    cfg = {"seed": 0, "wordings": iwslt_instructions(), "rl_probe": J.RL_PROBE, "shards": shards,
           "qe_bracket_share": 0.3}  # fmt: skip
    return J.build_items(cfg, cols or _cols(dirs), J.librisqa_transcripts(dirs["join"]), fake_llm)


def check_items(dirs):
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S
    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J
    from speech_llm.full_duplex.common.tasks.iwslt import tasks as it

    cols = _cols(dirs)
    shards = [{"task": t, "lang": lg, "shard": 0, "start": 0, "n": 12} for t, lg in S.CELLS]
    items, stats = build(dirs, shards, cols)
    rp = J.RL_PROBE
    probe = set()
    for task, names in rp["tables"].items():
        tabs = [cols[n] for n in names]
        for k, j in S.rl_probe_rows(tabs, task, tuple(rp["langs"][task]), n_probe=rp["n_probe"], seed=rp["seed"],
                                    min_s=rp["min_s"], max_s=rp["max_s"]):  # fmt: skip
            probe.add(S.segment_key(tabs[k]["id"][j]))
    # LibriSQA: every question on a probed recording (the recording = the id before "#") is excluded
    lq = cols["librisqa"]["id"]
    rec = {
        lq[j].split("#")[0]
        for _, j in S.rl_probe_rows(
            [cols["librisqa"]],
            "sqa",
            ("en",),
            n_probe=rp["n_probe"],
            seed=rp["seed"],
            min_s=rp["min_s"],
            max_s=rp["max_s"],
        )
    }
    sibs = [i for i in lq if i.split("#")[0] in rec and i.split("#")[1].startswith("1")]
    assert sibs, "items: no probed recording has a second question (the tables test nothing)"
    got = J.probe_segments(cols, rp)
    for i in sibs:
        assert S.segment_key(i) in got, f"items: {i} shares a probed recording but is not excluded"
    from speech_llm.full_duplex.moshi_family.corpora.sft_dialogue_corpus import heldout

    drops, joined = {}, 0
    for sh, its, st in zip(shards, items, stats["shards"]):
        task, lang = sh["task"], sh["lang"]
        for k, v in st["drops"].items():
            drops[(task, lang, k)] = v
        assert its, (task, lang, st)
        for x in its:
            seg = S.segment_key(x["row_id"])
            assert seg not in probe, f"items: {x['id']} uses RL probe recording {x['row_id']}"
            assert heldout(x["id"], S.HELDOUT_EVERY) == S.heldout_id(f"segment:{seg}"), (
                f"items: {x['id']} not on its recording's held-out side")  # fmt: skip
            if task in ("asr", "s2tt") and lang != "zh":
                rp_ = x["reply"]
                assert not any(c.isdigit() for c in rp_["spoken"]) and any(c.isdigit() for c in rp_["text"]), rp_
                assert sum(rp_["groups"]) == len(rp_["spoken"].split()), rp_
            rl = S.reply_lang(task, lang)
            assert x["reply_lang"] == rl and S.lang_ok(x["reply"]["text"] if task != "qe" else "the", rl), x
            if task == "sqa":
                q = x["meta"]["question_en"] if lang == "en" else x["meta"]["question"]
                assert x["system_prompt"].endswith(q), (x["system_prompt"], q)
            if task == "qe":
                m = x["meta"]
                assert (
                    m[m["answer"].lower()] == m["reference"] and m[{"A": "b", "B": "a"}[m["answer"]]] == m["worse"]
                ), m
                assert m["a"] in x["system_prompt"] and m["b"] in x["system_prompt"], x["system_prompt"]
                spoken = it.qe_choice_speech(x["reply"]["spoken"])
                text = it.qe_choice_text(x["reply"]["text"]) or it.qe_choice_speech(x["reply"]["text"])
                assert spoken == text == m["answer"], x["reply"]
                assert m["judge"] <= S.QE_WORSE_MAX_SCORE, m
            if task == "qe":
                assert not x["reply"]["spoken"].startswith("Option"), f"items: QE reply {x['reply']['spoken']!r}"
            if task == "sqa":
                a = x["meta"]["answer_en"]
                assert not a.endswith("?") and len(a.split()) <= 30, f"items: SQA answer {a!r} kept"
            texts = [x["user_text"], x["reply"]["text"], x["meta"].get("reference", "")]
            assert not any(re.search(r"(^| )[‘’“”‚„]( |$)", t) for t in texts), f"items: a quote token in {texts}"
            joined += sum(("l’Unione" in t) + ("Europe’s" in t) for t in texts)
        if task == "qe":
            assert {x["meta"]["answer"] for x in its} == {"A", "B"}, (lang, [x["meta"]["answer"] for x in its])
    assert joined, "items: no Europarl text with a joined quote (the tables test nothing)"
    for why in ("answer_question", "answer_long"):
        assert any(k[0] == "sqa" and k[2] == why for k in drops), f"items: no SQA drop {why}: {drops}"
    assert drops.get(("sqa", "it", "translate_lang")), f"items: an English 'Italian' answer was kept: {drops}"
    assert drops.get(("sqa", "en", "verify")), f"items: an answer the check refused was kept: {drops}"
    assert any(k[2] == "worse_unchanged" for k in drops), f"items: an unchanged worse translation was kept: {drops}"
    assert any(k[2] == "qe_not_worse" for k in drops), f"items: a pair judged not worse was kept: {drops}"
    assert drops.get(("sqa", "de", "translate_lang")), f"items: an English answer under a German question: {drops}"
    # shard 1 built alone == shard 1 built with shard 0
    alone, _ = build(dirs, [{"task": "qe", "lang": "de", "shard": 1, "start": 12, "n": 6}], cols)
    both, _ = build(dirs, [{"task": "qe", "lang": "de", "shard": 0, "start": 0, "n": 12},
                           {"task": "qe", "lang": "de", "shard": 1, "start": 12, "n": 6}], cols)  # fmt: skip
    assert alone[0] == both[1], "items: a shard depends on its group"
    print(f"[items] ok ({sum(map(len, items))} items, drops {sorted(drops.items())[:6]})")


def check_assemble():
    import speech_llm.full_duplex.data.seamless_text as ST

    from speech_llm.full_duplex.moshi_family.corpora.sft_dialogue_corpus import assistant_words, decode_tracks
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S
    from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W
    from speech_llm.full_duplex.common.tasks.iwslt import tasks as it

    sr = W.SR_TTS
    wav = np.zeros(int(1.6 * sr), np.float32)
    wav[int(0.3 * sr) : int(1.3 * sr)] = 0.2 * np.sin(np.arange(int(1.0 * sr)) / 7)
    chars = list("▁Answer▁A.")
    # "Answer" 0.3-0.9 s, "A." 1.0-1.3 s; spaces in the gaps
    spans = [(0.25, 0.3)] + [(0.3 + 0.1 * i, 0.4 + 0.1 * i) for i in range(6)] + [(0.9, 1.0), (1.0, 1.2), (1.2, 1.3)]
    reply = {"wav": wav, "chars": chars, "spans": spans, "text": ST.spoken_text(chars)}
    user = np.zeros(int(3.0 * W.SR_OUT), np.float32)
    user[: int(2.0 * W.SR_OUT)] = 0.1 * np.sin(np.arange(int(2.0 * W.SR_OUT)) / 5)
    base = {
        "id": "iwslt_qe_de_000_0",
        "cell": "qe_de",
        "task": "qe",
        "lang": "de",
        "reply_lang": "en",
        "source": "covost2",
        "row": 0,
        "row_id": "covost2/x/st-de",
        "duration": 3.0,
        "user_text": "hello there",
        "gap_s": 0.5,
        "instruction_lang": "en",
        "system_prompt": "Which is better? A: x B: y",
        "meta": {},
    }
    for form in ("spoken", "bracket"):
        r = S.qe_reply("A", random.Random(0), bracket_share=1.0 if form == "bracket" else 0.0)
        r = {**r, "spoken": "Answer A.", "text": r["text"] if form == "bracket" else "Answer A."}
        row = W.assemble({**base, "reply": r}, user, reply, "en/assistant/seamless/seamless_spk001.wav", "answer a",
                         0.0, 1)  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:  # the shard as the worker writes it, read back as the reader does
            from datasets import Dataset, load_from_disk

            Dataset.from_list([row], features=W._features()).save_to_disk(tmp)
            t = load_from_disk(tmp).data.table
            row = {c: t.column(c)[0].as_py() for c in t.column_names}
        tracks, tsr = decode_tracks(row)
        assert tsr == W.SR_OUT and len(tracks["user"]) == len(tracks["assistant"])
        a = tracks["assistant"]
        voiced = np.flatnonzero(np.abs(a) > 1e-3) / tsr
        words = assistant_words(row)
        assert len(words) == 2, words
        for w, (s0, e0), _ in words:
            assert voiced[0] - 0.02 <= s0 < e0 <= voiced[-1] + 0.02, (form, w, s0, e0, voiced[0], voiced[-1])
        assert words[0][1][0] >= 2.0 + 0.5 - 0.01, ("reply before the user's end + gap", words)
        text = "".join(w for w, _, _ in words)
        if form == "bracket":
            assert it.qe_choice_text(text) == "A" and row["segments"]["text"][1] == "[ANSWER: A]", text
        else:
            assert it.qe_choice_speech(text) == "A", text
    # the reply's first word USER_TAIL_S + the gap after the user's speech end: a segment with silence after its
    # speech and one cut right at its end (the old timeline clamped to it), the reply's first word 0.3 s into its audio
    for user_s in (3.0, 2.0):
        r = {**S.qe_reply("A", random.Random(0)), "spoken": "Answer A.", "text": "Answer A."}
        row = W.assemble({**base, "reply": r, "duration": user_s}, user[: int(user_s * W.SR_OUT)], reply,
                         "en/assistant/seamless/seamless_spk001.wav", "answer a", 0.0, 1)  # fmt: skip
        got = row["turns"]["start_time"][1] - row["turns"]["end_time"][0]
        assert abs(got - (S.USER_TAIL_S + base["gap_s"])) < 0.002, (
            f"assemble: reply {got:.3f} s after the user's speech end, drawn {S.USER_TAIL_S + base['gap_s']}"
        )
    zh = S.words_from_chars(list("▁委员会,AI批准。"), [(i * 0.1, i * 0.1 + 0.1) for i in range(10)], "zh")
    assert [w["text"] for w in zh] == ["委", "员", "会", "AI", "批", "准"], zh
    print("[assemble] ok")


def check_cer():
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S

    assert S.cer("Mr. President, I know.", "Mr President I know", "en") == 0.0
    assert S.cer("", "abc", "en") == 1.0 and S.cer("xxxxxxxxxx", "ab", "en") == 1.0
    assert abs(S.cer("委员会批准", "委员会批准了", "zh") - 1 / 6) < 1e-9
    assert S.cer("他们叫沃尔特和詹姆斯", "他们叫Walter和James", "zh") == 0.0  # transliterated names free in place
    assert S.cer("委员会今天在会议上没有批准沃尔特", "委员会今天在会议上批准AI", "zh") > 0.1, (
        "cer: an added negation is free"
    )
    assert S.cer("她喜欢", "她喜欢AI", "zh") > 0, "cer: a name left out is free"
    assert S.cer("Mr. Smith", "Mister Smith", "en") == 0.0, "cer: titles"
    # Europarl-ST's separated apostrophes and quotation marks, per language; CoVoST2 text untouched
    for lang, raw, want in [("it", "l ’ Unione", "l’Unione"), ("it", "dell ’ Europa", "dell’Europa"),
                            ("it", "un po ’ di tempo", "un po’ di tempo"), ("it", "E ’ vero", "E’ vero"),
                            ("en", "Europe ’ s", "Europe’s"), ("en", "the Member States ’ obligations",
                                                              "the Member States’ obligations"),
                            ("en", "the ‘ suspected ’ cases", "the ‘suspected’ cases"), ("en", "is ‘ done ’.",
                                                                                      "is ‘done’."),
                            ("de", "eine „ Grenze “ zu ziehen", "eine „Grenze“ zu ziehen"),
                            ("de", "eine ‚ Grenze ‘ zu", "eine ‚Grenze‘ zu")]:  # fmt: skip
        got = S.source_text(raw, "europarl", lang)
        assert got == want, f"source_text: {raw!r} -> {got!r}, want {want!r}"
    assert S.source_text("Let ’ em", "covost2", "en") == "Let ’ em", "source_text: CoVoST2 text changed"
    print("[cer] ok")


def check_cell_order():
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S

    rows = {("t", "asr", "en"): [5, 6, 7]}
    got = S.cell_order(("asr", "en"), {("t", "asr", "en"): 1.0}, rows, 0, 0, 3)
    assert sorted(j for _, j in got) == [5, 6, 7], got
    try:
        S.cell_order(("asr", "en"), {("t", "asr", "en"): 1.0}, rows, 0, 0, 4)
    except RuntimeError:
        pass
    except Exception as e:
        raise AssertionError(f"cell_order: {e!r}") from e
    else:
        raise AssertionError("cell_order: a used-up source cycled (the same row twice in a cell)")
    print("[cell_order] ok")


def check_speech():
    from num2words import num2words

    from speech_llm.full_duplex.common.tasks.iwslt import sft as S
    from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W

    qe = {"task": "qe", "reply_lang": "en", "meta": {"answer": "A"},
          "reply": {"spoken": "The answer is A.", "numbers": {}}}  # fmt: skip
    assert S.readback_err("The answer is A.", qe) == 0.0
    assert S.readback_err("The answer is B.", qe) == 1.0, "speech: the opposite QE letter passes"
    # numbers: spelled for the speech, written in the text stream, read back as digits or words
    f = S.spoken_form("Mrs. Rossi paid 1,850 euros in 1980.", "en", num2words)
    assert f["text"] == "Mrs. Rossi paid 1,850 euros in 1980." and not any(c.isdigit() for c in f["spoken"]), f
    item = {"task": "asr", "reply_lang": "en", "meta": {}, "reply": f}
    assert S.readback_err("Missus Rossi paid 1850 euros in 1980.", item) < 0.02, S.readback_err(
        "Missus Rossi paid 1850 euros in 1980.", item
    )
    assert S.readback_err(f["spoken"].replace("Mrs.", "Mrs"), item) == 0.0
    spoken = [{"text": w, "start": float(k), "end": k + 0.5} for k, w in enumerate(f["spoken"].split())]
    m = S.map_words(spoken, f["words"], f["groups"])
    assert [w["text"] for w in m] == f["words"] and m[3]["start"] == 3.0 and m[3]["end"] < m[4]["start"], m
    assert S.map_words(spoken[:-1], f["words"], f["groups"]) is None
    assert S.spoken_form("Il 3,5 per cento", "it", num2words)["words"] is None  # decimals stay written
    pc = {"task": "asr", "reply_lang": "en", "meta": {}, "reply": S.spoken_form("Prices rose 20%.", "en", num2words)}
    assert S.readback_err("Prices rose 20%.", pc) == 0.0 and S.readback_err("Prices rose 20 percent.", pc) == 0.0, pc
    assert S.readback_err("Prices rose 20.", pc) > 0.1, "speech: a percent left out is free"
    qa, why = S.check_translated_qa({"question": "Wann kommt er an?", "answer": "Tomorrow."}, "When does he arrive?",
                                    "Tomorrow.", "de")  # fmt: skip
    assert qa is None, f"speech: an untranslated English answer kept ({why})"

    class Tok:  # a SentencePiece stand-in: one id per word, 0 = unknown
        unk_token_id = 0
        vocab = ("<unk>", "Call", "now.", "你好")

        def __call__(self, text, **_):
            from types import SimpleNamespace

            return SimpleNamespace(input_ids=[self.vocab.index(w) if w in self.vocab else 0 for w in text.split()])

        def decode(self, ids):
            return " ".join(self.vocab[i] for i in ids)

    sp = object.__new__(W.SeamlessSpeech)
    sp.tok, sp.unk = Tok(), 0
    assert sp.targets("Call \U00010348 now.", "en") == [], "speech: a name lost as an unknown token is spoken"
    assert sp.targets("你好 。", "zh") == [3], "speech: punctuation lost as an unknown token refused"
    print("[speech] ok")


def check_voices():
    import speech_llm.full_duplex.moshi_family.rl.asr.seamless_asr as sa

    from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W

    class Tts:
        mismatch = 0

        def __init__(self, *a, **k):
            pass

        def targets(self, text, lang):
            return [] if "\U00010348" in text else [1]

        def speak(self, texts, lang, spk):
            if any("\U00010348" in t for t in texts):
                raise ValueError("nothing to speak")
            return [{"wav": np.full(int(5 * W.SR_TTS), 0.1, np.float32), "chars": list(t), "spans": [], "text": t}
                    for t in texts]  # fmt: skip

    class Asr:
        def __init__(self, *a, **k):
            pass

        def transcribe_many(self, wavs, sr, langs):
            return ["hello there"] * len(wavs)

    with tempfile.TemporaryDirectory() as tmp:
        cfg = {
            "out": tmp,
            "index": f"{tmp}/index.json",
            "stats": f"{tmp}/stats.json",
            "max_err": 0.1,
            "min_s": 3.0,
            "max_s": 20.0,
            "texts": {"en": [[1, "hello there"], [2, "hello \U00010348"], [3, "hello there"]]},
        }
        with patched(W, "SeamlessSpeech", Tts), patched(sa, "SeamlessAsr", Asr):
            try:
                W.run_voices(cfg)
            except ValueError as e:
                raise AssertionError(f"voices: one unspeakable text aborts the job ({e})") from e
        with open(cfg["index"]) as f:
            assert json.load(f)["en"] == ["seamless_spk001", "seamless_spk003"]
    print("[voices] ok")


def check_empty():
    import speech_llm.full_duplex.moshi_family.rl.asr.seamless_asr as sa
    from datasets import load_from_disk

    from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W

    class Dummy:
        mismatch = 0

        def __init__(self, *a, **k):
            pass

    with tempfile.TemporaryDirectory() as tmp:
        items = os.path.join(tmp, "items.jsonl")
        with open(items, "w") as f:
            f.write(json.dumps({"id": "x"}) + "\n")
        with open(os.path.join(tmp, "voices.json"), "w") as f:
            json.dump({}, f)
        part = {"items": items, "out_hf": os.path.join(tmp, "hf"), "stats": os.path.join(tmp, "stats.json")}
        cfg = {"datasets": {}, "voices_index": os.path.join(tmp, "voices.json"), "parts": [part], "seed": 0}
        with patched(W, "SeamlessSpeech", Dummy), patched(W, "Tables", Dummy), patched(sa, "SeamlessAsr", Dummy), \
                patched(W, "speak_items", lambda *a: {}):  # fmt: skip
            W.run_speak(cfg)
            assert os.path.exists(os.path.join(part["out_hf"], "dataset_info.json")), "empty: no dataset written"
            assert len(load_from_disk(part["out_hf"])) == 0
            hf2 = os.path.join(tmp, "hf2")
            W.run_speak({**cfg, "parts": [{**part, "out_hf": hf2}]})  # stats there, dataset not: redone
            assert os.path.exists(os.path.join(hf2, "dataset_info.json")), "empty: a part with stats only skipped"
            for f in os.listdir(hf2):  # the Arrow file gone, state + info left: redone
                if f.endswith(".arrow"):
                    os.remove(os.path.join(hf2, f))
            W.run_speak({**cfg, "parts": [{**part, "out_hf": hf2}]})
            assert any(f.endswith(".arrow") for f in os.listdir(hf2)), "empty: a part without its Arrow file skipped"
    print("[empty] ok")


def check_llm():
    import openai

    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J

    class Down:
        def __init__(self, **_):
            from types import SimpleNamespace

            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **_):
            raise ConnectionError("server down")

    with patched(openai, "OpenAI", Down), patched(J.time, "sleep", lambda s: None):
        try:
            got = J.vllm_llm("http://x", "m", workers=2)([("p", {"type": "object"})])
        except RuntimeError:
            got = "raised"
    assert got == "raised", f"llm: an exhausted request came back as {got!r}"
    print("[llm] ok")


def _spoken_row(rid: str, user_text: str, reply_text: str, heard: str) -> dict:
    """A corpus row as the speech job writes it (``assemble``): 2 s of user speech, a 1 s reply."""
    from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W

    wav = np.zeros(int(1.2 * W.SR_TTS), np.float32)
    wav[int(0.1 * W.SR_TTS) : int(1.1 * W.SR_TTS)] = 0.2 * np.sin(np.arange(int(1.0 * W.SR_TTS)) / 7)
    chars = list("▁" + reply_text.replace(" ", "▁"))
    spans = [(0.1 + 0.9 * i / len(chars), 0.1 + 0.9 * (i + 1) / len(chars)) for i in range(len(chars))]
    reply = {"wav": wav, "chars": chars, "spans": spans, "text": reply_text}
    user = 0.1 * np.sin(np.arange(int(2.0 * W.SR_OUT)) / 5).astype(np.float32)
    item = {"id": rid, "cell": "s2tt_it", "task": "s2tt", "lang": "it", "reply_lang": "it", "source": "europarl",
            "row": 0, "row_id": f"europarl/{rid}/st-it", "duration": 2.0, "user_text": user_text, "gap_s": 0.5,
            "instruction_lang": "en", "system_prompt": "Translate.", "meta": {},
            "reply": {"spoken": reply_text, "text": reply_text, "words": None, "groups": None,
                      "numbers": {}}}  # fmt: skip
    return W.assemble(item, user, reply, "it/assistant/seamless/seamless_spk001.wav", heard, 0.0, 1)


def check_filter():
    """``IwsltSftFilter.run`` on two shards, its Seamless ASR (``run_user_asr``, in process) faked: the user track up
    to the segment's length says ``said`` (anything else is heard as noise)."""
    import speech_llm.full_duplex.moshi_family.rl.asr.seamless_asr as sa
    from datasets import Dataset, load_from_disk
    from sisyphus import tk

    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J
    from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W

    said = "the committee approved the budget"

    class Asr:
        def __init__(self, *a, **k):
            pass

        def transcribe_many(self, wavs, sr, batch_size=16, langs=None):
            # the user's speech starts at 0 and the segment is 2 s; the assistant track starts silent
            return [said if len(w) <= 2 * sr + 1 and np.abs(w[: sr // 10]).max() > 0.01 else "mm" for w in wavs]

    def worker(python, script, args, log_label=""):
        with open(args[1]) as f:
            W.run_user_asr(json.load(f))

    rows = [_spoken_row("keep", said, "Answer A.", "answer a"),
            _spoken_row("keep2", said, "Gli articoli 4, paragrafo 1, e 2.", "Gli articoli 4 e 2."),
            _spoken_row("misaligned", "the fishing boats left at dawn", "Answer B.", "answer b"),
            _spoken_row("untranscribed", "", "Answer A.", "answer a")]  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        shards = []
        for k, part in enumerate((rows[:2], rows[2:3], rows[3:])):
            shards.append(os.path.join(tmp, f"speak_{k}"))
            Dataset.from_list(part, features=W._features()).save_to_disk(shards[-1])
        job = J.IwsltSftFilter(venv_python=tk.Path("/x/python"), shards=[tk.Path(d) for d in shards],
                               user_max_cer=J.FILTER["user_max_cer"])  # fmt: skip
        job.out_hfs = [tk.Path(os.path.join(tmp, f"hf_{k}")) for k in range(3)]
        job.out_stats_parts = [tk.Path(os.path.join(tmp, f"stats_{k}.json")) for k in range(3)]
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            with patched(sa, "SeamlessAsr", Asr), patched(J, "run_worker_script", worker):
                job.run()
        finally:
            os.chdir(cwd)
        kept = [load_from_disk(h.get())["id"] for h in job.out_hfs]
        stats = []
        for p in job.out_stats_parts:
            with open(p.get()) as f:
                stats.append(json.load(f))
    assert kept == [["keep", "keep2"], [], ["untranscribed"]], f"filter: kept {kept}"
    assert [st["drops"] for st in stats] == [{}, {"user_audio": 1}, {}], stats
    assert stats[2]["no_transcript"] == 1, f"filter: an item without a transcript not counted: {stats[2]}"
    print("[filter] ok")


def check_build(dirs):
    """The cells merge the filtered shards (``build_iwslt_sft``)."""
    from sisyphus import tk

    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl.track_rl_iwslt import iwslt_instructions

    c = J.build_iwslt_sft(datasets={k: tk.Path(dirs[k]) for k in ("covost2", "europarl", "librisqa")},
                          librisqa_join=tk.Path(dirs["join"]), wordings=iwslt_instructions(),
                          venv_python=tk.Path("/x/python"), cell_items=4, shard_items=2, group="all",
                          job_hours={"items": 1, "speak": 1, "filter": 1})  # fmt: skip
    for cell, path in c.cells.items():
        filtered = {p for s in c.shards[cell] for p in s["filter"].out_hfs}
        merged = set(path.creator.shard_paths)
        assert merged and merged <= filtered, f"build: {cell} merges unfiltered shards"
    print("[build] ok")


def check_groups():
    from i6_experiments.users.dorian_koch.speech_llm.sft_pipeline import job_groups

    sh = [("asr", "en", 0), ("qe", "de", 0), ("qe", "de", 1)]
    assert job_groups(sh, "all") == [sh], "groups: 'all' is not one job"
    assert job_groups(sh, "cell", 2) == [[sh[0]], [sh[1], sh[2]]], "groups: 'cell' mixes cells or splits a group"
    print("[groups] ok")


def run_all(dirs):
    check_qe_reply()
    check_groups()
    check_rl_probe(dirs)
    check_items(dirs)
    check_assemble()
    check_cer()
    check_cell_order()
    check_speech()
    check_voices()
    check_empty()
    check_llm()
    check_filter()
    check_build(dirs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["qe_template", "probe_seed", "no_exclude", "pair_letter", "words_unshifted",
                                         "probe_by_question", "id_split", "cycle", "zh_free_insert", "no_titles",
                                         "no_respell", "qe_letter", "unk_dropped", "empty_bare", "resume_stats_only",
                                         "llm_none", "judge_off", "qa_combined", "zh_empty_name", "percent",
                                         "untranslated", "voice_abort", "resume_no_arrow", "option_reply",
                                         "quotes_spaced", "sqa_answer_unchecked", "gap_clamped", "lead_ignored",
                                         "user_unchecked", "user_track", "merge_unfiltered",
                                         "no_transcript_dropped", "apostrophe_both", "probe_lang_index",
                                         "groups_all"])  # fmt: skip
    args = ap.parse_args()
    from speech_llm.full_duplex.common.tasks.iwslt import sft as S
    from speech_llm.full_duplex.common.tasks.iwslt import sft_jobs as J
    from speech_llm.full_duplex.common.tasks.iwslt import sft_speak as W
    from speech_llm.full_duplex.common.tasks.iwslt import tasks as it
    from i6_experiments.users.dorian_koch.speech_llm import sft_pipeline as sp
    import speech_llm.full_duplex.data.seamless_text as ST

    with tempfile.TemporaryDirectory() as tmp:
        dirs = tiny_tables(tmp)
        if args.mutant is None:
            run_all(dirs)
            print("check_iwslt_sft: PASS")
            return
        mut = {
            "qe_template": lambda: patched(S, "QE_REPLIES", (*S.QE_REPLIES, "Translation {x} wins.")),
            "probe_seed": lambda: source_mutant(
                it, "probe_rows", "[int(seed), 11, int(lang_index)]", "[int(seed) + 1, 11, int(lang_index)]"
            ),
            "probe_lang_index": lambda: source_mutant(
                S, "rl_probe_rows", "it.probe_rows(rows[lang], li,", "it.probe_rows(rows[lang], 0,"
            ),
            "groups_all": lambda: source_mutant(
                sp, "job_groups", '"all": "all"', '"all": (sc, lg, k)'
            ),
            "no_exclude": lambda: source_mutant(
                J, "probe_segments", 'out.add(S.segment_key(tabs[k]["id"][j]))', "pass"
            ),
            "probe_by_question": lambda: source_mutant(
                S, "segment_key", 're.sub(r"#\\d+$", "", base_id(row_id))', "base_id(row_id)"
            ),
            "id_split": lambda: patched(S, "item_id", lambda base, segment, every=25: base),
            "cycle": lambda: source_mutant(S, "cell_order", "if used[s] >= len(rows[s]):", "if False:"),
            "zh_free_insert": lambda: source_mutant(S, "_zh_errors", "cur[i - 1] + 1,", "cur[i - 1] + 0,"),
            "no_titles": lambda: source_mutant(S, "norm_chars", 'if lang == "en":', "if False:"),
            "no_respell": lambda: source_mutant(S, "cer", "hyp = respell_numbers(hyp, numbers or {})", "pass"),
            "qe_letter": lambda: source_mutant(S, "readback_err", '!= item["meta"]["answer"]', '== "never"'),
            "unk_dropped": lambda: source_mutant(
                ST, "tokens_lost", "return keep(text) != keep(decoded)", "return False"
            ),
            "empty_bare": lambda: source_mutant(
                W,
                "run_speak",
                'ds.save_to_disk(part["out_hf"], **({} if rows else {"num_shards": 1}))',
                'ds.save_to_disk(part["out_hf"]) if rows else os.makedirs(part["out_hf"], exist_ok=True)',
            ),
            "resume_stats_only": lambda: source_mutant(W, "run_speak", ' and shard_loads(part["out_hf"])', ""),
            "resume_no_arrow": lambda: source_mutant(
                W,
                "shard_loads",
                "load_from_disk(path)",
                'assert os.path.exists(os.path.join(path, "dataset_info.json"))',
            ),
            "zh_empty_name": lambda: source_mutant(
                S, "_zh_errors", "for k in range(1, min(i, wmax) + 1)", "for k in range(0, min(i, wmax) + 1)"
            ),
            "percent": lambda: source_mutant(
                S,
                "respell_numbers",
                """return out.replace("%", f" {numbers['%']}") if "%" in numbers else out""",
                "return out",
            ),
            "untranslated": lambda: source_mutant(
                S, "check_translated_qa", "if squash(a) == squash(src_a):", "if False:"
            ),
            "voice_abort": lambda: source_mutant(W, "run_voices", " if tts.targets(text, lang) else None", ""),
            "llm_none": lambda: source_mutant(
                J, "vllm_llm", 'raise RuntimeError(f"vLLM request failed 3 times: {err!r}")', "return None"
            ),
            "judge_off": lambda: source_mutant(S, "check_judged_worse", "score <= QE_WORSE_MAX_SCORE", "score <= 4"),
            "qa_combined": lambda: source_mutant(
                S,
                "check_translated_qa",
                "if not (lang_ok(q, lang) and lang_ok(a, lang)):",
                'if not lang_ok(f"{q} {a}", lang):',
            ),
            "pair_letter": lambda: source_mutant(
                J, "_finish", 'pair, letter = ((ref, bad), "A")', 'pair, letter = ((ref, bad), "B")'
            ),
            "words_unshifted": lambda: source_mutant(
                W, "assemble", 'w_start = [round(t0 + w["start"], 3)', 'w_start = [round(w["start"], 3)'
            ),
            "option_reply": lambda: patched(S, "QE_REPLIES", (*S.QE_REPLIES, "Option {x}.")),
            "quotes_spaced": lambda: source_mutant(
                S, "source_text", 'return rejoin_quotes(t, lang) if source == "europarl" else t', "return t"
            ),
            "sqa_answer_unchecked": lambda: source_mutant(
                J, "_draft", 'item["drop"] = S.check_sqa_answer(ref)', 'item["drop"] = None'
            ),
            # the worker imports the module as iwslt.sft: its own module object (W.S)
            "gap_clamped": lambda: source_mutant(
                W.S,
                "timeline",
                "start = round(user_end_s + USER_TAIL_S + gap_s - lead_s, 3)",
                "start = round(min(user_len_s, user_end_s + USER_TAIL_S) + gap_s - lead_s, 3)",
            ),
            "lead_ignored": lambda: source_mutant(W.S, "timeline", "+ gap_s - lead_s, 3)", "+ gap_s, 3)"),
            "user_unchecked": lambda: source_mutant(
                J, "filter_shard", "kept = user_cer is None or user_cer <= user_max_cer", "kept = True"
            ),
            "user_track": lambda: source_mutant(
                W, "run_user_asr", 'a["speaker"].index("user")', 'a["speaker"].index("assistant")'
            ),
            "apostrophe_both": lambda: source_mutant(
                S,
                "rejoin_quotes",
                'apostrophe = "letter" if italian else ("" if lang == "it" else "clitic")',
                'apostrophe = "letter"',
            ),
            "no_transcript_dropped": lambda: source_mutant(
                J, "filter_shard", "if user_text.strip() else None", "if True else None"
            ),
            "merge_unfiltered": lambda: source_mutant(
                J, "build_iwslt_sft", 'j["filter"].out_hfs[j["part"]]', 'j["speak"].out_hfs[j["part"]]'
            ),
        }[args.mutant]
        with mut():
            try:
                run_all(dirs)
            except AssertionError as e:
                raise SystemExit(f"mutant {args.mutant}: caught ({str(e)[:160]})") from e  # nonzero: it fails
        print(f"mutant {args.mutant}: NOT caught")


if __name__ == "__main__":
    main()
