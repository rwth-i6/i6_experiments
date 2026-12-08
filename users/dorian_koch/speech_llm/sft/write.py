"""The writer loop: written, repaired, checked and retried dialogues for a list of seeds against a vLLM server, an
optional review pass, and the rows in ChatterboxInferenceV2's input format."""

from __future__ import annotations

import json
import os
import threading
import time

from ..workers.tts.chatterbox_v2_core import CUT
from .checks import validate
from .checks.identity import IdentityCap
from .identity import SEED_IDENTITY_FROM
from .checks.text import _utf8_safe
from .prompt import REVIEW_SCHEMA, WRITER_SCHEMA, review_text, writer_messages
from .repair import repair


def write_dialogues(seeds: list[dict], url: str, model: str, temperature: float, max_tries: int,
                    workers: int = 64, max_tokens: int = 12288, review: int = 0, identities: IdentityCap | None = None,
                    ticks: str | None = None,
                    writer_version: int | None = None) -> tuple[list[dict], dict]:  # fmt: skip
    """Write one dialogue per seed with the model served at ``url``: each attempt is repaired and checked, a rejected
    one is retried with the reason as feedback, a kept one optionally reviewed.

    :param url: an OpenAI-compatible server (vLLM).
    :param max_tries: writer attempts per seed; a retry sees the rejected attempt and why it was rejected.
    :param workers: requests in flight.
    :param review: review passes over a kept dialogue (``prompt.REVIEW_TEXT``): a reviewed version that passes the
        checks replaces it, else the previous one stays; a pass that lists no problem and no unsourced claim ends the
        loop (round 7: one pass took the judge from 13 to 19 of 48).
    :param identities: the invented-name counter (default: one over these seeds; a job's shards share one); used
        only before ``identity.SEED_IDENTITY_FROM``, from which the seed names a custom assistant (capped when the
        seeds are drawn: ``SftWriteDialogues.run`` assigns them over the whole job; unassigned ones are refused).
    :param ticks: the progress file ticked once per seed.
    :param writer_version: the job's ``sft_dialogues.WRITER_VERSION``, for the repair and check rules that changed with
        it (``repair``, ``validate``); None = the newest rules.
    :return: the rows (``SftWriteDialogues``' columns) and the stats (kept, dropped, rejection reasons with examples,
        review counts).
    """
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI

    from ..common import json_schema_format, ticked

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "nothing"), base_url=url, timeout=1800)
    identities = identities if identities is not None else IdentityCap(seeds=len(seeds))
    seed_named = writer_version is None or writer_version >= SEED_IDENTITY_FROM
    unnamed = [s["id"] for s in seeds if s.get("identity") == "custom" and "assistant_name" not in s]
    if seed_named and unnamed:  # ``SftWriteDialogues.run`` assigns them over the whole job: the cap is the job's
        raise RuntimeError(f"writer {writer_version}: custom seeds without an assigned identity: {unnamed[:3]}")
    # the thinking / until-clean keys: constants now, kept so a re-run writes the stats it wrote before
    stats = {"seeds": len(seeds), "kept": 0, "dropped_after_tries": 0, "reasons": {}, "examples": {},
             "thinking": False, "reasoning_effort": None, "traces": [], "reasons_by_scenario": {},
             "review": {"rounds": review, "until_clean": False, "changed": 0, "unchanged": 0, "rejected": {},
                        "clean_after": {}, "never_clean": 0, "examples": []}}  # fmt: skip
    lock = threading.Lock()  # the writer threads count into ``stats``: a read-modify-write each

    def review_loop(seed, obj):
        """Review rounds until one finds nothing; the last version that passed the checks is kept either way."""
        rv = stats["review"]
        for k in range(review):
            obj, clean = _review_once(client, model, max_tokens, rv, seed, obj, lock, writer_version)
            if clean:
                with lock:
                    rv["clean_after"][k + 1] = rv["clean_after"].get(k + 1, 0) + 1
                return obj
        with lock:
            rv["never_clean"] += 1
        return obj

    def one(seed):
        """One seed written: ``(dialogue, tries)``, or ``(None, last reason)`` after ``max_tries``."""
        last, msgs = None, writer_messages(seed)
        for k in range(max_tries):
            try:
                r = client.chat.completions.create(model=model, messages=msgs, temperature=temperature,
                                                   max_tokens=max_tokens, seed=k, extra_body=_writer_body(),
                                                   **json_schema_format(WRITER_SCHEMA, "dialogue"))  # fmt: skip
                obj = repair(json.loads(r.choices[0].message.content), seed, writer_version)
                why = validate(obj, seed, writer_version) or (None if seed_named else identities.take(obj, seed))
            except Exception as e:  # malformed output or a request error: retried like a failed check
                obj, why = None, f"error: {type(e).__name__}"
            if why is None:
                return (review_loop(seed, obj) if review else obj), k + 1

            # the next try sees what was wrong (one round of feedback)
            if obj is not None and k + 1 < max_tries:
                safe = _utf8_safe(obj, "ignore")  # a lone surrogate would make every later request fail to encode
                msgs = [
                    *writer_messages(seed),
                    {"role": "assistant", "content": json.dumps(safe, ensure_ascii=False)},
                    {"role": "user", "content": f"This was rejected by the checks: {why}"
                                                f"{_retry_hint(why, safe, seed)}. Write the whole conversation again, "
                                                f"fixing that and keeping every other rule."},
                ]  # fmt: skip
            with lock:
                _note_rejection(stats, seed, why, obj)
            last = why
        return None, last

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(ticked(one, ticks), seeds))  # ticks: one per seed written, for completed_fraction

    rows = []
    for seed, (obj, tries) in zip(seeds, res):
        if obj is None:
            stats["dropped_after_tries"] += 1
            continue
        rows.append({"id": seed["id"], "scenario": seed["scenario"], "lang": seed["lang"],
                     "prompt_lang": seed["prompt_lang"], "policy": seed["policy"], "level": seed["level"],
                     "system_prompt": obj["system_prompt"].strip(),
                     "assistant_name": (obj.get("assistant_name") or "").strip(),
                     "assistant_operator": (obj.get("assistant_operator") or "").strip(),
                     "user_facts": json.dumps(obj["user_facts"], ensure_ascii=False),
                     "dialogue": json.dumps(to_tts_dialogue(obj, seed), ensure_ascii=False),
                     "seed": json.dumps(seed, ensure_ascii=False), "tries": tries})  # fmt: skip
    stats["kept"] = len(rows)
    stats["kept_by_scenario"] = {}
    for r in rows:
        stats["kept_by_scenario"][r["scenario"]] = stats["kept_by_scenario"].get(r["scenario"], 0) + 1
    stats["wall_s"] = round(time.time() - t0, 1)
    stats["reasoning_chars_p50_p90"] = [0, 0] if seeds else None  # no reasoning without thinking
    return rows, stats


def write_groups(seed_lists: list[list[dict]], write_fn, workers: int) -> list:
    """Run ``write_fn(seeds, workers)`` for every list at once (one server for a group of shards), the ``workers``
    requests in flight shared by list size; results in list order."""
    from concurrent.futures import ThreadPoolExecutor

    total = sum(len(s) for s in seed_lists) or 1
    ws = [max(1, round(workers * len(s) / total)) for s in seed_lists]
    with ThreadPoolExecutor(max(1, len(seed_lists))) as ex:
        return list(ex.map(write_fn, seed_lists, ws))


def _writer_body() -> dict:
    """The vLLM request extras: thinking off (the writer never thinks: a thinking pass cost 3-5x without a judged
    gain). Sampling not given in the request comes from the model's generation_config (vLLM ``--generation-config
    auto``)."""
    return {"chat_template_kwargs": {"enable_thinking": False}}


def _retry_hint(why: str, obj: dict, seed: dict | None = None) -> str:
    """The rejected name or operator, named in the feedback (trial 2, v13: told only that the name was loaded, the
    writer picked the same Chinese name again in most retries; 44% kept in Chinese). A seed that names the assistant
    (writer v17 on): the names to use, whatever the identity check said."""
    if (seed or {}).get("assistant_name") and ("assistant name" in why or "operator" in why):
        return (
            f' (write the name exactly as "{seed["assistant_name"]}" and the operator exactly as '
            f'"{seed["assistant_operator"]}", in the system prompt and in the two fields)'
        )
    if "invented assistant name" in why or "invented operator" in why or "frequent invented" in why:
        return (
            f" (it used the name {obj.get('assistant_name')!r} and the operator {obj.get('assistant_operator')!r}: "
            f"invent different, neutral ones)"
        )
    return ""


def _review_once(client, model: str, max_tokens: int, rv: dict, seed: dict, obj: dict, lock: threading.Lock,
                 writer_version: int | None = None) -> tuple[dict, bool]:  # fmt: skip
    """One review pass (``prompt.REVIEW_TEXT``) over a kept dialogue: ``(the reviewed version if it passes the checks,
    else obj; clean = no problem and no unsourced claim)``; counts into ``rv`` (``stats["review"]``) under ``lock``."""
    from ..common import json_schema_format

    msgs = [*writer_messages(seed), {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
            {"role": "user", "content": review_text(seed)}]  # fmt: skip
    try:
        r = client.chat.completions.create(model=model, messages=msgs, temperature=0.3,
                                           max_tokens=max(max_tokens, 10000), extra_body=_writer_body(),
                                           **json_schema_format(REVIEW_SCHEMA, "review"))  # fmt: skip
        new = json.loads(r.choices[0].message.content)
        problems = new.pop("problems", [])
        claims = new.pop("claims", [])
        new = repair(new, seed, writer_version)
        why = validate(new, seed, writer_version)
    except Exception as e:
        new, problems, why = None, [], f"error: {type(e).__name__}"
    if why is not None:
        with lock:
            rv["rejected"][why] = rv["rejected"].get(why, 0) + 1
        return obj, False
    same = json.dumps(new, sort_keys=True) == json.dumps(obj, sort_keys=True)
    with lock:
        rv["unchanged" if same else "changed"] += 1
        if not same and len(rv["examples"]) < 40:
            rv["examples"].append(
                _utf8_safe({"id": seed["id"], "claims": claims, "problems": problems, "before": obj, "after": new})
            )
    return new, not problems and not any(c.get("source") == "none" for c in claims)


def _note_rejection(stats: dict, seed: dict, why: str, obj) -> None:
    """Count a rejected attempt in ``stats`` (reasons, per scenario, up to 3 examples per scenario); the caller holds
    the stats lock."""
    stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
    by = stats["reasons_by_scenario"].setdefault(seed["scenario"], {})
    by[why] = by.get(why, 0) + 1
    ex = stats["examples"].setdefault(why, [])
    if sum(e["id"].startswith(seed["scenario"] + "_") for e in ex) < 3 and obj is not None:  # 3 per scenario
        ex.append({"id": seed["id"], "obj": _utf8_safe(obj)})


def to_tts_dialogue(obj: dict, seed: dict) -> dict:
    """ChatterboxInferenceV2's input row for a written dialogue: turns with languages (``<cut/>`` kept: the TTS stops
    the turn there) and a voice per role of that person's gender, ``<lang>/<role>/<gender>/rng_v`` (the voice pool's
    layout, ``sft_pipeline.SftVoicePool``): the user's from the user's language (an accent in a switched language is
    the user's own), the assistant's from the language it speaks most (``assistant_voice_lang``)."""
    c = seed["cast"]
    vl = {"user": seed["lang"], "assistant": assistant_voice_lang(obj, seed)}
    turns = [{"speaker": t["speaker"], "lang": t["lang"], "text": t["text"]} for t in obj["turns"]]
    return {"lang": seed["lang"], "turns": turns,
            "voices": {r: f"{vl[r]}/{r}/{c[r]['gender']}/rng_v" for r in ("assistant", "user")}}  # fmt: skip


def assistant_voice_lang(obj: dict, seed: dict) -> str:
    """The language the assistant speaks most in the dialogue (characters; Chinese ones count three): its voice
    prompt comes from that language's pool, since Chatterbox carries the prompt's accent into every language (a
    German-pool voice speaking Russian after a switch sounded German, 2026-11-17)."""
    from ..workers.tts.chatterbox_v2_core import parse_segments

    n: dict = {}
    for t in obj["turns"]:
        if t["speaker"] == "assistant":
            for s in parse_segments(t["text"].replace(CUT, " "), t["lang"]):
                n[s["lang"]] = n.get(s["lang"], 0) + len(s["text"]) * (3 if s["lang"] == "zh" else 1)
    return max(n, key=n.get) if n else seed["lang"]
