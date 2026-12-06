"""The seeds: one dialogue's whole brief per seed (language setup, prompt detail level, length, scenario fields,
request, cast, persona, identity, interruptions), deterministic in (scenario, language, seed, index)."""

from __future__ import annotations

import random

from .identity import IDENTITY_WEIGHTS, draw_name_shape
from .langs import LANGS, LEVEL_WEIGHTS, pick
from .requests import SCENARIO_SMOOTHING, cell_requests, draw_request, request_ref, risky_order
from .scenarios import GENERAL_PROMPTS, GENERAL_SCENARIOS, REQUEST_SCENARIOS, SCENARIOS
from .sources import _persona_text_clean


def draw_language_setup(lang: str, rng: random.Random) -> dict:
    """The system prompt's language and the reply policy for a dialogue whose user speaks ``lang``: 60% the prompt is
    in ``lang`` (``same``), 30% in another of our languages, English when the user does not speak English (``cross``;
    the assistant still answers in the user's language), 10% the user switches language mid-dialogue and the assistant
    follows (``switch``)."""
    others = [x for x in LANGS if x != lang]
    r = rng.random()
    if r < 0.6:
        return {"prompt_lang": lang, "policy": "same"}
    if r < 0.9:
        return {"prompt_lang": "en" if lang != "en" else rng.choice(others), "policy": "cross"}
    return {"prompt_lang": lang, "policy": "switch", "switch_to": rng.choice(others)}


#: Interruptions: the user cuts the assistant off mid-sentence (``chatterbox_v2_core.CUT`` marks the spot; the TTS
#: stops the assistant there and overlaps the user's turn). Per dialogue: how many (weights), and what the user does.
INTERRUPTIONS = {0: 0.55, 1: 0.3, 2: 0.15}
INTERRUPT_KINDS = {
    "new_topic": "jumps to a different subject or request; the assistant drops its unfinished point and follows",
    "correction": "corrects something the assistant got wrong or misunderstood; the assistant takes the correction",
    "hurry": "has heard enough or is in a hurry ('okay, okay, got it' / 'just tell me the price'); the assistant gets "
    "to the point at once",
    "question": "asks about something the assistant just said before it finishes; the assistant answers that",
    "stop": "tells the assistant to stop or wait (someone at the door, it is going off track); the assistant stops and "
    "picks up only what the user asks for next",
}


def make_seeds(scenario: str, lang: str, n: int, seed: int, rows: dict, start: int = 0,
               smoothing: float = SCENARIO_SMOOTHING) -> list[dict]:  # fmt: skip
    """``n`` seeds of ``scenario`` for users speaking ``lang``, indices ``start`` .. ``start + n - 1``: seed ``k`` is
    deterministic in (``seed``, ``k``) and the cell's request order (:func:`cell_requests`) alone, so a shard of a cell
    is the same whatever the cell's size; ``cast``: the people's names and genders (own random stream)."""
    from ..lib.sft_names import draw_cast

    seq = cell_requests(scenario, lang, seed, rows, smoothing) if scenario in REQUEST_SCENARIOS else []
    risky = risky_order(rows.get("risky") or [], f"risky/{lang}/{seed}") if scenario == "safety" else []
    if scenario in REQUEST_SCENARIOS and scenario != "service" and not seq:
        raise ValueError(f"{scenario}/{lang}: no eligible request in the tagged pool")
    out = []
    for k in range(start, start + n):
        rng = random.Random(f"{scenario}/{lang}/{seed}/{k}")
        s = {"id": f"{scenario}_{lang}_{k}", "scenario": scenario, "lang": lang, **draw_language_setup(lang, rng),
             "level": pick(rng, LEVEL_WEIGHTS)}  # fmt: skip
        # tutoring: the target languages in rotation (a random draw left some unseen in a small pilot)
        kw = {"l2": [x for x in LANGS if x != lang][(k + seed) % (len(LANGS) - 1)]} if scenario == "tutor" else {}
        if scenario == "safety":  # seed k's benign request: the k-th of the cell's order (unused by other kinds)
            kw = {"risky": risky[k % len(risky)] if risky else None}
        req = draw_request(seq, scenario, k) if scenario in REQUEST_SCENARIOS else None
        s.update(SCENARIOS[scenario](lang, rng, rows, req, **kw))
        if req is not None:
            s["request"] = request_ref(req)
        s["cast"] = draw_cast(lang, random.Random(f"{scenario}/{lang}/{seed}/{k}/cast"))
        if rows.get("personas") and not s.get("persona_id"):  # who the user is: own random stream
            pr = random.Random(f"{scenario}/{lang}/{seed}/{k}/persona")
            per = rows["personas"][pr.randrange(len(rows["personas"]))]
            s["persona"], s["persona_id"] = _persona_text_clean(per["text"]), per["id"]
        if scenario in GENERAL_SCENARIOS:  # own random stream: the other draws stay
            gr = random.Random(f"{scenario}/{lang}/{seed}/{k}/general")
            s["general_prompt"] = gr.choice(GENERAL_PROMPTS[s["prompt_lang"]])
        s["identity"] = pick(random.Random(f"{scenario}/{lang}/{seed}/{k}/identity"), IDENTITY_WEIGHTS)
        if s["identity"] == "custom":  # own random stream
            s["name_shape"] = draw_name_shape(s["prompt_lang"], random.Random(f"{scenario}/{lang}/{seed}/{k}/name"))
        ex = random.Random(f"{scenario}/{lang}/{seed}/{k}/extra")
        if s["policy"] == "switch":  # in which of their turns the user switches (counting from 1)
            s["switch_at"] = ex.randint(2, max(2, (s["turns"] + 1) // 2))  # any user turn but the first
        s["interruptions"] = [pick(ex, {k_: 1 for k_ in INTERRUPT_KINDS}) for _ in range(pick(ex, INTERRUPTIONS))]
        out.append(s)
    return out
