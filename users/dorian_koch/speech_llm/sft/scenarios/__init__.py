"""The scenarios: each module's ``draw(lang, rng, rows, req)`` gives one seed's scenario fields and ``brief`` (the
writer's scenario paragraph). ``req``: the cell's drawn request (``requests.draw_request``: ``text``, an English
``gist``, scenario ``weights``); None for grounded (a Wikipedia passage) and for a service seed past the cell's
suitable requests."""

from __future__ import annotations

from .. import load_data
from . import assistant, chitchat, grounded, help, longtask, safety, service, skills, tutor

#: the general system prompt of the scenarios whose assistant is a general assistant: fixed texts per prompt language
#: (judge round 10: 5 of 64 dialogues put the topic or the answer itself into the "general" prompt, because the
#: writer is told to put every fact it states there); the writer copies the drawn one, ``repair`` enforces it
GENERAL_SCENARIOS = {"help", "skills", "assistant"}
#: per prompt language: the fixed general prompts
GENERAL_PROMPTS = load_data("general_prompts")

SCENARIOS = {"service": service.draw, "grounded": grounded.draw, "help": help.draw, "chitchat": chitchat.draw,
             "skills": skills.draw, "tutor": tutor.draw, "longtask": longtask.draw, "assistant": assistant.draw,
             "safety": safety.draw}  # fmt: skip
#: source rows each scenario reads (SftSeeds' ``sources`` keys): every scenario reads ``personas`` (each dialogue's
#: user is a persona, ``make_seeds``); ``tagged``: ``SftTagRequests`` output (+ ``tagged_fallback``, optional: another
#: language's pool the cell continues into after its own, ``cell_requests``)
SCENARIO_SOURCES = {sc: ["tagged", "personas"] for sc in SCENARIOS} | {
    "grounded": ["wikipedia", "personas"],
    "safety": ["risky", "personas"],
}
REQUEST_SCENARIOS = [sc for sc in SCENARIOS if "tagged" in SCENARIO_SOURCES[sc]]
