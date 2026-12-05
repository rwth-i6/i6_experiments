"""Chitchat: casual conversation with a companion assistant about something from the user's life."""

from __future__ import annotations

from ..langs import LOCALES
from ..requests import FROM_REQ
from ..sources import _persona_text_clean

ASSISTANT_TRAITS = ["warm and curious", "calm and thoughtful", "cheerful and a bit playful", "dry humour, kind",
                    "enthusiastic", "gentle and encouraging"]  # fmt: skip


def draw(lang, rng, rows, req):
    """A chitchat seed: the companion's personality, the user (a persona of its own), the topic from the request."""
    traits = rng.choice(ASSISTANT_TRAITS)
    loc = rng.choice(LOCALES[lang])
    per = rows["personas"][rng.randrange(len(rows["personas"]))]  # adapted to the locale (``_persona_text``)
    user = (f"The user (their name is the one under PEOPLE, not any name in this description; adapt details tied "
            f"to another country to someone living in {loc}): {_persona_text_clean(per['text'])}")  # fmt: skip
    brief = (f"Casual conversation with a companion assistant whose personality is {traits}; put that personality in "
             f"the system prompt. {user} They talk about something around this, as it fits this user's life "
             f"({FROM_REQ}): {req['gist']}. The assistant listens, asks natural "
             f"follow-up questions, shares light opinions, remembers what the user said earlier in the conversation, "
             f"and never claims human experiences it cannot have.")  # fmt: skip
    return {"traits": traits, "locale": loc, "persona_id": per["id"], "brief": brief, "turns": rng.randint(8, 12)}
