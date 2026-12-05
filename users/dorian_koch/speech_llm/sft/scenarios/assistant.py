"""Assistant: the production assistant with its general system prompt, over another scenario's topic."""

from __future__ import annotations

from ..identity import PRODUCT
from ..langs import pick

#: the topic underneath a production conversation: another scenario's brief (not service or grounded: they need
#: business facts / a passage in the prompt, which a general production prompt does not have)
ASSISTANT_TOPICS = {"help": 0.35, "chitchat": 0.2, "skills": 0.2, "longtask": 0.1, "tutor": 0.15}


#: share of production conversations the assistant opens with its greeting (the rest: the user speaks first)
ASSISTANT_OPENS = 0.9


def draw(lang, rng, rows, req):
    """An assistant seed: the production assistant (``PRODUCT``) with its general prompt, over an inner scenario's
    seed, and who opens the conversation."""
    from . import SCENARIOS  # the inner scenario (at module level the import would be circular)

    # the topic underneath: ASSISTANT_TOPICS x the request's weight for it (+0.05: every topic stays possible)
    sub = pick(rng, {k: v * (0.05 + req["weights"][k]) for k, v in ASSISTANT_TOPICS.items()})
    inner = SCENARIOS[sub](lang, rng, rows, req)
    opens = "assistant" if rng.random() < ASSISTANT_OPENS else "user"
    start = (
        "The conversation opens with the assistant's short greeting asking how it can help (without its name); "
        "then the user says what they want."
        if opens == "assistant"
        else "The user speaks first."
    )
    brief = (f"A production voice assistant: {PRODUCT['name']}, made by {PRODUCT['maker']}. The system prompt is the "
             f"GENERAL one it runs with for every user, as in a real product (it need not name the assistant or its "
             f"maker): that it talks "
             f"with people by voice, how it speaks (friendly, concise, natural spoken language), that it is honest "
             f"about being an AI and about what it does not know or cannot do; nothing about this conversation's "
             f"topic or user. {start} What follows (ignore anything below about the system prompt's content: it stays "
             f"general): {inner['brief']}")  # fmt: skip
    # the inner scenario's fields at top level (a tutoring topic brings its policy, l2 and level for validation)
    return {**{k: v for k, v in inner.items() if k != "brief"}, "topic": sub, "brief": brief,
            "turns": inner["turns"] + (opens == "assistant"), "opens": opens, "product": dict(PRODUCT)}  # fmt: skip
