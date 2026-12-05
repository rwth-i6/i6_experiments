"""Long task: a multi-step task worked through step by step, with constraints the user gives along the way."""

from __future__ import annotations

from ..requests import FROM_REQ


def draw(lang, rng, rows, req):
    """A long-task seed: a multi-step task from the request, fitted to the user."""
    brief = (f"A practical voice assistant helps with a multi-step task that fits the user's life (see WHO THE USER "
             f"IS), based on this ({FROM_REQ}) and specific to this person: {req['gist']}. The system prompt only "
             f"describes the assistant; the "
             f"user's situation and constraints (dates, budget, people, preferences, equipment, what they already "
             f"have) come up during the conversation, some only when the assistant asks, some changed later by the "
             f"user. They work through it step by step; the assistant keeps track of what the user said and decided, "
             f"refers back to it, and summarises briefly at the end (only what was said and decided).")  # fmt: skip
    return {"brief": brief, "turns": rng.randint(14, 20)}
