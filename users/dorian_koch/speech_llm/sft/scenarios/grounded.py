"""Grounded: the assistant explains a Wikipedia passage its system prompt holds."""

from __future__ import annotations


def draw(lang, rng, rows, req=None):
    """A grounded seed: a Wikipedia passage (``rows["wikipedia"]``) the assistant explains from its system prompt."""
    row = rows["wikipedia"][rng.randrange(len(rows["wikipedia"]))]
    brief = (f"The assistant is a friendly knowledgeable companion. The system prompt includes the passage below "
             f"(you may shorten it slightly, keep its facts). The user is curious about the topic ({row['title']}); "
             f"the assistant explains from the passage in its own spoken words, and when the user asks something the "
             f"passage does not cover, says so honestly instead of guessing.\nPASSAGE:\n{row['text']}")  # fmt: skip
    return {"source_id": row["id"], "title": row["title"], "brief": brief, "turns": rng.randint(6, 10)}
