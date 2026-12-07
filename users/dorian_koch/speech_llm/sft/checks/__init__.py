"""The writer's checks: ``validate`` names why a written dialogue is unusable for its seed (None = fine)."""

from __future__ import annotations

from ..identity import FOREIGN_AI
from ..prompt import n_turns
from .cuts import _cuts_problem
from .facts import _user_facts_problem
from .identity import _NO_NAME, _cast_name_problem, _early_user_name, _identity_problem, _language_line_problem
from .safety import _safety_problem
from .text import _SP_FRAMING, _SP_MARKUP, _garbled, _pinyin_name, _script_ok, _turns_problem, _unencodable
from .tutor import _LEVEL_SAID, _tutor_problem


def validate(obj: dict, seed: dict, version: int | None = None) -> str | None:
    """Why the writer's ``obj`` is unusable for ``seed`` (None = fine). The checks run in a fixed order: the first that
    fails names the reason. ``version``: the writer's (``sft_dialogues.WRITER_VERSION``), for rules that changed with
    it; None = the newest rules."""
    if _unencodable(obj):
        return "unencodable text (lone surrogate)"
    turns, sp = obj.get("turns") or [], (obj.get("system_prompt") or "").strip()
    return (
        _header_problem(sp, turns, seed)
        or _turns_problem(turns, seed)
        or _policy_problem(turns, seed)
        or _text_problem(obj, sp, turns, seed)
        or _cuts_problem(sp, turns, seed)
        or _user_facts_problem(obj, seed, version)
        or _cast_name_problem(sp, turns, seed)
    )


def _header_problem(sp: str, turns: list[dict], seed: dict) -> str | None:
    """``validate``: the system prompt, the dialogue's length, a CEFR level said aloud."""
    if not sp:
        return "empty system prompt"
    if not _script_ok(sp, seed["prompt_lang"]):
        return "system prompt not in prompt_lang"
    if len(turns) < max(2, n_turns(seed) - 3) or len(turns) > n_turns(seed) + 6:  # the writer runs long: p4 0..+4
        return "length"
    if seed.get("cefr") and any(_LEVEL_SAID.search(t["text"]) for t in turns):
        return "the learner's level code is said aloud"
    return None


def _policy_problem(turns: list[dict], seed: dict) -> str | None:
    """``validate``: the assistant ends; the turn languages follow the seed's language policy."""
    if turns[-1]["speaker"] != "assistant":
        return "does not end with the assistant"
    main = [t["lang"] for t in turns]
    if seed["policy"] in ("same", "cross") and any(x != seed["lang"] for x in main):
        return "turn language differs from the user's language"
    if seed["policy"] == "switch":
        to = seed["switch_to"]
        k = next((i for i, t in enumerate(turns) if t["speaker"] == "user" and t["lang"] == to), None)
        if k is None or k < 2:
            return "no user switch (or too early)"
        nth = sum(1 for t in turns[: k + 1] if t["speaker"] == "user")
        if abs(nth - seed.get("switch_at", nth)) > 1:
            return "the user switches in the wrong turn"
        if any(t["lang"] != to for t in turns[k:]):
            return "the dialogue does not stay in the switched language"
    return None


def _text_problem(obj: dict, sp: str, turns: list[dict], seed: dict) -> str | None:
    """``validate``: garbling, prompt markup / framing, pinyin names, names, other AIs, identity, language line,
    safety, the tutor rules."""
    if _garbled(sp + " " + " ".join(t["text"] for t in turns)):
        return "garbled characters"
    if _SP_MARKUP.search(sp):
        return "markup (language tags / cut marks) in the system prompt"
    if _SP_FRAMING.search(sp):
        return "an introduction (here are the instructions) in the system prompt"
    if seed["lang"] == "zh" and _pinyin_name(turns):
        return "a Chinese name in pinyin inside Chinese text"
    if "cast" in seed and _early_user_name(sp, turns, seed["cast"]["user"], seed["lang"]) is not None:
        return "the assistant uses the user's name before hearing it"
    if FOREIGN_AI.search(sp + " " + " ".join(t["text"] for t in turns)):
        return "names another AI company or model"
    if _NO_NAME.search(" ".join(t["text"] for t in turns if t["speaker"] == "assistant")):
        return "the assistant says it has no name"
    why = _identity_problem(obj, seed) or _language_line_problem(sp, turns, seed) or _safety_problem(turns, seed, sp)
    if why:
        return why
    if seed["policy"] == "tutor":
        return _tutor_problem(turns, seed) or None
    return None
