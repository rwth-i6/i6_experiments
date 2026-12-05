"""The languages of the SFT dialogues (ids, names, locales, how a prompt names one), the system prompt's detail
levels, and the weighted draw every seed uses."""

from __future__ import annotations

import random
import re

#: our languages: id -> the name the writer gets
LANGS = {"en": "English", "de": "German", "zh": "Mandarin Chinese (simplified characters)", "ru": "Russian"}
#: native locales a dialogue is set in
LOCALES = {
    "en": ["the United States", "the United Kingdom", "Canada", "Australia", "Ireland"],
    "de": ["Germany", "Austria", "Switzerland"],
    "zh": ["mainland China"],
    "ru": ["Russia"],
}
#: a language named in a system prompt, in any prompt language: a non-English dialogue's prompt says which language
#: the assistant speaks (production prompts state it; English is the default and needs no line)
LANG_NAMED = {
    "en": re.compile(r"(?i)english|englisch|английск|英语|英文"),
    "de": re.compile(r"(?i)deutsch|german|немецк|德语|德文"),
    "ru": re.compile(r"(?i)russisch|russian|русск|俄语|俄文"),
    "zh": re.compile(r"(?i)chinesisch|chinese|mandarin|китайск|中文|汉语|普通话|国语|华语"),
}
#: system-prompt detail levels (PersonaPlex: prompts "at varying detail levels") and their draw weights
LEVELS = {
    "short": "one or two sentences: who the assistant is and only the facts it needs",
    "medium": "a short paragraph: role, the facts it needs, one line on tone",
    "detailed": "two short paragraphs: role and background, every fact it needs, how to speak (tone, length)",
}
LEVEL_WEIGHTS = {"short": 0.3, "medium": 0.4, "detailed": 0.3}


def pick(rng: random.Random, weights: dict):
    """One key of ``weights``, drawn with its value as the weight."""
    return rng.choices(list(weights), weights=list(weights.values()))[0]
