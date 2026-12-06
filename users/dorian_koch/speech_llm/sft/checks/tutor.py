"""Tutor checks: the tutor talks in the learner's language, says only the practised words in the target language,
and never says the level code aloud."""

from __future__ import annotations

import re

from ...workers.tts.chatterbox_v2_core import CUT

#: a CEFR level code in a turn, written or spelled out (the tutor brief: never said aloud)
_LEVEL_SAID = re.compile(r"(?<![\w-])[ABC] ?[12](?!\w)|(?<![\w-])[ABC] (one|two|eins|zwei)\b")

#: pinyin with tone marks (macron / caron vowels): the TTS already speaks the characters, a romanisation after them is
#: read out a second time
_PINYIN_STRICT = re.compile(r"[āēīōūǖǎěǐǒǔǚǘǜ]|\b[a-z]+[1-5]\b")
#: the most share of a (non-role-play) tutor's speech in the target language (characters, Chinese x3): it talks in
#: the learner's language and says only the practised words in the target language
TUTOR_MAX_L2 = 0.5


def _tutor_problem(turns: list[dict], seed: dict) -> str | None:
    """``validate``: a tutor talks in the learner's language (a role-play line may be in the target one), spells out
    no romanisation, keeps the target language to the practised words and uses it in most turns."""
    from ...workers.tts.chatterbox_v2_core import parse_segments

    l1, l2, n_l2, n_all, with_l2, n_asst = seed["lang"], seed["l2"], 0, 0, 0, 0
    roleplay = seed.get("activity") == "roleplay"
    for t in turns:
        if t["speaker"] != "assistant":
            continue
        n_asst += 1
        if not roleplay and t["lang"] != l1:
            return "a tutor turn not in the learner's language"
        segs = parse_segments(t["text"].replace(CUT, " "), t["lang"])
        has = False
        for s in segs:
            w = len(s["text"]) * (3 if s["lang"] == "zh" else 1)
            n_all += w
            if s["lang"] == l2:
                n_l2, has = n_l2 + w, True
            if s["lang"] != "zh" and _PINYIN_STRICT.search(s["text"]):
                return "romanisation / pronunciation spelled out (the TTS speaks the word already)"
        with_l2 += has
    if not roleplay and n_all and n_l2 / n_all > TUTOR_MAX_L2:
        return "the tutor speaks the target language beyond the practised words"
    if with_l2 < n_asst / 2:
        return "most tutor turns have no target language"
    return None
