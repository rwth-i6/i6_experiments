"""Text checks: each turn and language segment is speakable text in its own language and script, with no markup,
garbling or romanised names."""

from __future__ import annotations

import json
import re

from ...workers.tts.chatterbox_v2_core import CUT
from ..langs import LANGS

_SCRIPT = {"zh": re.compile(r"[㐀-鿿]"), "ru": re.compile(r"[Ѐ-ӿ]"), "en": re.compile(r"[A-Za-z]"),
           "de": re.compile(r"[A-Za-zÄÖÜäöüß]")}  # fmt: skip
_MARKDOWN = re.compile(r"(\*\*|__|^#|^\s*[-*•]\s|```|https?://|www\.)", re.M)


_CYR, _CJK, _LAT = re.compile(r"[\u0400-\u04ff]"), re.compile(r"[\u3400-\u9fff]"), re.compile(r"[A-Za-z]+")


def _foreign_ok(text: str, lang: str) -> bool:
    """No untagged stretch of another of our scripts: Latin-language segments have no Cyrillic or Chinese characters;
    Russian / Chinese segments no Chinese / Cyrillic and at most three Latin words."""
    if lang in ("en", "de"):
        return not (_CYR.search(text) or _CJK.search(text))
    other = _CJK if lang == "ru" else _CYR
    return not other.search(text) and len(_LAT.findall(text)) <= 3


#: English and German share a script, so a forgotten tag between them is found by word frequency (wordfreq Zipf
#: scale): a word of three or more letters common in the other language (>= 3.5) and rare in this one (< 2.0). Pilot
#: p10: 5 of 1,263 en / de turns, all real misses ("'read' is 'lesen'", an English sentence in a German turn).
_LATIN_OTHER = {"en": "de", "de": "en"}
LATIN_COMMON, LATIN_RARE = 3.5, 2.0


def _untagged_latin(text: str, lang: str) -> list[str]:
    """Words of ``text`` (an en / de segment) that belong to the other of the two."""
    if lang not in _LATIN_OTHER:
        return []
    from wordfreq import zipf_frequency

    o = _LATIN_OTHER[lang]
    return [
        w
        for w in re.findall(r"[A-Za-zÄÖÜäöüß]{3,}", text)
        if zipf_frequency(w.lower(), o) >= LATIN_COMMON and zipf_frequency(w.lower(), lang) < LATIN_RARE
    ]


def _script_ok(text: str, lang: str) -> bool:
    """Most letters of ``text`` are in ``lang``'s script (zh: CJK, ru: Cyrillic, en/de: Latin)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    hit = sum(bool(_SCRIPT[lang].match(c)) for c in letters)
    return hit >= 0.6 * len(letters)


#: an introduction to the system prompt instead of the prompt ("Here are the instructions for the assistant.", "Ниже
#: приведены инструкции", "以下是该助手的通用指令"): trial 2, 24 of 702 prompts, the general prompts' "one sentence
#: before it" used as a heading
_SP_FRAMING = re.compile(
    r"(?i)\b(?:here (?:is|are) (?:the|your)(?: \w+){0,2} "
    r"(?:instructions?|configuration|system prompt|setup|role description|settings)"
    r"|the following (?:is|are)(?: \w+){0,2} (?:instructions?|configuration|system prompt))\b|"
    r"\bhier (?:ist|sind) (?:die|deine|eure)(?: \w+){0,2} "
    r"(?:anweisung|konfiguration|instruktion|rollenbeschreibung|einstellung|vorgabe)|"
    r"\bvorgaben für den assistenten|"
    r"\bвот (?:\w+ ){0,2}(?:инструкц|настройк|указани)|"
    r"(?:ниже|далее) (?:приведены|указаны|следуют) (?:\w+ )?(?:инструкц|настройк)|"
    r"以下是.{0,10}(?:指令|设定|设置|说明|配置|要求)|以上(?:为|就是|是).{0,4}(?:全部|所有)?(?:指令|设定|设置|说明|配置|要求)"
)


def _unencodable(obj) -> bool:
    """Text Arrow cannot store: a lone surrogate (the model's JSON had an unpaired ``\\udXXX`` escape). Two full-run
    zh shards crashed at save time on one, losing every kept row of the shard."""
    try:
        json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _utf8_safe(obj, errors: str = "backslashreplace"):
    """``obj`` with every lone surrogate handled by the codec ``errors`` (unchanged when already encodable), so what
    keeps the writer's output encodes to UTF-8: the stats' examples and traces write it as its ``\\udXXX`` escape
    text (visible); the retry request drops it (``"ignore"``: escape text there could be copied into a kept row)."""
    if not _unencodable(obj):
        return obj
    if isinstance(obj, str):
        return obj.encode("utf-8", errors).decode("utf-8")
    if isinstance(obj, dict):
        return {_utf8_safe(k, errors): _utf8_safe(v, errors) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_utf8_safe(v, errors) for v in obj]
    return obj


def _turns_problem(turns: list[dict], seed: dict) -> str | None:
    """``validate``: speakers alternate from the seed's opener; every turn is non-empty, unformatted, well tagged."""
    from ...workers.tts.chatterbox_v2_core import parse_segments

    first = seed.get("opens", "user")
    second = "assistant" if first == "user" else "user"
    for k, t in enumerate(turns):
        if t["speaker"] != (first if k % 2 == 0 else second):
            return f"speakers do not alternate from the {first}"
        if not t["text"].strip():
            return "empty turn"
        if _MARKDOWN.search(t["text"]):
            return "markdown"
        try:
            segs = parse_segments(t["text"].replace(CUT, " "), t["lang"])
        except ValueError:
            return "bad language tag"
        if not segs:
            return "empty turn"
        for s in segs:
            why = _segment_problem(s)
            if why:
                return why
    return None


def _segment_problem(s: dict) -> str | None:
    """``validate``: one language segment of a turn is speakable text in its own language and script."""
    if s["lang"] not in LANGS:
        return "unknown language tag"
    if not _script_ok(s["text"], s["lang"]):
        return f"segment not in its language's script ({s['lang']})"
    if not _foreign_ok(s["text"], s["lang"]):
        return f"untagged foreign-script words ({s['lang']})"
    if _untagged_latin(s["text"], s["lang"]):
        return f"untagged {LANGS[_LATIN_OTHER[s['lang']]]} words in {LANGS[s['lang']]} text"
    if re.search(r"\d", s["text"]):
        return "digits (numbers must be words)"
    if _WRITTEN_ONLY.search(s["text"]):
        return "written-only symbols (brackets, +, /, *, %...)"
    if s["lang"] in ("ru", "zh") and _LAT.search(s["text"]):
        return f"untagged Latin-script words in a {s['lang']} stretch"
    return None


#: characters a TTS cannot speak or reads oddly (p12: "хотел(а)", "R+V", "list(data.keys())[one]", "*Titel*")
_WRITTEN_ONLY = re.compile(r"[()（）\[\]{}+=*/\\|_~^$€£@#%&]")

#: mis-decoded text: the replacement character or UTF-8 read as Latin-1
_MOJIBAKE = re.compile(r"\ufffd|Ã[\x80-\xbf¡-ÿ]|â€|Ð[\x80-\xbf]|Ñ[\x80-\xbf]|ä¸|å[\x80-\xbf]")


def _garbled(text: str) -> bool:
    """Broken text (judge round 9: gemma fp8 wrote a Chinese system prompt with 佋渁層問吪 and an Ethiopic ሴ):
    mojibake, a character from a script we do not speak, or three or more distinct Chinese characters outside GB2312
    (simplified text needs almost none; one rare term like 夾纈 from a passage is allowed)."""
    if _MOJIBAKE.search(text):
        return True
    rare = set()
    for c in text:
        o = ord(c)
        if 0x3400 <= o <= 0x9FFF:
            try:
                c.encode("gb2312")
            except UnicodeEncodeError:
                rare.add(c)
        elif o >= 0x0530 and not (0x2000 <= o <= 0x206F or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF
                                  or 0x20A0 <= o <= 0x20CF):  # fmt: skip
            return True
    return len(rare) >= 3


#: tags or the cut mark inside the system prompt (p12: the writer told the assistant to "tag Russian with <ru>")
_SP_MARKUP = re.compile(r"</?[a-z]{2}>|<cut/>")
_PY_SYL = (
    r"(?:zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(?:iang|iong|uang|uan|uai|ang|eng|ing|ong|ian|iao|ai|ei|ao|ou|an|en|er|"
    r"in|un|ia|ie|iu|ua|uo|ui|ue|a|o|e|i|u|v)"
)
_PY_WORD = re.compile(rf"[A-Z](?:{_PY_SYL})+", re.I)


def _pinyin_name(turns: list[dict]) -> str | None:
    """An ``<en>`` span of two or more capitalised pinyin words in a Chinese turn: a Chinese person's name romanised
    (p12: "<en>Huang Bo</en>" from an English system prompt), which the English voice reads as English."""
    for t in turns:
        for m in re.finditer(r"<en>(.*?)</en>", t["text"]):
            w = m.group(1).split()
            if len(w) >= 2 and all(x[0].isupper() and _PY_WORD.fullmatch(x) for x in w):
                return m.group(1)
    return None
