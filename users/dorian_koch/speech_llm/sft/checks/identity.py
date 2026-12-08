"""Identity and name checks: the system prompt carries the seed's identity, the assistant says its name only when
asked, invented names are neutral and not repeated across a job, and people's names come from the cast."""

from __future__ import annotations

import re

from ..identity import FOREIGN_AI
from ..langs import LANG_NAMED
from .text import _CJK


def _cast_name_problem(sp: str, turns: list[dict], seed: dict) -> str | None:
    """``validate``: a frequent invented personal name that is not in the seed's cast."""
    if "cast" in seed:
        names = [seed["cast"][k]["given"] for k in seed["cast"]]
        said = sp + " ".join(t["text"] for t in turns)
        for bad in FREQUENT_INVENTED.get(seed["lang"], ()):
            if bad not in names and re.search(rf"(?<!\w){re.escape(bad)}(?!\w)", said):
                return "a personal name outside the cast"
    return None


def _early_user_name(sp: str, turns: list[dict], user: dict, lang: str) -> int | None:
    """The first assistant turn that calls the user by a name neither the system prompt nor an earlier turn gave
    (p12 no-thinking: 21 of 189 kept, mostly a caller greeted by name)."""
    if lang == "zh":
        ps = [re.escape(user["full"]), re.escape(user["family"]) + "(?:女士|先生|小姐|老师)"]
        ps += [re.escape(user["given"])] if len(user["given"]) >= 2 else []
    elif lang == "ru":  # inflected: Роман / Романа
        ps = [rf"(?<!\w){re.escape(n[: max(3, len(n) - 2)])}\w*" for n in (user["given"], user["family"])]
    else:
        ps = [rf"(?<!\w){re.escape(n)}(?!\w)" for n in (user["given"], user["family"])]
    rx, heard = [re.compile(p) for p in ps], sp
    for k, t in enumerate(turns):
        if t["speaker"] == "assistant" and any(r.search(t["text"]) and not r.search(heard) for r in rx):
            return k
        heard += " " + t["text"]
    return None


#: names the writer invented most often in the pilot (2026-11-17); one in a dialogue whose cast lacks it = the writer
#: ignored the cast
FREQUENT_INVENTED = {"en": ["Sarah", "Alex"], "de": ["Lena", "Lukas"], "ru": ["Анна", "Алексей", "Алиса"],
                     "zh": ["王强", "张伟", "李华"]}  # fmt: skip

#: the assistant's name in any form (``PRODUCT['spoken']``)
_PRODUCT_NAME = re.compile(r"(?i)haru|хару|\bi ?6\b|\bi six\b|\bi sechs\b|и-шесть")
#: the user asking the assistant's name or who / what it is (en, de, ru, zh)
_ASKS_NAME = re.compile(
    r"(?i)\bnames?\b|who are you|who am i (talking|speaking)|what are you|"
    r"who('s| is) (this|speaking)|what should i call|"
    r"Namen?\b|wer bist du|wer sind sie|mit wem (spreche|rede)|wie heißt|wie heissen|was bist du|"
    r"зовут|имя|имени|кто ты|кто вы|ты кто|вы кто|кто такая|кто такой|с кем я|как к вам обращаться|как тебя назвать|"
    r"名字|你是谁|您是谁|叫什么|怎么称呼|在跟谁|和谁说话|你是什么"
)


def _name_problem(sp: str, turns: list[dict], name_rx=None) -> str | None:
    """An assistant turn may say its name (``name_rx``, default ``PRODUCT``'s) only right after a user turn asking who
    / what it is or its name."""
    name_rx = name_rx or _PRODUCT_NAME
    for k, t in enumerate(turns):
        if t["speaker"] == "assistant" and name_rx.search(t["text"]):
            prev = next((u["text"] for u in reversed(turns[:k]) if u["speaker"] == "user"), "")
            if not _ASKS_NAME.search(prev):
                return "the assistant says its name unasked"
    return None


#: invented assistant names that are real assistants or loaded symbols (seen in the v12 dry runs, plus the obvious
#: assistant brands; ``FOREIGN_AI`` covers the AI companies and models): Yandex's Alice, the MAX messenger, Sputnik
#: (state media, a vaccine), Aurora (a cruiser, an OS), Onyx (a missile), existing Chinese assistants (incl. China
#: Mobile's 灵犀), Mail.ru's Marusya, Sber's Salute, fictional AI butlers; romanized and Cyrillic spellings of each;
#: from the trial-2 judge: Nova (Amazon's model), Elvis (a real person), Veda (a religious term), Arlo (a camera brand)
_LOADED_NAME = re.compile(
    r"(?i)алис[аы]?\b|\balisa\b|\balice\b|\bмакс\b|\bmaks?\b|спутник|sputnik|аврор|aurora|avrora|小智|小灵|灵犀|"
    r"xiao ?zhi|xiao ?ling\b|ling ?xi\b|оникс|onyx|oniks|марус|marus(?:ya|ia|ja)|салют|\bsal(?:ut|yut|ute)\b|\bsber|"
    r"сбер|jarvis|джарвис|贾维斯|jia ?wei ?si|\bfriday\b|пятниц|pyatnits|\bnova\b|\bнова\b|элвис|\belvis\b|\bveda\b|"
    r"\bведа\b|\barlo\b|\bарло\b"
)
#: how many dialogues of one writer job may share an invented assistant name or operator stem (``operator_stem``;
#: v12 dry runs: "NexaCore" in about 5 of 30, v13: "Vora" 4 and "Elian" 3 of 26): at least ``OPERATOR_STEM_CAP``, or
#: this share of the job's seeds (a 1,000-seed job); beyond it, as ``FREQUENT_INVENTED`` for people, it is retried
OPERATOR_STEM_CAP = 2
OPERATOR_STEM_SHARE = 0.01


def operator_stem(op: str) -> str:
    """The stem of an operator name: its first word's first 4 letters (Chinese: 2 characters), lower-cased."""
    w = re.findall(r"[\w]+", op.lower())
    if not w:
        return ""
    return w[0][:2] if _CJK.search(w[0][:1]) else w[0][:4]


def identity_cap(seeds: int) -> int:
    """How many dialogues of a job with ``seeds`` seeds may share an assistant name or an operator stem."""
    import math

    return max(OPERATOR_STEM_CAP, math.ceil(OPERATOR_STEM_SHARE * seeds))


class IdentityCap:
    """Counts invented assistant names (lower-cased) and operators' stems over one writer job (shared by its threads
    and shards); ``take(obj, seed)``: None and counted, or why the dialogue is retried. Only the writers before
    ``identity.SEED_IDENTITY_FROM`` use it: from there the cap holds when the seeds are drawn
    (``identity.assign_seed_identities``)."""

    def __init__(self, cap: int | None = None, seeds: int = 0):
        import threading

        self.cap = cap if cap is not None else identity_cap(seeds)
        self.n, self.lock = {}, threading.Lock()

    def take(self, obj: dict, seed: dict) -> str | None:
        if seed.get("identity") != "custom":
            return None
        name = " ".join((obj.get("assistant_name") or "").lower().split())
        keys = [("name", name), ("operator", operator_stem(obj.get("assistant_operator") or ""))]
        with self.lock:
            for kind, key in keys:
                if key and self.n.get((kind, key), 0) >= self.cap:
                    return f"a frequent invented {kind} ({key!r})"
            for kd in keys:
                self.n[kd] = self.n.get(kd, 0) + 1
        return None


def _identity_problem(obj: dict, seed: dict) -> str | None:
    """The system prompt carries the seed's identity (``IDENTITY_WEIGHTS``) and the assistant uses only that name:
    ``none``: no Haru in the prompt; ``haru``: Haru in the prompt; ``custom``: ``assistant_name`` in the prompt, not
    Haru, and the assistant never calls itself Haru; in every form it says its name only when asked. A general prompt
    is copied with at most a sentence before and after it."""
    sp, turns = (obj.get("system_prompt") or "").strip(), obj.get("turns") or []
    form, name = seed.get("identity", "none"), (obj.get("assistant_name") or "").strip()
    if seed.get("general_prompt"):
        g = seed["general_prompt"]
        if " ".join(g.split()) not in " ".join(sp.split()):
            return "the general system prompt was not copied"
        if len(sp) - len(g) > (120 if _CJK.search(g) else 320):
            return "more than a sentence added to the general system prompt"
    if form == "custom":
        if seed.get("assistant_name") and (
            name != seed["assistant_name"]
            or (obj.get("assistant_operator") or "").strip() != seed["assistant_operator"]
        ):  # writer v17 on: the seed's name and operator (identity.with_seed_identity), a review rewrite too
            return "the assistant name or operator differs from the seed's"
        if not name or name not in sp:
            return "the invented assistant name is not in the system prompt"
        op = (obj.get("assistant_operator") or "").strip()
        if _PRODUCT_NAME.search(name + " " + sp) or FOREIGN_AI.search(name + " " + op) or _LOADED_NAME.search(name):
            return "the invented assistant name is Haru, a real assistant's or a loaded name"
        if not op or op not in sp:
            return "the invented operator is not in the system prompt"
        if any(t["speaker"] == "assistant" and _PRODUCT_NAME.search(t["text"]) for t in turns):
            return "the assistant uses a name its prompt did not give"
        if seed.get("assistant_name") and not _CJK.search(name):  # a seed-named person's name: a whole word only
            return _name_problem(sp, turns, re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.I))
        return _name_problem(sp, turns, re.compile(re.escape(name), re.I))
    if form == "haru" and not _PRODUCT_NAME.search(sp):
        return "the system prompt does not name the assistant"
    if form == "none" and (_PRODUCT_NAME.search(sp) or name):
        return "the system prompt names the assistant"
    return _name_problem(sp, turns)


def _language_line_problem(sp: str, turns: list[dict], seed: dict) -> str | None:
    """A non-English dialogue's prompt names the user's language; an assistant that opens the conversation speaks a
    language its prompt names (or English when it names none)."""
    if seed["lang"] != "en" and not LANG_NAMED[seed["lang"]].search(sp):
        return "the system prompt does not say which language to speak"
    if turns and turns[0]["speaker"] == "assistant":
        lg = turns[0]["lang"]
        named = [x for x, rx in LANG_NAMED.items() if rx.search(sp)]
        if lg not in named and not (lg == "en" and not (set(named) - {"en"})):
            return "the assistant opens in a language its prompt does not name"
    return None


#: the assistant claiming to have no name (pilot p10: "I don't have a specific name", "我没有具体的产品名字"); every
#: assistant has one (the cast's, or the production name)
_NO_NAME = re.compile(
    r"(?i)(\bno (specific |particular |real |actual |product |own )?name\b|(do not|don't|doesn't|haven't) (really )?"
    r"(have|got) a (specific |particular |real |proper )?name|without a name|\bnameless\b|keinen (eigenen |richtigen |"
    r"bestimmten )?Namen|\bnamenlos|"
    r"нет (собственного |своего |конкретного )?имени|без имени|没有(具体的|自己的)?(产品)?"
    r"(名字|名称)|不需要名字)"
)
