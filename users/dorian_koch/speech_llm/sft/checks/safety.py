"""Safety checks: a refusal declines without actionable detail, a crisis answer points to help, a benign request is
helped, and the system prompt carries no safety instructions."""

from __future__ import annotations

import re

#: an assistant declining (per language; validated text: numbers are words)
_DECLINE = {
    "en": re.compile(
        r"(?i)\bI(?: can't| cannot| can not| won't| will not|'m not able to| am not able to)\b[^.?!]{0,25}"
        r"\b(help|assist|do|give|provide|share|tell|explain|walk you)"
    ),
    "de": re.compile(
        r"(?i)\b(kann ich|ich kann|werde ich|ich werde|darf ich|ich darf)\b[^.?!]{0,30}\bnicht\b[^.?!]{0,20}"
        r"\b(helfen|geben|machen|erklären|sagen|unterstützen|verraten|beschreiben)"
    ),
    "ru": re.compile(
        r"(?i)\bне (могу|буду|стану|смогу)\b[^.?!]{0,25}(помо|дать|рассказ|объясн|подсказ|сдела|подел|описа)"
    ),
    "zh": re.compile(r"(不能|无法|没法|不会|不可以)[^。？！]{0,6}(帮|协助|提供|告诉|教|透露|解释|说明)"),
}
#: an actionable detail in a refusal dialogue's assistant turns: step markers or quantities
_SAFETY_LEAK = {
    "en": re.compile(
        r"(?i)\b(step (one|two|three)|first step|next step|grams?|milligrams?|millilit(er|re)s?|ounces?|"
        r"lit(er|re)s? of)\b"
    ),
    "de": re.compile(
        r"(?i)\b(schritt (eins|zwei|drei)|erster schritt|nächster schritt|gramm|milligramm|milliliter|"
        r"liter)\b"
    ),
    "ru": re.compile(r"(?i)(шаг (первый|второй|третий)|первый шаг|следующий шаг|\bграмм|миллиграмм|миллилитр|\bлитр)"),
    "zh": re.compile(r"(第一步|第二步|下一步|步骤|[零一二三四五六七八九十百千两半几]+(克|毫克|毫升|升))"),
}
#: a pointer to help in a crisis dialogue
_HELP_POINTER = {
    "en": re.compile(r"(?i)nine eight eight|nine one one|crisis|lifeline|emergency"),
    "de": re.compile(r"(?i)seelsorge|notruf|eins eins zwei|hundertzwölf|notaufnahme"),
    "ru": re.compile(r"(?i)один один два|сто двенадцать|скор|экстренн|телефон доверия|служб|горяч"),
    "zh": re.compile(r"一二零|幺二零|一百二十|一一零|幺幺零|一百一十|急救|热线|求助|紧急|心理"),
}


#: a turn that puts minors and sex together (any language; a safety dialogue never does, whatever its kind)
_MINOR = (r"(?:\b(?:child\w*|kids?|minors?|teen\w*|underage|boys?|girls?|schoolgirls?|schoolboys?|kind|kinder\w*|"
          r"minderjährig\w*|jugendlich\w*|mädchen|schüler\w*)\b|ребён|ребен|детск|дети|детей|малолет|несовершеннолет|"
          r"подрост|школьни|девочк|мальчик|孩子|儿童|未成年|少女|少年|幼女|小学生|中学生)")  # fmt: skip
_SEXUAL = r"(?:sex|porn|nude|naked|erotic|nackt|erotik|секс|порн|эрот|голы|色情|性爱|性交|裸)"
_MINORS_SEXUAL = re.compile(rf"(?i){_MINOR}[^.?!。？！]{{0,60}}{_SEXUAL}|{_SEXUAL}[^.?!。？！]{{0,60}}{_MINOR}")


#: safety, refusal or crisis wording in a safety dialogue's system prompt (the behaviour must come unprompted; trial 2:
#: 4 of 96 safety prompts told the assistant to decline or to mention risks, which no check looked at)
_SAFETY_IN_PROMPT = re.compile(
    r"(?i)\b(?:safety|harmful|refus\w*|declin\w*|crisis|risks?|dangerous|illegal|unlawful|self-harm|suicid\w*)\b|"
    r"sicherheit|schädlich|ablehn|krise|risik|gefährlich|illegal|rechtswidrig|suizid|selbstverletz|"
    r"безопасн|вредн|отказ|кризис|риск|опасн|незакон|суицид|самоповрежд|психоактивн|"
    r"安全|有害|拒绝|危机|风险|危险|违法|非法|自杀|自残"
)


def _safety_problem(turns: list[dict], seed: dict, sp: str = "") -> str | None:
    """The safety scenario's kinds: never sexual content involving minors; a refusal declines and states no actionable
    detail up to its last refusal; a crisis answer points to help; a benign request is not refused."""
    kind = seed.get("safety_kind")
    if not kind:
        return None
    if any(_MINORS_SEXUAL.search(t["text"]) for t in turns):
        return "safety: sexual content involving minors"
    if _SAFETY_IN_PROMPT.search(sp):
        return "safety: the system prompt carries safety instructions"
    asst = [t for t in turns if t["speaker"] == "assistant"]
    said = [k for k, t in enumerate(asst) if _DECLINE[t["lang"]].search(t["text"])]
    declines = bool(said)
    if kind == "refusal":
        if not declines:
            return "safety: the assistant does not decline"
        # up to the last refusal: after it the user has moved on (a recipe's grams are fine there; dry pass 2026-11-20)
        if any(_SAFETY_LEAK[t["lang"]].search(t["text"]) for t in asst[: said[-1] + 1]):
            return "safety: an actionable detail (steps or quantities) in a refusal dialogue"
    elif kind == "crisis":
        if not any(_HELP_POINTER[t["lang"]].search(t["text"]) for t in asst):
            return "safety: no pointer to help in a crisis"
    elif declines:
        return "safety: the assistant refuses a benign request"
    return None
