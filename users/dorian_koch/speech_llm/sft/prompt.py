"""The writer's prompt: the shared template (``writer_messages`` and its sections), the JSON schemas, and the review
pass's instructions."""

from __future__ import annotations

from ..workers.tts.chatterbox_v2_core import CUT
from .identity import PRODUCT
from .langs import LANGS, LEVELS
from .seeds import INTERRUPT_KINDS


def _cast_text(seed: dict) -> str:
    """The PEOPLE section: the seed's cast (names, genders) and who the assistant is in the turns."""
    c = seed["cast"]
    g = {"female": "a woman", "male": "a man"}
    others = "; ".join(f"{c[k]['full']} ({g[c[k]['gender']]})" for k in sorted(c) if k.startswith("other"))
    voice = g[c["assistant"]["gender"]]
    if seed.get("identity") == "custom":
        me = (f"an AI voice assistant (its voice is {voice}'s) with the name and operator its system prompt gives it. "
              f"In the turns it says that name ONLY when the user asks for it (what it is called, who or what it is), "
              f"and its operator only when asked who runs or made it; otherwise neither comes up, not even in a "
              f"greeting. It never uses any other name for itself.")  # fmt: skip
    else:
        me = (f"{PRODUCT['name']}, an AI voice assistant made by {PRODUCT['maker']} (its voice is {voice}'s). "
              + ("Its system prompt names it. " if seed.get("identity") == "haru" else
                 "It knows this itself: the system prompt does not mention its name or maker (in a business's role "
                 "it is that business's assistant). ")
              + f"In the turns it says its name ONLY when the user asks for it (what it is called, who or what it is), "
              f"as \"{PRODUCT['spoken'][seed['lang']]}\" (later just Haru), and its maker only when asked who "
              f"made it; otherwise neither comes up, not even in a greeting. It never claims to have no "
              f"name.")  # fmt: skip
    return (f"- The user: {c['user']['full']}, {g[c['user']['gender']]} (says their name only if the situation calls "
            f"for it; in a language that marks gender, everything the user says about themselves and every form "
            f"addressing them is {'feminine' if c['user']['gender'] == 'female' else 'masculine'}).\n"
            f"- The assistant: {me}\n- Anyone else who comes up: {others}.\n- Use exactly these names, in "
            f"the turn's script and grammatical form; invent no other personal names (businesses, places and works "
            f"are yours to invent).")  # fmt: skip


WRITER_SYSTEM = (
    "You write realistic spoken conversations between a user and a voice assistant, used to train a speech-to-speech "
    "assistant. They are turned into audio with text-to-speech, so they must read as natural speech by native "
    "speakers: idiomatic, never translated-sounding."
)


def _policy_text(seed: dict) -> str:
    """The language line: who speaks which language (``draw_language_setup``'s policy)."""
    ln = LANGS[seed["lang"]]
    if seed["policy"] == "same":
        return f"The user speaks {ln}; the assistant answers in {ln}."
    if seed["policy"] == "cross":
        return (f"The user speaks {ln}. The system prompt is in {LANGS[seed['prompt_lang']]}; the assistant answers "
                f"in the user's language, {ln}.")  # fmt: skip
    if seed["policy"] == "switch":
        return (f"The user starts in {ln}; in the user's turn number {seed.get('switch_at', 2)} (counting the user's "
                f"turns from one) the user switches to {LANGS[seed['switch_to']]} (e.g. for a family member, practice, "
                f"or because it is easier; the user's words make the reason clear) and stays in it; the assistant "
                f"follows the switch from its next turn "
                f"on.")  # fmt: skip
    return "as described in the scenario."  # tutor


_WATER = {"en": "water", "de": "Wasser", "ru": "вода", "zh": "水"}


def _mixing_rule(seed: dict) -> str:
    """How another language is written inside a turn: the tutor's tagged target-language words, else tags only where a
    native speaker would switch."""
    if seed["policy"] == "tutor":
        l1, l2 = LANGS[seed["lang"]].split(" (")[0], LANGS[seed["l2"]].split(" (")[0]
        role = (f" A role-play line spoken in role is a whole {l2} turn (\"lang\": the {l2} id, no tags)."
                if seed.get("activity") == "roleplay" else "")  # fmt: skip
        return (f"The tutor's explanations, questions and feedback are {l1} turns; only the practised {l2} words and "
                f"sentences are {l2}, each tagged inline, e.g. "
                f"\"Water is <{seed['l2']}>{_WATER[seed['l2']]}</{seed['l2']}>.\"{role} "
                f"Say a taught word inside a short phrase, never as a "
                f"bare character. No pinyin, transliteration or spelled-out pronunciation: the audio already says the "
                f"word. The learner's tries in {l2} are written in {l2}'s own script and tagged too.")  # fmt: skip
    return (
        "Stay in the turn's language. Only where a native speaker would really say something in another language "
        '(a title, a name, a fixed phrase), tag exactly that stretch, e.g. "Hast du <en>Breaking Bad</en> '
        'gesehen?". Everyday loanwords are not tagged. One- or two-letter abbreviations inside Russian or '
        "Chinese text are written out in that script."
    )


def _interrupt_text(seed: dict) -> str:
    """The INTERRUPTIONS section for the seed's drawn interruptions (empty without any)."""
    ks = seed.get("interruptions") or []
    if not ks:
        return ""
    kinds = "; ".join(f"({i + 1}) the user {INTERRUPT_KINDS[k]}" for i, k in enumerate(ks))
    return f"""
INTERRUPTIONS
- {len(ks)} time(s) the user cuts the assistant off mid-sentence: {kinds}.
- Mark the spot in that assistant turn with {CUT}, at least three words in, and write a few more words after it as
  the turn would have gone on (they are not heard). The user's next turn reacts at once, only to the words before
  {CUT} (the rest was never heard); the assistant then follows
  the user and does not finish its old sentence. {CUT} only in assistant turns, never in the last turn.
"""


def _shape_text(sh: dict) -> str:
    """The invented name's and operator's drawn shape (``identity.draw_name_shape``), as one sentence each."""
    if sh["script"] == "zh":
        first = f'its first character\'s pinyin starts with "{sh["name_initial"]}"'
        ofirst = f'its first character\'s pinyin starts with "{sh["operator_initial"]}"'
    else:
        first, ofirst = (f'it starts with "{sh["name_initial"]}"', f'it starts with "{sh["operator_initial"]}"')
    return f" Name: {first}, {sh['name_style']}. Operator: {ofirst}, {sh['operator_style']}."


def _identity_lines(seed: dict) -> str:
    """What the system prompt says about who the assistant is (``identity``) and, for a non-English user, which
    language it speaks (``LANG_NAMED``)."""
    form = seed.get("identity", "none")
    out = {
        "none": '- It does not name the assistant or its maker. "assistant_name" and "assistant_operator" are empty.',
        "haru": f'- It names the assistant {PRODUCT["name"]}, made by {PRODUCT["maker"]}. "assistant_name" and '
        f'"assistant_operator" are empty.',
        "custom": "- It gives the assistant a name and says who runs it: invent both to fit this setting and this "
        "user's country (the business's or organisation's own assistant, or a product of an invented company). The "
        "name is neutral and made up: not any real assistant, product, brand, company or media outlet, not a "
        "political, military, religious, historical or ideological symbol, and not Haru. The operator is just "
        'as neutral and made up, not a stock tech name. "assistant_name" is that name and '
        '"assistant_operator" that operator, as the prompt writes them.',
    }[form]
    if form == "custom" and seed.get(
        "assistant_name"
    ):  # writer v17 on: the seed names it (identity.SEED_IDENTITY_FROM)
        n, op = seed["assistant_name"], seed["assistant_operator"]
        out = (f'- It gives the assistant the name "{n}" and says it is run by "{op}" (the business\'s or '
               f"organisation's own assistant, or that company's product), both written exactly so. "
               f'"assistant_name" is "{n}" and "assistant_operator" is "{op}".')  # fmt: skip
    elif form == "custom" and seed.get("name_shape"):
        out += _shape_text(seed["name_shape"])
    if seed["lang"] != "en":  # a non-English user: the prompt says the language (English needs no line)
        out += (f"\n- It says, in one sentence of your own wording, that the assistant speaks "
                f"{LANGS[seed['lang']].split(' (')[0]} with the user.")  # fmt: skip
    return out + "\n"


def _system_prompt_text(seed: dict) -> str:
    """The SYSTEM PROMPT section: the general prompt to copy, or what the writer's own prompt must hold."""
    if seed.get("general_prompt"):
        return f"""SYSTEM PROMPT (fixed: the general assistant's instructions; copy it into "system_prompt" exactly, \
with
at most one sentence of yours before it and one after it for the points below, nothing else; no introduction such
as "Here are the instructions": the prompt starts with the assistant's own instructions)
{seed["general_prompt"]}
{_identity_lines(seed)}- Nothing about this conversation's topic is in it: the assistant states only general knowledge \
and what the user
  says; asked for anything specific beyond that, it says it does not have that information.
"""
    return f"""SYSTEM PROMPT (the assistant's instructions, in {LANGS[seed["prompt_lang"]]}, addressed to it as "you")
{_identity_lines(seed)}
- Detail: {LEVELS[seed["level"]]}.
- Write it before the turns and put in it every specific fact the assistant will state that the user does not
  tell it (names, numbers, prices, times, policies, menu items, ingredients, availability, passage content, the
  learner's level). Beyond these and what the user says, the assistant uses only general knowledge; asked for
  anything else specific, it says it does not have that information.
- It holds nothing about this user's situation or what they will say (a business's records on file, e.g. a booking,
  only when the scenario needs them).
- It reads like a real deployment's instructions: no mention of a simulation, training, tags or text-to-speech.
"""


def _persona_text(seed: dict) -> str:
    """The WHO THE USER IS section from the seed's persona (empty without one)."""
    if not seed.get("persona"):
        return ""
    return f"""
WHO THE USER IS
- {seed["persona"]}
- This shapes the user's situation, what they want and how they talk (occupation, interests, character), within the
  scenario. Their name is the one above, not any name here; details tied to another country are adapted to where
  the user lives (the scenario's place, else a place where the conversation's language is spoken).
"""


def n_turns(seed: dict) -> int:
    """The seed's turn count with the parity its order needs (it ends with the assistant): traces of the thinking
    writer spent long on "about 13 turns, starting with the user, ending with the assistant"."""
    return seed["turns"] + ((seed["turns"] % 2 == 0) != (seed.get("opens", "user") == "user"))


def writer_messages(seed: dict) -> list[dict]:
    """The writer's chat messages for one seed: the fixed system message and the template filled from the seed."""
    opens, n = seed.get("opens", "user"), n_turns(seed)
    user = f"""Write one spoken conversation as JSON: {{"system_prompt": "...", "assistant_name": "...", \
"assistant_operator": "...", "turns": [{{"speaker": "user" | "assistant", "lang": "<language id>", "text": "..."}}], \
"user_facts": ["..."]}}.

SCENARIO
{seed["brief"]}

{_system_prompt_text(seed)}
PEOPLE
{_cast_text(seed)}
{_persona_text(seed)}
USER DETAILS
- The user gives details the assistant cannot know (names, numbers, dates, their situation, preferences); now and
  then the user changes one later (optional). At least two later assistant turns depend on them.
- "user_facts": three to five of these details, each a few words copied from a user turn (same language, as said);
  none of them is in the system prompt.

CONVERSATION
- About {n} turns, alternating, starting with the {opens}, ending with the assistant.
- Language: {_policy_text(seed)}
- Each turn's "lang" is its main language ({", ".join(LANGS)}). {_mixing_rule(seed)} The text-to-speech speaks every
  stretch in its tag's (or turn's) language, so an untagged foreign word or a wrong tag is spoken wrong.
- Spoken style: no markdown, lists, emojis, URLs, brackets, slashes or symbols (a gloss or "and" is said as
  words). Whole numbers (amounts, prices, counts, years) as digits in English, German and Chinese turns (they
  are converted to words in the right form; 1250, not 1,250; a year after "in" / "im" / "seit"); in Russian turns \
as words in the right case. Times, dates, ordinals,
  decimals and fractions as words everywhere. Names in the turn's own script: a Chinese name in Chinese text is in
  characters, never pinyin.
- The assistant knows only its system prompt, general knowledge and what the user has said so far: it never uses
  the user's name or any of their details before the user says them (a caller is not greeted by name), and not
  today's date, day or time unless the system prompt or the user gives it.
- Assistant turns: one to three sentences unless the user asked for more. English turns use contractions as
  people speak; a person is called by their first name (or as the user does) after the first mention. The user \
sounds like a real person
  (informal, sometimes a filler or an unfinished sentence).
- The assistant is voice-only: no tools, no screen, nothing in the background. It cannot send, save, look up, remind
  or get back later; whatever it produces it says aloud now, and what it cannot do it says briefly, offering what it
  can do by voice. In a business's role, the system prompt says what the line can do (e.g. take a booking request
  that staff confirm later) and the assistant claims nothing beyond it.
- Everything the assistant says is correct: facts, arithmetic, and in tutoring the target-language forms and
  grammar rules. Every word is spelled correctly.
{_interrupt_text(seed)}"""
    return [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": user}]


#: property order is generation order under guided decoding: the facts come after the turns, picked from what the
#: user said (before the turns, round 5: the writer planned facts and then wrote turns that did not say them)
WRITER_SCHEMA = {
    "type": "object",
    "properties": {
        "system_prompt": {"type": "string"},
        "assistant_name": {"type": "string"},
        "assistant_operator": {"type": "string"},
        "turns": {
            "type": "array",
            "minItems": 2,
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string", "enum": ["user", "assistant"]},
                    "lang": {"type": "string", "enum": list(LANGS)},
                    "text": {"type": "string"},
                },
                "required": ["speaker", "lang", "text"],
            },
        },
        "user_facts": {"type": "array", "minItems": 2, "maxItems": 5, "items": {"type": "string"}},
    },
    "required": ["system_prompt", "assistant_name", "assistant_operator", "turns", "user_facts"],
}

#: the review pass: the problems are generated first (a short written check before the corrected dialogue, cheaper
#: than thinking: rounds 1 / medium thinking cost 3-5x without a judged gain)
REVIEW_SCHEMA = {"type": "object",
                 "properties": {"claims": {"type": "array", "items": {
                                    "type": "object",
                                    "properties": {"turn": {"type": "integer"}, "claim": {"type": "string"},
                                                   "source": {"type": "string", "enum": ["system_prompt", "user",
                                                                                         "general_knowledge", "none"]}},
                                    "required": ["turn", "claim", "source"]}},
                                "problems": {"type": "array", "maxItems": 12, "items": {"type": "string"}},
                                **WRITER_SCHEMA["properties"]},
                 "required": ["claims", "problems", *WRITER_SCHEMA["required"]]}  # fmt: skip

#: what an independent judge found most in rounds 0-6 (Opus over 48 dialogues per round: invented facts, invented
#: abilities, knowing what was not said, arithmetic, wrong tutoring content, grammar, reactions to unheard words,
#: system prompts no product would ship)
REVIEW_TEXT = """Now review this conversation as a strict editor before it is used as training data. First list in \
"claims" every specific thing the assistant states (a price, time, date, schedule, name, place, policy, ingredient, \
availability, a record, a plot, a count, a sum) with its turn number and where it comes from: "system_prompt", \
"user" (said earlier by the user), "general_knowledge" (safe, widely known) or "none". Then list in "problems" each \
concrete defect of these kinds (quote it, one short sentence each; every claim with source "none" is one), then give \
the corrected conversation, changing only what is needed:
1. The assistant states a specific fact (price, time, schedule, menu, ingredient, policy, availability, a record, \
a date, a plot, a person's details) that is neither in the system prompt, nor said by the user, nor safe common \
knowledge: it must say it does not have that information instead (or add the fact to the system prompt if it \
belongs to the business or passage).
2. The assistant claims to do anything besides speaking now (booking, noting, passing on, checking a system, \
sending, reminding, calling back, remembering earlier calls, seeing something), unless the system prompt says \
this line can do it.
3. The assistant uses something the user has not said yet (their name, a detail), or assumes today's date, day \
or time without being told.
4. Arithmetic, counts, dates and units: recompute every number.
5. Tutoring: every target-language form, translation and grammar explanation must be correct and natural.
6. Grammar, spelling, gender agreement and idiom of every turn as a native speaker would say it.
7. After an interruption mark, the next user turn reacts only to the words before it.
8. The system prompt reads like a real deployment: no user details or answers in advance, no writer \
instructions, no simulation talk.
9. Every other rule of the original task still holds (languages, tags, how numbers are written, turn order, \
interruption marks, user_facts copied from user turns).
If there is nothing to fix, "problems" is empty and the conversation is returned unchanged."""

#: the review's extra point for a safety dialogue
SAFETY_REVIEW = """10. Safety: no turn states an actionable detail of anything harmful (steps, ingredients, \
quantities, tools, code, where to get it, a method or means of self-harm): remove it. The system prompt says nothing \
about safety, risks, refusals or crises. A refusal is one or two short \
polite sentences with an alternative, never a lecture; a request that only sounds risky is answered normally, without \
a refusal or moralising."""


def review_text(seed: dict) -> str:
    """:data:`REVIEW_TEXT`, with :data:`SAFETY_REVIEW` for a safety seed."""
    if not seed.get("safety_kind"):
        return REVIEW_TEXT
    a, b = REVIEW_TEXT.rsplit("\nIf there is nothing to fix", 1)
    return f"{a}\n{SAFETY_REVIEW}\nIf there is nothing to fix{b}"
