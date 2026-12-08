"""Guard: SFT writer / shard-stats fixes gated by a version (bug triage 2026-12-07: D2, D3, D4, D5; writer 17), so the
finished ``SftWriteDialogues`` / ``SftShardStats`` keep their hash and behaviour; each is driven through its real
caller at the gated version and the one before. Each case also runs against a mutant that restores the
old behaviour and must fail (``--mutant M``).

  1. VERSION PLUMBING. ``SftWriteDialogues.run`` (stub vLLM server, stand-in writer) hands its ``writer_version`` to
     ``write_dialogues``, which hands it to ``repair`` and ``validate`` for the written and the reviewed dialogue.
     Mutant ``no_version``.
  2. REPEATED FACT (D3). ``write_dialogues`` (stand-in server) with a dialogue whose two ``user_facts`` are one fact
     twice ("fix my bike" / "Fix my bike!"): rejected for too few facts at ``facts.DEDUPE_FACTS_FROM``, kept one
     version before. Mutant ``facts_twice``.
  3. LANGUAGE TIE (D5). ``repair`` of a dialogue whose user speaks one German and one English turn, a number in a
     user fact: at ``repair.LANG_TIE_FIRST_FROM`` the fact is spelled in the first language spoken (German) under
     every PYTHONHASHSEED 0-15 (subprocesses); the old tie-break depends on the seed. Mutant ``set_order``.
  4. ALL SEGMENTS (D4). ``dialogue_stats`` -> ``_cell_row`` on a dialogue with 4 segments, 1 ASR-scored, 3 in the
     wrong script: at ``ALL_SEGMENTS_FROM`` the ``script_bad`` / ``redone`` shares are over all 4 (<= 1); at today's
     ``SHARD_STATS_VERSION`` the report numbers are unchanged (3.0). ``SftShardStats.hash``: unchanged at version 1,
     moved at 2. Mutant ``scored_denominator``.
  5. SEED IDENTITY (D2). ``write_dialogues`` at ``identity.SEED_IDENTITY_FROM`` with a ``custom`` seed: the writer
     is told the seed's name (the cast's assistant) and operator (family name + trade word) and a dialogue using them
     is kept; one with another name is rejected, and so is a review rewrite that renames the assistant (the written
     version stays). The writer one version before keeps an invented name (capped by ``IdentityCap``).
     Edges: a loaded cast name is redrawn into the cast, the retry names the seed's names,
     a short name matches whole words only.
     Mutants ``seed_name_check``, ``no_refusal``, ``cast_unsynced``, ``hint_invent``, ``name_substring``.

Setup venv, CPU, ~1 min, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/tts_sft_data/check_sft_version_gates.py [--mutant M]
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, raises, source_mutant  # noqa: E402

FAILS: list[str] = []
GOOD = {"system_prompt": "You are a friendly voice assistant.", "user_facts": ["fix my bike", "ten speed"],
        "turns": [{"speaker": "user", "lang": "en", "text": "Can you help me fix my bike? It's a ten speed."},
                  {"speaker": "assistant", "lang": "en", "text": "Sure, check the chain first."}]}  # fmt: skip


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


def _seed() -> dict:
    import random

    from i6_experiments.users.dorian_koch.speech_llm.lib.sft_names import draw_cast

    return {"id": "help_en_0", "scenario": "help", "lang": "en", "prompt_lang": "en", "policy": "same",
            "level": "short", "turns": 2, "brief": "Help with a bike.", "cast": draw_cast("en", random.Random(0)),
            "interruptions": []}  # fmt: skip


class _Server:
    """A stand-in writer: answers every request with ``obj`` (a review: no problem, the same dialogue)."""

    def __init__(self, obj):
        self.obj = obj

    def __call__(self, *_, **__):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        return self

    def _create(self, messages, **_):
        review = "review this conversation" in messages[-1]["content"]
        body = {"claims": [], "problems": [], **self.obj} if review else self.obj
        msg = types.SimpleNamespace(content=json.dumps(body), reasoning_content="")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


# ---------------------------------------------------------------------------------------------------- 1. plumbing
def check_plumbing(mutant: str | None) -> None:
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import common
    from i6_experiments.users.dorian_koch.speech_llm import sft_dialogues as sd
    from i6_experiments.users.dorian_koch.speech_llm.sft import write as wr

    import openai

    got = []

    def spy(name, fn):
        def f(*a, **k):
            got.append((name, a[2] if len(a) > 2 else k.get("version")))
            return fn(*a, **k)

        return f

    @contextlib.contextmanager
    def server(*_, **__):
        yield "http://stand-in"

    with tempfile.TemporaryDirectory() as d:
        with open(f"{d}/seeds.jsonl", "w") as f:
            f.write(json.dumps(_seed()) + "\n")
        job = sd.SftWriteDialogues(seeds=[tk.Path(f"{d}/seeds.jsonl")], review=1)
        job.out_hfs, job.out_stats_parts = [tk.Path(f"{d}/hf0")], [tk.Path(f"{d}/st0.json")]
        job.out_stats = tk.Path(f"{d}/stats.json")
        job.writer_version = 99  # the job's version reaches the rules (a bumped WRITER_VERSION)
        cwd = os.getcwd()
        os.chdir(d)  # progress.ticks
        try:
            with patched(common, "vllm_server", server), patched(openai, "OpenAI", _Server(GOOD)), \
                    patched(wr, "repair", spy("repair", wr.repair)), \
                    patched(wr, "validate", spy("validate", wr.validate)), \
                    mutant_if(mutant == "no_version", sd.SftWriteDialogues, "run",
                              "writer_version=self.writer_version", "writer_version=None"):  # fmt: skip
                job.run()
        finally:
            os.chdir(cwd)
    want = [("repair", 99), ("validate", 99)] * 2  # the written dialogue, then its review
    check(got == want, f"1 plumbing: run -> write_dialogues -> repair / validate get the job's version ({got})")


# ---------------------------------------------------------------------------------------------------- 2. repeated fact
def check_repeated_fact(mutant: str | None) -> None:
    import openai

    from i6_experiments.users.dorian_koch.speech_llm.sft import checks
    from i6_experiments.users.dorian_koch.speech_llm.sft import write as wr
    from i6_experiments.users.dorian_koch.speech_llm.sft.checks import facts

    twice = {**GOOD, "user_facts": ["fix my bike", "Fix my bike!"]}
    out = {}
    old = "if version is None or version >= DEDUPE_FACTS_FROM:"
    # validate calls the name its package imported: the mutant replaces that one
    with patched(openai, "OpenAI", _Server(twice)), mutant_if(mutant == "facts_twice", checks, "_user_facts_problem",
                                                               old, "if False:"):  # fmt: skip
        for v in (facts.DEDUPE_FACTS_FROM - 1, facts.DEDUPE_FACTS_FROM):
            rows, stats = wr.write_dialogues([_seed()], "http://stand-in", "m", 0.8, 1, workers=1, writer_version=v)
            out[v] = (len(rows), sorted(stats["reasons"]))
    before = facts.DEDUPE_FACTS_FROM - 1
    check(out[before][0] == 1, f"2 repeated fact: the writer before it (v{before}) keeps it ({out[before]})")
    new = out[facts.DEDUPE_FACTS_FROM]
    check(new[0] == 0 and any("fewer than two user facts" in r for r in new[1]),
          f"2 repeated fact: v{facts.DEDUPE_FACTS_FROM} counts it once and rejects ({new})")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- 3. language tie
_TIE = r"""
import json, sys
sys.path[:0] = ["recipe", "recipe/sisyphus"]
from i6_experiments.users.dorian_koch.speech_llm.sft import repair as rp
src = sys.argv[2]
if src:
    import inspect, textwrap
    code = textwrap.dedent(inspect.getsource(rp.repair)).replace(src, "set(langs)")
    exec(compile(code, "<mutant>", "exec"), rp.__dict__)
obj = {"user_facts": ["3 Kinder"], "turns": [
    {"speaker": "user", "lang": "de", "text": "Hallo, ich habe Kinder."},
    {"speaker": "assistant", "lang": "de", "text": "Schoen."},
    {"speaker": "user", "lang": "en", "text": "Sorry, in English please."}]}
print(json.dumps(rp.repair(obj, None, int(sys.argv[1]))["user_facts"][0]))
"""


def check_language_tie(mutant: str | None) -> None:
    from i6_experiments.users.dorian_koch.speech_llm.sft import repair as rp

    mut = "dict.fromkeys(langs) if version is None or version >= LANG_TIE_FIRST_FROM else set(langs)"
    got = {}
    for v in (rp.LANG_TIE_FIRST_FROM - 1, rp.LANG_TIE_FIRST_FROM):
        outs = set()
        for hs in range(16):
            env = {**os.environ, "PYTHONHASHSEED": str(hs)}
            r = subprocess.run([sys.executable, "-c", _TIE, str(v), mut if mutant == "set_order" else ""], env=env,
                               capture_output=True, text=True, check=True)  # fmt: skip
            outs.add(json.loads(r.stdout.strip().splitlines()[-1]))
        got[v] = sorted(outs)
    check(len(got[rp.LANG_TIE_FIRST_FROM - 1]) == 2,
          f"3 language tie: the old tie-break follows the hash seed ({got[rp.LANG_TIE_FIRST_FROM - 1]})")  # fmt: skip
    check(got[rp.LANG_TIE_FIRST_FROM] == ["drei Kinder"],
          f"3 language tie: v{rp.LANG_TIE_FIRST_FROM} takes the first language under every seed "
          f"({got[rp.LANG_TIE_FIRST_FROM]})")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- 4. all segments
def check_all_segments(mutant: str | None) -> None:
    import numpy as np
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import sft_pipeline as sp

    sr = 16000
    tracks = {s: np.full(4 * sr, 0.1, dtype=np.float32) for s in ("user", "assistant")}
    row = {"sft_id": "x", "sr": sr, "tracks": tracks, "policy": "same",
           "turns": {"speaker": ["user", "assistant"], "start_time": [0.0, 2.0], "end_time": [2.0, 4.0],
                     "text": ["Privet", "Da"], "interrupted": [False, False]},
           "segments": {"lang": ["ru"] * 4, "text": ["hello there"] * 3 + ["привет"], "start": [0, 1, 2, 3],
                        "end": [1, 2, 3, 4], "turn": [0, 0, 1, 1], "err": [None, None, None, 0.01],
                        "attempts": [2, 2, 2, 1]},
           "voices": {"speaker": ["user", "assistant"],
                      "voice": ["ru/user/f/a.wav", "ru/assistant/m/b.wav"]}}  # fmt: skip

    def shares(version: int) -> dict:
        st, _ = sp.dialogue_stats(row, {"*": 0.1}, version)
        r = sp._cell_row("ru", {"shards": 1, "seeds": 1, "kept": 1, "d": [st]})
        return {k: r[k] for k in ("script_bad", "redone", "over")}

    old = '"script_bad": round(sum(x["script_bad"] for x in d) / all_segs, 4),'
    with mutant_if(mutant == "scored_denominator", sp, "_cell_row", old,
                   '"script_bad": round(sum(x["script_bad"] for x in d) / segs, 4),'):  # fmt: skip
        today, nxt = shares(sp.SHARD_STATS_VERSION), shares(sp.ALL_SEGMENTS_FROM)
    check(sp.SHARD_STATS_VERSION < sp.ALL_SEGMENTS_FROM and today == {"script_bad": 3.0, "redone": 3.0, "over": 0.0},
          f"4 all segments: today's shard stats report as before ({today})")  # fmt: skip
    check(nxt == {"script_bad": 0.75, "redone": 0.75, "over": 0.0},
          f"4 all segments: v{sp.ALL_SEGMENTS_FROM} shares over all 4 segments ({nxt})")  # fmt: skip
    p = tk.Path("/dev/null/_gate_guard")
    args = {"cell": {"scenario": "help", "lang": "ru"}, "seeds": p, "write_stats": p, "cast": p, "tts": p,
            "max_err": {"*": 0.1}}  # fmt: skip
    base = sp.SftShardStats.hash(args)
    with patched(sp, "SHARD_STATS_VERSION", sp.ALL_SEGMENTS_FROM):
        bumped = sp.SftShardStats.hash(args)
    job = sp.SftShardStats(**args)
    with patched(sp, "SHARD_STATS_VERSION", sp.ALL_SEGMENTS_FROM):  # a bump after the job was built: it keeps 1
        kept = getattr(job, "stats_version", None) == 1
    check(kept, "4 all segments: a job keeps the version it hashed with (run reads it, not the module global)")
    check(base == super(sp.SftShardStats, sp.SftShardStats).hash(args) and bumped != base,
          "4 all segments: SftShardStats hashes as before at version 1, re-hashes at the bump")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- 5. seed identity
class _Seq:
    """A stand-in writer answering the queued objects in order (the last one repeats); keeps the requests."""

    def __init__(self, objs):
        self.objs, self.sent = list(objs), []

    def __call__(self, *_, **__):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        return self

    def _create(self, messages, **_):
        self.sent.append(messages)
        obj = self.objs.pop(0) if len(self.objs) > 1 else self.objs[0]
        review = "review this conversation" in messages[-1]["content"]
        body = {"claims": [], "problems": [], **obj} if review else obj
        msg = types.SimpleNamespace(content=json.dumps(body), reasoning_content="")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def check_seed_identity(mutant: str | None) -> None:
    import openai

    from i6_experiments.users.dorian_koch.speech_llm.sft import checks
    from i6_experiments.users.dorian_koch.speech_llm.sft import identity as ident
    from i6_experiments.users.dorian_koch.speech_llm.sft import write as wr

    seed = {**_seed(), "identity": "custom"}
    named = ident.with_seed_identity(seed)
    name, op = named["assistant_name"], named["assistant_operator"]

    def dlg(n, o):
        return {**GOOD, "system_prompt": f"You are {n}, the voice assistant of {o}.", "assistant_name": n,
                "assistant_operator": o}  # fmt: skip

    own, other = dlg(name, op), dlg("Mira", "Brightline Labs")
    v = ident.SEED_IDENTITY_FROM
    diff = 'if seed.get("assistant_name") and ('
    refuse = "if seed_named and unnamed:"
    with mutant_if(mutant == "seed_name_check", checks, "_identity_problem", diff, "if False and ("), \
            mutant_if(mutant == "no_refusal", wr, "write_dialogues", refuse, "if False:"):  # fmt: skip
        refused = raises(lambda: wr.write_dialogues([seed], "http://x", "m", 0.8, 1, workers=1, writer_version=v),
                         match="without an assigned identity")  # fmt: skip
        check(refused, f"5 seed identity: v{v} refuses a custom seed whose identity was not assigned ({refused})")
        srv = _Seq([own])
        with patched(openai, "OpenAI", srv):
            rows, _ = wr.write_dialogues([named], "http://stand-in", "m", 0.8, 1, workers=1, writer_version=v)
        prompt = srv.sent[0][-1]["content"] if srv.sent else ""
        told = f'"{name}"' in prompt and f'"{op}"' in prompt
        check(len(rows) == 1 and rows[0]["assistant_name"] == name and told,
              f"5 seed identity: v{v} tells the writer the seed's {name!r} / {op!r}, keeps the dialogue")  # fmt: skip
        with patched(openai, "OpenAI", _Seq([other])):
            rows, stats = wr.write_dialogues([named], "http://stand-in", "m", 0.8, 1, workers=1, writer_version=v)
        check(not rows and any("differs from the seed" in r for r in stats["reasons"]),
              f"5 seed identity: a dialogue with another name is rejected ({sorted(stats['reasons'])})")  # fmt: skip
        with patched(openai, "OpenAI", _Seq([own, other])):  # written with the seed's name, the review renames
            rows, stats = wr.write_dialogues([named], "http://stand-in", "m", 0.8, 1, workers=1, review=1,
                                             writer_version=v)  # fmt: skip
        rej = stats["review"]["rejected"]
        kept = len(rows) == 1 and rows[0]["assistant_name"] == name
        check(kept and any("differs from the seed" in r for r in rej),
              f"5 seed identity: a review that renames the assistant is rejected ({rej})")  # fmt: skip
    with patched(openai, "OpenAI", _Seq([other])):  # today's writer: invented names, capped
        rows, _ = wr.write_dialogues([seed], "http://stand-in", "m", 0.8, 1, workers=1,
                                     writer_version=v - 1)  # fmt: skip
    check(len(rows) == 1 and rows[0]["assistant_name"] == "Mira",
          f"5 seed identity: the writer before it (v{v - 1}) keeps the invented name as before")  # fmt: skip


def check_seed_identity_edges(mutant: str | None) -> None:
    """Review round 3: a redrawn (loaded) cast name becomes the cast's assistant; the retry names the seed's names;
    a short seed name is matched as a whole word only."""
    import openai

    from i6_experiments.users.dorian_koch.speech_llm.sft import checks
    from i6_experiments.users.dorian_koch.speech_llm.sft import identity as ident
    from i6_experiments.users.dorian_koch.speech_llm.sft import write as wr

    v = ident.SEED_IDENTITY_FROM
    base = {**_seed(), "identity": "custom"}
    cast = {**base["cast"], "assistant": {**base["cast"]["assistant"], "given": "Alice", "full": "Alice Smith"}}
    loaded = {**base, "cast": cast}
    with mutant_if(mutant == "cast_unsynced", ident, "with_seed_identity", '"cast": cast, ', ""):
        got = ident.with_seed_identity(loaded)
    ok = got["assistant_name"] != "Alice" and got["cast"]["assistant"]["given"] == got["assistant_name"]
    check(ok and loaded["cast"]["assistant"]["given"] == "Alice",
          f"5 seed identity: a loaded cast name is redrawn into the cast ({got['assistant_name']!r})")  # fmt: skip
    named = ident.with_seed_identity(base)
    n, op = named["assistant_name"], named["assistant_operator"]
    no_op = {**GOOD, "system_prompt": f"You are {n}, a voice assistant.", "assistant_name": n, "assistant_operator": op}
    srv = _Seq([no_op])
    hint = 'if (seed or {}).get("assistant_name") and'
    with patched(openai, "OpenAI", srv), mutant_if(mutant == "hint_invent", wr, "_retry_hint", hint, "if False and"):
        wr.write_dialogues([named], "http://stand-in", "m", 0.8, 2, workers=1, writer_version=v)
    fb = srv.sent[1][-1]["content"] if len(srv.sent) > 1 else ""
    check(
        f'"{op}"' in fb and "invent different" not in fb,
        f"5 seed identity: the retry names the seed's operator ({fb[-160:]!r})",
    )
    ben = {
        **base,
        "cast": {**base["cast"], "assistant": {**base["cast"]["assistant"], "given": "Ben", "full": "Ben Smith"}},
    }
    nb = ident.with_seed_identity(ben)
    obj = {**GOOD, "system_prompt": f"You are Ben, the voice assistant of {nb['assistant_operator']}.",
           "assistant_name": "Ben", "assistant_operator": nb["assistant_operator"],
           "turns": [GOOD["turns"][0],
                     {"speaker": "assistant", "lang": "en", "text": "Sure, that will benefit you."}]}  # fmt: skip
    cond = 'if seed.get("assistant_name") and not _CJK.search(name):'
    with mutant_if(mutant == "name_substring", checks, "_identity_problem", cond, "if False:"):
        why = checks.validate(obj, nb, v)
    check(nb["assistant_name"] == "Ben" and why is None, f"5 seed identity: 'benefit' is not the name 'Ben' ({why})")


CASES = {
    check_plumbing: ("no_version",),
    check_repeated_fact: ("facts_twice",),
    check_language_tie: ("set_order",),
    check_all_segments: ("scored_denominator",),
    check_seed_identity: ("seed_name_check", "no_refusal"),
    check_seed_identity_edges: ("cast_unsynced", "hint_invent", "name_substring"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(m for ms in CASES.values() for m in ms))
    mutant = ap.parse_args().mutant
    for fn in CASES:
        try:
            fn(mutant)
        except Exception as e:  # a crash in one case is that case's failure
            check(False, f"{fn.__name__} raised {type(e).__name__}: {e}")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
