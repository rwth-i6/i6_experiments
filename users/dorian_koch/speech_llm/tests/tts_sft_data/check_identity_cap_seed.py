"""Guard (bug D6, see its row in bugs-2026-12-07.md): the identity cap of ``SftWriteDialogues`` holds when the seeds
are drawn, so the kept dialogues are the same for any worker count and finishing order. Real ``run`` with a stand-in
writer, the assignment order, per-language capacity, the old finish-time cap below writer 17. Mutants: ``no_seed_cap``,
``finish_cap``, ``list_order``, ``no_cast_check``. Setup venv, CPU, ~1 min: ``CUDA_HOME=/usr .venv/bin/python <file>``.
"""

import argparse
import collections
import contextlib
import json
import os
import random
import re
import sys
import tempfile
import time
import types
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, raises, source_mutant  # noqa: E402

FAILS: list[str] = []
N_SEEDS, N_SHARDS = 90, 3
GIVEN3 = ["Mira", "Lena", "Tom"]
STATES = re.compile(r'the name "(.+?)" and says it is run by "(.+?)"')


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


def _seeds(lang: str, n: int, collide: bool, custom_every: int = 1) -> list[dict]:
    """``n`` seeds, every ``custom_every``-th custom; ``collide``: every cast assistant is one of 3 given names."""
    from i6_experiments.users.dorian_koch.speech_llm.lib.sft_names import draw_cast

    out = []
    for i in range(n):
        cast = draw_cast(lang, random.Random(i))
        if collide:
            g = GIVEN3[i % 3]
            cast["assistant"] = {"gender": "female", "given": g, "family": "Roth", "full": f"{g} Roth"}
        out.append({"id": f"c{i:04d}", "scenario": "help", "lang": lang, "prompt_lang": lang, "policy": "same",
                    "level": "short", "turns": 2, "brief": f"Help with a bike. [c{i:04d}]", "cast": cast,
                    "interruptions": [], "identity": "custom" if i % custom_every == 0 else "none"})  # fmt: skip
    return out


class _Writer:
    """A stand-in writer: uses the name and operator its prompt states (an old writer invents one of 3 names), after
    ``delay[seed id]`` seconds, so the dialogues finish in the order of the delays."""

    def __init__(self, delay: dict):
        self.delay = delay

    def __call__(self, *_, **__):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        return self

    def _create(self, messages, **_):
        text = "\n".join(m["content"] for m in messages)
        sid = re.findall(r"\[(c\d{4})\]", text)[0]
        time.sleep(self.delay[sid])
        m = STATES.search(text)
        name, op = m.groups() if m else (GIVEN3[int(sid[1:]) % 3], f"{GIVEN3[int(sid[1:]) % 3]} Labs")
        obj = {"system_prompt": f"You are {name}, the voice assistant of {op}.", "assistant_name": name,
               "assistant_operator": op, "user_facts": ["fix my bike", "ten speed"],
               "turns": [{"speaker": "user", "lang": "en", "text": "Can you help me fix my bike? It's a ten speed."},
                         {"speaker": "assistant", "lang": "en", "text": "Sure, check the chain first."}]}  # fmt: skip
        msg = types.SimpleNamespace(content=json.dumps(obj), reasoning_content="")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def _run_job(seeds: list[dict], workers: int, delay: dict, **job_kw) -> list[tuple]:
    """``SftWriteDialogues.run`` over ``N_SHARDS`` shards of ``seeds``: ``[(id, name, operator)]`` of the kept rows."""
    import openai
    from datasets import load_from_disk
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import common
    from i6_experiments.users.dorian_koch.speech_llm import sft_dialogues as sd

    @contextlib.contextmanager
    def server(*_, **__):
        yield "http://stand-in"

    k = len(seeds) // N_SHARDS
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i in range(N_SHARDS):
            with open(f"{d}/seeds{i}.jsonl", "w") as f:
                f.writelines(json.dumps(s) + "\n" for s in seeds[i * k : (i + 1) * k])
            paths.append(tk.Path(f"{d}/seeds{i}.jsonl"))
        job = sd.SftWriteDialogues(seeds=paths, workers=workers, max_tries=1, **job_kw)
        job.out_hfs = [tk.Path(f"{d}/hf{i}") for i in range(N_SHARDS)]
        job.out_stats_parts = [tk.Path(f"{d}/st{i}.json") for i in range(N_SHARDS)]
        job.out_stats = tk.Path(f"{d}/stats.json")
        cwd = os.getcwd()
        os.chdir(d)  # progress.ticks
        try:
            with patched(common, "vllm_server", server), patched(openai, "OpenAI", _Writer(delay)):
                job.run()
        finally:
            os.chdir(cwd)
        stats = [json.loads(Path(f"{d}/st{i}.json").read_text()) for i in range(N_SHARDS)]
        return sorted((r["id"], r["assistant_name"], r["assistant_operator"])  # an empty shard has no dataset to load
                      for i, st in enumerate(stats) if st["kept"] for r in load_from_disk(f"{d}/hf{i}"))  # fmt: skip


def _worst(rows: list[tuple]) -> int:
    from i6_experiments.users.dorian_koch.speech_llm.sft.checks.identity import operator_stem

    names = collections.Counter(n.lower() for _, n, _ in rows)
    stems = collections.Counter(operator_stem(o) for _, _, o in rows)
    return max(max(names.values(), default=0), max(stems.values(), default=0))


def _delays(ids: list[str], order: str) -> dict:
    ids = sorted(ids)
    if order == "shuffled":
        random.Random(7).shuffle(ids)
    return {s: 0.003 * k for k, s in enumerate(ids if order != "descending" else ids[::-1])}


def check_real_run(mutant: str | None) -> None:
    from i6_experiments.users.dorian_koch.speech_llm import sft_dialogues as sd
    from i6_experiments.users.dorian_koch.speech_llm.sft import identity as ident
    from i6_experiments.users.dorian_koch.speech_llm.sft import write as wr
    from i6_experiments.users.dorian_koch.speech_llm.sft.checks.identity import identity_cap

    seeds = _seeds("en", N_SEEDS, collide=True)
    ids, cap = [s["id"] for s in seeds], identity_cap(N_SEEDS)
    no_cap = "if all(used[k] < cap for k in keys(out[i])):"
    take = "(None if seed_named else identities.take(obj, seed))"
    seed_cap_off = mutant in ("no_seed_cap", "finish_cap")
    # ``run`` calls the names ``sft_dialogues`` bound at import: patch them there too (sd is imported before)
    with mutant_if(seed_cap_off, ident, "assign_seed_identities", no_cap, "if True:"), \
            mutant_if(mutant == "finish_cap", wr, "write_dialogues", take, "identities.take(obj, seed)"), \
            patched(sd, "assign_seed_identities", ident.assign_seed_identities), \
            patched(sd, "write_dialogues", wr.write_dialogues):  # fmt: skip
        got = {(w, o): _run_job(seeds, w, _delays(ids, o)) for w, o in ((1, "ascending"), (8, "descending"),
                                                                       (64, "shuffled"))}  # fmt: skip
    first = got[(1, "ascending")]
    check(all(r == first for r in got.values()),
          f"1 the written ids and identities are the same under 1/8/64 workers and 3 completion orders "
          f"({ {k: len(v) for k, v in got.items()} })")  # fmt: skip
    check(len(first) == N_SEEDS, f"1 nothing is dropped for its identity ({len(first)} of {N_SEEDS} kept)")
    check(_worst(first) <= cap, f"1 no name or operator stem exceeds the cap {cap} (most used: {_worst(first)})")
    names = {n for _, n, _ in first}
    check(len(names) > 3, f"1 the 3 colliding cast names were redrawn ({len(names)} names)")
    check(wr.SEED_IDENTITY_FROM == ident.SEED_IDENTITY_FROM, "1 write and identity share the version constant")


def check_order(mutant: str | None) -> None:
    from i6_experiments.users.dorian_koch.speech_llm.sft import identity as ident

    seeds = _seeds("en", N_SEEDS, collide=True)
    ref = {s["id"]: (s["assistant_name"], s["assistant_operator"]) for s in ident.assign_seed_identities(seeds)}
    shuffled = list(seeds)
    random.Random(3).shuffle(shuffled)
    by_id = 'sorted(range(len(seeds)), key=lambda i: seeds[i]["id"])'
    with mutant_if(mutant == "list_order", ident, "assign_seed_identities", by_id, "range(len(seeds))"):
        a = {s["id"]: (s["assistant_name"], s["assistant_operator"]) for s in ident.assign_seed_identities(shuffled)}
        again = ident.assign_seed_identities(ident.assign_seed_identities(seeds)[:30])
    check(a == ref, "2 a shuffled seed list gets every seed's identity as in id order")
    check(all(s["assistant_name"] == ref[s["id"]][0] for s in again), "2 a second call over a part changes nothing")
    out = ident.assign_seed_identities(seeds)
    rest = lambda s: {k: v for k, v in s.items() if k not in ("cast", "assistant_name", "assistant_operator")}  # noqa: E731
    others = lambda s: {k: v for k, v in s["cast"].items() if k != "assistant"}  # noqa: E731
    check(all(rest(o) == rest(s) and others(o) == others(s) for o, s in zip(out, seeds)),
          "2 a redraw changes only the cast's assistant and assistant_* (brief, request, others stay)")  # fmt: skip
    no_cast = {k: v for k, v in seeds[0].items() if k != "cast"}
    with mutant_if(mutant == "no_cast_check", ident, "assign_seed_identities",
                   'if "cast" not in seeds[i]:', "if False:"):  # fmt: skip
        why = raises(lambda: ident.assign_seed_identities([no_cast]), match="without a cast")
    check(why, f"2 a custom seed without a cast raises ({why})")


def check_capacity(mutant: str | None) -> None:
    from i6_experiments.users.dorian_koch.speech_llm.sft import identity as ident
    from i6_experiments.users.dorian_koch.speech_llm.sft.checks.identity import identity_cap, operator_stem

    for lang in ("en", "de", "ru", "zh"):
        t0 = time.time()
        out = [s for s in ident.assign_seed_identities(_seeds(lang, 1000, False, 2)) if "assistant_name" in s]
        cap = identity_cap(1000)
        used = collections.Counter(s["assistant_name"].lower() for s in out)
        stems = collections.Counter(operator_stem(s["assistant_operator"]) for s in out)
        worst = max(*used.values(), *stems.values())
        check(
            worst <= cap,
            f"3 {lang}: 500 custom seeds of 1,000 fit under the cap {cap} (worst {worst}, {time.time() - t0:.1f}s)",
        )


def check_old_writer(mutant: str | None) -> None:
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import sft_dialogues as sd
    from i6_experiments.users.dorian_koch.speech_llm.sft import identity as ident
    from i6_experiments.users.dorian_koch.speech_llm.sft.checks.identity import identity_cap

    seeds = _seeds("en", N_SEEDS, collide=True)
    ids, cap, old = [s["id"] for s in seeds], identity_cap(N_SEEDS), ident.SEED_IDENTITY_FROM - 1
    a = _run_job(seeds, 64, _delays(ids, "ascending"), writer_version=old)
    b = _run_job(seeds, 64, _delays(ids, "descending"), writer_version=old)
    check(
        0 < len(a) < N_SEEDS and _worst(a) <= cap,
        f"4 v{old}: the finish-time cap holds ({len(a)} of {N_SEEDS} kept, most used {_worst(a)} <= {cap})",
    )
    check(a != b, f"4 v{old}: which dialogues are kept follows the completion order, as before")
    new = sd.SftWriteDialogues(seeds=[tk.Path("/dev/null/_cap_guard")])
    check(sd.WRITER_VERSION >= ident.SEED_IDENTITY_FROM and new.writer_version == sd.WRITER_VERSION,
          f"4 a new job writes at WRITER_VERSION {sd.WRITER_VERSION} (>= {ident.SEED_IDENTITY_FROM})")  # fmt: skip


CASES = {
    check_real_run: ("no_seed_cap", "finish_cap"),
    check_order: ("list_order", "no_cast_check"),
    check_capacity: (),
    check_old_writer: (),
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
