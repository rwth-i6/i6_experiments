"""Guard: ``AudioJudgeAgreement.run`` grades as its reference graders do, and its summary states every n.

``run`` is driven against a stub vLLM server whose replies are a function of (message, seed), as vLLM's seeded
sampling is:

  1. SAMPLING. Knowledge calls use the benchmark's ``JUDGE_SAMPLING`` (gemma's: temperature 0, fixed seed) and
     JSON mode; self-play calls use ``SelfPlayJudgeV2``'s own default temperature (built here, not copied). Mutant
     ``temp_literal``.
  2. RESEED (judge v2). A self-play reply that fails to parse under the message's seed is retried with a new seed
     (seed + attempt, as ``SelfPlayJudgeV2``) and graded; v1 (the pinned finished job) re-sends the same seed.
     Mutant ``retry_same_seed``.
  3. TRIES (judge v2). A call that always fails is tried ``SPJ2_ATTEMPTS`` times (self-play) and
     ``JUDGE_MAX_ATTEMPTS`` times (knowledge), as the reference graders; v1 3 times. Mutant ``three_tries``.
  4. COUNTS (judge v2). ``summary.json`` states how many scenarios each within-scenario Spearman mean averages
     (2 here) and per label how many conversations lack a condition (``n_dropped``, 1 here); v1 has neither. Mutants
     ``no_scenario_n``, ``drop_uncounted``.

Setup venv, CPU, ~10 s, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_audio_judge_settings.py [--mutant M]
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import types

sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe/speech_llm/full_duplex", __file__.rsplit("/", 2)[0]]

import openai  # noqa: E402
from _guardlib import patched, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import audio_judge as aj  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as kb  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import selfplay_bench as sb  # noqa: E402

FAILS: list[str] = []
MUTANTS = {
    "temp_literal": ("temperature=sb.SPJ2_TEMPERATURE", "temperature=0.7"),
    "retry_same_seed": ('kw["seed"] = (seed + attempt * v["reseed"]) % (2**31)', 'kw["seed"] = seed'),
    "three_tries": ('attempts = v["sp_tries"]', "attempts = 3"),
    "no_scenario_n": ('counts=v["counts"]', "counts=False"),
}
#: mutants of ``summarize`` (``run`` calls it through the module)
SUMMARY_MUTANTS = {
    "drop_uncounted": ('["n_dropped"] = sum(lb == label for lb, _ in sp_ids) - len(vs)', '["n_dropped"] = 0'),
}


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def sp_reply(score: int, audio: bool) -> str:
    metrics = sb.SPJ2_METRICS + (aj.SPEECH_METRICS if audio else ())
    return json.dumps({m: {"reason": "stub", "score": score} for m in metrics})


def items() -> list[dict]:
    """40 knowledge questions; 2 scenarios x 3 self-play conversations (scores vary within a scenario); one self-play
    message that parses only under a new seed (RESEED), one that always fails (FAILALL); 40 padding rows keep the
    failure share of every condition under the 5% gate."""
    out = []
    for i in range(40):
        base = {"pop": "know", "tag": "t", "i": i, "ref": i % 2, "audio": []}
        out += [{**base, "cond": c, "msg": f"know {i} {c}"} for c in ("K_text", "K_audio")]
    out += [{"pop": "know", "tag": "t", "i": 99, "ref": 1, "audio": [], "cond": "K_text", "msg": "know FAILALL"}]
    for j in range(46):
        scn, special = j % 2, {0: " RESEED", 1: " FAILALL"}.get(j, "")
        ref = {m: 1 + (j // 2) % 5 for m in sb.SPJ2_METRICS}
        base = {"pop": "sp", "tag": "L", "i": j, "id": f"c{j}", "scenario": f"s{scn}", "ref": ref, "audio": []}
        out += [
            {**base, "cond": c, "msg": f"sp {j} {c} score={1 + (j // 2) % 5}{special}"} for c in ("S_text", "S_audio")
        ]
    return out


def run(version: int, mutant: str | None) -> tuple[list[tuple[str, dict]], dict, list[dict]]:
    """``run`` of a judge-``version`` job over ``items()``: (calls as (message, kwargs), summary, rows)."""
    calls: list[tuple[str, dict]] = []

    def create(*, messages, **kw):
        msg = messages[0]["content"][0]["text"]
        calls.append((msg, dict(kw)))
        if "FAILALL" in msg:
            raise ValueError("stub judge failure")
        if msg.startswith("know"):
            content = json.dumps({"binary": int(msg.split()[1]) % 2, "quality": 4, "reasoning": "stub"})
        else:
            cond = msg.split()[2]
            base_seed = int(hashlib.md5((msg + cond).encode()).hexdigest(), 16) % (2**31)
            if "RESEED" in msg and kw.get("seed") == base_seed:
                content = "I think the conversation was fine."  # this seed's reply never parses
            else:
                content = sp_reply(int(msg.split("score=")[1].split()[0]), cond == "S_audio")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))])

    class FakeOpenAI:
        def __init__(self, *a, **k):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))

    @contextlib.contextmanager
    def server(*_a, **_k):
        yield "http://127.0.0.1:9/v1"

    its = items()
    with tempfile.TemporaryDirectory() as td:
        job = object.__new__(aj.AudioJudgeAgreement)
        job.__dict__.update(items=lambda: its, judge_model="stub", judge_version=version,
                            out_rows=types.SimpleNamespace(get_path=lambda: f"{td}/rows.jsonl"),
                            out_summary=types.SimpleNamespace(get_path=lambda: f"{td}/summary.json"))  # fmt: skip
        cwd = os.getcwd()
        os.chdir(td)
        try:
            with contextlib.ExitStack() as st:
                st.enter_context(patched(aj, "judge_audio_sr", lambda m: 16000))
                st.enter_context(patched(aj, "at_rate", lambda paths, sr: paths))
                st.enter_context(patched(common, "vllm_server", server))
                st.enter_context(patched(openai, "OpenAI", FakeOpenAI))
                if mutant in MUTANTS:
                    st.enter_context(source_mutant(aj.AudioJudgeAgreement, "run", *MUTANTS[mutant]))
                if mutant in SUMMARY_MUTANTS:
                    st.enter_context(source_mutant(aj, "summarize", *SUMMARY_MUTANTS[mutant]))
                with contextlib.redirect_stdout(open(os.devnull, "w")):
                    job.run()
            with open(f"{td}/summary.json") as f:
                summary = json.load(f)
            with open(f"{td}/rows.jsonl") as f:
                rows = [json.loads(line) for line in f]
        finally:
            os.chdir(cwd)
    return calls, summary, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted({**MUTANTS, **SUMMARY_MUTANTS}))
    mutant = ap.parse_args().mutant
    from sisyphus import tk

    ref_temp = sb.SelfPlayJudgeV2(runs={"x": tk.Path("/x/guard_audio_judge/asr")}).temperature
    for version in (2, 1):
        calls, summary, rows = run(version, mutant)
        know = [kw for m, kw in calls if m.startswith("know") and "FAILALL" not in m]
        sp = [kw for m, kw in calls if m.startswith("sp ") and "FAILALL" not in m and "RESEED" not in m]
        if version == 2:
            check(all(kw.get("temperature") == kb.JUDGE_SAMPLING["temperature"]
                      and kw.get("seed") == kb.JUDGE_SAMPLING["seed"]
                      and kw.get("response_format") == {"type": "json_object"} for kw in know),
                  f"1 knowledge calls sample as gemma's grading ({know[0]})")  # fmt: skip
            check(all(kw.get("temperature") == ref_temp for kw in sp),
                  f"1 self-play calls use SelfPlayJudgeV2's temperature {ref_temp} ({sp[0].get('temperature')})",
                  )  # fmt: skip
        reseed = [r for r in rows if r["pop"] == "sp" and r["i"] == 0]  # conversation 0 is the RESEED one
        seeds = [kw.get("seed") for m, kw in calls if "RESEED" in m and " S_text " in m]
        graded = all(r["reply"] is not None for r in reseed)
        if version == 2:
            check(graded and len(seeds) == 2 and seeds[1] == seeds[0] + 1,
                  f"2 v2: an unparsable seeded reply is retried under a new seed, graded (seeds {seeds})")  # fmt: skip
        else:
            check(not graded and len(set(seeds)) == 1,
                  f"2 v1 (pinned): retries re-send the same seed, the call fails ({len(seeds)} tries)")  # fmt: skip
        n_sp = sum(1 for m, _ in calls if "FAILALL" in m and " S_text " in m)
        n_k = sum(1 for m, _ in calls if m == "know FAILALL")
        want = (sb.SPJ2_ATTEMPTS, kb.JUDGE_MAX_ATTEMPTS) if version == 2 else (3, 3)
        check(
            (n_sp, n_k) == want, f"3 v{version}: tries of a failing self-play / knowledge call {(n_sp, n_k)} == {want}"
        )
        wn = summary["selfplay"].get("within_scenario_n")
        dropped = summary["selfplay"]["label_means_overall"]["L"].get("n_dropped")
        if version == 2:
            check(wn == {"S_text": 2, "S_audio": 2} and dropped == 1,
                  f"4 v2: the summary states the scenario counts ({wn}) and the dropped conversations ({dropped})",
                  )  # fmt: skip
        else:
            check(wn is None and dropped is None, f"4 v1 (pinned): no counts, the finished summary's format ({wn})")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
