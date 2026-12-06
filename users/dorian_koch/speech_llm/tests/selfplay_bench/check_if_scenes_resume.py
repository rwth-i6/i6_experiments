"""Guard: ``SelfPlayPersonaIfScenes`` rejects ill-formed requirements also after a resume (state review 2026-11-07,
#21).

``parse_scenes`` marks a scenario whose B requirements are ill-formed (``build_if_prompt_b`` not ok) on the job
(``_bad_requirement``), and ``rule_reject`` drops it as ``bad_requirement``. Before: (a) the generation cache kept only
the parsed tuples, so a resumed job reused them without parsing and the marks were gone (ill-formed scenarios reached
the pool); (b) the mark was a read-modify-write of a set from up to 64 threads; (c) an attempt whose reply failed to
parse halfway still marked its first scenarios, though a retry with another reply was kept. Now the cache keeps each
reply and a resumed job parses it again (``generate_scenario_batches(reparse=True)``; no hash input changes), and a
reply's marks are added at once, under a lock, only when it parsed whole.

The real ``SelfPlayPersonaIfScenes.run`` on a fake server (``vllm_server`` / ``openai.OpenAI`` patched), 160 requests,
2 per call, every 4th with an ill-formed requirement:

  [1] fresh run, 64 threads, a tiny switch interval: every ill-formed scenario is rejected as ``bad_requirement``
  [2] resume: a second job with the first one's ``calls.jsonl`` (verify cache removed) requests no generation call and
      rejects the same scenarios. CAN FAIL: the old code kept all 40 (shown at landing; it also lost a mark in one of
      three fresh runs, 39 of 40: the thread race, and rejected the flaky call's kept retry: [3])
  [3] a retried call: attempt 1 marks a scenario and then fails to parse, attempt 2 is well-formed: not rejected
  [4] a cache entry without its reply (written before the fix) is requested again, not reused unparsed

Run from the setup root (seconds, no GPU):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_if_scenes_resume.py
"""

import contextlib
import json
import os
import shutil
import sys
import tempfile
import types
from typing import ClassVar

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
SETUP_DIR = os.getcwd()

import openai  # noqa: E402
from sisyphus import tk  # noqa: E402

import i6_experiments.users.dorian_koch.speech_llm.selfplay_bench as sb  # noqa: E402

N, PER_CALL = 160, 2
TEXTS = [f"BADREQ: name {i + 2} owls." if i % 4 == 1 else f"Name {i + 2} birds." for i in range(N)]
BAD = {f"if_{i}" for i in range(N) if i % 4 == 1}
FLAKY = "if_6"  # [3]: its call's first reply marks it, then fails to parse


class _Client:
    """Generation: one scenario per request, a bad requirement for BADREQ requests; the call holding ``FLAKY`` first
    answers with a bad requirement for it and a scenario missing ``b_who``. Verify: every check passes."""

    gen_calls: ClassVar[list] = []
    seen: ClassVar[dict] = {}
    refuse_generation = False

    def __init__(self, **_):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, *, messages, **_):
        import re

        user = messages[1]["content"]
        if messages[0]["content"] == sb.SP_IF_VERIFY_SYSTEM:
            items = re.split(r"(?m)^Item \d+\n", user)[1:]
            body = {"items": [{"i": j + 1, "keeps_all": True, "b_asks": True, "a_neutral": True, "problem": ""}
                              for j in range(len(items))]}  # fmt: skip
        else:
            if _Client.refuse_generation:
                raise AssertionError("a resumed job requested a generation call it had cached")
            _Client.gen_calls.append(user)
            reqs = re.findall(r"(?m)^\d+\. (.*)$", user.split("give each its request number.\n", 1)[1].split("\n\n")[0])
            pairs = re.findall(r"(?m)^\d+\. A: (\S+), B: (\S+)$", user)
            first = _Client.seen.setdefault(user, 0) == 0
            _Client.seen[user] += 1
            flaky = first and any(f"B{FLAKY[3:]}x" == b for _, b in pairs)
            scen = []
            for j, (q, (a, b)) in enumerate(zip(reqs, pairs)):
                bad = q.startswith("BADREQ") or (flaky and j == 0)
                s = {"request": j + 1, "name": "x", "prompt_a": f"Your name is {a}. You answer questions about "
                                                                "anything.",
                     "b_who": f"Your name is {b}.", "b_ask": "Ask for " + q,
                     "b_requirements": ["use the word “owl”"] if bad else ["it is spoken"]}  # fmt: skip
                if flaky and j == 1:
                    del s["b_who"]  # parse fails after the first scenario was marked
                scen.append(s)
            body = {"scenarios": scen}
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(body)))]
        )


def _job(src: str, pool: str):
    """The job as a new process sees it: sisyphus hands back the same Job object for the same arguments, so the
    state an earlier ``run`` left on it (``_bad_requirement``) is dropped, as a requeued job starts without it."""
    job = sb.SelfPlayPersonaIfScenes(requests=tk.Path(src), n_keep=N - len(BAD), per_call=PER_CALL)  # every good one
    job.__dict__.pop("_bad_requirement", None)
    os.makedirs(pool, exist_ok=True)
    job.out_dir = tk.Path(pool)
    return job


def _reasons(pool: str) -> dict:
    with open(os.path.join(pool, "rejected.jsonl")) as f:
        return {r["scenario"]: r["reason"] for r in map(json.loads, f)}


def main():
    orig = sb.vllm_server, openai.OpenAI, sys.getswitchinterval()
    sb.vllm_server = contextlib.contextmanager(lambda *_a, **_k: iter(["http://fake"]))
    openai.OpenAI = _Client
    sys.setswitchinterval(1e-6)  # many thread switches inside parse_scenes (the old read-modify-write lost marks)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src")
            os.makedirs(src)
            with open(os.path.join(src, "provenance.jsonl"), "w") as f:
                for i, t in enumerate(TEXTS):
                    f.write(json.dumps({"scenario": f"if_{i}", "prompt": t, "tulu_id": i, "constraints": []}) + "\n")
            with open(os.path.join(src, "names.json"), "w") as f:
                json.dump({f"if_{i}": [[f"A{i}x", "f", "ES"], [f"B{i}x", "m", "GH"]] for i in range(N)}, f)
            with open(os.path.join(src, "grader_info.json"), "w") as f:
                json.dump({f"if_{i}": "notes" for i in range(N)}, f)

            # [1] fresh run
            run1 = os.path.join(tmp, "run1")
            os.makedirs(run1)
            os.chdir(run1)
            _job(src, os.path.join(run1, "pool")).run()
            r1 = _reasons(os.path.join(run1, "pool"))
            got = {s for s, r in r1.items() if r == "bad_requirement"}
            assert got == BAD, f"fresh run: bad_requirement {len(got)} of {len(BAD)} ({sorted(BAD - got)[:5]} missed)"
            retries = int(FLAKY in {f"if_{i}" for i in range(N)})  # the flaky call's second attempt
            assert len(_Client.gen_calls) == N // PER_CALL + retries, len(_Client.gen_calls)
            print(f"  ok   [1] fresh run: all {len(BAD)} ill-formed requirements rejected (64 threads)")
            # [3] the flaky call's second reply was well-formed: its scenario is not marked
            assert FLAKY not in r1, r1.get(FLAKY)
            print(f"  ok   [3] a reply that failed to parse after marking {FLAKY} left no mark (its retry is kept)")

            # [2] resume from the generation cache
            run2 = os.path.join(tmp, "run2")
            os.makedirs(run2)
            shutil.copy(os.path.join(run1, "calls.jsonl"), run2)
            os.chdir(run2)
            _Client.refuse_generation = True
            _job(src, os.path.join(run2, "pool")).run()
            r2 = _reasons(os.path.join(run2, "pool"))
            got2 = {s for s, r in r2.items() if r == "bad_requirement"}
            assert got2 == BAD, (
                f"resumed job: bad_requirement for {len(got2)} of {len(BAD)} ill-formed scenarios (the rest kept)"
            )
            assert r2 == r1, "a resumed job rejected other scenarios than the fresh one"
            print(f"  ok   [2] resumed from calls.jsonl, no generation call: the same {len(BAD)} rejected")

            # [4] an old-format entry (no reply kept) is generated again
            run3 = os.path.join(tmp, "run3")
            os.makedirs(run3)
            with open(os.path.join(run1, "calls.jsonl")) as f, open(os.path.join(run3, "calls.jsonl"), "w") as g:
                for line in f:
                    rec = json.loads(line)
                    if rec["i"] == 0:
                        rec.pop("raw", None)
                    g.write(json.dumps(rec) + "\n")
            os.chdir(run3)
            _Client.refuse_generation, n0 = False, len(_Client.gen_calls)
            _job(src, os.path.join(run3, "pool")).run()
            assert len(_Client.gen_calls) == n0 + 1, len(_Client.gen_calls) - n0
            assert _reasons(os.path.join(run3, "pool")) == r1
            print("  ok   [4] a cached call without its reply is requested again (1 call); same rejections")
    finally:
        sb.vllm_server, openai.OpenAI = orig[:2]
        sys.setswitchinterval(orig[2])
        os.chdir(SETUP_DIR)
    print("check_if_scenes_resume: all passed")


if __name__ == "__main__":
    main()
