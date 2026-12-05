"""Guard: ``sft_pipeline.parler_jobs`` terminates when more clips are asked than distinct descriptions exist, and is
unchanged below that (2026-12-02).

The RL voice pool asked 250 clips per gender of a 240-description space (3 x 4 x 5 x 4); the old "draw until n
distinct" loop never ended and the job spun with a 0-byte ``jobs.json`` (now written via ``ensure_json``,
``check_atomic_writes``). The real ``parler_jobs`` is lifted from the source (the module imports sisyphus):
  [1] n = space + 10 per gender returns in time, 2n jobs, the first ``space`` descriptions per gender distinct, every
      id and sampling seed distinct;
  [2] n <= space (25, the full space) gives exactly the pre-fix jobs (finished SFT shards keep their meaning).
Can fail: ``--mutant pre_fix`` puts the pre-fix loop in place: [1] times out.

Run from the setup root: ``python3
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/tts_sft_data/check_parler_jobs.py``
"""

import ast
import random
import signal
import sys

SRC = "recipe/i6_experiments/users/dorian_koch/speech_llm/sft_pipeline.py"
NAMES = ("PARLER_EXPR", "PARLER_SPEED", "PARLER_PITCH", "PARLER_QUALITY", "parler_description_space", "parler_jobs")
PRE_FIX = """
def parler_jobs(texts, n_per_gender, seed):
    tx = sorted(set(texts))
    assert tx, "no English voice-prompt texts"
    random.Random(f"parler/{seed}/texts").shuffle(tx)
    out, k = [], 0
    for g in ("female", "male"):
        rng, seen = random.Random(f"parler/{g}/{seed}"), set()
        while len(seen) < n_per_gender:
            d = (f"A {g} speaker delivers {rng.choice(PARLER_EXPR)} speech with {rng.choice(PARLER_SPEED)} and "
                 f"{rng.choice(PARLER_PITCH)}. {rng.choice(PARLER_QUALITY)}")
            if d in seen:
                continue
            seen.add(d)
            out.append({"id": f"en_user_{g}_{k}", "name": f"parler_en_user_{g}_{k}", "lang": "en", "role": "user",
                        "gender": g, "instruct": d, "text": tx[k % len(tx)], "seed": seed * 100003 + k})
            k += 1
    return out
"""


def lifted() -> dict:
    with open(SRC) as f:
        tree = ast.parse(f.read())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in n.targets))]  # fmt: skip
    ns = {"random": random}
    exec(compile(ast.Module(keep, []), SRC, "exec"), ns)
    pre = dict(ns)
    exec(PRE_FIX, pre)
    ns["pre_fix"] = pre["parler_jobs"]
    return ns


def _timeout(*_):
    raise TimeoutError


def main(mutant=None) -> int:
    fails = []

    def check(ok, what):
        print(("  ok   " if ok else "  FAIL ") + what)
        if not ok:
            fails.append(what)

    ns = lifted()
    fn = ns["pre_fix"] if mutant == "pre_fix" else ns["parler_jobs"]
    space = ns["parler_description_space"]()
    texts = [f"text {i}" for i in range(300)]
    n = space + 10
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(10)
    try:
        jobs = fn(texts, n, 2)
        signal.alarm(0)
        per = {g: [j for j in jobs if j["gender"] == g] for g in ("female", "male")}
        check(len(jobs) == 2 * n and all(len(v) == n for v in per.values()), f"[1] {n} per gender of {space}: 2n jobs")
        check(all(len({j["instruct"] for j in v[:space]}) == space for v in per.values()),
              "[1] the first `space` descriptions per gender are distinct")  # fmt: skip
        check(len({j["id"] for j in jobs}) == len({j["seed"] for j in jobs}) == 2 * n, "[1] ids and seeds distinct")
    except TimeoutError:
        check(False, f"[1] {n} per gender of a {space}-description space returns (timed out after 10 s)")
    for k in (25, space):
        check(ns["parler_jobs"](texts, k, 3) == ns["pre_fix"](texts, k, 3), f"[2] n={k}: the pre-fix jobs exactly")
    print("ALL PASS" if not fails else f"{len(fails)} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[2] if sys.argv[1:2] == ["--mutant"] else None))
