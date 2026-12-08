"""Guard: the SFT dialogue writer's threads count into ``stats`` without losing counts (``sft.write``, 2026-12-07).

The bug: ``write_dialogues``' writer threads (``workers`` in flight) updated ``stats`` (rejection reasons, per
scenario, examples, review counts) with unlocked read-modify-writes: an interleaved pair lost an increment, and the
example caps could be exceeded. Report numbers only (``stats_<i>.json`` -> ``SftShardStats`` / ``SftDataReport``); no
dialogue row reads them.

The real ``write_dialogues`` runs 64 threads against a stub OpenAI client: some seeds are rejected on every try, the
others kept and then rejected on every review pass. The rejection reason's hash sleeps (the GIL is released inside each
read-modify-write), so unlocked updates interleave for sure:

  [1] reasons, reasons per scenario, review rejections and never-clean counts are exact; at most 3 examples per
      scenario and reason.
  [2] CAN FAIL: the lock replaced by a no-op (source mutant of ``write_dialogues``) loses counts.

Run from the setup root (CPU, seconds):
    CUDA_HOME=/usr .venv/bin/python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/tts_sft_data/check_sft_write_stats.py
"""

import json
import os
import sys
import time
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))  # the tests/ root: _guardlib
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import source_mutant  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.sft import write as W  # noqa: E402

N_REJECT, N_KEEP, TRIES, REVIEW = 60, 30, 3, 2
FAILS: list[str] = []


def check(ok, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class SlowReason(str):
    """A rejection reason whose hash sleeps: every dict update on it yields the GIL mid read-modify-write."""

    def __hash__(self):
        time.sleep(0.0005)
        return str.__hash__(self)


class Client:
    """``openai.OpenAI`` stand-in: writer requests get a dialogue, review requests a review."""

    def __init__(self, **_):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    @staticmethod
    def create(*, messages, **_):
        review = len(messages) > 1 and messages[-1]["role"] == "user" and messages[-1]["content"] == "REVIEW"
        body = {"kind": "review", "problems": ["x"], "claims": []} if review else {"kind": "writer"}
        msg = types.SimpleNamespace(content=json.dumps({**body, "system_prompt": "s", "user_facts": []}))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def validate(obj, seed, *_):
    if obj.get("kind") == "review":
        return SlowReason("review rejected")
    return SlowReason("writer rejected") if seed["reject"] else None


def run() -> dict:
    seeds = [{"id": f"sc{i % 4}_{i}", "scenario": f"sc{i % 4}", "lang": "en", "prompt_lang": "en", "policy": "p",
              "level": 1, "reject": i < N_REJECT} for i in range(N_REJECT + N_KEEP)]  # fmt: skip
    sys.modules["openai"] = types.SimpleNamespace(OpenAI=Client)
    ids = types.SimpleNamespace(take=lambda obj, seed: None)
    old = {k: getattr(W, k) for k in ("validate", "repair", "writer_messages", "review_text", "to_tts_dialogue")}
    W.validate, W.repair, W.to_tts_dialogue = validate, (lambda obj, seed, *_: obj), (lambda obj, seed, *_: {})
    W.writer_messages, W.review_text = (lambda seed: [{"role": "system", "content": "w"}]), (lambda seed: "REVIEW")
    try:
        _rows, stats = W.write_dialogues(seeds, "http://stub", "m", 0.8, TRIES, workers=64, review=REVIEW,
                                         identities=ids)  # fmt: skip
    finally:
        for k, v in old.items():
            setattr(W, k, v)
    return stats


def exact(st: dict) -> tuple[bool, str]:
    by = {sc: v.get("writer rejected", 0) for sc, v in st["reasons_by_scenario"].items()}
    rv = st["review"]
    ex = max(len(v) for v in st["examples"].values())
    got = (st["reasons"].get("writer rejected"), sum(by.values()), rv["rejected"].get("review rejected"),
           rv["never_clean"], st["kept"])  # fmt: skip
    want = (N_REJECT * TRIES, N_REJECT * TRIES, N_KEEP * REVIEW, N_KEEP, N_KEEP)
    return got == want and ex <= 3 * 4, f"(reasons, per scenario, review rejected, never clean, kept) {got} vs {want}"


if __name__ == "__main__":
    ok, detail = exact(run())
    check(ok, f"[1] 64 threads: every count exact, example caps held {detail}")
    nolock = "lock = __import__('contextlib').nullcontext()"
    with source_mutant(W, "write_dialogues", "lock = threading.Lock()", nolock):
        lost, mdetail = exact(run())
    check(not lost, f"[2] CAN FAIL: no lock -> counts lost {mdetail}")
    if FAILS:
        print(f"\nFAILED ({len(FAILS)}):\n  " + "\n  ".join(FAILS))
        sys.exit(1)
    print("\nALL CHECKS PASSED")
