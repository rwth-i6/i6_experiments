"""Guard: the LLM-written system-prompt pool (``system_prompts.pool.SystemPromptPool``), 2026-12-13.

WHY. MT v10 draws knowledge-task and generic self-play prompts from this pool. Its filters are what keep a voice
model's prompts speakable (ASCII, no written-medium asks), varied (no near-duplicate base prompt) and split cleanly
(a held-out base takes all its rewrites with it). A filter that silently stops applying still writes a plausible pool.
Each item drives the real code without an LLM:

  1. FOLD. ``fold_ascii`` maps typographic quotes / dashes / non-breaking spaces / euro signs, drops accents, joins
     lines, strips wrapping quotes; anything else non-ASCII, or nothing left, is None.
  2. REJECT. ``reject_reason``: a word count outside the bounds and each written-medium ask are rejected; a plain
     prompt (and words like "linked" or "tablespoon") is kept.
  3. CALLS. ``SystemPromptPool.calls``: deterministic for a seed, every kind and level present, ``per_call`` items per
     call, ``REWRITES`` distinct styles per item, a "person" identity's name drawn from the name pool, the form drawn
     from ``FORMS``; the request names each item's topic and styles.
  4. FILTER. ``SystemPromptPool.filter`` on a fake reply: a near-duplicate base, a non-ASCII base and a written-medium
     base are dropped with their reason; a rewrite equal to its base or to a sibling rewrite, or asking for a bullet
     list, is dropped alone; ids are ``<base_id>-<variant>``; every variant of a base carries its
     base's split; a failed call (None) is skipped.
     ACROSS BASES: a later call's base equal to an earlier base's rewrite, and a later rewrite repeating an earlier
     base, are dropped as near duplicates, so no text sits in two groups (it could land in both splits).
  5. HASH. editing the generator text (``PoolSpec.styles``) moves the job id; the seed moves it; the same arguments
     keep it.
  6. LABELS. ``apply_labels``: a base labelled a user request drops its whole group, a rewrite labelled one drops
     alone, the forbids label is copied, a group whose check failed is kept unlabelled; the check schema asks both
     labels.
  CAN FAIL: ``--mutant`` runs item 4 with ``reject_reason`` returning None (no filter); ``--mutant dedup`` with
  ``ngrams`` returning an empty set (no deduplication); ``--mutant requests`` runs item 6 with the user-request label
  ignored: each must fail.

Setup venv, login node, seconds:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_system_prompt_pool.py [--mutant]
"""

import dataclasses
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import tk  # noqa: E402

import i6_experiments.users.dorian_koch.speech_llm.system_prompts.pool as sp  # noqa: E402

MUTANT = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv[:-1] else "--mutant" in sys.argv
NAMES = {"DE": [["Anna", "f"], ["Jonas", "m"]], "JP": [["Yuki", "u"]], "BR": [["Joao", "m"], ["Ana", "f"]]}


def check_fold() -> None:
    assert sp.fold_ascii("“You’re  the host – be calm…”") == "You're the host - be calm...", \
        sp.fold_ascii("“You’re  the host – be calm…”")  # fmt: skip
    assert sp.fold_ascii("Café owner José,\nfriendly") == "Cafe owner Jose, friendly"
    assert sp.fold_ascii("tickets cost 5€") == "tickets cost 5 euros"
    for bad in ("你好 assistant", "   ", "", "“”", "smile \U0001f600"):
        assert sp.fold_ascii(bad) is None, bad
    print("[1] fold: typographic marks mapped, accents dropped, the rest refused")


def check_reject(reject) -> None:
    assert reject(None, 1, 8) is not None
    assert reject("Be kind and brief.", 1, 8) is None
    assert reject("one two three four five six seven eight nine", 1, 8) == "length"
    assert reject("Hi", 3, 8) == "length"
    for medium in ("Give a bullet list of tips.", "Send them a link to the menu.", "Reply with an emoji at the end.",
                   "Show a table of prices.", "Email the caller a summary.", "Use markdown headers."):  # fmt: skip
        assert reject(medium, 1, 0) == "written medium", medium
    for fine in ("You are a chef; add a tablespoon of salt.", "Help with linked lists in Python, spoken plainly."):
        assert reject(fine, 1, 0) is None, fine
    print("[2] reject: length bounds and written-medium asks refused, plain prompts kept")


def job(names_path: str, **kw) -> sp.SystemPromptPool:
    return sp.SystemPromptPool(names=tk.Path(names_path), **{"spec": sp.POOL_V2, **kw})


def check_calls(j: sp.SystemPromptPool) -> None:
    a, b = j.calls(NAMES), j.calls(NAMES)
    assert a == b, "calls() not deterministic for a seed"
    spec = j.spec
    assert {c.kind for c in a} == {k.name for k in spec.kinds}
    assert {c.level for c in a} == {lv.name for lv in spec.levels}
    pool_names = {n for v in NAMES.values() for n, _ in v}
    persons = 0
    for c in a:
        assert len(c.items) == j.per_call
        for it in c.items:
            assert len(set(it.styles)) == spec.rewrites and set(it.styles) <= set(spec.styles)
            assert it.form in dict(spec.forms) and it.topic in spec.topics
            assert it.topic in c.user and all(s in c.user for s in it.styles)
            if it.identity.kind == "person":
                persons += 1
                assert it.identity.name in pool_names and it.identity.name in it.identity_text
    assert persons > 0, "no person identity drawn"
    assert abs(sum(w for _, w in spec.forms) - 1) < 1e-9
    print(f"[3] calls: {len(a)} deterministic calls, all kinds and levels, {persons} names from the pool")


def fake(j: sp.SystemPromptPool) -> tuple[list, list]:
    """Three calls: call 0 with per_call prompts (some bad), call 1 failed (None), call 2 repeating call 0's texts."""
    calls = j.calls(NAMES)[:3]
    calls = [dataclasses.replace(c, level="short") for c in calls]
    base_ok = "You are a calm guide who explains the night sky to curious callers in simple words."
    prompts = [
        {"prompt": base_ok, "rewrites": [base_ok, "Explain the stars very simply to everyone who calls tonight.",
                                         "Give a bullet list of planets."]},
        # near duplicate of the first (shares a 6-gram)
        {"prompt": "Be a calm guide who explains the night sky to curious kids.", "rewrites": ["a", "b", "c"]},
        {"prompt": "Sei un assistente 你好 gentile per tutti.", "rewrites": ["a", "b", "c"]},
        {"prompt": "Reply with an emoji after each answer, friendly host.", "rewrites": ["a", "b", "c"]},
    ]
    prompts += [{"prompt": f"Talk about topic number {k} with warmth and patience always.",
                 "rewrites": [f"topic {k} warmly", f"warm talk on {k}", f"patient chat {k}"]}
                for k in range(j.per_call - len(prompts))]  # fmt: skip
    # call 2: its first base is call 0's kept rewrite (dropped with its group), its second base is new but one rewrite
    # repeats call 0's base (dropped alone)
    later = [{"prompt": "Explain the stars very simply to everyone who calls tonight.", "rewrites": ["x", "y", "z"]},
             {"prompt": "You coach runners before their first marathon with calm advice.",
              "rewrites": [base_ok, "coach new runners calmly", "marathon coach, calm"]}]  # fmt: skip
    later += [{"prompt": f"Prompt {k} on bread {k} baked at {k} home {k} slowly.",  # every 6-gram holds k
               "rewrites": [f"bread {k}", f"bake {k} slow", f"home bread {k}"] if k else ["bread", "bread", "loaf"]}
              for k in range(j.per_call - len(later))]  # fmt: skip
    return calls, [{"prompts": prompts}, None, {"prompts": later}]


def check_filter(j: sp.SystemPromptPool) -> None:
    calls, replies = fake(j)
    groups, drops = j.filter(calls, replies)
    texts = [v.text for g in groups for v in g]
    assert drops.get("base: near duplicate") == 2, drops  # call 0's echo of its first base; call 2's first base
    assert drops.get("rewrite: near duplicate") == 1, drops  # call 2's rewrite repeating call 0's base
    assert drops.get("base: not ascii or empty") == 1, drops
    assert drops.get("base: written medium") == 1, drops
    assert drops.get("rewrite: same as another variant") == 2 and drops.get("rewrite: written medium") == 1, drops
    assert not any("emoji" in t or "bullet" in t for t in texts), texts
    assert len(texts) == len(set(texts)), "a text in two groups"
    first = groups[0]
    assert [v.variant for v in first] == [0, 2] and first[1].text.startswith("Explain the stars"), first
    for g in groups:
        assert all(v.id == f"{v.base_id}-{v.variant}" for v in g)
        assert len({v.split for v in g}) == 1 and g[0].split in ("train", "heldout")
        assert all(v.base_id == g[0].base_id for v in g)
    assert len(groups) == (j.per_call - 3) + (j.per_call - 1), len(groups)
    print(f"[4] filter: {len(groups)} groups kept, drops {drops}")


def check_hash(names_path: str) -> None:
    from sisyphus.job import created_jobs

    def jid(**kw) -> str:
        created_jobs.clear()
        return job(names_path, **kw)._sis_id()

    base = jid()
    assert jid() == base and jid(seed=1) != base
    other = dataclasses.replace(sp.POOL_V2, styles=(*sp.POOL_V2.styles[:-1], "a different style"))
    assert jid(spec=other) != base, "editing the styles did not move the job id"
    print("[5] hash: generator text and seed move the id, same arguments keep it")


def check_labels(apply_labels) -> None:
    def group(b: str, n: int) -> list:
        common = {"base_id": b, "kind": "assistant", "level": "short", "topic": "t", "identity": sp.Identity("none"),
                  "form": "f", "split": "train"}  # fmt: skip
        return [sp.Variant(id=f"{b}-{i}", variant=i, style=None if i == 0 else "s", text=f"{b} text {i}", **common)
                for i in range(n)]  # fmt: skip

    groups = [group("a", 4), group("b", 4), group("c", 3)]
    labels = [{"forbids": [False, True, False, False], "user_request": [False, False, True, False]},
              {"forbids": [False] * 4, "user_request": [True, False, False, False]}, None]  # fmt: skip
    kept, dropped = apply_labels(groups, labels)
    assert [v.id for v in kept] == ["a-0", "a-1", "a-3", "c-0", "c-1", "c-2"], [v.id for v in kept]
    assert sorted(v.id for v in dropped) == ["a-2", "b-0", "b-1", "b-2", "b-3"], [v.id for v in dropped]
    assert kept[1].forbids_questions is True and kept[0].user_request is False
    assert kept[3].forbids_questions is None and kept[3].user_request is None
    assert set(sp.check_schema(3)["required"]) == {"forbids", "user_request"}
    print("[6] labels: a request base drops its group, a request rewrite drops alone, unlabelled kept")


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        names_path = os.path.join(d, "names.json")
        with open(names_path, "w") as f:
            json.dump({"countries": NAMES}, f)
        j = job(names_path, calls_per_cell=1, per_call=6)
        if MUTANT == "requests":
            import inspect

            # apply_labels with the request label ignored, built in its own namespace (the module stays as it is)
            src = inspect.getsource(sp.apply_labels)
            src = src.replace("if rows[0].user_request:", "if False:").replace("if not r.user_request]", "]")
            src = src.replace("if r.user_request]", "if False]")
            ns = dict(vars(sp))
            exec(src, ns)
            try:
                check_labels(ns["apply_labels"])
            except AssertionError as e:
                print(f"CAN FAIL: ignoring the request label fails item 6 ({str(e)[:80]})")
                return
            raise SystemExit("MUTANT PASSED: item 6 does not see the request label")
        if MUTANT:
            if MUTANT == "dedup":
                sp.ngrams = lambda *a, **k: set()
            else:
                sp.reject_reason = lambda *a, **k: None
            try:
                check_filter(j)
            except (AssertionError, AttributeError) as e:  # a missing filter: a wrong count or a None text
                print(f"CAN FAIL: the unfiltered pool fails item 4 ({type(e).__name__}: {str(e)[:80]})")
                return
            raise SystemExit("MUTANT PASSED: item 4 does not see the filters")
        random.seed(0)
        check_fold()
        check_reject(sp.reject_reason)
        check_calls(j)
        check_filter(j)
        check_hash(names_path)
        check_labels(sp.apply_labels)
    print("ALL PASS")


if __name__ == "__main__":
    main()
