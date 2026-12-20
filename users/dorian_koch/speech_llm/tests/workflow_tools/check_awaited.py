"""Guard: ``awaited.py`` turns an item READY exactly when its expected results have landed in RESULTS.jsonl.

An awaited item that never turns READY is a result nobody reads; one that turns READY early is a read-out of numbers
that are not all there. Both are checked on a temporary log, plus closing an item and the pattern count (``--expect``).
``--since`` is parsed (a one-digit day compared as text sorted wrong); ``add`` warns when the patterns match more known
tags than ``--expect`` (any of them would turn it READY). ``add`` against a sink manifest: a pattern no sink produces is
refused (a Mimi probe item waited on a kind with no sink), and the same arm's sinked results no pattern covers are
listed (a staleness item left out the arm's MFDB); a refused bare arm name (patterns match whole tags) is answered with
the sinked tags containing it (MT v4's item, 2026-11-07). ``--brief`` is one line per item cut to the terminal width
(the default prints every landed result in full), ``show <id>`` one item in full, ``claim <id> --by X`` marks "being
read by X" for ``CLAIM_TTL_S`` (a second reader is refused, ``--force`` overrides, ``done`` clears it); readers are told
apart by ``--session`` id, not by the label (session names are titles that get renamed: a renamed session renews its
own claim, another session under the same title is refused); a refusal says how old the sink manifest is (it is
rewritten about a minute after a manager restart). The open-items view ends with the GPU test node command for each
<= 30 min 1-GPU job pending over an hour, and for no other job (agent review III, R7).
Mutants (``--mutant``): each must make this guard fail.

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/workflow_tools/check_awaited.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import awaited


MUTANTS = (
    "claim_ignores_closed",
    "fit_tiny_ellipsis",
    "torn_append",
    "dup_key_collides",
    "brief_header_overflow",
    "claim_never_expires",
    "done_keeps_claim",
    "brief_not_truncated",
    "refusal_no_age",
    "claim_reader_by_name",
    "claim_label_over_session",
    "testnode_hint_any_wait",
    "testnode_hint_any_gpus",
)


def apply_mutant(name: str) -> None:
    """Break one behaviour of ``awaited`` in place (the guard must then fail)."""
    if name == "claim_ignores_closed":
        awaited.open_item = lambda path, iid: awaited.items(path)[iid]
    elif name == "fit_tiny_ellipsis":
        awaited.fit = lambda line, width: line if len(line) <= width else line[: max(width - 3, 0)] + "..."
    elif name == "torn_append":
        awaited.append = lambda path, rec: open(path, "a").write(json.dumps(rec) + "\n")  # noqa: SIM115
    elif name == "dup_key_collides":
        awaited.dup_key = lambda out, item_id: f"{item_id}.1"
    elif name == "brief_header_overflow":  # only the reason is cut, as before
        awaited.fit = lambda line, width: line[: max(width, 10)] if "being read" not in line else line
    elif name == "claim_never_expires":
        awaited.CLAIM_TTL_S = 10**12
    elif name == "done_keeps_claim":
        orig = awaited.claim_text
        awaited.claim_text = lambda item, now=None: orig(dict(item, closed=None), now)
    elif name == "brief_not_truncated":
        awaited.shutil = types.SimpleNamespace(get_terminal_size=lambda fallback: os.terminal_size((10**6, 24)))
    elif name == "refusal_no_age":
        awaited.manifest_age = lambda *a, **k: ""
    elif name == "claim_reader_by_name":
        awaited.same_reader = lambda c, by, session: by == c.get("by")
    elif name == "claim_label_over_session":  # the label fallback also for a session-bound claim
        awaited.same_reader = lambda c, by, session: (
            session == c["session"] if session and c.get("session") else bool(by) and by == c.get("by")
        )
    elif name == "testnode_hint_any_wait":
        awaited.TESTNODE_PENDING_S = 0
    elif name == "testnode_hint_any_gpus":
        orig_hints = awaited.testnode_hints
        awaited.testnode_hints = lambda lines, now=None: orig_hints([x.replace("gpu:2", "gpu:1") for x in lines], now)


def run(*argv, rc=0) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        assert awaited.main(list(argv)) == rc, argv
    return buf.getvalue()


def check_sinks(d: str) -> None:
    """``add`` against a sink manifest."""
    aw, log, man = (os.path.join(d, n) for n in ("A2.jsonl", "R2.jsonl", "S2.json"))
    arm = "ppx_ft_some_long_arm_name"
    with open(man, "w") as f:
        json.dump({"written": "2026-10-30 10:00:00", "tags": [f"benchmark/llm_judge/n1000/{arm}", f"fdb_{arm}"]}, f)
    base = ["--file", aw, "--log", log, "--sinked", man]
    out = run(*base, "add", "--tag", "mimi_aug_probe/*", "--why", "w", rc=2)
    assert "refused" in out, out
    run(*base, "add", "--tag", "mimi_aug_probe/*", "--why", "w", "--unsinked")
    out = run(*base, "add", "--tag", arm, "--why", "w", rc=2)  # the bare arm name: no tag equals it
    assert "refused" in out and f"benchmark/llm_judge/n1000/{arm}" in out and f"--tag '*{arm}*'" in out, out
    assert "matches 2 tag(s)" in out and "restart" not in out, out  # the typo case, not the no-sink causes
    out = run(*base, "add", "--tag", "mimi_aug_probe/*", "--why", "w", rc=2)
    assert "no known tag contains it" in out and "--unsinked" in out and "SINK_KINDS" in out, out
    out = run(*base, "add", "--tag", f"benchmark/llm_judge/n1000/{arm}*", "--why", "w")
    assert f"fdb_{arm}" in out and "not awaited" in out, f"the arm's MFDB was not listed:\n{out}"
    out = run(*base, "add", "--tag", f"benchmark/llm_judge/n1000/{arm}*", "--tag", f"fdb_{arm}", "--why", "w")
    assert "not awaited" not in out and "warning" not in out, out
    out = run(*base, "add", "--tag", f"*{arm}*", "--why", "w")  # 2 tags match, 1 expected
    assert "match 2 known tags but --expect is 1" in out, f"an over-broad pattern was not flagged:\n{out}"


def check_brief_claim(d: str) -> None:
    """``--brief``, ``show``, ``claim``, and the refusal's manifest age."""
    aw, log, man = (os.path.join(d, n) for n in ("A3.jsonl", "R3.jsonl", "S3.json"))
    os.environ["COLUMNS"] = "80"
    base = ["--file", aw, "--log", log, "--sinked", os.path.join(d, "none.json")]
    long_why = "decides whether the long held-out loss table still matters " * 6
    run(*base, "add", "--tag", "benchmark/b/n1000/*", "--why", long_why)
    run(*base, "add", "--tag", "benchmark/c/n1000/arm", "--why", "short reason")
    land(log, "benchmark/b/n1000/a", 0.2)
    out = run(*base, "--brief")
    lines = out.splitlines()
    assert max(map(len, lines)) <= 80, f"a --brief line exceeds the terminal width:\n{out}"
    assert "[1] READY 1/1" in lines[0] and lines[0].endswith("...") and "[2] waiting 0/1" in lines[1], out
    assert "acc " not in out and "1 of 2 ready" in lines[-1], f"--brief printed result lines:\n{out}"
    assert run(*base, "list", "--brief") == out, "list --brief differs from --brief"
    assert "acc 20.0%" in run(*base), "the default output lost its landed result lines"
    full = run(*base, "show", "1")
    assert long_why.strip() in " ".join(full.split()) and "acc 20.0%" in full and "[2]" not in full, full
    run(*base, "show", "7", rc=2)
    # claims: shown by --brief and the default, refused for a second reader, --force, expiry, cleared by done
    run(*base, "claim", "1", "--by", "session A")
    for out in (run(*base, "--brief"), run(*base)):
        assert "being read by session A since" in out and out.count("being read") == 1, out
    out = run(*base, "claim", "1", "--by", "session B", rc=3)
    assert "already being read by session A" in out and "--force" in out, out
    run(*base, "claim", "1", "--by", "session A")  # the same reader renews
    run(*base, "claim", "1", "--by", "session B", "--force")
    assert "being read by session B" in run(*base, "--brief") and "session A" not in run(*base, "--brief")
    run(*base, "claim", "9", "--by", "x", rc=2)
    with open(aw, "a") as f:  # a claim older than the TTL does not show and does not block
        old = time.time() - 3 * 3600  # not CLAIM_TTL_S: a mutant changes that
        f.write(
            json.dumps({"event": "claim", "id": 2, "by": "old", "at_unix": old, "at": "2026-01-01 10:00:00"}) + "\n"
        )
    assert "being read" in run(*base, "--brief") and "by old" not in run(*base, "--brief"), "a stale claim shows"
    run(*base, "claim", "2", "--by", "fresh")  # not refused by the stale one
    run(*base, "done", "1", "--note", "read")
    assert "being read by session B" not in run(*base, "list", "--all"), "done did not clear the claim"
    assert "closed" in run(*base, "show", "1")
    # an older reader (only add/done) loads a file with claim lines: the events are skipped
    assert sorted(awaited.items(aw)) == [1, 2]
    # identity = session id: the label (a session's title) is renamed, or another session takes it over
    b2 = ["--file", os.path.join(d, "A3s.jsonl"), "--log", log, "--sinked", os.path.join(d, "none.json")]
    run(*b2, "add", "--tag", "benchmark/s/n1000/arm", "--why", "w")
    run(*b2, "claim", "1", "--session", "sid-A", "--by", "Fixing the probe")
    run(*b2, "claim", "1", "--session", "sid-A", "--by", "Renamed title")  # renamed since: the same reader renews
    assert "being read by Renamed title" in run(*b2, "--brief")
    out = run(*b2, "claim", "1", "--session", "sid-B", "--by", "Renamed title", rc=3)  # same title, other session
    assert "already being read by Renamed title" in out, out
    run(*b2, "claim", "1", "--session", "sid-B", rc=3)
    out = run(*b2, "claim", "1", "--by", "Renamed title", rc=3)  # no --session, the same title: refused
    assert "already being read by Renamed title" in out, out
    assert awaited.items(b2[1])[1]["claim"].get("session") == "sid-A", "a label-only claim replaced the session's"
    assert "--session" in run(*b2, "claim", "1", rc=2), "a claim without --session or --by was accepted"
    # the refusal says how old the sink manifest is
    base = ["--file", aw, "--log", log, "--sinked", man]
    for written, want in ((time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 30)), " s ago"),
                          ("2026-10-30 10:00:00", " h ago")):  # fmt: skip
        with open(man, "w") as f:
            json.dump({"written": written, "tags": ["benchmark/other/n1000/arm_x"]}, f)
        out = run(*base, "add", "--tag", "nothing_like_it/*", "--why", "w", rc=2)
        assert f"manifest written {written}, " in out and want in out and "retry" in out, out


def check_log_robustness(d: str) -> None:
    """Events appended after a torn last line survive; any number of same-id adds are all kept; a long claimer
    name does not push a ``--brief`` line past the terminal width."""
    aw, log = os.path.join(d, "A4.jsonl"), os.path.join(d, "R4.jsonl")
    base = ["--file", aw, "--log", log, "--sinked", os.path.join(d, "none.json")]
    add = {"event": "add", "tags": ["t/x"], "expect": 1, "why": "w", "at": "2026-10-29 10:00:00", "at_unix": 0}
    with open(aw, "w") as f:
        f.write(json.dumps({**add, "id": 1}) + "\n" + '{"event": "add", "id": 5, "ta')  # torn, no newline
    run(*base, "add", "--tag", "t/y", "--why", "after the torn line")
    out = run(*base)
    assert "after the torn line" in out and "[2]" in out, f"an add after a torn last line was lost:\n{out}"
    with open(aw, "a") as f:
        for n in range(3):
            f.write(json.dumps({**add, "id": 7, "why": f"same id {n}"}) + "\n")
    out = run(*base, "list")
    assert all(f"same id {n}" in out for n in range(3)), f"a third add with one id overwrote another:\n{out}"
    assert {"7", "7.1", "7.2"} <= {str(i) for i in awaited.items(aw)}, sorted(map(str, awaited.items(aw)))
    os.environ["COLUMNS"] = "80"
    run(*base, "claim", "1", "--by", "a session with a very long descriptive name " * 3)
    out = run(*base, "--brief")
    assert max(map(len, out.splitlines())) <= 80, f"a long claimer name overflowed --brief:\n{out}"
    os.environ["COLUMNS"] = "2"
    tiny = [x for x in run(*base, "--brief").splitlines() if not x.startswith("awaited:")]  # not stderr warnings
    assert tiny and max(map(len, tiny)) <= 2, f"--brief exceeds a 2-column terminal: {tiny}"
    os.environ["COLUMNS"] = "80"
    # a `done` between the caller reading the items and taking the lock: the claim is refused, nothing appended
    stale = awaited.items(aw)
    run(*base, "done", "2")
    before = open(aw).read()  # noqa: SIM115
    with contextlib.redirect_stderr(io.StringIO()) as err:
        assert awaited.claim(aw, stale, 2, "late reader", False) == 2, "a claim on an item closed meanwhile succeeded"
    assert "closed meanwhile" in err.getvalue() and open(aw).read() == before, err.getvalue()  # noqa: SIM115


def check_testnode_hint(base: list[str]) -> None:
    """The open-items view names the test-node command for a short 1-GPU job pending > 1 h, only for that one."""
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 7200))
    fresh = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 600))
    sis = "i6_experiments.users.x.speech_inference.SpeechInference.f9K6Ssj3cs2g.run"
    lines = [
        f"101_[1]|{sis}|30:00|gres/gpu:1|{t0}|/rwthfs/setup|/x/sis worker",
        f"102|lr_probe|20:00|gres/gpu:1|{t0}|/hpcwork/u/sbatch/lr|/hpcwork/u/sbatch/lr/run.sh",
        f"103|two_gpus|20:00|gres/gpu:2|{t0}|/x|/x/run.sh",
        f"104|long|02:00:00|gres/gpu:1|{t0}|/x|/x/run.sh",
        f"105|fresh|20:00|gres/gpu:1|{fresh}|/x|/x/run.sh",
        f"106|cpu|20:00|(null)|{t0}|/x|/x/run.sh",
    ]
    orig = awaited.pending_jobs
    awaited.pending_jobs = lambda: lines
    try:
        out = run(*base)
    finally:
        awaited.pending_jobs = orig
    hints = [x for x in out.splitlines() if x.startswith("hint: ")]
    assert len(hints) == 2, f"want hints for 101 and 102 only:\n{out}"
    assert (
        "./hpc-test-job.py work/i6_experiments/users/x/speech_inference/SpeechInference.f9K6Ssj3cs2g "
        "--setup-dir /rwthfs/setup --timeout 1680"
    ) in hints[0], hints[0]
    assert (
        "./hpc-scancel.py --cluster i6-rz 102 && ./hpc-run.py --cluster i6-rz --shell 'ssh login23-g-1 "
        '"cd /hpcwork/u/sbatch/lr && timeout 1680 bash /hpcwork/u/sbatch/lr/run.sh"\''
    ) in hints[1], hints[1]
    assert awaited.limit_s("1-00:00:00") == 86400 and awaited.limit_s("UNLIMITED") is None


def land(log: str, tag: str, acc: float, produced_at: str | None = None) -> None:
    """Append one result record to the results log."""
    rec = {"tag": tag, "summary": {"overall": {"accuracy": acc, "n": 1000}}}
    if produced_at:
        rec["produced_at"] = produced_at
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")


def main(mutant: str | None = None) -> None:
    """Run every case (with ``mutant`` applied first, when given)."""
    if mutant:
        apply_mutant(mutant)
    os.environ.pop("CLAUDE_CODE_SESSION_ID", None)  # --session's default: the cases pass it explicitly
    real_pending = awaited.pending_jobs
    awaited.pending_jobs = lambda: []  # the real queue's hints are no part of the other cases
    with tempfile.TemporaryDirectory() as d:
        aw, log = os.path.join(d, "AWAITED.jsonl"), os.path.join(d, "RESULTS.jsonl")
        # no manifest here (the default RESULTS_SINKED.json of a setup root would refuse these made-up tags)
        base = ["--file", aw, "--log", log, "--sinked", os.path.join(d, "no_manifest.json")]
        run(*base, "add", "--tag", "benchmark/x/n1000/*", "--expect", "2", "--why", "decides X", "--next", "read it")
        run(*base, "add", "--tag", "benchmark/y/n1000/arm", "--why", "decides Y")
        out = run(*base)
        assert "waiting 0/2" in out and "waiting 0/1" in out and "0 of 2 ready" in out, out
        land(log, "benchmark/x/n1000/a", 0.2)
        land(log, "benchmark/other/n1000/a", 0.3)  # matches no pattern
        out = run(*base)
        assert "waiting 1/2" in out and "READY" not in out, f"one of two landed must not be READY:\n{out}"
        land(log, "benchmark/x/n1000/b", 0.25)
        out = run(*base)
        assert out.count("READY") == 1 and "acc 25.0%" in out and "decides X" in out, out
        run(*base, "done", "1", "--note", "read out")
        out = run(*base)
        assert "[1]" not in out and "[2] waiting 0/1" in out, out
        assert "closed" in run(*base, "list", "--all")
        # a result produced before the item was marked (a re-run under the same tag) does not make it READY
        land(log, "benchmark/z/n1000/arm", 0.4, produced_at="2026-10-01 12:00:00")
        run(*base, "add", "--tag", "benchmark/z/n1000/arm", "--why", "decides Z")
        out = run(*base)
        assert "[3] waiting 0/1" in out, f"an old result made a fresh item READY:\n{out}"
        land(log, "benchmark/z/n1000/arm", 0.5, produced_at="2099-01-01 00:00:00")
        assert "[3] READY" in run(*base), "the new result does not make it READY"
        # --since is parsed, not compared as typed: "2026-11-7" sorts after "2026-11-10" as text
        run(*base, "add", "--tag", "benchmark/w/n1000/arm", "--why", "decides W", "--since", "2026-11-7")
        assert awaited.items(aw)[4]["since"] == "2026-11-07 00:00:00", awaited.items(aw)[4]
        land(log, "benchmark/w/n1000/arm", 0.5, produced_at="2026-11-10 08:00:00")
        assert "[4] READY" in run(*base), "a result after a one-digit --since day did not count"
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                awaited.main([*base, "add", "--tag", "t", "--why", "w", "--since", "yesterday"])
            except SystemExit as e:
                assert e.code == 2
            else:
                raise AssertionError("an unparsable --since was accepted")
        run(*base, "done", "4")
        # a torn line does not break every call; two adds with one id are both listed
        with open(aw, "a") as f:
            f.write(
                '{"event": "add", "id": 3, "tags": ["t/dup"], "expect": 1, "why": "dup", "at": '
                '"2026-10-29", "at_unix": 0}\n'
            )
            f.write('{"event": "add", "id": 9, "ta\n')
        out = run(*base)
        assert "decides Z" in out and "dup" in out, f"a duplicate id replaced an item:\n{out}"
        check_sinks(d)
        check_brief_claim(d)
        check_log_robustness(d)
        awaited.pending_jobs = real_pending
        check_testnode_hint(base)
    print("check_awaited: ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    main(ap.parse_args().mutant)
