"""Results we are waiting on, and why: a watchlist over the result sink (``RESULTS.jsonl``).

Waiting on a result used to mean a background monitor or a note in a session's context, both lost when the session
ends. Mark it here instead; any later session (or the digest) asks which marked results have landed, with their numbers
and what they were for:

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tools/awaited.py add \\
        --tag 'benchmark/llm_judge-parakeet_v3/n1000/*' --expect 5 \\
        --why "Parakeet v3 vs Whisper reply ASR: decides the knowledge default" --next "run analysis/asr_compare.py"
    python3 .../awaited.py              # every open item: READY (all its results landed, numbers shown) or waiting
    python3 .../awaited.py done 3 --note "read out 10-29: v3 = v2 within noise"
    python3 .../awaited.py list --all   # also the closed ones
    python3 .../awaited.py --brief      # one line per item (id, state, landed/expected, age, why), no result lines
    python3 .../awaited.py show 3       # one item in full, open or closed
    python3 .../awaited.py claim 3 --session <your session id> [--by "<label>"]   # "I am reading this": others see it
                                        # for 2 h; done clears it. The reader is the session id (a name changes)

The open-items view ends with one hint per <= 30 min single-GPU job of ours PENDING over an hour on RWTH (``squeue``):
the GPU test node runs it now, with the exact command (sessions sat idle for hours behind such jobs).

A ``--tag`` is a result tag as ``read_results.py`` prints it (the output name; ``fnmatch`` patterns allowed);
``--expect N`` = how many tags the patterns must match in total (default: one per ``--tag``). An item is READY once that
many have landed. ``AWAITED.jsonl`` (setup root) is an append-only event log:
``add`` / ``done`` / ``claim`` lines (an older reader ignores ``claim``).
A claim refuses a second reader while one is under ``CLAIM_TTL_S`` old (``--force`` overrides). Readers are told
apart by session id (``--session``; session names are titles that change, and two sessions can share one); ``--by``
is the label shown, and decides only for a claim without an id.
``add`` checks the patterns against ``RESULTS_SINKED.json`` (every sink tag in the graph, written at each manager
start): a pattern no sink can produce is refused (``--unsinked`` to override: declared but the manager not restarted
yet), and sinked results of the same arm that no pattern covers are listed, so an item does not miss part of the arm's
suite. Dependency-free (the login node's python3, 3.9), like ``read_results.py``.
"""

from __future__ import annotations

import argparse
import fnmatch
import getpass
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_results

DEFAULT_FILE = "AWAITED.jsonl"
DEFAULT_SINKED = "RESULTS_SINKED.json"
CLAIM_TTL_S = 2 * 3600
TESTNODE = "login23-g-1"
TESTNODE_MAX_S = 30 * 60  # the GPU test node kills GPU processes at 30 min
TESTNODE_PENDING_S = 3600
SQUEUE_FMT = "%i|%j|%l|%b|%V|%Z|%o"


def pending_jobs() -> list[str]:
    """Our pending SLURM jobs as ``SQUEUE_FMT`` lines; none off RWTH (no test node) or without squeue."""
    if not os.path.isdir("/rwthfs") or not shutil.which("squeue"):
        return []
    import subprocess

    r = subprocess.run(["squeue", "-u", getpass.getuser(), "-h", "-t", "PD", "-o", SQUEUE_FMT],
                       capture_output=True, text=True, timeout=30, check=False)  # fmt: skip
    return r.stdout.splitlines() if r.returncode == 0 else []


def limit_s(timelimit: str) -> int | None:
    """Seconds of a SLURM time limit (``30:00``, ``01:30:00``, ``1-00:00:00``); None for UNLIMITED."""
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", timelimit.strip())
    if not m:
        return None
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + se


def testnode_hints(lines: list[str], now: float | None = None) -> list[str]:
    """One line per <= 30 min 1-GPU job pending over an hour: the command that runs it on the GPU test node."""
    now = time.time() if now is None else now
    out = []
    for line in lines:
        f = line.split("|")
        if len(f) < 7:
            continue
        jid, name, lim, gres, submit, workdir, command = f[0], f[1], limit_s(f[2]), f[3], f[4], f[5], "|".join(f[6:])
        gpus = re.search(r"gpu(?::[A-Za-z]\w*)?[:=](\d+)", gres)
        try:
            waited = now - time.mktime(time.strptime(submit, "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            continue
        if lim is None or lim > TESTNODE_MAX_S or not gpus or gpus.group(1) != "1" or waited < TESTNODE_PENDING_S:
            continue
        parts = name.split(".")
        if len(parts) >= 4:  # Sisyphus: <module.path>.<JobClass>.<hash>.<task>, parsed from the end
            job = "/".join([*parts[:-3], f"{parts[-3]}.{parts[-2]}"])
            task = "" if parts[-1] == "run" else f" --task {parts[-1]}"
            cmd = (
                f"./hpc-test-job.py work/{job}{task} --setup-dir {workdir} --timeout 1680 (cancel the queued copy "
                "first: a STEWARD cancel request when a steward runs)"
            )
        else:
            cmd = (
                f"./hpc-scancel.py --cluster i6-rz {jid} && ./hpc-run.py --cluster i6-rz --shell "
                f"'ssh {TESTNODE} \"cd {workdir} && timeout 1680 bash {command}\"'"
            )
        out.append(
            f"hint: {jid} ({lim // 60} min, 1 GPU) pending {waited / 3600:.1f} h; the GPU test node runs it now: {cmd}"
        )
    return out


def events(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for x in f:
            if x.strip():
                try:
                    out.append(json.loads(x))
                except json.JSONDecodeError:  # a torn line (a session killed mid-write) must not break every call
                    print(f"awaited: skipping an unparsable line: {x[:80]!r}", file=sys.stderr)
    return out


def dup_key(out: dict, item_id: int) -> str:
    """The first unused ``<id>.<n>`` key for another add with an id already in ``out``."""
    n = 1
    while f"{item_id}.{n}" in out:
        n += 1
    return f"{item_id}.{n}"


def items(path: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for e in events(path):
        if e["event"] == "add":
            if e["id"] in out:  # two concurrent adds before the lock existed: keep both, never drop one
                key = dup_key(out, e["id"])
                print(f"awaited: duplicate id {e['id']} ({e['why'][:40]!r}); shown as {key}", file=sys.stderr)
                out[key] = {**e, "id": key, "closed": None}
                continue
            out[e["id"]] = {**e, "closed": None}
        elif e["event"] == "done" and e["id"] in out:
            out[e["id"]]["closed"] = e
        elif e["event"] == "claim" and e["id"] in out:
            out[e["id"]]["claim"] = e
    return out


def append(path: str, rec: dict) -> None:
    """Append one event line; a file whose last line is torn (no trailing newline) gets one first, so the record is
    not glued onto the fragment and skipped as unparsable."""
    with open(path, "a+b") as f:
        end = f.tell()
        if end:
            f.seek(end - 1)
            torn = f.read(1) != b"\n"
            f.seek(end)
            if torn:
                f.write(b"\n")
        f.write((json.dumps(rec) + "\n").encode())


def landed(item: dict, records: dict) -> list[str]:
    """Tags matching the item that were produced after it was marked: a re-run under the same tag (judge bump,
    hpc-rerun, code_version) must not read as READY on the old numbers. A record without a time counts."""
    since = item.get("since") or item.get("at", "")
    return [
        t
        for t in matching(item, records)
        if not read_results.when(records[t]) or read_results.when(records[t]) >= since
    ]


def matching(item: dict, records: dict) -> list[str]:
    """Every tag the item's patterns match, whenever produced."""
    pats = read_results.with_old_names(item["tags"])  # a renamed arm's results may carry its old name
    return sorted({t for t in records for p in pats if fnmatch.fnmatchcase(t, p)})


def _arm_key(pattern: str) -> str:
    """The longest path component of a pattern, cut at its first wildcard (the arm name, usually); "" if none is
    distinctive."""
    parts = [re.split(r"[*?\[]", p)[0] for p in pattern.split("/")]
    best = max(parts, key=len, default="")
    return best if len(best) >= 12 and best not in ("n1000", "eval", "summary") else ""


def sink_check(tags: list[str], sinked: list[str], records: dict) -> tuple[list[str], list[str]]:
    """``(patterns no sink or past record can match, sinked tags of the same arms that no pattern covers)``."""
    known = set(sinked) | set(records)
    pats = read_results.with_old_names(tags)
    dead = [
        t for t in tags if not any(fnmatch.fnmatchcase(k, p) for k in known for p in read_results.with_old_names([t]))
    ]
    keys = {k for k in map(_arm_key, tags) if k}
    covered = {k for k in known for p in pats if fnmatch.fnmatchcase(k, p)}
    missed = sorted(s for s in sinked if s not in covered and any(k in s for k in keys))
    return dead, missed


def near_tags(pattern: str, known, n: int = 3) -> list[str]:
    """Up to ``n`` known tags containing the pattern's longest literal piece: a pattern matches WHOLE tags, so a bare
    arm name (no ``benchmark/<grader>/n1000/`` prefix, no ``*``) matches nothing although the arm is sinked."""
    piece = max(re.split(r"[*?\[\]]", pattern), key=len)
    return sorted(k for k in known if piece and piece in k)[:n]


def manifest_age(written: str, now: float | None = None) -> str:
    """The sink manifest's age as text, e.g. ``45 s ago``; ``""`` if ``written`` is not ``YYYY-MM-DD HH:MM:SS``."""
    try:
        age = (now or time.time()) - time.mktime(time.strptime(written, "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return ""
    return f"{age:.0f} s ago" if age < 120 else f"{age / 60:.0f} min ago" if age < 7200 else f"{age / 3600:.1f} h ago"


def claim_text(item: dict, now: float | None = None) -> str:
    """``being read by X since HH:MM`` for an open item with a claim younger than ``CLAIM_TTL_S``, else ``""``."""
    c = item.get("claim")
    if item["closed"] or not c or (now or time.time()) - c["at_unix"] >= CLAIM_TTL_S:
        return ""
    return f"being read by {c.get('by') or c.get('session', '?')[:8]} since {c['at'][11:16]}"


def same_reader(c: dict, by: str, session: str) -> bool:
    """Whether claim ``c`` is the caller's own. A claim with a session id is only the same session's (a caller without
    ``--session`` never matches it, whatever its label); the label decides only for a claim without an id."""
    if c.get("session"):
        return session == c["session"]
    return bool(by) and by == c.get("by")


def refusal(dead: list[str], known: set, written: str) -> str:
    """The refusal for patterns that match no known tag: per pattern, either the likely typo (a piece of a tag given as
    if it were the whole tag) with the corrected ``--tag``, or the causes when nothing known even contains it."""
    out = [
        "refused: nothing was added, because these --tag patterns match no result tag, so the item could never "
        "turn READY. A --tag must match a WHOLE tag as read_results.py prints it (fnmatch: * = anything)."
    ]
    for p in dead:
        near = near_tags(p, known, n=10**9)
        if near:
            fix = "*" + p.strip("*") + "*"
            n_fix = sum(fnmatch.fnmatchcase(k, fix) for k in known)
            out.append(f"\n  --tag {p!r}: {len(near)} known tag(s) contain this text, but none IS it, e.g.")
            out += [f"      {k}" for k in near[:3]]
            out.append(f"    did you mean  --tag '{fix}'  (matches {n_fix} tag(s); narrow it if that is too many)")
        else:
            age = manifest_age(written)
            out.append(
                f"\n  --tag {p!r}: no known tag contains it (sink manifest written {written}"
                f"{f', {age}' if age else ''}). Either"
            )
            out.append(
                "    - the manager restarted just now: the manifest is rewritten about a minute later, retry then;"
            )
            out.append(
                "    - the eval is declared but the manager has not restarted since: restart it, or add --unsinked;"
            )
            out.append(
                "    - its job kind writes no result: add the class to result_notify.SINK_KINDS or call notify_result;"
            )
            out.append("    - or the name is wrong: look it up with read_results.py <substring>.")
    return "\n".join(out)


def show(item: dict, records: dict) -> bool:
    """Print one awaited item (state, why, next, tags, landed results); return True when it is READY."""
    got = landed(item, records)
    ready = len(got) >= item["expect"]
    age = (time.time() - item["at_unix"]) / 86400
    state = "READY" if ready else f"waiting {len(got)}/{item['expect']}"
    if item["closed"]:
        state = f"closed {item['closed']['at'][:10]}: {item['closed'].get('note', '')}"
    print(f"[{item['id']}] {state}  (marked {item['at'][:16]}, {age:.1f} d ago)")
    if claim_text(item):
        print(f"    {claim_text(item)}")
    print(f"    why:  {item['why']}")
    if item.get("next"):
        print(f"    next: {item['next']}")
    print(f"    tags: {', '.join(item['tags'])}")
    for t in got:
        print(f"      {t}: {read_results.render(records[t])[0]}")
    earlier = [t for t in matching(item, records) if t not in got]
    if earlier and not item["closed"]:
        print(f"    note: {len(earlier)} matching result(s) were produced before "
              f"{item.get('since') or item['at'][:16]} "
              f"and do not count (re-add with --since to count them): {', '.join(earlier[:3])}")  # fmt: skip
    return ready


def fit(line: str, width: int) -> str:
    """``line`` cut to ``width`` columns with a trailing ``...`` (the claim part too, when the header alone is long)."""
    if len(line) <= width:
        return line
    return line[:width] if width < 4 else line[: width - 3] + "..."


def brief(item: dict, records: dict, width: int) -> bool:
    """Print one line for an item: id, state, landed/expected, age, claim, then ``why`` cut to ``width`` columns.

    :param item: an entry of :func:`items`.
    :param records: the results log.
    :param width: the terminal width.
    :return: True when the item is READY.
    """
    got = len(landed(item, records))
    ready = got >= item["expect"]
    state = f"closed {item['closed']['at'][:10]}" if item["closed"] else "READY" if ready else "waiting"
    head = f"[{item['id']}] {state} {got}/{item['expect']} {(time.time() - item['at_unix']) / 86400:.1f}d"
    if claim_text(item):
        head += f" ({claim_text(item)})"
    print(fit(f"{head}  {' '.join(item['why'].split())}", width))
    return ready


def since_arg(text: str) -> str:
    """``--since`` as the sink's ``YYYY-MM-DD HH:MM:SS`` (compared as text: "2026-11-7" would sort after
    "2026-11-10")."""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return time.strftime("%Y-%m-%d %H:%M:%S", time.strptime(text.strip(), fmt))
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"not YYYY-MM-DD[ HH:MM[:SS]]: {text!r}")


def item_id(text: str) -> int | str:
    """An item id as typed: ``N``, or ``N.1`` for a duplicate."""
    return int(text) if text.isdigit() else text


def open_item(path: str, iid: int | str) -> dict | None:
    """The item with this id as the log says now, or None when it is missing or closed."""
    cur = items(path).get(iid)
    return None if cur is None or cur["closed"] else cur


def claim(path: str, its: dict, iid: int | str, by: str, force: bool, session: str = "") -> int:
    """Record that session ``session`` (label ``by``) is reading an item; refuse (3) when another reader's claim is
    fresh, unless ``force``."""
    import fcntl

    if iid not in its or its[iid]["closed"]:
        print(f"no open item {iid}", file=sys.stderr)
        return 2
    with open(path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = open_item(path, iid)  # re-read under the lock: a racing reader or a `done` is seen
        if cur is None:
            print(f"awaited [{iid}] was closed meanwhile (not claimed)", file=sys.stderr)
            return 2
        if claim_text(cur) and not same_reader(cur["claim"], by, session) and not force:
            print(f"awaited [{iid}] is already {claim_text(cur)}; wait, or --force", file=sys.stderr)
            return 3
        now = time.time()
        who = {"by": by, **({"session": session} if session else {})}
        append(path, {"event": "claim", "id": iid, **who, "at_unix": now,
                      "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))})  # fmt: skip
    print(f"awaited [{iid}] claimed by {by or session}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--log", default=read_results.DEFAULT_LOG, help="the results log")
    ap.add_argument("--sinked", default=DEFAULT_SINKED, help="the sink manifest (written at each manager start)")
    ap.add_argument("--brief", action="store_true", help="one line per item instead of the landed results")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("add", help="mark results as awaited")
    a.add_argument("--tag", action="append", required=True, help="result tag or fnmatch pattern (repeatable)")
    a.add_argument("--expect", type=int, help="tags that must land (default: one per --tag)")
    a.add_argument("--why", required=True, help="what the result decides or answers")
    a.add_argument("--next", default="", help="what to do once it has landed")
    a.add_argument(
        "--since", type=since_arg, help="count results produced from this time on (YYYY-MM-DD[ HH:MM]; default: now)"
    )
    a.add_argument(
        "--unsinked", action="store_true", help="accept patterns no sink produces yet (manager not restarted)"
    )
    d = sub.add_parser("done", help="close an item (after its read-out)")
    d.add_argument("id", type=item_id, help="item id (N, or N.1 for a duplicate)")
    d.add_argument("--note", default="")
    lst = sub.add_parser("list", help="show items")
    lst.add_argument("--all", action="store_true", help="include closed items")
    lst.add_argument("--brief", action="store_true", default=argparse.SUPPRESS, help="as the global --brief")
    sh = sub.add_parser("show", help="one item in full (open or closed)")
    sh.add_argument("id", type=item_id)
    cl = sub.add_parser("claim", help="record that you are reading an item (visible for 2 h; done clears it)")
    cl.add_argument("id", type=item_id)
    cl.add_argument(
        "--session",
        default=os.environ.get("CLAUDE_CODE_SESSION_ID", ""),
        help="who is reading: your session id (default $CLAUDE_CODE_SESSION_ID; not set on the cluster, pass it)",
    )
    cl.add_argument("--by", default="", help="a label shown to others (your current session name)")
    cl.add_argument("--force", action="store_true", help="claim although another reader's claim is fresh")
    chk = sub.add_parser("check", help="open items (the default)")
    chk.add_argument("--brief", action="store_true", default=argparse.SUPPRESS, help="as the global --brief")
    args = ap.parse_args(argv)

    its = items(args.file)
    if args.cmd == "add":
        import fcntl

        if os.path.exists(args.sinked):
            with open(args.sinked) as f:
                man = json.load(f)
            recs = read_results.load(args.log) if os.path.exists(args.log) else {}
            dead, missed = sink_check(args.tag, man["tags"], recs)
            if dead and not args.unsinked:
                print(refusal(dead, set(man["tags"]) | set(recs), man["written"]), file=sys.stderr)
                return 2
            over = sorted({k for k in set(man["tags"]) | set(recs) for p in args.tag if fnmatch.fnmatchcase(k, p)})
            expect = args.expect or len(args.tag)
            if len(over) > expect:
                print(
                    f"warning: the patterns match {len(over)} known tags but --expect is {expect}, so any {expect} "
                    f"of them make the item READY; narrow the patterns or raise --expect: {', '.join(over[:8])}"
                )
            if missed:
                print(f"note: {len(missed)} sinked result(s) of the same arm are not awaited (add a --tag if the "
                      f"decision needs them): {', '.join(missed[:8])}")  # fmt: skip
        else:
            print(f"awaited: no {args.sinked}, patterns not checked against the sinks", file=sys.stderr)

        # read + append under one lock: two sessions adding at once took the same id, and the later replaced the first
        with open(args.file, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            new_id = max((i for i in items(args.file) if isinstance(i, int)), default=0) + 1
            now = time.time()
            append(args.file, {"event": "add", "id": new_id, "tags": args.tag, "expect": args.expect or len(args.tag),
                               "why": args.why, "next": args.next, "by": getpass.getuser(), "at_unix": now,
                               **({"since": args.since} if args.since else {}),
                               "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))})  # fmt: skip
        print(f"awaited [{new_id}] added")
        return 0
    if args.cmd == "claim":
        if not (args.session or args.by):
            print("claim needs --session <your session id> (and optionally --by <label>)", file=sys.stderr)
            return 2
        return claim(args.file, its, args.id, args.by, args.force, args.session)
    if args.cmd == "done":
        if args.id not in its or its[args.id]["closed"]:
            print(f"no open item {args.id}", file=sys.stderr)
            return 2
        append(args.file, {"event": "done", "id": args.id, "note": args.note,
                           "at": time.strftime("%Y-%m-%d %H:%M:%S")})  # fmt: skip
        print(f"awaited [{args.id}] closed")
        return 0

    records = read_results.load(args.log) if os.path.exists(args.log) else {}
    if args.cmd == "show":
        if args.id not in its:
            print(f"no item {args.id}", file=sys.stderr)
            return 2
        show(its[args.id], records)
        return 0
    sel = [i for i in its.values() if (args.cmd == "list" and args.all) or not i["closed"]]
    if not sel:
        print("nothing awaited")
        return 0
    width = shutil.get_terminal_size((120, 24)).columns
    ready = sum(
        brief(i, records, width) if args.brief else show(i, records) for i in sorted(sel, key=lambda i: float(i["id"]))
    )
    summary = f"{ready} of {len(sel)} ready"
    print(fit(summary, width) if args.brief else summary)
    for hint in testnode_hints(pending_jobs())[:5]:
        print(hint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
