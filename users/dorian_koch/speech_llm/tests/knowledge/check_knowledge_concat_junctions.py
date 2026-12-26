"""Guard: knowledge-concat junction hazards (code review 2026-12-03, A10), driven on the REAL ``plan_sequence`` /
``assemble`` / ``VoiceGroupedRows`` with constructed rows.

``knowledge_concat`` splices 2-4 unrelated knowledge dialogues into one training item. At a BARGE-IN junction dialogue
B's user starts while A's last answer is still playing: A's assistant finishes its word (up to item frame ``base + c``,
the cut), B's user channel starts at A's frame ``on``, and B's assistant channel is written only from the cut on
(``Piece.a_from``). Three hazards were reported; each is reproduced here with its exact input, and the opt-in fix
``ConcatCfg(safe_junctions=True)`` (new runs only; default False = every earlier arm's stream, unchanged) is checked:

  1. (a) CRASH. B so short that its OWN barge-in point (a later junction, B -> C) lies before B's ``a_from`` (A's tail
     is still playing there): C's assistant starts before A's tail ends -> ``assemble`` raises "two dialogues on one
     assistant frame". Safe: the junction becomes a gap.
  2. (b) LEAK. B's first answer word starts before ``a_from``: its text is emitted while A's tail audio plays and B's
     audio has not begun. Safe: that word is dropped (as A's cut words are).
  3. (c) SELF-CONCAT. ``same_voice`` off takes the next row of the stream; at an epoch boundary the last row of one
     permutation can be the first of the next, so an item holds the same dialogue twice. Safe: draw another row.
     (``same_voice`` already skips rows in the item: checked too.)
  4. REAL DATA. The v6 / v7 rows (60,000, measured 2026-12-05): last answer starts >= 2.15 s after the user's start,
     first answer word >= 1.37 s after it, so the tail B must undercut (``c - on``, <= the lead 0.8 s + 2 frames in the
     default lead rule) is never reached. Fuzz on rows with those timings (words <= 1 s): the default and the safe
     config build IDENTICAL plans and words, no crash, no leak, in the lead rule and in ``barge_pos_frac``.

The hazards need user turn + gap < the tail (a word of > 1 s covering the barge-in point in ``barge_pos_frac`` mode;
the lead rule cannot): 1-3 PASS lines say "reproduced" for the default config and "fixed" for the safe one.

CAN FAIL (``--mutant``, each a mutation of the real source): ``no_gap_fallback`` / ``no_tail_break`` (a),
``no_word_drop`` (b), ``no_redraw`` (c).

CPU, numpy only (setup .venv or the moshi_family venv)::

    CUDA_HOME=/usr PYTHONPATH=recipe:recipe .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_knowledge_concat_junctions.py [--mutant
        M]
"""

import argparse
import inspect
import sys
import textwrap

import numpy as np

FAILS: list[str] = []
FR = 12.5
FILLER = 40
MUTANTS = {
    "no_gap_fallback": ("plan_sequence", "        if barge and cfg.safe_junctions:", "        if False:"),
    "no_word_drop": ("assemble", "if plan.safe_junctions and p.junction", "if False and p.junction"),
    "no_tail_break": ("plan_sequence", "if cfg.safe_junctions and end < max(", "if False and end < max("),
    "no_redraw": ("plan_sequence", "        if cfg.safe_junctions and take_next is None:", "        if False:"),
}


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def build_meta(rows: list):
    """``rows``: dicts ``n`` (frames), ``u`` user start, ``a`` last assistant start, ``e`` answer end (s)."""
    from speech_llm.full_duplex.moshi_family.corpora.knowledge_concat import ConcatMeta

    n = len(rows)
    return ConcatMeta(
        n_frames=np.array([r["n"] for r in rows], dtype=np.int64),
        user_start=np.array([r["u"] for r in rows], dtype=np.float64),
        last_asst_start=np.array([r["a"] for r in rows], dtype=np.float64),
        ans_end=np.array([r["e"] for r in rows], dtype=np.float64),
        ok=np.ones(n, dtype=bool),
        barge_ok=np.ones(n, dtype=bool),
        silence_filler=np.full((8, FILLER), 7, dtype=np.int64),
    )


def codes_of(rows: list):
    """Per piece's row: ``(ca, cu, words)`` with code value ``1000 * row + frame`` (row and frame readable)."""
    return lambda plan, words: [
        (
            np.tile(1000 * p.row + np.arange(rows[p.row]["n"]), (8, 1)),
            np.tile(1000 * p.row + np.arange(rows[p.row]["n"]), (8, 1)),
            words[p.row],
        )
        for p in plan.pieces
    ]


def plan_and_assemble(rows: list, words: dict, stream, cfg, *, voice=None, window=2000, seed=0):
    from speech_llm.full_duplex.moshi_family.corpora import knowledge_concat as kc

    meta = build_meta(rows)
    rng = np.random.default_rng(seed)
    it = iter(stream)
    take_row, take_next = (lambda: int(next(it))), None
    if cfg.same_voice:
        grouped = kc.VoiceGroupedRows(it, voice, meta.ok, {"skipped_rows": 0})
        take_row, take_next = grouped.first, grouped.next_same
    plan = kc.plan_sequence(take_row, rng, meta, lambda r: words[r], window_frames=window, fr=FR, cfg=cfg,
                            take_next=take_next)  # fmt: skip
    out = kc.assemble(plan, codes_of(rows)(plan, words), meta, fr=FR, onset_floor=False)
    return plan, out


def cfg_of(safe: bool, **kw):
    from speech_llm.full_duplex.moshi_family.corpora.knowledge_concat import ConcatCfg

    base = {"dialogues": [3, 3], "gap_sec": [0.3, 0.3], "barge_prob": 1.0, "barge_lead_sec": [0.8, 0.8],
                "min_next_sec": 1.0, "tail_frames": 1, "safe_junctions": safe}  # fmt: skip
    return ConcatCfg.from_dict({**base, **kw})


# A: 24 s, its last answer (2 s .. 22 s) ends in one long word (10 s .. 23.5 s) that covers the barge-in point 21.2 s.
A = {"n": 300, "u": 0.0, "a": 2.0, "e": 22.0}
A_WORDS = [("long", (10.0, 23.5), "S")]
# B: a 0.2 s user turn, a 1.5 s answer; C: ordinary.
B = {"n": 60, "u": 0.0, "a": 0.2, "e": 1.7}
B_WORDS = [("short", (0.2, 1.7), "S")]
C = {"n": 100, "u": 0.0, "a": 3.0, "e": 7.0}
C_WORDS = [("c", (3.0, 7.0), "S")]


def check_crash() -> None:
    rows, words = [A, B, C], {0: A_WORDS, 1: B_WORDS, 2: C_WORDS}
    try:
        plan_and_assemble(rows, words, [0, 1, 2], cfg_of(False))
        err = None
    except AssertionError as e:
        err = str(e)
    check(err is not None and "two dialogues on one assistant frame" in err,
          "1a (a) REPRODUCED, default config: A(n=300 frames, answer 2-22 s, one word 10-23.5 s) -> B(user 0-0.2 s, "
          "answer "
          f"0.2-1.7 s) -> C, barge-in at both junctions: assemble raises {err!r}")  # fmt: skip
    try:
        plan, _out = plan_and_assemble(rows, words, [0, 1, 2], cfg_of(True))
        err = None
    except AssertionError as e:
        err = str(e)
    check(err is None, f"1b CAN FAIL: safe_junctions builds the same input without a crash ({err!r})")
    if err is None:
        kinds = [p.junction for p in plan.pieces]
        check(kinds == ["start", "barge", "gap"], f"1c the unplaceable barge-in became a gap junction ({kinds})")
    # review round: B ends (frame 287) inside A's assistant tail (to 295): a gap after B has no free assistant frame
    short = {"n": 22, "u": 0.0, "a": 0.2, "e": 1.7}
    rows2 = [A, short, C]
    for safe in (False, True):
        try:
            plan, _out = plan_and_assemble(rows2, words, [0, 1, 2], cfg_of(safe))
            err = None
        except AssertionError as e:
            err = str(e)
        if not safe:
            check(err is not None, f"1d (a) REPRODUCED, default config, B only 22 frames long: assemble raises {err!r}")
        else:
            check(err is None and [p.row for p in plan.pieces] == [0, 1],
                  f"1e CAN FAIL: safe_junctions ends the item instead ({err!r}, rows "
                  f"{[p.row for p in plan.pieces] if err is None else None})")  # fmt: skip
    # the same inside a tail by barge_pos_frac: B starts mid-way through A's long closing word
    pos = {"barge_pos_frac": [0.5, 0.5], "dialogues": [3, 3]}
    A2 = {"n": 300, "u": 0.0, "a": 2.0, "e": 22.0}
    for safe in (False, True):
        try:
            plan_and_assemble([A2, short, C], words, [0, 1, 2], cfg_of(safe, **pos))
            err = None
        except AssertionError as e:
            err = str(e)
        if not safe:
            check(err is not None, f"1f (a) REPRODUCED, default config, barge_pos_frac 0.5: assemble raises {err!r}")
        else:
            check(err is None, f"1g CAN FAIL: safe_junctions builds it without a crash ({err!r})")


def check_leak() -> None:
    rows = [A, {"n": 100, "u": 0.0, "a": 0.4, "e": 4.0}, C]
    words = {0: A_WORDS, 1: [("early", (0.4, 1.0), "S"), ("late", (2.6, 4.0), "S")], 2: C_WORDS}
    for safe in (False, True):
        plan, (_ca, _cu, wout) = plan_and_assemble(rows, words, [0, 1, 2], cfg_of(safe, dialogues=[2, 2]))
        pb = plan.pieces[1]
        frames = {w: round(s * FR) for w, (s, _e), _ in wout if w in ("early", "late")}  # item frames
        in_tail = [w for w, f in frames.items() if f < pb.a_from]  # before the cut: A's tail audio plays
        if not safe:
            check(
                in_tail == ["early"],
                "2a (b) REPRODUCED, default config: B's word 'early' (row 0.4 s) lands at "
                "item "
                f"frame {frames.get('early')} < a_from {pb.a_from}, in A's still-playing tail ({in_tail})",
            )
        else:
            check(in_tail == [] and "late" in frames,
                  f"2b CAN FAIL: safe_junctions drops it and keeps the later word ({sorted(frames)}, a_from "
                  f"{pb.a_from})")  # fmt: skip


def check_self_concat() -> None:
    import itertools

    rows = [{"n": 100, "u": 0.0, "a": 3.0, "e": 7.0}] * 8
    words = {i: C_WORDS for i in range(8)}
    stream = [5, 6, 7, 7, 0, 1, 2, 3, 4]  # epoch 1 ends on 7, epoch 2 begins with 7: the second item is (7, 7)
    cfg = {"dialogues": [2, 2], "barge_prob": 0.0}
    for safe in (False, True):
        items = [
            [p.row for p in plan_and_assemble(rows, words, stream[o:], cfg_of(safe, **cfg))[0].pieces] for o in (0, 2)
        ]
        if not safe:
            check(
                items == [[5, 6], [7, 7]],
                f"3a (c) REPRODUCED, default config: stream 5,6,7 | 7,0,... gives items {items}",
            )
        else:
            check(
                items == [[5, 6], [7, 0]], f"3b CAN FAIL: safe_junctions never repeats a dialogue in an item ({items})"
            )
    plan, _ = plan_and_assemble(rows, words, itertools.cycle([7, 7, 0, 1, 2]), cfg_of(False, same_voice=True, **cfg),
                                voice=np.zeros(8, dtype=np.int64))  # fmt: skip
    got = [p.row for p in plan.pieces]
    check(got == [7, 0], f"3c same_voice already skips a repeat (stream 7,7,0 gives {got})")
    # only one usable row: the redraw cannot find another, so the safe config ends the item instead of repeating it
    plan, _ = plan_and_assemble(rows, words, itertools.repeat(7), cfg_of(True, **cfg))
    check(
        [p.row for p in plan.pieces] == [7], f"3d CAN FAIL: no second row, no repeat ({[p.row for p in plan.pieces]})"
    )


def realistic_rows(rng, n_rows=40):
    """Rows with the v6 / v7 timing bounds measured 2026-12-05: last answer starts >= u + 2.15 s, first word >= u + 1.37
    s (u = user start), words <= 1 s."""
    rows, words = [], {}
    for i in range(n_rows):
        u = float(rng.uniform(0.0, 1.0))
        dur = float(rng.uniform(8.0, 24.0))
        w, t = [], u + float(rng.uniform(1.37, 4.0))
        while t < dur - 1.0:
            d = float(rng.uniform(0.1, 1.0))
            w.append((f"w{i}_{len(w)}", (t, t + d), "S"))
            t += d + float(rng.uniform(0.0, 0.3))
        last = float(rng.uniform(u + 2.15, max(u + 2.2, w[-1][1][0])))
        rows.append({"n": int(dur * FR), "u": u, "a": last, "e": w[-1][1][1]})
        words[i] = w
    return rows, words


def check_real_data_fuzz() -> None:
    rng = np.random.default_rng(0)
    rows, words = realistic_rows(rng)
    n_barge = n_items = 0
    crashed = mismatch = leaks = 0
    for label, extra in (("lead rule", {}), ("barge_pos_frac [0.2, 0.9]", {"barge_pos_frac": [0.2, 0.9]})):
        for k in range(400):
            stream = np.random.default_rng(k).permutation(len(rows)).tolist() * 3
            res = []
            for safe in (False, True):
                cfg = cfg_of(
                    safe, dialogues=[2, 4], barge_prob=0.6, barge_lead_sec=[0.2, 0.8], min_next_sec=2.0, **extra
                )
                try:
                    plan, (ca, cu, wout) = plan_and_assemble(rows, words, stream, cfg, seed=k)
                except AssertionError:
                    crashed += 1
                    res.append(None)
                    continue
                res.append((len(plan.pieces), [p.junction for p in plan.pieces], ca.tobytes(), cu.tobytes(), wout))
                for p in plan.pieces:
                    if p.junction == "barge":
                        n_barge += safe
                        base = p.offset - p.src0
                        leaks += sum(
                            1 for w, (s, _e), _ in words[p.row] if p.src0 / FR <= s and round(s * FR) < p.a_from - base
                        )
            n_items += 1
            mismatch += res[0] is None or res[1] is None or res[0] != res[1]
        print(f"  ({label}: {n_items} items so far, {n_barge} barge-in junctions)")
    check(crashed == 0 and leaks == 0 and mismatch == 0 and n_barge > 300,
          f"4 real-data timings: {n_items} items, {n_barge} barge-in junctions: {crashed} crashes, {leaks} words in a "
          "tail, "
          f"{mismatch} items where the safe config differs from the default")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    from speech_llm.full_duplex.moshi_family.corpora import knowledge_concat as kc

    if mutant:
        fn, old, new = MUTANTS[mutant]
        src = textwrap.dedent(inspect.getsource(getattr(kc, fn)))
        assert src.count(old.strip()) == 1, old
        ns = dict(kc.__dict__)
        exec(compile(src.replace(old.strip(), new.strip()), "<mutant>", "exec"), ns)
        setattr(kc, fn, ns[fn])
    check(kc.ConcatCfg().safe_junctions is False, "0 the default config is unchanged (safe_junctions off)")
    check_crash()
    check_leak()
    check_self_concat()
    check_real_data_fuzz()
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
