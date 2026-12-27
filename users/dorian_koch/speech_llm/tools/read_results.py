"""Read `RESULTS.jsonl` back out: one line per result, every kind the sink writes, grouped by arm.

The never-miss-a-result sink appends one JSON line per finished experiment, which is the right shape for *not losing*
a result and the wrong shape for *reading* one -- a checkpoint sweep lands as 12 unordered lines interleaved with every
other arm's (`a8_long`'s 12 re-probe points sat unread 2026-08-05 -> 09-07), and a sink attached after the fact lands
years of old results at once. So: group by arm, order by step, and sort ``--recent`` by when the result was PRODUCED.

Dependency-free and sisyphus-free (the login node's system python3, 3.9):

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tools/read_results.py --recent 40      # newest results
    python3 .../read_results.py a8_long ppx_rl_sp_mono                                         # some arms
    python3 .../read_results.py --raw a17_diag                                                 # full JSON

Kinds (shape of the line's ``summary``): knowledge (acc% / quality, n), MFDB (turn-take TOR / median latency,
backchannel JSD / TOR, pause TORs, interruption rating), MRQA (acc_upstream / acc_strict per subset), spj2 (overall /
adherence / coherence per label), coherence (mean [ci] per label), held-out loss (per run / step), training and RL runs
(last step + last value of each digested metric). A shape no reader knows prints its keys with ``?`` instead of
pretending to be empty. The quick scorer's n=64 carries ~3.9 points of standard error: a trajectory that moves by less
than ~8 points between steps has not moved.
"""

# The login node's system `python3` predates PEP 604, and the whole point of this script is that it runs without the
# setup venv -- so keep the modern annotations lazy.
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

DEFAULT_LOG = "RESULTS.jsonl"
#: `quick_moshi_ft_<tag>_s<step>` / `.../<tag>_s<step>` -> (tag, step); anchored to the final `_s<digits>`
_TAG_STEP = re.compile(r"^(?P<tag>.+?)_s(?P<step>\d+)$")
MFDB_TASKS = (
    "candor_turn_taking",
    "icc_backchannel",
    "candor_pause_handling",
    "synthetic_pause_handling",
    "synthetic_user_interruption",
)


def _split_tag(tag: str) -> tuple[str, int | None]:
    m = _TAG_STEP.match(tag)
    if not m:
        return tag, None
    return m.group("tag"), int(m.group("step"))


def _num(x, fmt="{:.3g}") -> str:
    if isinstance(x, dict):
        x = x.get("mean")
    return "-" if not isinstance(x, (int, float)) or isinstance(x, bool) else fmt.format(x)


def _parts(rec: dict) -> list:
    """The record's ``(label, payload)`` pairs (``summary`` is ``{label: payload}``; the oldest lines are bare)."""
    s = rec.get("summary")
    if not isinstance(s, dict):
        return [("", rec)]
    if "overall" in s:  # the oldest lines: a bare grading summary
        return [("", s)]
    return list(s.items())


def _overall(p) -> dict:
    for node in (p, p.get("summary") if isinstance(p, dict) else None):
        if isinstance(node, dict) and isinstance(node.get("overall"), dict) and "accuracy" in node["overall"]:
            return node["overall"]
    return {}


def _humdial(p: dict) -> str:
    """One line for a HumDial-FDBench summary: the judge-free part (``HumDialTranscribe``) or the score."""
    if p["humdial"] == "score":
        full = p.get("full") is True
        h = (p.get("headline") if full else p.get("partial_headline")) or {}
        judge = p.get("judge") if p.get("leaderboard_judge") else f"{p.get('judge')}, NOT the leaderboard judge"
        tag = "" if full else f"PARTIAL ({'; '.join(p.get('partial') or ['no coverage record'])}) "
        return (
            f"{tag}HumDial {'+'.join(p.get('langs') or [])} [judge {judge}]: Int {_num(h.get('Int'), '{:.1f}')} "
            f"Rej {_num(h.get('Rej'), '{:.1f}')} Delay {_num(h.get('Delay'), '{:.3f}')}s Final "
            f"{_num(h.get('Final'), '{:.1f}')}"
        )
    w = p.get("without_judge") or {}
    lat = w.get("latency") or {}
    parts = w.get("parts") or {}
    pause = (p.get("categories") or {}).get("pause") or {}
    tag = (
        ""
        if p.get("full") is True
        else f"PARTIAL (limit {p.get('limit')}, {len(p.get('categories') or {})} categories) "
    )
    return (
        f"{tag}HumDial {p.get('lang')} (no judge): L {_num(w.get('Delay'), '{:.3f}')}s (stop "
        f"{_num(lat.get('stop'), '{:.2f}')}"
        f" resp {_num(lat.get('response'), '{:.2f}')} first {_num(lat.get('first_response'), '{:.2f}')}), "
        f"pause rej {_num(pause.get('rejection_rate'), '{:.3f}')}, "
        f"3rd-party-before rej {_num(parts.get('third_party_before_rejection'), '{:.3f}')}"
    )


def _stop_window(p: dict) -> str:
    """One line for a ``HumDialStopWindow`` summary: stop rates after interruptions (I) and backchannels (B), F1."""
    cells = []
    for stream in ("audio", "text", "control"):
        m = p.get(stream) or {}
        cells.append(
            f"{stream} I {_num(m.get('I'), '{:.3f}')} (n={m.get('n_I', '?')}) B {_num(m.get('B'), '{:.3f}')} "
            f"(n={m.get('n_B', '?')}) F1 {_num(m.get('F1'), '{:.3f}')}"
        )
    tag = f"PARTIAL (limit {p.get('limit')}) " if p.get("partial") else ""
    return f"{tag}stop window: " + " | ".join(cells) + f" | same prefix {_num(p['same_prefix'], '{:.3f}')}"


def _wl_data(p: dict) -> str:
    """One line for a ``WlInterjectionData`` summary: items kept, per split the stop / continue items and voices."""
    cells = []
    for split, kinds in p["by_split"].items():
        n = {k: sum(v for name, v in kinds.items() if name.startswith(k + "/")) for k in ("stop", "continue")}
        cells.append(
            f"{split} {n['stop']} stop / {n['continue']} continue, {(p.get('voices') or {}).get(split, '?')} voices"
        )
    drops = ", ".join(f"{v} {k}" for k, v in (p.get("drops") or {}).items())
    return (
        f"interjections: kept {p.get('kept')}/{p.get('items')} (dropped {drops or 0}), "
        f"{_num(p.get('audio_hours'))} h; " + "; ".join(cells)
    )


def _mcif(p: dict) -> str:
    """One line for an MCIF short-track summary: per metric and language the text-stream score (/ the speech
    transcript's, when scored)."""
    cells = []
    for key, c in sorted(p["metrics"].items()):
        t, s = c.get("text"), c.get("speech")
        cells.append(f"{key} {_num(t, '{:.3f}')}" + ("" if "speech" not in c else f"/{_num(s, '{:.3f}')}"))
    return f"MCIF {p.get('mcif')} text/speech: " + " ".join(cells)


def _mrqa(p: dict) -> str:
    """One line per MRQA summary: upstream / strict accuracy (monologue) per factual set, score (ASR) per scored set."""
    cells = []
    for sub in ("llama_questions", "web_questions", "trivia_qa", "halueval"):
        m = (p.get(sub) or {}).get("monologue") or (p.get(sub) or {}).get("asr") or {}
        if m:
            cells.append(
                f"{sub.split('_')[0]} {_num(m.get('acc_upstream'), '{:.3f}')}/{_num(m.get('acc_strict'), '{:.3f}')}"
            )
    return "MRQA up/strict " + " ".join(cells)


def _oab(p: dict) -> str:
    """One line per OpenAudioBench summary, the text column per set on Table 8's scale: upstream / strict, then the
    empty and the failed it leaves out; ``*`` = graded by upstream's judge (comparable to the paper)."""
    cells = []
    for sub in ("llama_questions", "web_questions", "trivia_qa", "alpaca_eval", "reasoning_qa"):
        m = (p.get(sub) or {}).get("text") or {}
        up = next((v for k, v in m.items() if k.startswith("table_scale_") and "_strict_" not in k), None)
        strict = next((v for k, v in m.items() if k.startswith("table_scale_strict_")), None)
        cells.append(
            f"{sub.split('_')[0]} {_num(up, '{:.1f}')}/{_num(strict, '{:.1f}')}"
            f" e{m.get('n_empty', '?')} f{m.get('n_check_failed', '?')}{'*' if m.get('comparable_to_paper') else ''}"
        )
    return f"OAB {p['judge']['model']} text up/strict: " + " ".join(cells)


def _mib(p: dict) -> str:
    h = p["headline"]
    cells = [
        f"{k} {h[k]['npass']}/{h[k]['n']}"
        for k in ("spoken_task", "timing", "whisper_volume", "grounded")
        if isinstance(h.get(k), dict)
    ]
    line = "MIB " + " ".join(cells) + f" coh {h.get('coherence', '?')}"
    agree = ((p.get("released") or {}).get("agreement") or {}).get("per_task") or {}
    if agree:  # a release check: verdict agreement with upstream's Gemini
        a, n = sum(v["agree"] for v in agree.values()), sum(v["n"] for v in agree.values())
        line += f"; agree w/ upstream {a}/{n}"
    return line


def _label_lines(p: dict) -> list[str]:
    """spj2 / coherence: one line per label."""
    out = []
    for lab, v in p["labels"].items():
        if not isinstance(v, dict):
            continue
        if isinstance(v.get("metrics"), dict):  # spj2
            m = v["metrics"]
            keys = [k for k in ("overall", "adherence", "coherence", "responsiveness") if k in m]
            out.append(
                f"{lab}: " + " ".join(f"{k} {_num(m[k], '{:.2f}')}" for k in keys) + f" n={v.get('n_conv', '?')}"
            )
        elif "mean" in v:  # coherence
            ci = v.get("ci95") or ["?", "?"]
            out.append(
                f"{lab}: {_num(v['mean'], '{:.2f}')} [{_num(ci[0], '{:.2f}')}, {_num(ci[1], '{:.2f}')}] "
                f"n={v.get('n', '?')}"
            )
    return out


def _stream_lines(p: dict) -> list[str]:
    """Training / RL runs: per metrics stream its last step and the last value of each digested metric."""
    out = []
    streams = {"": p} if "rows" in p else {k: v for k, v in p.items() if isinstance(v, dict) and "rows" in v}
    for name, st in streams.items():
        last = " ".join(f"{k} {_num(v.get('last'))}" for k, v in st.items() if isinstance(v, dict) and "last" in v)
        label = name.replace("metrics.", "").replace(".jsonl", "") or "metrics"
        out.append(f"{label}: step {st.get('last_step', '?')} {last}".rstrip())
    return out


def _part_lines(lab0: str, p: dict) -> list[str]:
    """The lines of one payload of a kind other than knowledge / MFDB (empty if no reader knows it)."""
    if "openaudiobench" in p:  # OABScore
        return [_oab(p)]
    if "mean" in p and "judge" in p:  # MRQA
        return [_mrqa(p)]
    if isinstance(p.get("headline"), dict) and "spoken_task" in p["headline"]:  # InteractionBench (MIB)
        return [_mib(p)]
    if p.get("humdial") in ("transcribe", "score"):  # HumDialTranscribe / HumDialScore
        return [_humdial(p)]
    if {"audio", "text", "control", "same_prefix"} <= set(p):  # HumDialStopWindow
        return [_stop_window(p)]
    if {"by_split", "kept", "seconds_10_50_90"} <= set(p):  # WlInterjectionData
        return [_wl_data(p)]
    if p.get("mcif") and isinstance(p.get("metrics"), dict):  # McifDuplexSummary
        return [_mcif(p)]
    if "sft_report" in p and isinstance(p.get("totals"), dict):  # SftDataReport
        t = p["totals"]
        return [
            f"SFT {p['sft_report']}: kept {t.get('kept')}/{t.get('seeds')}, {t.get('hours')} h, "
            f"CER {_num(t.get('cer_mean'), '{:.3f}')}, over {_num(t.get('over'), '{:.3f}')}; flags {p.get('n_flags')}"
        ]
    if isinstance(p.get("result"), dict) and "evaluator" in p:  # one VoiceBench subset
        r = p["result"]
        v = r.get("acc", r.get("final"))
        return [f"{lab0} {_num(v, '{:.1f}' if 'acc' in r else '{:.3f}')} n={p.get('n', '?')}"]
    if isinstance(p.get("summary"), dict) and "success_rate" in p["summary"]:  # one MTR cell
        m = p["summary"]
        return [
            f"{m.get('scenario', m.get('dimension'))} success {_num(m['success_rate'], '{:.3f}')} lat "
            f"{_num(m.get('avg_latency'), '{:.2f}')}"
        ]
    if {"thresholds", "kept", "n_train", "n_heldout"} <= set(p):  # RlVoicePool
        return [_voice_pool(p)]
    if isinstance(p.get("labels"), dict):
        return _label_lines(p)
    if isinstance(p.get("rows"), list) and p["rows"] and isinstance(p["rows"][0], dict) and "run" in p["rows"][0]:
        return [
            f"{r.get('run')}@{r.get('step')} {r.get('set', '')} loss "
            f"{_num((r.get('metrics') or {}).get('loss'), '{:.4f}')}"
            for r in p["rows"]
        ]
    if ("rows" in p and ("last_step" in p or p.get("rows") == 0)) or any(
        isinstance(v, dict) and "rows" in v for v in p.values()
    ):
        return _stream_lines(p)
    return []


def _mfdb(tasks: dict) -> str:
    """One line for MFDB tasks' eval.json payloads, keyed by task."""
    by = tasks
    cells = []
    tt, bc = by.get("candor_turn_taking"), by.get("icc_backchannel")
    if tt:
        cells.append(
            f"turn TOR {_num(tt.get('average_take_turn'), '{:.2f}')} lat {_num(tt.get('median_latency'), '{:.2f}')}s"
        )
    if bc:
        cells.append(f"bc JSD {_num(bc.get('JSD'), '{:.3f}')} TOR {_num(bc.get('TOR'), '{:.2f}')}")
    for t, short in (("candor_pause_handling", "c-pause"), ("synthetic_pause_handling", "s-pause")):
        if by.get(t):
            cells.append(f"{short} TOR {_num(by[t].get('average_take_turn'), '{:.2f}')}")
    if by.get("synthetic_user_interruption"):
        cells.append(f"interrupt {_num(by['synthetic_user_interruption'].get('average_rating'), '{:.2f}')}")
    if not cells:  # one task's eval.json on its own (a per-task sink)
        p = next(iter(tasks.values()))
        cells.append(" ".join(f"{k} {_num(v, '{:.3f}')}" for k, v in p.items() if not isinstance(v, (list, str))))
    return "MFDB " + " | ".join(cells)


_CORPUS_KEYS = {"n_calls", "hours", "frames"}


def _corpus(shards: list[dict]) -> str:
    """One line for a sharded corpus's per-shard stats.json payloads (FisherTwoSidedCodes)."""
    tot = {k: sum(s.get(k) or 0 for s in shards) for k in ("n_calls", "hours", "words_a", "words_b", "frames")}
    return (
        f"corpus {len(shards)} shards: {tot['n_calls']} calls, {tot['hours']:.1f} h, "
        f"words {tot['words_a']}/{tot['words_b']}, {tot['frames']} frames"
    )


def _voice_pool(p: dict) -> str:
    """One line for an RlVoicePool summary: kept / train / held-out voices, drops, speaker-model thresholds."""
    n_kept = sum((p.get("kept") or {}).values())
    n_cand = sum((p.get("candidates") or {}).values())
    skipped = ", ".join(f"{v} {k}" for k, v in (p.get("skipped") or {}).items())
    n_priv = sum((p.get("dropped_privacy") or {}).values())
    n_bal = sum((p.get("dropped_balance") or {}).values())
    thr = ", ".join(f"{k} {v}" for k, v in (p.get("thresholds") or {}).items())
    return (
        f"voice pool: kept {n_kept}/{n_cand} candidates (train {p['n_train']}, held-out {p['n_heldout']}); "
        f"skipped {skipped or 0}, dropped {n_priv} privacy + {n_bal} balance; max cos thresholds {thr}"
    )


def render(rec: dict) -> tuple[str, bool]:
    """``(one-line text, recognised)`` for a record of any kind."""
    parts = _parts(rec)
    tasks = {}
    shards = []
    out = []
    for lab0, p in parts:
        if not isinstance(p, dict):
            continue
        o = _overall(p)
        if _CORPUS_KEYS <= set(p):
            shards.append(p)
        elif o:
            out.append(f"acc {100 * o['accuracy']:.1f}% q {_num(o.get('avg_quality'), '{:.2f}')} n={o.get('n', '?')}")
        elif {"average_take_turn", "JSD", "average_rating"} & set(p):
            tasks[lab0] = p  # an MFDB task's eval.json, labelled by its task
        else:
            out.extend(_part_lines(lab0, p))
    if tasks:
        out.append(_mfdb(tasks))
    if shards:
        out.append(_corpus(shards))
    if not out and parts and all(isinstance(p, str) for _, p in parts):
        out.append("artifacts: " + ", ".join(str(k) for k in (rec.get("summary") or {})))
    if out:
        return "; ".join(out), True
    keys = sorted({k for _, p in parts if isinstance(p, dict) for k in p})[:8]
    return f"? no reader for keys {keys} (--raw)", False


def renamed_runs() -> dict[str, str]:
    """``label_free_hash.RENAMED_RUNS`` ({new name: old name}), read from the source so this script needs no package."""
    import ast

    with open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hashing", "label_free_hash.py")
    ) as f:
        src = f.read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "RENAMED_RUNS":
            return ast.literal_eval(node.value)
    return {}


def with_old_names(patterns: list[str]) -> list[str]:
    """``patterns`` plus each with a renamed arm's new name replaced by its old one. A ResultNotify's tag is label-free,
    so its line keeps the name the arm had when the job was set up; a query by the current name must find it too.
    (Query-side on purpose: rewriting stored tags would hit arms whose names merely contain an old name.)"""
    out = list(patterns)
    for p in patterns:
        for new, old in renamed_runs().items():
            if new in p:
                out.append(p.replace(new, old))
    return out


def load(path: str) -> dict[str, dict]:
    """Last line wins per tag -- a re-run appends rather than replacing."""
    out: dict[str, dict] = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn final line from a live writer is normal, not an error
            if isinstance(rec, dict) and rec.get("tag"):
                out[rec["tag"]] = rec
    return out


def when(rec: dict) -> str:
    return rec.get("produced_at") or rec.get("at") or ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filters", nargs="*", help="substrings; an arm is shown if any matches its tag")
    ap.add_argument("--log", default=DEFAULT_LOG, help=f"path to the results log (default {DEFAULT_LOG})")
    ap.add_argument("--raw", action="store_true", help="dump each matching record as JSON instead")
    ap.add_argument("--recent", type=int, metavar="N", help="the N newest results (by produced_at), one line each")
    ap.add_argument("--check", action="store_true", help="exit 1 if any record has no reader (lists them)")
    args = ap.parse_args(argv)

    if not os.path.exists(args.log):
        print(f"no {args.log} -- run from the setup root", file=sys.stderr)
        return 2

    records = load(args.log)
    filters = with_old_names(args.filters)

    def keep(t):
        return not filters or any(f in t for f in filters)

    sel = {t: r for t, r in records.items() if keep(t)}
    if not sel:
        print("no matching results", file=sys.stderr)
        return 3

    if args.raw:
        for tag in sorted(sel):
            print(json.dumps(sel[tag], indent=2))
        return 0

    if args.check:
        bad = [t for t, r in sel.items() if not render(r)[1]]
        print(f"{len(sel) - len(bad)}/{len(sel)} records rendered")
        for t in bad:
            print("  no reader:", t, render(sel[t])[0])
        return 1 if bad else 0

    if args.recent:
        for tag, rec in sorted(sel.items(), key=lambda tr: when(tr[1]))[-args.recent :]:
            print(f"{when(rec)[:16]}  {tag}  [{rec.get('note', '')}]")
            print("    " + render(rec)[0])
        return 0

    arms: dict[str, list[tuple[int | None, dict]]] = defaultdict(list)
    for tag, rec in sel.items():
        arm, step = _split_tag(tag)
        arms[arm].append((step, rec))
    for arm in sorted(arms):
        points = sorted(arms[arm], key=lambda p: (p[0] is None, p[0] or 0))
        span = sorted({when(r)[:10] for _, r in points if when(r)})
        stamp = "" if not span else span[0] if len(span) < 2 else f"{span[0]}..{span[-1]}"
        print(f"{arm}  [{stamp}]")
        for step, rec in points:
            print(f"    {'final' if step is None else step}: {render(rec)[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
