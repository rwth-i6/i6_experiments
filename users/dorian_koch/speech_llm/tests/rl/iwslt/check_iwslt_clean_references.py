"""Guard: the IWSLT RL arm's references are the cleaned text for new arms (B5k): CoVoST2 rows carry CSV quoting (15% of
its ASR rows: ``"He served in the ship ""X"", ..."``), which ``iwslt.sft.clean_text`` undoes for the SFT cells; the RL
source used the raw ``str(text).strip()``. Driven through the real callers: ``rl_spec.iwslt.iwslt_if_tasks`` (policy ->
``IwsltItems.clean_references``) -> ``IwsltItemSource`` on a table of quoted rows. Each case also runs against a mutant
that restores the old behaviour and must fail (``--mutant M``).

  1. SEGMENTS. At MT v8's policy (finished arms) the ASR / S2TT references and the QE pair are the raw stripped text
     (nothing changes for them); at the latest policy every drawn and probe segment's reference is
     ``clean_text(raw)`` and no QE option (the reference or a damaged copy, donor text included) holds a doubled
     quote. Mutants ``no_clean`` (``IwsltItemSource.reference`` strips only), ``qe_donor_raw`` (the QE donor text
     read raw), ``donor_stripped`` (an old policy strips the donor text, which every arm before kept as it is;
     the table's German / Chinese rows end in a space).
  2. ANCHORS. ``attach_anchors`` asks the anchors provider for the cleaned reference (the S2TT ceiling is the
     reference's speech). Mutant ``anchor_raw``.
  3. SQA. LibriSQA's text holds real quotation marks, not CSV quoting: its reference stays the raw text at every
     policy. Mutant ``sqa_cleaned``.
  4. POLICY. ``iwslt_if_tasks`` sets the flag at the latest policy only; mutant ``old_policy_on``.
  5. EMPTY. A quoted row that cleans to nothing is never a training draw at the latest policy (the old behaviour
     draws it); the probe split is unchanged. Mutant ``empty_drawn``.
  6. REJOIN. Europarl-ST rows ("Europe ’ s", "„ Grenze “"): at ``RL2_POLICY_2026_12_10`` the references are
     ``clean_text`` only (as its arms were declared), from ``RL2_POLICY_2026_12_11`` (latest) also
     ``iwslt.sft.rejoin_quotes`` (as the SFT cells), in segments, QE donors and anchors; CoVoST2 rows never. Mutants
     ``no_rejoin`` (the latest policy leaves them separated), ``rejoin_at_12_10`` (the 12-10 epoch rejoins).

Setup venv, CPU, ~20 s, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/iwslt/check_iwslt_clean_references.py [--mutant M]
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")
os.environ["WORLD_SIZE"] = "1"

from _guardlib import patched, source_mutant  # noqa: E402

FAILS: list[str] = []
#: MT v8's policy: the finished Haru IWSLT arm's
OLD = "rl2-2026-11-06"
#: the epoch that cleans the references but keeps Europarl-ST's separated quotes
CLEAN_ONLY = "rl2-2026-12-10"
INSTRUCTIONS = {"asr": {"en": ("a",)}, "sqa": {"en": ("a",)}, "s2tt": {f"{x}:en": ("a",) for x in ("de", "zh")},
                "qe": {f"{x}:en": ("{a} {b}",) for x in ("de", "zh")}}  # fmt: skip
N = 12


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


def _ogg() -> bytes:
    import numpy as np
    import soundfile as sf

    b = io.BytesIO()
    t = np.arange(16000 * 2) / 16000
    sf.write(b, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 16000, format="OGG", subtype="VORBIS")
    return b.getvalue()


def quoted(text: str) -> str:
    """CSV quoting as CoVoST2 rows have it: the doubled inner quotes inside outer ones."""
    return '"' + text.replace('"', '""') + '"'


def table(d: str) -> tuple[str, dict]:
    """A dataset of quoted CoVoST2-style rows (asr, st-de, st-zh) and LibriSQA-style rows whose real quotation marks
    sit at both ends; -> its dir, ``{row id: raw text}``."""
    from datasets import Dataset

    audio = {"bytes": _ogg(), "path": None}
    rows = []
    for i in range(N):
        for task, lang, name, text in (
            ("asr", "en", "asr", f'He said "word {i}" to the big ship now'),
            ("st", "de", "st-de", f'Er sagte "Wort {i}" zum grossen Schiff jetzt'),
            ("st", "zh", "st-zh", f'他说了"词{i}"给那艘大船现在'),
        ):
            trailing = " " if task == "st" else ""  # a trailing space: only the donor path must keep it
            rows.append((f"covost2/r{i}/{name}", task, lang, quoted(text) + trailing))
        rows.append((f"librisqaI/1-2-{i}#0/sqa-en", "sqa", "en", f'"Are you mad too, said number {i}?"'))
        # Europarl-ST writes apostrophes and quotation marks as tokens of their own
        rows.append((f"europarl_st/e{i}/asr-en", "asr", "en", f"Europe ’ s ‘ suspected ’ word {i} now"))
        rows.append((f"europarl_st/e{i}/st-de", "st", "de", f"eine „ Grenze “ und Wort {i} jetzt"))
    # quoted rows that clean to nothing: no reference to score against
    rows.extend((f"covost2/empty{i}/asr", "asr", "en", '""') for i in range(4))
    rows = [{"id": i, "audio": audio, "duration": 5.0, "task": t, "src_lang": "en", "tgt_lang": lg, "prompt": "",
             "content": "Question?" if t == "sqa" else "", "text": x} for i, t, lg, x in rows]  # fmt: skip
    Dataset.from_list(rows).save_to_disk(f"{d}/ds")
    return f"{d}/ds", {r["id"]: r["text"] for r in rows}


class StubAnchors:
    """Records the items the source asks anchors for (the S2TT references)."""

    def __init__(self):
        self.refs: list[str] = []

    def get(self, items):
        from speech_llm.full_duplex.common.tasks.iwslt.tasks import ChannelAnchor, ItemAnchors

        self.refs += [i.reference for i in items]
        return [ItemAnchors(ChannelAnchor(0.1, 0.9), ChannelAnchor(0.1, 0.9))] * len(items)

    def prefetch(self, items):
        pass


def sources(path: str, policy: str) -> dict:
    from speech_llm.full_duplex.moshi_family.rl.data.iwslt_source import IwsltItemSource

    from speech_llm.full_duplex.common.rl_spec.iwslt import iwslt_if_tasks

    tasks = iwslt_if_tasks({t: (path,) for t in INSTRUCTIONS}, INSTRUCTIONS, policy=policy, langs=("de", "zh"),
                           n_probe=2)  # fmt: skip
    return {t.source.task: IwsltItemSource(t.source, sr=16000, log=lambda *_: None) for t in tasks}


def lang_of(row_id: str) -> str:
    return row_id.rsplit("-", 1)[-1] if "-" in row_id.rsplit("/", 1)[-1] else "en"


def expected(policy: str, raw: dict):
    """``row id -> its reference`` at ``policy``: raw stripped, cleaned, or cleaned + rejoined (Europarl-ST)."""
    from speech_llm.full_duplex.common.tasks.iwslt.sft import clean_text, source_text

    if policy == OLD:
        return lambda rid: raw[rid].strip()
    if policy == CLEAN_ONLY:
        return lambda rid: clean_text(raw[rid])
    return lambda rid: source_text(raw[rid], "europarl" if rid.startswith("europarl") else "covost2", lang_of(rid))


def check_references(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.tasks.iwslt import tasks as iwslt_tasks
    from speech_llm.full_duplex.common.tasks.iwslt.sft import clean_text

    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_source as src
    from speech_llm.full_duplex.common.rl_spec import iwslt as spec_iwslt
    from speech_llm.full_duplex.common.rl_spec.policy import RL2_POLICY_LATEST

    real_clean = spec_iwslt.iwslt_clean_references
    muts = [
        mutant_if(mutant == "no_clean", src.IwsltItemSource, "reference", "t = clean_text(text)",
                  "t = str(text).strip()"),
        mutant_if(mutant == "qe_donor_raw", src.IwsltItemSource, "segment",
                  "donor=self.reference(donor_text, row_id=donor_id, lang=lang, donor=True)",
                  "donor=donor_text"),
        mutant_if(mutant == "no_rejoin", src.IwsltItemSource, "reference",
                  'return rejoin_quotes(t, lang) if self.spec.rejoin_quotes and row_id.startswith("europarl") else t',
                  "return t"),
        patched(spec_iwslt, "iwslt_rejoin_quotes", real_clean)
        if mutant == "rejoin_at_12_10" else contextlib.nullcontext(),
        mutant_if(mutant == "donor_stripped", src.IwsltItemSource, "reference",
                  "return text if donor else text.strip()",
                  "return text.strip()"),
        mutant_if(mutant == "anchor_raw", src.IwsltItemSource, "_anchor_item",
                  'ref = self.reference(str(self.tables[k].column("text")[j].as_py()), row_id=rid, lang=lang)',
                  'ref = str(self.tables[k].column("text")[j].as_py()).strip()'),
        patched(spec_iwslt, "iwslt_clean_references", lambda policy, task: real_clean(policy, "asr"))
        if mutant == "sqa_cleaned" else contextlib.nullcontext(),
        mutant_if(mutant == "empty_drawn", src.IwsltItemSource, "__init__", "self._drop_empty_cleaned()\n",
                  "pass\n"),
        patched(spec_iwslt, "iwslt_clean_references", lambda policy, task: True) if mutant == "old_policy_on"
        else contextlib.nullcontext(),
    ]  # fmt: skip
    with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
        for m in muts:
            stack.enter_context(m)
        path, raw = table(d)
        for policy, new in ((OLD, False), (CLEAN_ONLY, True), (RL2_POLICY_LATEST, True)):
            srcs = sources(path, policy)
            want = expected(policy, raw)
            asr = srcs["asr"]
            drawn = [asr.sample().meta["iwslt"]["row_id"] for _ in range(3 * len(asr.train["en"]))]
            empties = sorted({r for r in drawn if "/empty" in r})
            check(
                bool(empties) != new,
                f"5 empty reference at {policy}: {len(drawn)} training draws, empty rows "
                f"drawn: {empties[:2]} ({'never' if new else 'the old behaviour draws them'})",
            )
            asr.seek(0)
            for task in ("asr", "s2tt"):
                s = srcs[task]
                segs = [s.sample() for _ in range(2 * len(s.langs) * 3)] + s.probe_segments()
                bad = [(m["row_id"], m["reference"]) for x in segs if (m := x.meta["iwslt"])
                       and m["reference"] != want(m["row_id"])]  # fmt: skip
                europarl = [m["reference"] for x in segs if (m := x.meta["iwslt"])["row_id"].startswith("europarl")]
                check(bool(europarl), f"6 {task} at {policy}: Europarl-ST rows drawn ({len(europarl)})")
                check(not bad, f"1 {task} at {policy}: {len(segs)} references are the {'cleaned' if new else 'raw'} "
                               f"text ({bad[:1]})")  # fmt: skip
            s = srcs["qe"]
            donors: list[str] = []
            real_qe_pair = iwslt_tasks.qe_pair

            def record(ref, lang, rng, donor=""):
                donors.append(donor)
                return real_qe_pair(ref, lang, rng, donor=donor)

            with patched(iwslt_tasks, "qe_pair", record):
                segs = [s.sample() for _ in range(60)] + s.probe_segments()
            by_text = {want(r) for r in raw}
            check(
                len(donors) == len(segs) and set(donors) <= by_text if new else set(donors) <= set(raw.values()),
                f"1 qe donors at {policy}: {len(donors)} donor texts, "
                f"{'cleaned' if new else 'byte-for-byte the raw text (trailing space kept)'}",
            )
            metas = [x.meta["iwslt"] for x in segs]
            opts = [o for m in metas for o in (m["qe_a"], m["qe_b"])]
            quote_artefacts = [o for o in opts if '""' in o]
            refs_ok = all(m["reference"] == want(m["row_id"]) for m in metas)
            check(
                refs_ok and bool(quote_artefacts) != new,
                f"1 qe at {policy}: {len(opts)} options, {len(quote_artefacts)} with quote artefacts "
                f"({'none' if new else 'the old behaviour keeps them'})",
            )
            sq = srcs["sqa"]
            refs = {m["reference"] for x in [sq.sample() for _ in range(6)] + sq.probe_segments()
                    if (m := x.meta["iwslt"])}  # fmt: skip
            check(all(r.startswith('"') and r.endswith('"') for r in refs),
                  f"3 sqa at {policy}: references stay the raw text ({sorted(refs)[:1]})")  # fmt: skip
            st = srcs["s2tt"]
            anchors = StubAnchors()
            st.attach_anchors(anchors)
            for _ in range(4):
                st.sample()
            check(bool(anchors.refs) and all(r == clean_text(r) for r in anchors.refs) == new,
                  f"2 anchors at {policy}: {len(anchors.refs)} references asked, "
                  f"{'cleaned' if new else 'raw'} ({anchors.refs[:1]})")  # fmt: skip
            separated = [r for r in anchors.refs if " “" in r]
            check(bool(separated) == (policy != RL2_POLICY_LATEST),
                  f"6 anchors at {policy}: {len(separated)} with a separated quote ({separated[:1]})")  # fmt: skip


def check_policy_flag(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.rl_spec import iwslt as spec_iwslt
    from speech_llm.full_duplex.common.rl_spec.policy import RL2_POLICY_LATEST

    data = {t: ("/dev/null/x",) for t in INSTRUCTIONS}
    on = patched(spec_iwslt, "iwslt_clean_references", lambda policy, task: True)
    flags, rejoin = {}, {}
    with on if mutant == "old_policy_on" else contextlib.nullcontext():
        for p in (OLD, CLEAN_ONLY, RL2_POLICY_LATEST):
            tasks = spec_iwslt.iwslt_if_tasks(data, INSTRUCTIONS, policy=p, langs=("de", "zh"))
            flags[p] = {t.source.task: t.source.clean_references for t in tasks}
            rejoin[p] = {t.source.task: t.source.rejoin_quotes for t in tasks}
    check(set(flags[OLD].values()) == {False}, f"4 policy: MT v8's policy keeps the raw text ({flags[OLD]})")
    check(flags[RL2_POLICY_LATEST] == {"asr": True, "s2tt": True, "sqa": False, "qe": True},
          f"4 policy: the latest policy cleans asr / s2tt / qe, not sqa ({flags[RL2_POLICY_LATEST]})")  # fmt: skip
    check(rejoin[RL2_POLICY_LATEST] == flags[RL2_POLICY_LATEST] and not any(rejoin[CLEAN_ONLY].values()),
          f"6 policy: the latest policy rejoins where it cleans, 12-10 never ({rejoin})")  # fmt: skip


CASES = {
    check_references: (
        "no_clean",
        "qe_donor_raw",
        "anchor_raw",
        "sqa_cleaned",
        "empty_drawn",
        "donor_stripped",
        "no_rejoin",
        "rejoin_at_12_10",
    ),
    check_policy_flag: ("old_policy_on",),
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
