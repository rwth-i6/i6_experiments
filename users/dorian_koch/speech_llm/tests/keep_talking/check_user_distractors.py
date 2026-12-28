"""Guard: keep-talking rows (``keep_talking.plan`` -> ``sft_dialogue_codes --distractors``) on real SFT dialogues.

A distractor over the user's own turn or past the assistant's turn teaches the opposite; so does a changed assistant.
Run in a setup root or view (moshi_family venv, CPU): python <this file> [--mutant M]
"""

import argparse
import io
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import asdict

SETUP = os.getcwd()
sys.path[:0] = [os.path.join(SETUP, "recipe"), os.path.join(SETUP, "recipe", "sisyphus")]
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from datasets import load_from_disk  # noqa: E402

from speech_llm.full_duplex.data.corpora import sft_dialogue_codes as sdc  # noqa: E402
from speech_llm.full_duplex.data.corpora import user_distractor_plan as udp  # noqa: E402
from speech_llm.full_duplex.data.corpora import user_distractors as ud  # noqa: E402
from speech_llm.full_duplex.data.corpora.sft_dialogue_corpus import heldout  # noqa: E402
from speech_llm.full_duplex.data.corpora.user_distractor_mix import DistractorMix  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2 as m  # noqa: E402

PER_CELL, SEED, CELLS, SR = 6, 1, 3, sdc.MIMI_SR
#: bugs this guard must catch (``run_guards.py --mutants``)
MUTANTS = {
    "blind_planner": "placement no longer looks at the user's words",
    "any_donor": "background speech may come from any row of the cell, held-out ones included",
    "any_language": "a dialogue whose user speaks another language gets English distractors",
}
#: letters no English-speaking user's words hold (Cyrillic, CJK)
OTHER_SCRIPT = re.compile(r"[\u0400-\u04ff\u3400-\u9fff]")
ap = argparse.ArgumentParser()
ap.add_argument("--mutant", choices=sorted(MUTANTS))
mutant = ap.parse_args().mutant
if mutant == "blind_planner":
    ud.user_clear = lambda user, a, b: True
if mutant == "any_donor":
    real_cell_rows = udp.cell_rows
    udp.cell_rows = lambda table, name, a: (real_cell_rows(table, name, a)[0], list(range(table.num_rows)))
if mutant == "any_language":
    udp.cell_rows = lambda table, name, a: tuple(
        sdc.select_rows(table, name, per_cell=n, prompt_lang=a.prompt_lang, heldout_every=a.heldout_every,
                        seed=a.seed, split=a.split)
        for n in (a.per_cell, table.num_rows)
    )  # fmt: skip
fails = []


def ck(cond, label, extra=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {label} {extra}", flush=True)
    if not cond:
        fails.append(label)


def site_faults(assistant, user, d) -> list[str]:
    """Which placement rules distractor ``d`` breaks, recomputed here from the words."""
    turn = next((t for t in ud.turns(assistant) if t[0] <= d.site <= t[1]), None)
    if turn is None:
        return ["outside every assistant turn"]
    ends = [w for w in turn[2] if abs(w[1][1] - d.site) < 1e-6]
    need = ud.NEED_S[d.kind]
    out = []
    if not ends or not ud.PHRASE_END.search(ends[0][0]):
        out.append("not at a phrase end")
    if d.site - turn[0] < ud.LEAD_S or turn[1] - d.site < need:
        out.append("too close to the turn's edge")
    if any(w[1][0] < d.site + need and w[1][1] > d.site - ud.CLEAR_S[0] for w in user):
        out.append("a user word near it")
    return out


def refused(fn) -> bool:
    try:
        fn()
    except RuntimeError:
        return True
    return False


def flac(x) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


job = m.english_sft_codes()
loud = dict(job.loudness_norm)
tables = {n: load_from_disk(p.get_path()).data.table for n, p in job.cells[:CELLS]}

# 1. the plan on real rows, by the worker's own two calls per cell: sites obey the rules, donors are of the split
print("[1] plan")
plans, n_d, faults, foreign, n_mixed = {}, 0, [], [], 0
args = argparse.Namespace(
    per_cell=PER_CELL, prompt_lang="en", heldout_every=job.heldout_every, seed=SEED, split="train"
)
for name, table in tables.items():
    rows, donors = udp.cell_rows(table, name, args)
    ids, langs, policy = (table.column(c).to_pylist() for c in ("id", "prompt_lang", "policy"))
    pool = [i for i in range(table.num_rows)
            if langs[i] == "en" and policy[i] == "same" and not heldout(ids[i], job.heldout_every)]  # fmt: skip
    ck(donors == pool and len(pool) < table.num_rows, f"{name}: donors are the English-only train rows",
       f"({len(donors)} donor rows, {len(pool)} such rows of {table.num_rows})")  # fmt: skip
    drawn = sdc.select_rows(table, name, per_cell=PER_CELL, prompt_lang="en", heldout_every=job.heldout_every,
                            seed=SEED, split="train")  # fmt: skip
    ck(set(rows) <= set(drawn), f"{name}: the planned rows are of the builder's own draw")
    n_mixed += len(drawn) - len(rows)
    plan, tts = udp.plan_cell(name, table, rows, donors, SEED, job.max_sec, Counter())
    again, _ = udp.plan_cell(name, table, rows, donors, SEED, job.max_sec, Counter())
    ck(plan == again, f"{name}: the same plan on a second call", f"({len(plan)} of {len(rows)} rows)")
    ck([ud.PlanRow.of(json.loads(json.dumps(asdict(r)))) for r in plan] == plan, f"{name}: the plan reads back")
    plans[name] = {r.row: r for r in plan}
    for r in plan:
        assistant, user, _ = udp.row_words(table, r.row, job.max_sec)
        turns = json.loads(table.column("dialogue")[r.row].as_py())["turns"]
        foreign += [r.id for t in turns if t["speaker"] == "user" and t["lang"] != "en"]
        foreign += [r.id for w in user if OTHER_SCRIPT.search(w[0])]
        for d in r.distractors:
            n_d += 1
            faults += [(r.id, f) for f in site_faults(assistant, user, d)]
            if d.kind == "background":
                other = udp.user_voice(table, d.donor) != udp.user_voice(table, r.row)
                ck(other and d.donor in pool, f"{r.id}: a train row in another voice")
    ck(len({(t["item"], t["part"]) for t in tts}) == len(tts), f"{name}: one utterance per (row, part)")
ck(n_d >= 12 and not faults, "every planned site obeys the rules", f"({n_d} distractors, faults {faults[:3]})")
ck(not foreign, "every planned row's user speaks English only", f"({sorted(set(foreign))[:3]})")
ck(n_mixed > 0, "can fail: the draw holds mixed-language dialogues", f"({n_mixed} left out)")
# CAN FAIL: the same recheck on a row whose user and assistant words are exchanged
name, table = next(iter(tables.items()))
r = next(iter(plans[name].values()))
assistant, user, _ = udp.row_words(table, r.row, job.max_sec)
ck(any(site_faults(user, assistant, d) for d in r.distractors), "can fail: the roles exchanged break a rule")

# 2. the mix through the worker's own prepare_row: only the user track changes, only inside the planned spans
print("[2] mix")
mix = DistractorMix(plans, {})
rng = np.random.default_rng(0)
for rows in plans.values():
    for r in rows.values():
        for d in r.distractors:
            if d.kind != "background":
                seconds = 0.5 if d.kind == "backchannel" else 2.0
                y = (0.05 * rng.standard_normal(round(seconds * SR))).astype(np.float32)
                mix.clips.setdefault(r.id, {})[d.part] = {"flac": flac(y), "err": 0.0}
n_mixed, n_rec, level_err, outside, moved, misfits, shown = 0, 0, [], 0, 0, [], None
for name, rows in plans.items():
    table = tables[name]
    for i, r in rows.items():
        kw = {"aug_cfg": None, "noise_pool": None, "item_id": r.id}
        a0, u0, aw0, uw0, _ = sdc.prepare_row(table, i, loud, job.max_sec, 12.5, **kw)
        a1, u1, aw1, uw1, info = sdc.prepare_row(
            table, i, loud, job.max_sec, 12.5, **kw, distract=lambda u, aw, uw: mix.mix(table, name, i, u, aw, uw)
        )
        moved += int(not np.array_equal(a0, a1) or aw0 != aw1 or uw0 != uw1)
        changed = np.flatnonzero(u0 != u1)
        spans = []
        n_rec += len(info["distractors"])
        ck(mix.keep(info["distractors"]) == any(not d.skipped for d in info["distractors"]), f"{r.id}: kept iff mixed")
        for d in info["distractors"]:
            if d.skipped:
                continue
            n_mixed += 1
            s, e = round(d.at * SR), round((d.at + d.seconds) * SR)
            spans.append((s, e))
            added = ud.rms((u1 - u0)[s:e]) / ud.speech_rms(u0, uw0, SR)
            level_err.append(abs(20 * np.log10(added) - d.level_db))
            misfits += [w for w in [ud.misfit(d, d.seconds, aw1, uw1, len(u1) / SR)] if w]
        inside = np.zeros(len(u1), bool)
        for s, e in spans:
            inside[s:e] = True
        outside += int(np.count_nonzero(~inside[changed]))
        if spans:
            shown = (a0, a1, u0, u1, aw0, uw0, r)
ck(n_mixed >= 12 and moved == 0, "the assistant's track and both sides' words are untouched", f"({n_mixed} mixed)")
ck(sum(mix.counts.values()) == n_rec, "every record is counted, mixed or not", f"{dict(mix.counts)}")
ck(outside == 0, "the user track changes only inside the mixed spans", f"({outside} samples outside)")
ck(not misfits, "every mixed clip ends inside the assistant's turn, clear of the user's words", f"{misfits[:3]}")
ck(max(level_err) < 1.0, "each clip sits at its recorded level", f"(worst {max(level_err):.2f} dB off)")
# CAN FAIL: the same comparison with the two tracks exchanged
a0, a1, u0, u1, aw0, uw0, r = shown
ck(not np.array_equal(u0, u1) and np.array_equal(a0, a1), "can fail: a mix into the assistant's track would show")

# 3. a clip that outlasts the assistant's turn is skipped and leaves the track alone
print("[3] misfit")
d = r.distractors[0]
long = (0.05 * rng.standard_normal(40 * SR)).astype(np.float32)
u2, recs = ud.mix_row(u0, [(d, long), (d, None)], aw0, uw0, SR)
ck([x.skipped for x in recs] == ["assistant_stops", "no_clip"] and np.array_equal(u2, u0), "skipped, unchanged")
short = (0.05 * rng.standard_normal(round(0.3 * SR))).astype(np.float32)
peaked = u0.copy()
peaked[round(d.at * SR) : round((d.at + 0.3) * SR)] = 0.99
u3, full = ud.mix_row(peaked, [(d, short)], aw0, uw0, SR)
_, quiet = ud.mix_row(u0, [(d, short)], aw0, uw0, SR)
ck(full[0].skipped == "no_headroom" and np.array_equal(u3, peaked), "no room under the peak: skipped, unchanged")
ck(quiet[0].skipped == "", "can fail: the same clip on the quiet track is mixed")
ck(len({ud.side_talk_text(random.Random(k)) for k in range(200)}) > 100, "side talk varies")

# 4. the build's bookkeeping: a row without a fitting distractor is dropped with its reasons; the end check
print("[4] end check")
lone = DistractorMix(plans, {})
want = Counter({f"{d.kind}/assistant_stops": 1, f"{d.kind}/no_clip": 1})
ck(not lone.keep(recs) and lone.no_fit == 1 and lone.counts == want, "a dropped row's reasons are counted")
cell = next(iter(plans))


def end_check(written: dict, selected: dict):
    """``Converter.check_done`` on a bare converter with these per-cell counts."""
    conv = object.__new__(sdc.Converter)
    conv.stats, conv.args = {"failed": 0, "by_source": written}, argparse.Namespace(max_fail_frac=0.01)
    conv.distractors = lone
    conv.check_done(selected)


ck(refused(lambda: end_check({cell: 0}, {cell: 10})), "a cell whose planned rows are all lost stops the build")
ck(
    not refused(lambda: end_check({cell: 3, "none": 0}, {cell: 10, "none": 0})),
    "a cell without planned rows may be empty",
)
ck(refused(lambda: end_check({cell: 3}, {cell: 4})), "too many rows without a distractor stop the build")

if fails:
    raise AssertionError(f"check_user_distractors: FAILED {fails}")
print("check_user_distractors: all ok")
