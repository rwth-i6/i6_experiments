"""Guard: ``SelfPlayTrainScenarioMix(minimal_prefix=False)`` (MT v10: no training prompt carries the Minimal line).

  [1] hash: the default and an explicit ``minimal_prefix=True`` are the same job (every declared mix keeps its id);
      False is another job;
  [2] the real ``run`` on a tiny pool and a ``base`` = a real ``SelfPlayTrainScenarioSet``: with True the pool rows
      get the Minimal line and the base rows are copied as they are; with False no prompt starts with it, the pool rows
      are as written and the base rows are their set's prompts with the line (and its space) removed, nothing else
      changed (ids, voices, the other columns), and ``stats.json`` says so.
CAN FAIL: ``--mutant pool_prefix`` (the flag ignored for pool rows), ``--mutant base_kept`` (base rows not stripped),
``--mutant hashed`` (True enters the hash).

Run from the setup root (~20 s, no GPU):
    CUDA_HOME=/usr .venv/bin/python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_selfplay_mix_no_minimal.py
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
from datasets import Dataset, load_from_disk  # noqa: E402
from sisyphus import tk  # noqa: E402

import i6_experiments.users.dorian_koch.speech_llm.selfplay_bench as sb  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.persona_prompts import PERSONA_MINIMAL  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import source_mutant  # noqa: E402

MUTANTS = {
    "pool_prefix": (sb.SelfPlayTrainScenarioMix, "run", "self.minimal_prefix and pool_minimal_prefix(d)",
                    "pool_minimal_prefix(d)"),
    "base_kept": (sb.SelfPlayTrainScenarioMix, "run", "if not self.minimal_prefix:", "if False:"),
}  # fmt: skip


def _jdump(obj, p):
    with open(p, "w") as f:
        json.dump(obj, f)


def main(tmp: str) -> list:
    fails = []

    def check(ok, what):
        print(("  ok   " if ok else "  FAIL ") + what)
        if not ok:
            fails.append(what)

    pool = os.path.join(tmp, "topic")
    os.makedirs(pool)
    _jdump([["topic", f"t{i}", f"Your name is A{i}. Talk.", f"Your name is B{i}. Listen.", "l"] for i in range(4)],
           os.path.join(pool, "scenarios.json"))  # fmt: skip
    _jdump({f"t{i}": [["Ana", "f", "ES"], None] for i in range(4)}, os.path.join(pool, "names.json"))
    vd = os.path.join(tmp, "voices")
    Dataset.from_list([{"label": f"v{i}", "codes": np.full(16, i, np.int16)} for i in range(5)]).save_to_disk(vd)
    v1d = os.path.join(tmp, "v1")
    os.makedirs(v1d)
    v1 = [[c, f"{c}_s{i}", f"Your name is P{i}. {c} a b c d e", f"Your name is Q{i}. {c} a b c d e", "general"]
          for c in sb.SPJ2_CATEGORIES[:3] for i in range(2)]  # fmt: skip
    _jdump(v1, os.path.join(v1d, "scenarios.json"))
    vset = sb.SelfPlayTrainScenarioSet(scenarios=tk.Path(os.path.join(v1d, "scenarios.json")), voices=tk.Path(vd))
    vset.out_dir = tk.Path(os.path.join(v1d, "dataset"))
    vset.run()
    base_rows = {r["id"]: r for r in load_from_disk(vset.out_dir.get_path())}

    def mix(**kw):
        return sb.SelfPlayTrainScenarioMix(pools={"topic": tk.Path(pool)}, weights={"topic": 1.0}, voices=tk.Path(vd),
                                           n_rows=None, base=vset.out_dir, **kw)  # fmt: skip

    # the arguments of every mix declared before the flag
    args = {"pools": {"topic": tk.Path(pool)}, "weights": {"topic": 1.0}, "voices": tk.Path(vd), "n_rows": None,
            "seed": 0, "base": vset.out_dir}  # fmt: skip
    h = sb.SelfPlayTrainScenarioMix.hash
    check(h({**args, "minimal_prefix": True}) == h(args) != h({**args, "minimal_prefix": False})
          and mix()._sis_id() == mix(minimal_prefix=True)._sis_id() != mix(minimal_prefix=False)._sis_id(),
          "[1] minimal_prefix=True hashes as a mix without the flag (same job), False another")  # fmt: skip

    def run(tag, **kw):
        m = mix(**kw)
        m.out_dir, m.out_stats = tk.Path(os.path.join(tmp, tag)), tk.Path(os.path.join(tmp, f"{tag}.json"))
        m.run()
        with open(m.out_stats.get_path()) as f:
            return {r["id"]: r for r in load_from_disk(m.out_dir.get_path())}, json.load(f)

    on, _ = run("on")
    off, st = run("off", minimal_prefix=False)
    lead = PERSONA_MINIMAL + " "
    pool_on = [r for i, r in on.items() if i.startswith("sptr2:topic:")]
    check(len(pool_on) == 4 and all(r["context"][0].startswith(lead) and r["context_other"][0].startswith(lead)
                                    for r in pool_on), "[2] True: pool rows get the Minimal line")  # fmt: skip
    check(all(on[i]["context"] == r["context"] and on[i]["context_other"] == r["context_other"]
              for i, r in base_rows.items()), "[2] True: base rows copied as they are")  # fmt: skip
    check(all(r["context"][0].startswith(lead) for r in base_rows.values()), "[2] (the set's prompts carry the line)")
    check(set(off) == set(on) and not any(p.startswith(PERSONA_MINIMAL) for r in off.values()
                                          for p in r["context"] + r["context_other"]),
          "[2] False: no prompt starts with the Minimal line")  # fmt: skip
    check(all(off[f"sptr2:topic:t{i}"]["context"] == [f"Your name is A{i}. Talk."] for i in range(4)),
          "[2] False: pool rows as written")  # fmt: skip
    check(all(off[i]["context"] == [p[len(lead):] for p in r["context"]]
              and off[i]["context_other"] == [p[len(lead):] for p in r["context_other"]] for i, r in base_rows.items()),
          "[2] False: base prompts = the set's without the line")  # fmt: skip
    same = [k for k in base_rows[next(iter(base_rows))] if k not in ("context", "context_other")]
    check(all(np.array_equal(np.asarray(off[i][k]), np.asarray(on[i][k])) for i in base_rows for k in same),
          "[2] False: every other column of the base rows unchanged")  # fmt: skip
    check(st.get("minimal_line") == "none (minimal_prefix=False)", "[2] stats name it")
    return fails


if __name__ == "__main__":
    mut = sys.argv[2] if sys.argv[1:2] == ["--mutant"] else None
    with tempfile.TemporaryDirectory(prefix="check_mix_no_minimal_") as tmp:
        if mut == "hashed":  # True enters the hash: every declared mix moves
            sb.SelfPlayTrainScenarioMix.__sis_hash_exclude__ = {"base": None}
            fails = main(tmp)
        elif mut in MUTANTS:
            with source_mutant(*MUTANTS[mut]):
                fails = main(tmp)
        elif mut is None:
            fails = main(tmp)
        else:
            raise SystemExit(f"unknown mutant {mut}; one of {[*MUTANTS, 'hashed']}")
    print("ALL PASS" if not fails else f"{len(fails)} FAILED")
    sys.exit(1 if fails else 0)
