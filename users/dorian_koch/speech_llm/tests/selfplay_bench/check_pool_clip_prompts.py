"""Guard: per-clip system prompts drawn from a prompt-pool split (``system_prompts.clip_prompts.PoolClipPrompts``),
2026-12-19.

WHY. The knowledge benchmark under held-out pool prompts reads MT v10's knowledge under prompts its training never
drew. A draw that leaks a ``train`` prompt, or a prompt that forbids questions, still writes a plausible file and
would score the model on prompts it trained on (or tells it not to answer). Each item drives the real ``run``:

  1. SPLIT. Every clip key of the questions file gets a prompt; each is a ``heldout`` variant without
     ``forbids_questions``; with ``split="train"`` each is a train variant.
  2. STABLE. The same seed gives the same file; a clip keeps its prompt in a file of fewer clips; another seed moves
     some prompts.
  3. KEYS. Duplicate clip keys are refused.
  4. WORKER. ``run`` in a fresh process where ``speech_llm`` cannot be imported from the recipe (a Sisyphus
     worker: recipe imports resolve against the cwd = the job dir; the first real job died on this, 2026-12-19).
  CAN FAIL: ``--mutant split`` runs item 1 with the runtime ``load_pool`` ignoring the split and the label: it must
  fail (an ``AssertionError``, exit 1).

Setup venv, login node, seconds:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_pool_clip_prompts.py [--mutant split]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import tk  # noqa: E402

import i6_experiments.users.dorian_koch.speech_llm.system_prompts.clip_prompts as cp  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.common import speech_llm_src  # noqa: E402

sys.path.insert(0, speech_llm_src())
import speech_llm.full_duplex.moshi_family.rl.data.system_prompts as rt  # noqa: E402  (the module ``run`` imports)

WORKER = """
import importlib.abc, json, sys
class NoSpeechLlm(importlib.abc.MetaPathFinder):  # the recipe's speech_llm: gone after the worker's chdir
    def find_spec(self, name, path=None, target=None):
        if name == "speech_llm" and sys.argv[3] not in sys.path:
            raise ModuleNotFoundError("No module named 'speech_llm'")
sys.meta_path.insert(0, NoSpeechLlm())
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/sisyphus"]
from sisyphus import tk
import i6_experiments.users.dorian_koch.speech_llm.system_prompts.clip_prompts as cp
d = sys.argv[2]
j = cp.PoolClipPrompts(prompts=tk.Path(d + "/pool.jsonl"), questions=tk.Path(d + "/q3.jsonl"))
j.out_prompts, j.out_stats = tk.Path(d + "/w_prompts.json"), tk.Path(d + "/w_stats.json")
j.run()
print(len(json.load(open(d + "/w_prompts.json"))))
"""


def pool_rows() -> list[dict]:
    rows = []
    for i in range(40):
        split = "heldout" if i % 4 == 0 else "train"
        rows.append({"text": f"{split} prompt {i}", "split": split, "forbids_questions": i % 8 == 4})
    return rows


def run_job(d: str, keys: list[str], **kw) -> dict:
    q = os.path.join(d, f"q{len(keys)}.jsonl")
    with open(q, "w") as f:
        f.writelines(json.dumps({"index": k, "question": "?"}) + "\n" for k in keys)
    j = cp.PoolClipPrompts(prompts=tk.Path(os.path.join(d, "pool.jsonl")), questions=tk.Path(q), **kw)
    j.out_prompts, j.out_stats = tk.Path(os.path.join(d, "prompts.json")), tk.Path(os.path.join(d, "stats.json"))
    j.run()
    with open(j.out_prompts.get_path()) as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=("split",), default=None)
    mutant = ap.parse_args().mutant
    rows = pool_rows()
    heldout = {r["text"] for r in rows if r["split"] == "heldout" and not r["forbids_questions"]}
    train = {r["text"] for r in rows if r["split"] == "train"}
    keys = [str(i) for i in range(300)]
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "pool.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        if mutant == "split":
            real = rt.load_pool
            rt.load_pool = lambda path, **_: real(path, split="train") + real(path, split="heldout")
        out = run_job(d, keys)
        assert sorted(out) == sorted(keys), "a clip without a prompt"
        bad = sorted(set(out.values()) - heldout)
        assert not bad, f"prompts outside the held-out, answerable variants: {bad[:3]}"
        assert len(set(out.values())) == len(heldout), "300 draws over 5 variants should reach every one"
        assert set(run_job(d, keys, split="train", exclude_forbidding=False).values()) <= train
        print("[1] split: every clip gets a held-out prompt that does not forbid questions")
        assert run_job(d, keys) == out, "same seed, different file"
        sub = run_job(d, keys[::7])
        assert sub == {k: out[k] for k in keys[::7]}, "a clip's prompt depends on the other clips"
        other = run_job(d, keys, seed=1)
        assert sum(other[k] != out[k] for k in keys) > 100, "the seed does not move the draws"
        print("[2] stable: seeded, per clip, independent of the other clips")
        try:
            run_job(d, ["1", "2", "1"])
        except RuntimeError as e:
            assert "duplicate" in str(e), e
        else:
            raise AssertionError("duplicate clip keys accepted")
        print("[3] keys: duplicates refused")
        run_job(d, ["a", "b", "c"])  # writes q3.jsonl
        recipe = os.path.abspath("recipe")
        r = subprocess.run(
            [sys.executable, "-c", WORKER, recipe, d, speech_llm_src()],
            cwd=d,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0 and r.stdout.split()[-1] == "3", (
            f"run() in a worker-like process: rc {r.returncode} out {r.stdout[-300:]!r} err {r.stderr[-1500:]}"
        )
        print("[4] worker: run() needs no top-level speech_llm")
    print("OK")


if __name__ == "__main__":
    main()
