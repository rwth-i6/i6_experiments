"""Guard: output-changing fixes of the 2026-12-07 bug triage in i6 jobs (C9b, C7, C4b), each on for new jobs and off
(same hash) for the finished ones, driven through the real code. Each case also runs against a mutant that restores
the old behaviour and must fail (``--mutant M``).

  1. LLM FAILURES (C9b). ``VerifyBroadQuestions`` / ``InstructPromptPrep`` / ``InstructThreadPrep.run`` (stub vLLM
     server and client; calls for marked rows always raise): a failed call is counted in ``stats.json`` ``llm_fail``,
     not among the drop reasons; above ``common.LLM_FAIL_GATE`` (5 of 100 rows) the job raises after writing its
     outputs, at 1 of 200 it does not. Pinned (``max_llm_fail_share=None``, the finished sets): counted as a drop,
     no raise, and the hash is the one the class had before the knob. Mutants
     ``fail_as_drop``, ``no_gate``.
  2. LABEL MAPPING (C7). ``label_free_hash.check_graph`` on a ``SelfPlayCoherenceJudge`` whose job dir ``info`` maps
     its two labels to each other's runs (a swap) raises; the same mapping under another setup root, or under new
     labels (a renamed run), passes; two declarations that differ only in labels (one job) raise. Mutants
     ``no_disk_check``, ``no_collision_check``.
  3. COG LINE (C4b). ``PlotAttentionWeightsJobV2._save_overlays`` with ``plot_w_cog`` and no CTC alignment keeps the
     lines already drawn (it removed the last one); ``cog_removes_ctc_line_only=False`` (the finished plots) still
     removes it. ``hash``: the knob reaches ``Job.hash`` only for a cog plot without CTC at the default, never for a
     non-cog plot or the legacy value. Mutant ``cog_last_line``.

Setup venv, CPU, ~1 min, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/data_rows/check_triage_fixes.py [--mutant M]
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent
sys.path[:0] = [os.path.abspath("recipe"), os.path.abspath("recipe/sisyphus"), str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, source_mutant  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


# ---------------------------------------------------------------------------------------------------- 1. LLM failures
class _Client:
    """The verifier: raises for a row marked FAIL (every try), keeps the others."""

    def __init__(self, *_, **__):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, *, messages, **_):
        if "FAIL" in messages[-1]["content"]:
            raise ConnectionError("stand-in server down")
        reply = {"keep": True, "reason": "ok", "question": "q", "reference": "r",
                 "turns": [{"question": "q", "reference": "r"}]}  # fmt: skip
        msg = types.SimpleNamespace(content=json.dumps(reply))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def _rows(n: int, n_fail: int) -> list[dict]:
    q = lambda k: ("FAIL " if k < n_fail else "") + f"What is {k}?"  # noqa: E731
    return [{"id": f"r{k}", "question": q(k), "answer": "a", "source": "s", "category": "c", "thread_id": f"t{k}",
             "turn": 0, "n_turns": 1, "aliases": "[]"} for k in range(n)]  # fmt: skip


def _run(cls, n: int, n_fail: int, pickled_before: bool = False, **kw) -> tuple[dict | None, str | None]:
    """``cls.run`` on ``n`` rows (``n_fail`` failing) -> (stats.json, the error it raised)."""
    import openai
    from datasets import Dataset
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import common

    @contextlib.contextmanager
    def server(*_, **__):
        yield "http://stand-in"

    with tempfile.TemporaryDirectory() as d:
        Dataset.from_list(_rows(n, n_fail)).save_to_disk(f"{d}/in")
        job = cls(in_hf=tk.Path(f"{d}/in"), **kw)
        job.out_hf, job.out_stats, job.out_examples = (tk.Path(f"{d}/{x}") for x in ("out", "stats.json", "ex.jsonl"))
        if pickled_before:  # a job object from before the knob: no attribute
            del job.__dict__["max_llm_fail_share"]
        err = None
        with patched(common, "vllm_server", server), patched(openai, "OpenAI", _Client):
            try:
                with contextlib.chdir(d):  # run() writes progress.json into its cwd
                    job.run()
            except RuntimeError as e:
                err = str(e)
        stats = None
        if os.path.exists(f"{d}/stats.json"):
            with open(f"{d}/stats.json") as f:
                stats = json.load(f)
    return stats, err


def _reasons(stats: dict) -> str:
    return json.dumps(stats.get("top_drop_reasons"))


def check_llm_failures(mutant: str | None) -> None:
    from i6_experiments.users.dorian_koch.speech_llm import broad_questions, common, instruct_prompts

    base = common.VllmRowJob
    m1 = mutant_if(mutant == "fail_as_drop", base, "counts_llm_fail", 'reason.startswith("llm_fail:")', "False")
    m2 = mutant_if(mutant == "no_gate", base, "llm_fail_gate", "failed > share * total", "False")
    with m1, m2:
        for cls in (broad_questions.VerifyBroadQuestions, instruct_prompts.InstructPromptPrep,
                    instruct_prompts.InstructThreadPrep):  # fmt: skip
            name = cls.__name__
            st, err = _run(cls, 200, 1)
            check(err is None and st.get("llm_fail") == 1 and "llm_fail" not in _reasons(st),
                  f"1 {name}: 1 of 200 failed: counted apart, no raise ({st.get('llm_fail')}, {err})")  # fmt: skip
            st, err = _run(cls, 100, 5)
            check(err is not None and "5 of 100" in err and st is not None and st.get("llm_fail") == 5,
                  f"1 {name}: 5 of 100 failed: raises after writing stats ({err})")  # fmt: skip
            st, err = _run(cls, 100, 5, max_llm_fail_share=None)
            check(err is None and "llm_fail" not in st and "llm_fail" in _reasons(st),
                  f"1 {name} pinned: a failed call is a drop reason, no raise ({err})")  # fmt: skip
            st, err = _run(cls, 100, 5, pickled_before=True)
            check(err is None and st is not None and "llm_fail" not in st,
                  f"1 {name} pickled before the knob: runs as before ({err})")  # fmt: skip
    from sisyphus import tk

    p = tk.Path("/dev/null/_triage_guard_in")
    args = {"in_hf": p, "llm_name": "m", "prompt_version": 1}
    cls = broad_questions.VerifyBroadQuestions
    same = cls.hash({**args, "max_llm_fail_share": None}) == cls.hash(args)  # args = the class before the knob
    moved = cls.hash({**args, "max_llm_fail_share": common.LLM_FAIL_GATE}) != cls.hash(args)
    check(same and moved, "1 hash: the pinned value hashes as before the knob; the default re-hashes (a new job)")


# ---------------------------------------------------------------------------------------------------- 2. label mapping
def check_label_mapping(mutant: str | None) -> None:
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import selfplay_judge as sj
    from i6_experiments.users.dorian_koch.speech_llm.hashing import label_free_hash as lfh

    def path(root: str, x: str) -> tk.Path:
        return tk.Path(f"{root}/work/i6/SelfPlayTranscribe.{x}/output/dataset")

    def info(root: str, pairs: dict) -> str:
        body = ", ".join(
            f"'{k}': <Path {root}/work/i6/SelfPlayTranscribe.{v}/output/dataset>" for k, v in pairs.items()
        )
        return f"INPUT: x\nPARAMETER: llm_name: m\nPARAMETER: runs: {{{body}}}\nPARAMETER: temperature: 0.3\n"

    def run(declared: dict, disk: dict) -> str | None:
        job = sj.SelfPlayCoherenceJudge(runs={k: path("/main", v) for k, v in declared.items()})
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/info", "w") as f:
                f.write(info("/rwthfs/other", disk))
            job._sis_path = lambda *_a, **_k: f"{d}/info"
            try:
                with patched(lfh, "_COLLISIONS", []):
                    lfh.check_graph([job])
            except RuntimeError as e:
                return str(e)
        return None

    old = "if isinstance(p, tk.AbstractPath) and lab in disk[key] and disk[key][lab] != _path_key(p.get_path()):"
    with mutant_if(mutant == "no_disk_check", lfh, "on_disk_mismatches", old, "if False:"):
        swap = run({"a": "A", "b": "B"}, {"a": "B", "b": "A"})
        same = run({"a": "A", "b": "B"}, {"a": "A", "b": "B"})
        renamed = run({"c": "A", "d": "B"}, {"a": "A", "b": "B"})
    check(swap is not None and "'a'" in swap, f"2 label mapping: a swap against the job dir raises ({swap})")
    check(same is None and renamed is None, f"2 label mapping: same runs (other root) / renamed labels pass ({same})")
    with mutant_if(mutant == "no_collision_check", lfh, "check_graph", "for c, h, a, b in label_collisions()]",
                   "for c, h, a, b in []]"), patched(lfh, "_COLLISIONS", []), patched(lfh, "_SEEN", {}):  # fmt: skip
        x, y = path("/main", "X"), path("/main", "Y")
        sj.SelfPlayCoherenceJudge(runs={"p": x, "q": y}, temperature=0.31)
        sj.SelfPlayCoherenceJudge(runs={"p": y, "q": x}, temperature=0.31)  # labels swapped: the same job
        try:
            lfh.check_graph([])
            err = None
        except RuntimeError as e:
            err = str(e)
    check(err is not None and "declared with" in err, f"2 label mapping: a collision in the config raises ({err})")


# ---------------------------------------------------------------------------------------------------- 3. cog line
def check_cog_line(mutant: str | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sisyphus import Job, tk

    from i6_experiments.users.dorian_koch.jobs import attention as att

    cls = att.PlotAttentionWeightsJobV2

    def lines_after(fix: bool) -> list[int]:
        job = object.__new__(cls)
        with tempfile.TemporaryDirectory() as td:
            d = types.SimpleNamespace(get_path=lambda: td)
            job.__dict__.update(plot_w_cog=True, cog_removes_ctc_line_only=fix, out_plot_w_ctc_dir=d,
                                out_plot_w_cog_dir=d)  # fmt: skip
            _fig, axes = plt.subplots(2)
            for ax in axes:
                ax.plot([0, 1], [2, 2])  # a line drawn before (segment boundary / centre position)
            job._save_overlays(list(axes), "seq/1", None, [np.full((3, 5), 0.1), np.full((3, 5), 0.2)], 0)
            n = [len(ax.lines) for ax in axes]
            plt.close("all")
        return n

    cond = 'if ctc_alignment is not None or not getattr(self, "cog_removes_ctc_line_only", False):'
    with mutant_if(mutant == "cog_last_line", cls, "_save_overlays", cond, "if True:"):
        new, old = lines_after(True), lines_after(False)
    check(new == [2, 2], f"3 cog line: without CTC the drawn line stays, cog added ({new})")
    check(old == [1, 1], f"3 cog line: the legacy knob still removes it ({old})")
    p = tk.Path("/dev/null/_triage_guard_hdf")
    kw = {"att_weight_hdf": p, "targets_hdf": p, "seg_starts_hdf": None, "seg_lens_hdf": None,
          "center_positions_hdf": None, "target_blank_idx": None, "ref_alignment_blank_idx": 0,
          "ref_alignment_hdf": p, "json_vocab_path": p}  # fmt: skip
    seen = []
    real = Job.hash.__func__

    def spy(c, parsed_args):
        seen.append("cog_removes_ctc_line_only" in parsed_args)
        return real(c, parsed_args)

    with patched(Job, "hash", classmethod(spy)):
        for cog, fix in ((False, True), (True, False), (True, True)):
            cls(**kw, plot_w_cog=cog, cog_removes_ctc_line_only=fix, titles=[f"{cog}{fix}"])
    check(seen == [False, False, True], f"3 cog line: the knob is hashed only for a fixed cog plot ({seen})")


CASES = {
    check_llm_failures: ("fail_as_drop", "no_gate"),
    check_label_mapping: ("no_disk_check", "no_collision_check"),
    check_cog_line: ("cog_last_line",),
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
