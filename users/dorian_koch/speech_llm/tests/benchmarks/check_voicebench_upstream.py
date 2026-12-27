"""Guard: VoiceBench's upstream-protocol columns (the model's text response, upstream's OpenAI judge).

Proves:
1. Upstream's REAL ``api_judge.py`` + ``src/api`` (the pinned clone, ``output/voicebench/repo``) under the real
   ``voicebench_score_runner.py`` in upstream mode (fake ``openai`` client, fake evaluator): every row is one
   ``gpt-4o-mini`` call with n=3 at OpenAI (no base URL), and the summary's ``judge_usage`` counts exactly those
   calls and tokens.
2. Upstream's judge refuses to start without OPENAI_API_KEY; a local judge needs none.
3. ``voicebench_columns_py``: ``monologue`` adds the ``text`` column; ``openai_judge`` adds, per column, upstream-judge
   score jobs for the judged subsets only (CPU, no local judge, under ``voicebench/<tag>[_monologue]/``) and leaves
   every other job and every Gemma score job as it was (same ids);
4. A text column whose reply dir holds no monologue at all fails (a PersonaPlex reply without ``--monologue``).
5. The model table: every VoiceBench row but PersonaPlex's has the text column; PersonaPlex rows have none (their
   driver writes no monologue); ``OPENAI_JUDGES`` is off by default and reaches ``ppx_voicebench``.
6. Source mutants (``--mutant``): ``judge_uncounted``, ``no_key_check``, ``openai_on_rule``, ``openai_drops_first``,
   ``empty_text_ok``, ``row_without_text``, ``openai_not_passed`` all fail.

Run from the setup root (or worktree view), setup venv, CPU-only (~5 s):
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_voicebench_upstream.py \\
        [--mutant NAME | --selftest]
"""

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus"), str(Path(__file__).absolute().parent.parent)]
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
from datasets import Dataset  # noqa: E402
from sisyphus import tk  # noqa: E402

from _guardlib import patched, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import voicebench as vb  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.clip_store import write_clips  # noqa: E402

MUTANTS = (
    "judge_uncounted",
    "no_key_check",
    "openai_on_rule",
    "openai_drops_first",
    "empty_text_ok",
    "row_without_text",
    "openai_not_passed",
)
GEMMA = "google/gemma-4-31B-it"
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


#: Fake OpenAI client: records each request, answers " 4 " n times with usage = prompt chars / n tokens.
_FAKE_OPENAI = """import json, os
from types import SimpleNamespace as NS
class OpenAI:
    def __init__(self, **kw):
        self.chat = NS(completions=NS(create=self._create))
    def _create(self, *, model, messages, n=1, **kw):
        with open(os.environ["VB_GUARD_CALLS"], "a") as f:
            f.write(json.dumps({"model": model, "n": n, "base_url": os.environ.get("OPENAI_BASE_URL"),
                                "user": messages[-1]["content"]}) + "\\n")
        return NS(choices=[NS(message=NS(content=" 4 ")) for _ in range(n)],
                  usage=NS(prompt_tokens=len(messages[-1]["content"]), completion_tokens=n))
"""
_FAKE_EVALUATOR = """class _Ev:
    def evaluate(self, data):
        return {"scores": [item["score"] for item in data]}
evaluator_mapping = {"open": _Ev}
"""


def check_real_upstream_judge(root: Path, mutant: str | None) -> None:
    """[1] The real upstream judge in upstream mode: one gpt-4o-mini call per row at OpenAI, all of them counted."""
    from i6_experiments.users.dorian_koch.speech_llm.workers.eval import voicebench_score_runner as runner

    clone = SETUP / "output" / "voicebench" / "repo"
    if not (clone / "api_judge.py").is_file():
        check(False, f"[1] the pinned VoiceBench clone is at {clone}")
        return
    repo = root / "vb_repo"
    (repo / "src" / "evaluator").mkdir(parents=True)
    shutil.copy(clone / "api_judge.py", repo / "api_judge.py")
    shutil.copytree(clone / "src" / "api", repo / "src" / "api")
    (repo / "src" / "__init__.py").write_text("")
    (repo / "src" / "evaluator" / "__init__.py").write_text(_FAKE_EVALUATOR)
    site = root / "fake_site" / "openai"
    site.mkdir(parents=True)
    (site / "__init__.py").write_text(_FAKE_OPENAI)

    rows = [{"prompt": f"question {i}", "response": f"answer {i}"} for i in range(3)]
    resp = root / "resp.jsonl"
    resp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out, calls_file = root / "summary.json", root / "calls.jsonl"
    argv = ["runner", "--repo", str(repo), "--responses", str(resp), "--evaluator", "open"]
    argv += ["--out_summary", str(out), "--run_judge"]
    keys = ("PYTHONPATH", "VB_GUARD_CALLS", "OPENAI_BASE_URL")
    saved_env = {k: os.environ.get(k) for k in keys}
    saved_argv, saved_cwd, saved_path = sys.argv, os.getcwd(), list(sys.path)
    os.environ["PYTHONPATH"] = str(site.parent)
    os.environ["VB_GUARD_CALLS"] = str(calls_file)
    os.environ["OPENAI_BASE_URL"] = "http://leak.example/v1"
    with contextlib.ExitStack() as st:
        if mutant == "judge_uncounted":
            st.enter_context(
                source_mutant(runner, "main", "[sys.executable, launcher, usage, judge,", "[sys.executable, judge,")
            )
        try:
            sys.argv = argv
            os.chdir(root)
            runner.main()
        finally:
            sys.argv, sys.path[:] = saved_argv, saved_path
            os.chdir(saved_cwd)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
                del sys.modules[k]
    summary = json.loads(out.read_text())
    calls = [json.loads(x) for x in calls_file.read_text().splitlines()]
    check(
        len(calls) == 3 and all(c["model"] == "gpt-4o-mini" and c["n"] == 3 and c["base_url"] is None for c in calls),
        f"[1] one gpt-4o-mini n=3 call per row, at OpenAI's URL: {[(c['model'], c['base_url']) for c in calls]}",
    )
    check(summary["result"]["scores"] == [["4"] * 3] * 3, f"[1] upstream's judge parsed every answer: {summary}")
    want = {"calls": 3, "failed_calls": 0, "prompt_tokens": sum(len(c["user"]) for c in calls), "completion_tokens": 9}
    check(summary.get("judge_usage") == want, f"[1] judge_usage counts every call: {summary.get('judge_usage')}")


def check_key_required(mutant: str | None) -> None:
    """[2] Upstream's judge refuses without OPENAI_API_KEY; a local judge does not need it."""
    saved = os.environ.pop("OPENAI_API_KEY", None)
    try:
        with contextlib.ExitStack() as st:
            if mutant == "no_key_check":
                st.enter_context(source_mutant(vb, "_judge_endpoint", 'not os.environ.get("OPENAI_API_KEY")', "False"))
            refused = False
            try:
                with vb._judge_endpoint(None, None, vb.UPSTREAM_JUDGE):
                    pass
            except RuntimeError:
                refused = True
            check(refused, "[2] upstream's judge refuses to start without OPENAI_API_KEY")

            @contextlib.contextmanager
            def _fake_vllm(model, **kw):
                yield "http://127.0.0.1:9/v1"

            with patched(vb, "vllm_server", _fake_vllm), vb._judge_endpoint(None, GEMMA, vb.UPSTREAM_JUDGE) as url:
                check(url == "http://127.0.0.1:9/v1", "[2] a local judge starts without OPENAI_API_KEY")
            os.environ["OPENAI_API_KEY"] = "sk-guard"
            with vb._judge_endpoint(None, None, vb.UPSTREAM_JUDGE) as url:
                check(url is None, "[2] with the key, upstream's judge grades at OpenAI's default URL")
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
        if saved is not None:
            os.environ["OPENAI_API_KEY"] = saved


def _declare(openai_judge: bool, mutant: str | None):
    """``voicebench_columns_py`` over a judged, a qa and a rule-based subset -> (columns, {name: path})."""
    import speech_llm.full_duplex.sis_recipe.doriank.venvs as venvs

    registered: dict = {}
    dup: list = []

    def _register(name, path):
        if name in registered and str(registered[name]) != str(path):
            dup.append(name)
        registered.setdefault(name, path)

    with contextlib.ExitStack() as st:
        for venv in ("whisper_venv", "voicebench_venv", "voicebench_qa_venv"):
            st.enter_context(patched(venvs, venv, lambda v=venv: tk.Path(f"/guard/{v}")))
        st.enter_context(patched(tk, "register_output", _register))
        inf = lambda **kw: tk.Path(f"/guard/inf_{kw['tag']}_{kw['prompts_dir']}")  # noqa: E731
        st.enter_context(patched(vb, "_inference_out_dir", inf))
        if mutant == "openai_on_rule":
            st.enter_context(
                source_mutant(vb, "voicebench_columns_py", "judges if needs_judge else judges[:1]", "judges")
            )
        if mutant == "openai_drops_first":
            st.enter_context(
                source_mutant(vb, "voicebench_columns_py", "judges.append(_Judge())", "judges[:] = [_Judge()]")
            )
        cols = vb.voicebench_columns_py(
            tag="t",
            subsets=("alpacaeval", "sd-qa", "openbookqa"),
            local_judge_model=GEMMA,
            monologue=True,
            openai_judge=openai_judge,
        )
        first = vb.voicebench_columns_py(
            tag="t", subsets=("alpacaeval", "sd-qa", "openbookqa"), local_judge_model=GEMMA
        )
    check(not dup, f"[3] openai_judge={openai_judge}: no name registered for two paths ({dup})")
    return cols, registered, first


def _jobs(registered: dict) -> dict:
    """``{job id: job}`` of every registered output's creator."""
    return {p.creator._sis_id(): p.creator for p in registered.values() if p.creator is not None}


def check_columns(mutant: str | None) -> None:
    """[3] The text column and the OpenAI judge add score jobs only; Gemma's jobs keep their ids."""
    base_cols, base_reg, first = _declare(False, mutant)
    cols, reg, _ = _declare(True, mutant)
    by = {(c.responses, c.judge): c.summaries for c in cols}
    judged = {"alpacaeval", "sd-qa"}
    check(
        [(c.responses, c.judge) for c in base_cols] == [("asr", GEMMA), ("text", GEMMA)]
        and all(set(c.summaries) == {"alpacaeval", "sd-qa", "openbookqa"} for c in base_cols),
        f"[3] monologue adds the text column: {[(c.responses, c.judge, sorted(c.summaries)) for c in base_cols]}",
    )
    check(
        set(by) == {("asr", GEMMA), ("text", GEMMA), ("asr", "gpt-4o-mini"), ("text", "gpt-4o-mini")}
        and set(by[("asr", "gpt-4o-mini")]) == judged
        and set(by[("text", "gpt-4o-mini")]) == judged,
        f"[3] openai_judge adds both columns' judged subsets only: {[(k, sorted(v)) for k, v in by.items()]}",
    )
    check(
        len(first) == 1
        and {k: v.creator._sis_id() for k, v in first[0].summaries.items()}
        == {k: v.creator._sis_id() for k, v in base_cols[0].summaries.items()},
        "[3] without monologue: the ASR column alone, the same jobs as with it",
    )
    old, new = _jobs(base_reg), _jobs(reg)
    check(set(old) <= set(new), f"[3] openai_judge keeps every job of the Gemma graph: {sorted(set(old) - set(new))}")
    added = [new[k] for k in set(new) - set(old)]
    check(
        len(added) == 4
        and all(
            isinstance(j, vb.VoiceBenchScore)
            and j.local_judge_model is None
            and j.judge_base_url is None
            and "gpu" not in j.rqmt
            for j in added
        ),
        f"[3] openai_judge adds 4 CPU upstream-judge score jobs and nothing else: "
        f"{[(type(j).__name__, getattr(j, 'rqmt', None)) for j in added]}",
    )
    names = {n for n, p in reg.items() if p.creator in added}
    want = {f"voicebench/{t}/{s}/summary" for t in ("t", "t_monologue") for s in judged}
    check(names == want, f"[3] upstream-judged summaries under voicebench/<tag>[_monologue]/: {sorted(names)}")


def check_empty_text_refused(root: Path, mutant: str | None) -> None:
    """[4] A reply dir with no monologue at all fails the text column; one empty clip is fine."""
    ref = root / "ref"
    Dataset.from_list([{"prompt": "a"}, {"prompt": "b"}]).save_to_disk(str(ref))
    clips = [(i, np.zeros(1600, dtype=np.float32), 16000) for i in range(2)]
    results = {}
    for label, monos in (("none", None), ("one", {0: "hello"})):
        replies = root / f"replies_{label}"
        write_clips(str(replies), clips, monologues=monos)
        job = object.__new__(vb.VoiceBenchMonologueResponses)
        job.in_dir, job.ref_ds, job.model_tag, job.subset = tk.Path(str(replies)), tk.Path(str(ref)), "m", "alpacaeval"
        job.out_jsonl = tk.Path(str(root / f"mono_{label}.jsonl"))
        with contextlib.ExitStack() as st:
            if mutant == "empty_text_ok":
                st.enter_context(source_mutant(vb.VoiceBenchMonologueResponses, "run", "if n and empty == n:", "if 0:"))
            try:
                job.run()
                results[label] = "ok"
            except RuntimeError:
                results[label] = "refused"
    check(
        results == {"none": "refused", "one": "ok"}, f"[4] no text at all is refused, one empty clip is not: {results}"
    )


def check_model_table(mutant: str | None) -> None:
    """[5] Every VoiceBench row but PersonaPlex's grades its text response; OPENAI_JUDGES is off and passed on."""
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.benchmarks import track_model_table as tmt
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona as tp

    def _run():
        return types.SimpleNamespace()

    know = {n: _run() for n in ("ppx_rl_know_mono_garb_b04", "moshi_rl_know_mono_garb_b04")}
    know["moshi_rl_know_mono_garb_ramble_w60_b04"] = _run()
    with contextlib.ExitStack() as st:
        st.enter_context(patched(tp, "ppx_ckpt", lambda run, step=None: types.SimpleNamespace(rank=8)))
        st.enter_context(patched(tp, "ppx_overlay_rank", lambda run: 8))
        if mutant == "row_without_text":
            st.enter_context(
                source_mutant(
                    tmt,
                    "table_models",
                    "rows[name] = TableModel(name, spec, run, voicebench=TEXT_VB, mfdb=mfdb)",
                    "rows[name] = TableModel(name, spec, run, voicebench={}, mfdb=mfdb)",
                )
            )
        rows = tmt.table_models({"ppx_ft_guard_arm": _run()}, know)
        vb_rows = {name: m for name, m in rows.items() if m.voicebench is not None}
        ppx = {n for n, m in vb_rows.items() if "personaplex" in (m.spec.offline_module or m.spec.offline_script or "")}
        text = {n for n, m in vb_rows.items() if m.voicebench.get("monologue")}
        check(
            ppx and not (ppx & text) and text == set(vb_rows) - ppx,
            f"[5] text column on every VoiceBench row but PersonaPlex's: PersonaPlex {sorted(ppx)}, "
            f"without text {sorted(set(vb_rows) - text)}",
        )
        check(
            all("--monologue" not in m.spec.offline_extra_args for n, m in vb_rows.items() if n in ppx),
            "[5] no PersonaPlex row writes a monologue (so none can have the text column without new inference)",
        )
        check(tmt.OPENAI_JUDGES is False, "[5] OPENAI_JUDGES is off by default")

        seen: list = []
        st.enter_context(patched(tp, "ppx_voicebench", lambda *a, **kw: seen.append(kw)))
        st.enter_context(patched(tp, "ppx_suite", lambda *a, **kw: None))
        st.enter_context(patched(tp, "ppx_fdb_upstream", lambda *a, **kw: None))
        st.enter_context(patched(tmt, "register_oab", lambda *a, **kw: None))
        st.enter_context(patched(tmt, "register_selfplay_judge_v2", lambda *a, **kw: None))
        st.enter_context(patched(tmt, "OPENAI_JUDGES", True))
        if mutant == "openai_not_passed":
            st.enter_context(
                source_mutant(tmt, "register_model_table", '"openai_judge": OPENAI_JUDGES}', '"openai_judge": False}')
            )
        tmt.register_model_table({"ppx_ft_guard_arm": _run()}, know)
    n_calls = len(vb_rows) + sum(bool(m.vb_text) for m in rows.values())  # a vb_text row: its --monologue sidecar too
    check(
        len(seen) == n_calls and all(kw.get("openai_judge") is True for kw in seen),
        f"[5] OPENAI_JUDGES=True reaches every row's ppx_voicebench ({len(seen)} of {n_calls})",
    )


def run_selftest() -> int:
    """Verify the baseline passes and every mutant fails."""
    script = str(Path(__file__).resolve())
    for label, extra in [("baseline", []), *[(f"mutant:{m}", ["--mutant", m]) for m in MUTANTS]]:
        r = subprocess.run([sys.executable, script, *extra], capture_output=True, text=True, check=False)
        ok = (r.returncode == 0) == (label == "baseline")
        print(f"{'PASS' if ok else 'FAIL'} selftest {label} (rc={r.returncode})", flush=True)
        if not ok:
            print(r.stdout[-800:], r.stderr[-800:], flush=True)
            return 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=MUTANTS, default=None)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        return run_selftest()
    with tempfile.TemporaryDirectory(prefix="vb_upstream_guard_") as td:
        root = Path(td)
        check_real_upstream_judge(root, args.mutant)
        check_key_required(args.mutant)
        check_columns(args.mutant)
        check_empty_text_refused(root, args.mutant)
        check_model_table(args.mutant)
    if FAILS:
        print(f"\nFAILED ({len(FAILS)}): {FAILS}", flush=True)
        return 1
    print("\nALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
