"""Guard: the pre-existing defects found by the E501 review (Codex, 2026-12-05), each fixed and driven through its real
code. Each case also runs against a mutant that restores the old behaviour and must fail (``--mutant M``).

  1. LABEL SWAP. Two ``SelfPlayCoherenceJudge`` declarations whose runs swap labels are one label-free job; that is
     now reported by ``label_collisions`` (the graph guard ``check_label_free_hash`` fails on any). Mutant
     ``swap_unseen`` (the collision signature is the sorted labels alone).
  3. AUDIO JUDGE JSON. ``audio_judge.summarize`` over grades that all agree (kappa undefined) is strict JSON, the
     undefined statistics None. Mutant ``judge_nan``. ``AudioJudgeAgreement.run`` (stub server) raises when one
     condition fails on more than 5% of its calls although the pooled share is under 5% (mutant ``pooled_gate``);
     ``selfplay_audio_prompt`` refuses a rubric without the "Rate four things" line (mutant ``rate_assert``).
  4. MIXING PEEK. ``MixingDataset2`` (40-seq ``CachedDataset2`` children) reads an epoch in order, and
     ``is_less_than_num_seqs`` two seqs ahead of the next unread one raises "no peek-ahead" at once (before: a bare
     assert at a later read; a peek also loads the children past the unread seqs, so it stays unsupported). Mutant
     ``peek_unchecked``.
  5. ATTENTION BLANK. ``PlotAttentionWeightsJobV2.run``: a sequence without a reference alignment uses blank 0, the
     next one (with an alignment) the configured blank again. Mutant ``blank_sticky``.
  7. KNOWN TIES. ``knowledge_known_score._known_questions``: a length stratum whose scores all tie keeps its top
     quarter (by rank), not the whole stratum. Mutant ``ties_all``.
  S. VOICE MANIFEST. ``SftDesignVoices.run`` over a truncated ``jobs.json`` (a kill mid-write) rebuilds it before the
     voice-design worker reads it. Mutant ``manifest_reused``.

(``chatterbox_v2_inference.plan_dialogue``'s cut check: ``tts_sft_data/check_tts_bounded.py``.)

Setup venv, CPU, ~20 s, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_e501_review_fixes.py [--mutant M]
"""

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import types

sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe", __file__.rsplit("/", 2)[0]]

import numpy as np  # noqa: E402
import openai  # noqa: E402
from _guardlib import patched, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


# ---------------------------------------------------------------------------------------------------- 1. label swap
def check_label_swap(mutant: str | None) -> None:
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import selfplay_judge as sj
    from i6_experiments.users.dorian_koch.speech_llm.hashing import label_free_hash as lfh

    SelfPlayCoherenceJudge = sj.SelfPlayCoherenceJudge
    a, b = tk.Path("/x/guard_e501/runA"), tk.Path("/x/guard_e501/runB")
    with contextlib.ExitStack() as st:
        if mutant == "swap_unseen":  # selfplay_judge holds its own reference to the function
            new_sig = 'sig = f"{labels(parsed_args)!r} (label-keyed {legacy})"'
            st.enter_context(source_mutant(lfh, "label_free_hash", new_sig, "sig = repr(labels(parsed_args))"))
            st.enter_context(patched(sj, "label_free_hash", lfh.label_free_hash))
        n0 = len(lfh.label_collisions())
        j1 = SelfPlayCoherenceJudge(runs={"armA": a, "armB": b})
        j1b = SelfPlayCoherenceJudge(runs={"armA": a, "armB": b})
        n1 = len(lfh.label_collisions())
        j2 = SelfPlayCoherenceJudge(runs={"armA": b, "armB": a})
        n2 = len(lfh.label_collisions())
    check(j1 is j1b and n1 == n0, "1 label swap: the same declaration twice is no collision")
    check(j1 is j2 and n2 == n1 + 1, f"1 label swap: swapped labels are one job, reported as a collision ({n2 - n1})")


# ---------------------------------------------------------------------------------------------------- 3. audio judge
def check_audio_judge(mutant: str | None) -> None:
    from i6_experiments.users.dorian_koch.speech_llm import audio_judge as aj
    from i6_experiments.users.dorian_koch.speech_llm import selfplay_bench as sb

    items = [{"pop": "know", "tag": "t", "i": i, "ref": 1, "cond": c} for i in range(4) for c in ("K_text", "K_audio")]
    res = [{"reply": {"binary": 1}} for _ in items]
    with mutant_if(mutant == "judge_nan", aj, "summarize", "return _nan_to_none({", "return ({"):
        s = aj.summarize(items, res)
    try:
        json.dumps(s, allow_nan=False)
        strict = True
    except ValueError:
        strict = False
    k = s["knowledge"]["t"]
    check(strict and k["kappa_vs_gemma"]["text"] is None and k["agree_vs_gemma"]["text"] == 1.0,
          f"3 audio judge: undefined kappa is null, the summary strict JSON ({k['kappa_vs_gemma']})")  # fmt: skip

    def gate(n_failing: int) -> str:
        """``run`` over 100 K_text + 20 K_audio items, ``n_failing`` of the K_audio ones failing: the error or ''."""
        items = [{"pop": "know", "tag": "t", "i": i, "ref": 1, "cond": "K_text", "msg": "ok", "audio": []}
                 for i in range(100)]  # fmt: skip
        items += [{"pop": "know", "tag": "t", "i": i, "ref": 1, "cond": "K_audio",
                   "msg": "FAILME" if i < n_failing else "ok", "audio": []} for i in range(20)]  # fmt: skip
        verdict = types.SimpleNamespace(content='{"binary": 1, "quality": 4, "reasoning": "ok"}')

        def create(*, messages, **_kw):
            if "FAILME" in messages[0]["content"][0]["text"]:
                raise ValueError("stub judge failure")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=verdict)])

        class FakeOpenAI:
            def __init__(self, *a, **k):
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))

        @contextlib.contextmanager
        def server(*_a, **_k):
            yield "http://127.0.0.1:9/v1"

        with tempfile.TemporaryDirectory() as td:
            job = object.__new__(aj.AudioJudgeAgreement)
            job.__dict__.update(items=lambda: items, judge_model="stub",
                                out_rows=types.SimpleNamespace(get_path=lambda: f"{td}/rows.jsonl"),
                                out_summary=types.SimpleNamespace(get_path=lambda: f"{td}/summary.json"))  # fmt: skip
            cwd = os.getcwd()
            os.chdir(td)
            try:
                with contextlib.ExitStack() as st:
                    st.enter_context(patched(aj, "judge_audio_sr", lambda m: 16000))
                    st.enter_context(patched(aj, "at_rate", lambda paths, sr: paths))
                    st.enter_context(patched(common, "vllm_server", server))
                    st.enter_context(patched(openai, "OpenAI", FakeOpenAI))
                    st.enter_context(mutant_if(mutant == "pooled_gate", aj.AudioJudgeAgreement, "run", "if bad:",
                                               "if sum(failed.values()) > 0.05 * len(items):"))  # fmt: skip
                    job.run()
                return ""
            except RuntimeError as e:
                return str(e)
            finally:
                os.chdir(cwd)

    ok_run, bad_run = gate(1), gate(2)  # 1/20 = 5% passes; 2/20 = 10% of K_audio (2/120 pooled) must raise
    check(
        ok_run == "" and "K_audio" in bad_run,
        f"3 audio judge: one condition failing 10% raises, 5% does not ({bad_run[:90]})",
    )

    rendered = sb.render_judge_message(aj.SPJ2_RUBRIC, prompt_a="a", prompt_b="b", duration=60.0, n_a=3, n_b=4,
                                       transcript="{AUDIO}")  # fmt: skip
    assert "Rate six things" in aj.selfplay_audio_prompt(rendered, 3, 4)
    with mutant_if(mutant == "rate_assert", aj, "selfplay_audio_prompt",
                   'assert "Rate four things" in out, "the spj2 rubric\'s rating line changed"', "pass"):  # fmt: skip
        err = ""
        try:
            aj.selfplay_audio_prompt(rendered.replace("Rate four things", "Rate 4 things"), 3, 4)
        except AssertionError as e:
            err = str(e)
    check("rating line" in err, f"3 audio judge: a rubric without 'Rate four things' is refused ({err[:60]})")


# ---------------------------------------------------------------------------------------------------- 4. mixing peek
def mixing_tags(md: types.ModuleType, peek: bool) -> list | str:
    """``(tag, length)`` of every seq of one epoch of a real ``MixingDataset2`` over two 40-seq ``CachedDataset2``
    children (lengths 2 / 3), read in order; with ``peek``, ``is_less_than_num_seqs(i + 2)`` before each read. Or the
    error it raised."""
    from returnn.datasets.generating import StaticDataset

    def child(n: int, t: int) -> StaticDataset:
        d = StaticDataset(data=[{"data": np.zeros((t, 4), "float32")} for _ in range(n)], output_dim={"data": (4, 2)})
        d.initialize()
        return d

    ds = md.MixingDataset2(datasets={"a": child(40, 2), "b": child(40, 3)}, mixing_ratios={"a": 1.0, "b": 2.0},
                           how_to_handle_end_of_data={"a": "early_exit", "b": "early_exit"})  # fmt: skip
    ds.init_seq_order(epoch=1)
    out = []
    try:
        i = 0
        while ds.is_less_than_num_seqs(i) and i < 200:
            if peek:
                ds.is_less_than_num_seqs(i + 2)  # seqs i and i + 1 are still unread
            ds.load_seqs(i, i + 1)
            out.append((ds.get_tag(i), int(ds.get_data(i, "data").shape[0])))
            i += 1
    except Exception as e:  # the refusal (or the old late crash) is what this case reads
        return repr(e)
    return out


def check_mixing(mutant: str | None) -> None:
    # the module on its own: the package's __init__ imports returnn.frontend, which needs dm-tree (not in this venv)
    name = "i6_experiments.users.dorian_koch.datasets.MixingDataset"
    spec = importlib.util.spec_from_file_location(name, f"recipe/{name.replace('.', '/')}.py")
    md = importlib.util.module_from_spec(spec)
    sys.modules[name] = md
    spec.loader.exec_module(md)
    plain = mixing_tags(md, peek=False)
    with mutant_if(mutant == "peek_unchecked", md.MixingDataset2, "_get_raw_childindices_and_decision_at_seq_idx",
                   "if seq_idx > self.chooser_index:", "if False:"):  # fmt: skip
        peeked = mixing_tags(md, peek=True)
    check(isinstance(plain, list) and len(plain) > 40 and len({n for _, n in plain}) == 2,
          f"4 mixing: one epoch reads in order and mixes both children ({len(plain)} seqs)")  # fmt: skip
    check("no peek-ahead" in str(peeked), f"4 mixing: a peek two seqs ahead is refused at once ({str(peeked)[:120]})")


# ---------------------------------------------------------------------------------------------------- 5. attention
def check_attention(mutant: str | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from i6_experiments.users.dorian_koch.jobs import attention as att

    cls = att.PlotAttentionWeightsJobV2
    job = object.__new__(cls)
    seen = []
    with tempfile.TemporaryDirectory() as td:
        d = types.SimpleNamespace(get_path=lambda: td)
        w = np.full((2, 4), 0.25)
        data = ({"s/1": w, "s/2": w}, {"s/1": np.array([1, 2]), "s/2": np.array([1, 2])}, None, None, None, None,
                {"s/2": np.array([7, 1, 7, 2], dtype=np.int32)})  # fmt: skip
        job.__dict__.update(
            other_att_weights=None, seg_starts_hdf=None, seg_lens_hdf=None, center_positions_hdf=None,
            ctc_alignment_hdf=None, ref_alignment_hdf=None, ref_alignment_is_positional_alignment=None, titles=None,
            plot_w_color_gradient=False, plot_w_cog=False, vmin=0.0, vmax=1.0, scale=1.0, target_blank_idx=None,
            ref_alignment_blank_idx=7, out_plot_dir=d, out_plot_w_ctc_dir=d,
            load_data=lambda: data, _load_vocabs=lambda: ({1: "a", 2: "b"}, {1: "a", 2: "b"}),
            set_ticks=lambda ax, **kw: seen.append(kw["ref_alignment_blank_idx"]),
        )  # fmt: skip
        sticky = "blank_idx = self.ref_alignment_blank_idx = 0"
        with mutant_if(mutant == "blank_sticky", cls, "run", "blank_idx = 0", sticky):
            job.run()
    check(seen == [0, 7], f"5 attention: blank 0 only for the sequence without an alignment ({seen})")


# ---------------------------------------------------------------------------------------------------- 7. known ties
def check_known_ties(mutant: str | None) -> None:
    from speech_llm.full_duplex.internal_models.personaplex.eval import knowledge_known_score as kks

    rows = {}
    for k in range(8):  # stratum 1: eight questions, all the same score
        rows[k] = {"row": k, "question_id": f"tie{k}", "status": "ok", "score": -1.0, "n_tokens": 1}
    for k in range(8, 16):  # stratum 2: distinct scores
        rows[k] = {"row": k, "question_id": f"q{k}", "status": "ok", "score": -float(k), "n_tokens": 2}
    capped = "keep += tied if len(tied) <= 1 else tied[: max(0, n_cut - len(keep))]"
    with mutant_if(mutant == "ties_all", kks, "_top_quantile", capped, "keep += tied"):
        _q, _s, _thr, known, _kr, strat, _ks = kks._known_questions(rows, 0.25)
    n_tie = sum(x.startswith("tie") for x in strat)
    check(n_tie == 2 and len(strat) == 4, f"7 known ties: a tied stratum keeps its top quarter ({n_tie} of 8 tied)")
    check(known <= {f"tie{k}" for k in range(8)} and len(known) == 4, f"7 known ties: 16 scored, 4 known ({known})")


# ---------------------------------------------------------------------------------------------------- S. voice manifest
def check_voice_manifest(mutant: str | None) -> None:
    import subprocess

    import huggingface_hub
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import sft_dialogues as sd

    want = [{"id": "v0", "text": "Hallo."}, {"id": "v1", "text": "Guten Tag."}]
    read = []

    # the voice-design worker's first step reads the manifest
    def worker(cmd: list[str], check: bool = True, env: dict | None = None) -> None:
        with open(os.path.join(cmd[3], "jobs.json"), encoding="utf-8") as f:
            try:
                read.append(json.load(f))
            except ValueError:
                read.append("truncated")
        raise StopIteration  # the guard ends here: the GPU worker never runs

    job = object.__new__(sd.SftDesignVoices)
    with tempfile.TemporaryDirectory() as td:
        job.__dict__.update(texts=tk.Path("/x/texts"), langs=["de"], n_assistant=1, n_user=1, seed=1, region=0.5,
                            model="m", tts_python=tk.Path("/x/py"), out_work=tk.Path(td))  # fmt: skip
        with open(os.path.join(td, "jobs.json"), "w", encoding="utf-8") as f:
            f.write('[{"id": "v0", "te')  # cut mid-write
        with contextlib.ExitStack() as st:
            st.enter_context(patched(sd, "voice_prompt_texts", lambda texts, langs: {}))
            st.enter_context(patched(sd, "voice_design_jobs", lambda *a: want))
            st.enter_context(patched(subprocess, "run", worker))
            st.enter_context(patched(huggingface_hub, "snapshot_download", lambda m: m))
            old = 'os.path.exists(f"{w}/jobs.json") or json.dump(build(), open(f"{w}/jobs.json", "w"))'
            st.enter_context(
                mutant_if(
                    mutant == "manifest_reused", sd.SftDesignVoices, "run", 'resume_json(f"{w}/jobs.json", build)', old
                )
            )
            with contextlib.suppress(StopIteration):
                job.run()
    check(read == [want], f"S voice manifest: a truncated jobs.json is rebuilt before the worker reads it ({read})")


CASES = {
    check_label_swap: ["swap_unseen"], check_audio_judge: ["judge_nan", "pooled_gate", "rate_assert"],
    check_mixing: ["peek_unchecked"], check_attention: ["blank_sticky"], check_known_ties: ["ties_all"],
    check_voice_manifest: ["manifest_reused"],
}  # fmt: skip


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
