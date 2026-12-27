"""Guard: an RL run's step 0 on the dashboard is its init model, measured the way the run's own evals measure it.

``output/run_names.json`` carries per RL run ``init`` (``sis_recipe/doriank/rl_init.init_evals``): the result tags of
the model the run starts from, which trackio-sync logs as the run's ``bench/*`` at step 0. A wrong tag puts another
model's number, or the same model under another protocol, at the start of the curve.

Asserted with ``--graph`` (one config load, ~2 min), for every RL run registered through ``run_names.register_run``:
  [1] it has an init with a knowledge tag (``NO_KNOWLEDGE`` lists the runs whose init has none, with why) that has an
      n=1000 row, and a row in every protocol (grader table x sampler) the run's own knowledge evals use;
  [2] each tag's jobs run the init model: every inference / self-play job under it loads no adapter (released model)
      or the init run's checkpoint at the init step;
  [3] each tag's jobs equal the run's own eval jobs at its first evaluated step, field by field, except the adapter
      fields (``lora_*``, ``overlay_*``, ``--lora_rank`` / ``--lora_scaling``), labels and ``TOLERATED`` / ``SKIP_ARGS``
      (each with why: no output change, or at most 1 of the 1,000 knowledge rows): knowledge per grader table
      and at T 1 (seed, lead-in, sampler, grader, ASR), spj2 (the self-play exchange: PersonaPlex aligned or 2 frames
      late; scenarios, judge), MFDB per task (seed, batch); a fused eval (``FusedJobs``) as the jobs it absorbed;
  [4] the tags exist in the graph (knowledge n=1000, ``persona/spj2/judge/<tag>``, ``fdb/<tag>/<task>/eval``).

CAN FAIL: ``--mutant fused_as_is`` compares a fused eval as the ``FusedJobs``, not the job it absorbed ([3]);
``--mutant base_for_aligned`` points the MT v9 knowledge-only ablation's spj2 init at ``base`` (2 frames late
while the arm's self-play is aligned: [3]); ``--mutant released_for_sft`` points the user-text SFT RL run's init at
released PersonaPlex ([2]: no adapter where the SFT's is expected); ``--mutant no_t1_baseline`` drops released
PersonaPlex's T 1 rows ([1]: the runs evaluated at T 1 lose their baseline); ``--mutant missing_knowledge_tag`` gives a
run without knowledge evals of its own an undeclared init tag ([1]).

Run from the setup root (or a worktree view):
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/policy/check_rl_init_evals.py
    --graph [--mutant M]
"""

import argparse
import dataclasses
import logging
import os
import re
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
logging.disable(logging.WARNING)

from sisyphus import tk  # noqa: E402
from sisyphus.job_path import Path as SisPath  # noqa: E402

MUTANTS = ("fused_as_is", "base_for_aligned", "released_for_sft", "no_t1_baseline", "missing_knowledge_tag")
FUSED_AS_IS = False  # mutant fused_as_is
#: the job classes that load a model (their adapter fields are the init model; everything else must match)
MODEL_JOBS = ("SpeechInference", "PersonaSelfPlay")
ADAPTER_KEYS = {"lora_config", "lora_weights", "overlay_a", "overlay_b", "lora_rank_a", "lora_rank_b"}
LABEL_KEYS = {"label_a", "label_b"}
#: engine flags that carry the adapter, or (``--max_truncated_frac``) only a failure ceiling: ``duplex.reply.run_pairs``
#: raises above it and never changes a reply (the Moshi RL arms' evals lift it, base Moshi's keep it)
SKIP_ARGS = ("--lora_rank", "--lora_scaling", "--max_truncated_frac")
#: fields that differ between an init's row and a run's own while the rows stay comparable (class -> field -> why)
TOLERATED = {
    "WhisperTranscription": {"model_size": "Whisper's model, unused when ``asr`` names a Parakeet model"},
    # the legacy grading (False) spells a bare-string alias out letter by letter; 1 of the seeded 1,000 questions has
    # one (measured 2026-12-14 on the released row), so the settings differ by at most one graded row (0.1 pp). New
    # rows cannot be graded False (legacy_pins), so a run graded True reads a False init row and the reverse
    "LLMGrading": {"bare_alias_as_list": "differs on 1 of the 1,000 questions"},
}
#: RL runs whose init has no knowledge n=1000 row (output name -> why)
NO_KNOWLEDGE: dict = {}
SAMPLER_T1 = "_sampler_t1_no_topk"


def plain(v):
    """A model job's field as a comparable value (paths by their location: the same data job either way)."""
    if isinstance(v, SisPath):
        return str(v)
    if isinstance(v, dict):
        return tuple(sorted((k, plain(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(plain(x) for x in v)
    return repr(v)


def strip_adapter_args(args) -> tuple:
    out, skip = [], False
    for a in args or ():
        if skip:
            skip = False
        elif isinstance(a, str) and a in SKIP_ARGS:
            skip = True
        else:
            out.append(a)
    return tuple(out)


def source(p) -> tuple:
    """The job that writes ``p`` and the output's name; through a ``FusedJobs``, the job it absorbed."""
    from i6_experiments.users.dorian_koch.misc.fused_jobs import FusedJobs

    return (not FUSED_AS_IS and FusedJobs.source_job_for(p)) or (p.creator, p.path)


def model_of(job) -> tuple:
    """The model a model job loads: ``("released",)`` or ``(run job id, step)`` of its adapter."""
    kw = job._sis_kwargs
    paths = [kw.get(k) for k in ("lora_weights", "overlay_a", "overlay_b") if kw.get(k) is not None]
    if not paths:
        return ("released",)
    models = set()
    for p in paths:
        resolve = source(p)[0]
        src = getattr(resolve, "checkpoint", None) or resolve.run_dir
        models.add((src.creator.job_id(), resolve.step))
    assert len(models) == 1, f"{job.job_id()}: two models {models}"
    return models.pop()


def sig(v, models: list):
    """A comparable signature of ``v``: jobs by class and fields down to the model jobs (adapter fields and labels
    dropped there, the model they load appended to ``models``)."""
    if isinstance(v, SisPath):
        c, rel = source(v)
        return ("path", str(v)) if c is None else (job_sig(c, models), rel)
    if isinstance(v, dict):
        return tuple(sorted((k, sig(x, models)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(sig(x, models) for x in v)
    return repr(v)


_SIGS: dict = {}  # job id -> (signature, the models under it)


def job_sig(job, models: list) -> tuple:
    jid = job.job_id()
    if jid not in _SIGS:
        under = []
        _SIGS[jid] = (_job_sig(job, under), under)
    models.extend(_SIGS[jid][1])
    return _SIGS[jid][0]


def _job_sig(job, models: list) -> tuple:
    name, kw = type(job).__name__, dict(job._sis_kwargs)
    if name in MODEL_JOBS:
        models.append(model_of(job))
        kw = {k: v for k, v in kw.items() if k not in ADAPTER_KEYS | LABEL_KEYS}
        if "offline_extra_args" in kw:
            kw["offline_extra_args"] = strip_adapter_args(kw["offline_extra_args"])
        return (name, plain(kw))
    if name == "SelfPlayJudgeV2":  # runs: {label: transcript}; labels are names
        kw["runs"] = sorted(kw["runs"].values(), key=str)
    for k in TOLERATED.get(name, ()):
        if name != "WhisperTranscription" or kw.get("asr"):
            kw.pop(k, None)
    return (name, tuple(sorted((k, sig(v, models)) for k, v in kw.items())))


def flat(s, path: str = "") -> dict:
    """A signature as ``{path: leaf}`` (for the first differing field)."""
    if not isinstance(s, tuple):
        return {path: s}
    out = {}
    for i, x in enumerate(s):
        if isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], str):
            out.update(flat(x[1], f"{path}/{x[0]}"))
        else:
            out.update(flat(x, f"{path}/{i}"))
    return out


def first_diff(a, b) -> str:
    fa, fb = flat(a), flat(b)
    for k in sorted(set(fa) | set(fb)):
        if fa.get(k) != fb.get(k):
            return f"{k}: init {str(fa.get(k))[:200]} vs run {str(fb.get(k))[:200]}"
    return "?"


def own_key(keys, stems, *, suffix: str = "") -> str | None:
    """The run's own tag among ``keys`` at its first evaluated step (else its final one):
    ``<stem>[_s<step>]<suffix>``."""
    best = None
    for stem in stems:
        pat = re.compile(re.escape(stem) + r"(?:_s(\d+))?" + re.escape(suffix))
        for k in keys:
            m = pat.fullmatch(k)
            if m:
                step = int(m.group(1)) if m.group(1) else 10**9
                if best is None or step < best[0]:
                    best = (step, k)
    return best and best[1]


def compare(what: str, init_obj, own_obj, expect: tuple, errors: list) -> None:
    mi, mo = [], []
    si, so = sig(init_obj, mi), sig(own_obj, mo)
    if not mi or set(mi) != {expect}:
        errors.append(f"{what}: init jobs load {sorted(set(mi))}, the init model is {expect}")
    if si != so:
        errors.append(f"{what}: settings differ from the run's own eval: {first_diff(si, so)}")


def check_run(jid: str, reg, job, init, ctx: dict) -> list:
    from speech_llm.full_duplex.sis_recipe.doriank import rl_init

    errors = []
    arm = reg.output.rsplit("/", 1)[-1]
    own_stems = (f"ppx_ft_{arm}", arm)
    src, step = rl_init.init_of(job)
    expect = ("released",) if src is None else (src.job_id(), step)
    if init.knowledge is None:
        if reg.output not in NO_KNOWLEDGE:
            errors.append("no knowledge tag for its init")
    elif not any(init.knowledge in keys for keys in ctx["knowledge"].values()):
        errors.append(f"knowledge {init.knowledge}: no n=1000 row in any grader table")
    else:  # every protocol the run evaluates (grader table x sampler) needs the init's row in it
        for g, keys in ctx["knowledge"].items():
            for t in ("", SAMPLER_T1):
                ik, ok = init.knowledge + t, own_key(keys, own_stems, suffix=t)
                if ok is None:
                    continue
                if ik not in keys:
                    errors.append(f"knowledge {g} {ik}: no init row for the run's own protocol ({ok})")
                elif ik in keys:
                    compare(f"knowledge {g} {ik}", keys[ik], keys[ok], expect, errors)
    if init.spj2 is not None:
        own = own_key(ctx["exchange"], own_stems)
        if init.spj2 not in ctx["judges"]:
            errors.append(f"spj2 {init.spj2}: not declared")
        elif own is not None:
            if ctx["exchange"][init.spj2] != ctx["exchange"][own]:
                errors.append(f"spj2 {init.spj2}: exchange {ctx['exchange'][init.spj2]!r}, the run's own "
                              f"{ctx['exchange'][own]!r}")  # fmt: skip
            compare(f"spj2 {init.spj2}", ctx["judges"][init.spj2].out_summary, ctx["judges"][own].out_summary,
                    expect, errors)  # fmt: skip
    if init.mfdb is not None:
        itag = init.mfdb.removeprefix("fdb_")
        batch = "_b16" if itag.endswith("_b16") else ""
        own = own_key(ctx["mfdb"], own_stems, suffix=batch)
        tasks_i = ctx["mfdb"].get(itag)
        if not tasks_i:
            errors.append(f"mfdb {itag}: no fdb/<tag>/<task>/eval outputs")
        elif own is not None:
            tasks_o = ctx["mfdb"][own]
            if set(tasks_i) != set(tasks_o):
                errors.append(f"mfdb {itag}: tasks {sorted(tasks_i)} vs the run's {sorted(tasks_o)}")
            for task in sorted(set(tasks_i) & set(tasks_o)):
                compare(f"mfdb {itag} {task}", tasks_i[task], tasks_o[task], expect, errors)
    return errors


def apply_mutant(name, inits: dict, rn, ctx: dict) -> None:
    """Break ``inits`` / ``ctx`` (or the comparison) as mutant ``name`` says (``MUTANTS``)."""
    global FUSED_AS_IS
    by_output = {r.output: jid for jid, r in rn._RUNS.items()}
    FUSED_AS_IS = name == "fused_as_is"
    if name == "base_for_aligned":
        jid = by_output["rl_v2/ppx_rl_mt_v9_ablation_knowledge_task_only_no_selfplay_task_4_knowledge_groups_per_step"]
        inits[jid] = dataclasses.replace(inits[jid], spj2="base")
    elif name == "released_for_sft":
        jid = by_output["rl_knowledge/ppx_rl_knowledge_from_usertext_weight0p2_without_input_stream"]
        inits[jid] = dataclasses.replace(inits[jid], knowledge="personaplex_family_postport", spj2="base",
                                         mfdb="fdb_personaplex_family_postport")  # fmt: skip
    elif name == "no_t1_baseline":  # released PersonaPlex without its T 1 rows: MT v9 evaluates T 1 too
        for keys in ctx["knowledge"].values():
            keys.pop("personaplex_family_postport" + SAMPLER_T1, None)
    elif name == "missing_knowledge_tag":  # an init tag nothing declares, on a run with no knowledge eval of its own
        own = {k for keys in ctx["knowledge"].values() for k in keys}
        arms = {j: re.escape(r.output.rsplit("/", 1)[-1]) for j, r in rn._RUNS.items() if j in inits}
        bare = [j for j, a in arms.items() if not any(re.fullmatch(f"(ppx_ft_)?{a}(_s\\d+)?(_.*)?", k) for k in own)]
        jid = min(bare or inits)
        print(f"mutant missing_knowledge_tag on {rn._RUNS[jid].output} (own knowledge evals: {not bare})")
        inits[jid] = dataclasses.replace(inits[jid], knowledge="does_not_exist")


def check_graph(mutant) -> None:
    from sisyphus.loader import config_manager

    config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])

    from speech_llm.full_duplex.sis_recipe.doriank import rl_init
    from speech_llm.full_duplex.sis_recipe.doriank import run_names as rn
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona_spjudge as sj

    knowledge, mfdb = {}, {}  # {grader table: {tag: summary}}, {tag: {task: eval}}
    for t in tk.sis_graph.targets:
        o = getattr(t, "_output_path", None) or ""
        if m := re.fullmatch(r"benchmark/([^/]+)/n1000/([^/]+)/summary", o):
            knowledge.setdefault(m.group(1), {})[m.group(2)] = t._sis_path
        elif m := re.fullmatch(r"fdb/([^/]+)/([^/]+)/eval", o):
            mfdb.setdefault(m.group(1), {})[m.group(2)] = t._sis_path
    ctx = {"knowledge": knowledge, "judges": sj.SPJ2_JUDGES, "exchange": sj.SPJ2_EXCHANGE, "mfdb": mfdb}
    runs = {
        jid: (r, rn._JOBS[jid]) for jid, r in rn._RUNS.items() if type(rn._JOBS[jid]).__name__ in rl_init.RL_CLASSES
    }
    inits = {jid: rl_init.init_evals(job, r.output) for jid, (r, job) in runs.items()}
    apply_mutant(mutant, inits, rn, ctx)
    failed, kinds = {}, {}
    for jid, (r, job) in sorted(runs.items(), key=lambda x: x[1][0].output):
        errors = check_run(jid, r, job, inits[jid], ctx)
        if errors:
            failed[r.output] = errors
        kinds[inits[jid].model] = kinds.get(inits[jid].model, 0) + 1
    for out, errors in failed.items():
        print(f"FAIL {out}")
        for e in errors:
            print(f"   {e}")
    assert len(runs) > 50, f"only {len(runs)} RL runs: the registry is not the config's"
    assert not failed, f"{len(failed)} of {len(runs)} RL runs point step 0 at the wrong evals"
    with_tag = {k: sum(getattr(i, k) is not None for i in inits.values()) for k in ("knowledge", "spj2", "mfdb")}
    print(f"[1-4] ok {len(runs)} RL runs; tags declared {with_tag}; inits {kinds}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--mutant", choices=MUTANTS)
    args = ap.parse_args()
    assert args.graph, "this guard reads the real graph: --graph"
    check_graph(args.mutant)
    print("check_rl_init_evals: ok")
