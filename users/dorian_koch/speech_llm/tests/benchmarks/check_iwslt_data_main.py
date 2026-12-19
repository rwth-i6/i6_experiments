"""Guard: the IWSLT IF RL arms build on this setup's i6_core (main), with their data jobs.

The teammates' CoVoST2 / LibriSpeech getters pass ``concurrent=`` to ``TransformAndMapHuggingFaceDatasetJob``, which
i6_core main lacks (2026-12-01: turning an arm on raised ``TypeError`` while building the graph); ``iwslt_data.py``
builds those jobs without it. Builds both arms in-process with their flags on (graph only: nothing runs, no
manager), walks every job they depend on, and fails unless: the arm jobs build; every task reads CoVoST2 /
Europarl-ST / LibriSQA instruct datasets; no dependency was constructed with a ``concurrent`` argument; the CoVoST2
and LibriSpeech audio come from ``TransformAndMapHuggingFaceDatasetJob`` (i6_core main) and LibriSQA from the
teammates' join job; every data job's worker runs under ``TorchcodecWorker`` (datasets Audio needs torchcodec, the
manager .venv has none). Prints the data jobs. ``--mutant teammates``: the teammates' getters instead (the merged draft)
-> must fail on i6_core main; ``--mutant qe_wiring`` (QE reads Europarl-ST twice) and ``--mutant no_torchcodec`` -> must
fail.

Run from the setup root (needs ffmpeg on PATH, as the manager has):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_iwslt_data_main.py
"""

from __future__ import annotations

import argparse
import sys

sys.path[:0] = ["recipe/sisyphus", "recipe", "recipe/speech_llm/full_duplex"]


def _deps(job, seen: dict) -> dict:
    """``{job id: job}`` of ``job`` and everything it depends on."""
    for p in getattr(job, "_sis_inputs", ()):
        c = getattr(p, "creator", None)
        if c is not None and c._sis_id() not in seen:
            seen[c._sis_id()] = c
            _deps(c, seen)
    return seen


def build(mutant: str | None = None) -> dict:
    """``{arm name: (run job, {id: dependency job})}`` with both flags on."""
    from speech_llm.full_duplex.rl_spec.components import (
        ConstantNorm,
        FastTrainPerf,
        PersonaPlexModel,
        T1Sampler,
        Train,
    )
    from speech_llm.full_duplex.rl_spec.policy import RL2_POLICY_2026_11_06
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_iwslt as ti

    from speech_llm.prefix_lm.sis_recipe.exp2026_09_09_iwslt26_if import data as d

    if mutant == "teammates":  # the merged draft's data: the teammates' getters

        def old():
            speech = (d.get_covost2_instruct(), d.get_europarl_st_instruct())
            return {"asr": speech, "s2tt": speech, "sqa": (d.get_librisqa_instruct("I"),), "qe": speech}

    data_fn = ti.iwslt_data
    if mutant == "teammates":
        from speech_llm.full_duplex.sis_recipe.doriank.tracks.benchmarks.track_mcif import use_cluster_ffmpeg

        use_cluster_ffmpeg()  # their getters do not set it (the arm's data does): fail on concurrent=, not on ffmpeg
        ti.iwslt_data = old
    if mutant == "no_torchcodec":  # the data jobs' workers left in the manager .venv
        from speech_llm.full_duplex.sis_recipe.doriank.tracks.benchmarks import track_mcif

        track_mcif.torchcodec_worker = lambda job: None
    if mutant == "qe_wiring":  # QE loses CoVoST2 (Europarl-ST twice): same job kinds, same dataset count

        def rewired():
            out = dict(data_fn())
            out["qe"] = (d.get_europarl_st_instruct(),) * 2
            return out

        ti.iwslt_data = rewired
    # the two arms this guard is about on; the later SFT-init arms off (they need MT v8's sft_anchor in `train`)
    sft_flags = ("RL_IWSLT_IF_HARU_SFT", "RL_IWSLT_IF_HARU_SFT50", "RL_IWSLT_IF_HARU_SFT_S2TT")
    flags = ti.RL_IWSLT_IF_HARU, ti.RL_IWSLT_IF_PERSONAPLEX, {f: getattr(ti, f) for f in sft_flags}
    ti.RL_IWSLT_IF_HARU = ti.RL_IWSLT_IF_PERSONAPLEX = True
    for f in sft_flags:
        setattr(ti, f, False)
    ppx = PersonaPlexModel(hf_repo="nvidia/personaplex-7b-v1", sampler=T1Sampler(), perf=FastTrainPerf(), lora_rank=128,
                           context_frames=2000, stable_softmax=True)  # fmt: skip
    train = Train(max_steps=1000, lr=3e-6, grad_accum=8, num_samples=16, loss_norm=ConstantNorm(seconds=10.0),
                  metric_names="structured", max_staleness=1)  # fmt: skip
    try:
        runs = ti.register_iwslt_if_arms(RL2_POLICY_2026_11_06, ppx, train)
    finally:
        ti.RL_IWSLT_IF_HARU, ti.RL_IWSLT_IF_PERSONAPLEX = flags[:2]
        for f, v in flags[2].items():
            setattr(ti, f, v)
        ti.iwslt_data = data_fn
    return {name: (job, _deps(job, {})) for name, job in runs.items()}


def check(arms: dict) -> list[str]:
    fails = []
    if len(arms) != 2:
        fails.append(f"arms built: {sorted(arms)}")
    for name, (job, deps) in arms.items():
        kinds = {type(j).__name__ for j in deps.values()}
        need = (
            "TransformAndMapHuggingFaceDatasetJob",
            "EuroparlStToHfOggJob",
            "LibriSqaJoinJob",
            "BuildInstructDatasetJob",
        )
        fails.extend(f"{name}: no {n} in its graph" for n in need if n not in kinds)
        # each data job reads / writes datasets Audio in-process: its worker must run under the torchcodec venv
        fails.extend(
            f"{name}: {jid} worker not under TorchcodecWorker"
            for jid, j in deps.items()
            if type(j).__name__ in need and type(j._sis_worker_wrapper).__name__ != "TorchcodecWorker"
        )
        for jid, j in deps.items():
            if "concurrent" in (getattr(j, "_sis_kwargs", None) or {}):
                fails.append(f"{name}: {jid} constructed with concurrent=")
        # each task its datasets: asr / s2tt / qe CoVoST2 + Europarl-ST, sqa LibriSQA (by the instruct job's alias)
        from speech_llm.full_duplex.sis_recipe.doriank import iwslt_data as idata
        from speech_llm.prefix_lm.sis_recipe.exp2026_09_09_iwslt26_if import data as d

        alias = {str(idata.covost2_instruct()): "covost2_en_asr-st_de-zh", str(idata.librisqa_instruct()):
                 "librisqa_partI_sqa", str(d.get_europarl_st_instruct()): "europarl_st_en_asr-st_de-it"}  # fmt: skip
        want = {"iwslt_asr": 2, "iwslt_s2tt": 2, "iwslt_qe": 2, "iwslt_sqa": 1}
        for t in job.config_dict()["tasks"]:
            got = sorted(alias.get(str(d), str(d)).rsplit("/", 1)[-1] for d in t["source"]["datasets"])
            ok = (got == ["librisqa_partI_sqa"]) if t["name"] == "iwslt_sqa" else (
                got == ["covost2_en_asr-st_de-zh", "europarl_st_en_asr-st_de-it"])  # fmt: skip
            if not ok or len(got) != want[t["name"]]:
                fails.append(f"{name}: {t['name']} reads {got}")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["teammates", "qe_wiring", "no_torchcodec"])
    a = ap.parse_args()
    try:
        arms = build(a.mutant)
        fails = check(arms)
    except Exception as e:  # the mutant's TypeError is a failed check
        arms, fails = {}, [f"graph build raised {type(e).__name__}: {e}"]
    for name, (job, deps) in arms.items():
        print(f"{name}: {job._sis_id()}")
        for jid, j in sorted(deps.items()):
            if type(j).__name__ in ("TransformAndMapHuggingFaceDatasetJob", "EuroparlStToHfOggJob", "LibriSqaJoinJob",
                                    "BuildInstructDatasetJob"):  # fmt: skip
                print(f"    {jid}")
    if fails:
        print("FAIL\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("check_iwslt_data_main: OK (both arms and their data jobs build on this i6_core)")


if __name__ == "__main__":
    main()
