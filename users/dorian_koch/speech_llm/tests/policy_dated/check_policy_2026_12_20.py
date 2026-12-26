"""Guard: the 2026-12-20 speed policies (``RL2_POLICY_2026_12_20`` and ``POLICY_2026_12_20``) reach new RL v2 and
standalone SFT arms and move no earlier epoch.

  [1] epochs: ``RL2_POLICY_2026_12_18 < RL2_POLICY_2026_12_20 <= RL2_POLICY_LATEST`` and
      ``POLICY_2026_12_14 < POLICY_2026_12_20 <= POLICY_LATEST`` (both known, ``RULE_SFT_BMM_TRITON_CE`` dated 12-20).
  [2] RL v2 ``train_perf``: ``rl2-2026-12-20`` enables all 14 default full-precision speedups (keeping
      ``parakeet_procs=1`` so 2-GPU 80 GB runs fit GPU 0; ``presets.personaplex`` uses it and explicit
      ``.replace(...)`` overrides are kept); ``rl2-2026-12-18`` and earlier leave all 14 at defaults.
  [3] SFT ``fast_train_hparams``: ``2026-12-20`` adds ``sft_bmm_depformer`` and ``triton_stable_ce`` for PersonaPlex
      LoRA/Full, base-Moshi LoRA/Full, and MoshiRAG (and NOT for Audex or V1 RL); ``2026-12-14`` and every earlier
      epoch omit both.
  [4] rendered YAML & Sisyphus hash isolation across all 5 standalone SFT families: ``2026-12-20`` carries and renders
      both keys (explicit False kept), ``2026-12-14`` carries and renders neither, and the two hash apart.
  [5] standalone SFT launchers (PersonaPlex, base Moshi, MoshiRAG): ``read_knobs`` marks both keys read under
      ``_TrackingDict``, and each launcher's ``apply_train_perf`` guard fires when ONLY ``sft_bmm_depformer`` or ONLY
      ``triton_stable_ce`` is set and passes both kwargs through to ``apply_train_perf``.

Run from the setup root (CPU, ~5 s):
    CUDA_VISIBLE_DEVICES= .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy_dated/check_policy_2026_12_20.py [--mutant M]
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import os
import sys
import textwrap
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

import yaml

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path[:0] = [
    str(SETUP / "recipe"),
    str(SETUP / "recipe" / "sisyphus"),
    str(SETUP / "recipe" / "speech_llm" / "full_duplex"),
]
os.environ.setdefault("CUDA_HOME", "/usr")

import sisyphus.job  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import finetune  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib import finetune_adapters  # noqa: E402
from speech_llm.full_duplex.internal_models.moshi import finetune_launcher as moshi_l  # noqa: E402
from speech_llm.full_duplex.external_models.moshirag import finetune_launcher as moshirag_l  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex import finetune_launcher as ppx_l  # noqa: E402
from speech_llm.full_duplex.moshi_family.training import train_perf as tp_mod  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.train_loop import _TrackingDict  # noqa: E402
from speech_llm.full_duplex.common.rl_spec import policy as rl_policy  # noqa: E402
from speech_llm.full_duplex.common.rl_spec import presets as rl_presets  # noqa: E402
from speech_llm.full_duplex.common.rl_spec.components import FastTrainPerf  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank import policies as sft_policy  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank import runs  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.train_config import (  # noqa: E402
    MOSHI_LIB,
    MOSHI_LIB_FULL,
    MOSHIRAG_LIB,
    Corpus,
)

#: The 14 default full-precision Wave 1-7 RL speedups turned on at RL2_POLICY_2026_12_20.
RL2_1220_EXPECTED = {
    "decode_merged_lora_per_call": True,
    "decode_compile_backbone": True,
    "decode_fused_frame_graph": True,
    "parakeet_partial_cuda_graph": True,
    "parakeet_bf16": True,
    "parakeet_direct": True,
    "fast_not_pad_logmass": True,
    "sft_adaptive_release": True,
    "compile_train_split": True,
    "sft_bmm_depformer": True,
    "triton_stable_ce": True,
    "merge_rows_exact_scope": True,
    "knowledge_length_bucket": True,
    "fast_probe_batching": True,
}
RL2_1220_DEFAULTS = {
    f.name: f.default for f in dataclasses.fields(FastTrainPerf) if f.name in RL2_1220_EXPECTED
}
SFT_NEW_KEYS = ("sft_bmm_depformer", "triton_stable_ce")
SUPPORTED_SFT = ("personaplex_lib_lora", "personaplex_lib_full", "moshi_lib", "moshi_lib_full", "moshirag_lib")
UNSUPPORTED_SFT = ("audex_stage0", "audex_stage1", "rl_grpo")

MUTANTS = (
    "rl2_drops_12_20",
    "rl2_leaks_to_12_18",
    "sft_drops_rule",
    "sft_leaks_to_12_14",
    "renderer_drops_key",
    "launcher_guard_skips_bmm",
    "knobs_drop_triton",
)


def _mutated_fn(module, name: str, old: str, new: str):
    src = textwrap.dedent(inspect.getsource(getattr(module, name)))
    assert old in src, f"mutation anchor not found in {module.__name__}.{name}: {old!r}"
    mut_src = src.replace(old, new, 1)
    g = dict(vars(module))
    exec(compile(mut_src, f"<mutant {name}>", "exec"), g)
    fn = g[name]
    fn._mutant_src = mut_src
    return fn


@contextmanager
def _apply_mutant(name: str | None):
    if name is None:
        yield
        return
    with ExitStack() as stack:
        if name == "rl2_drops_12_20":
            fn = _mutated_fn(
                rl_policy,
                "train_perf",
                "decode_compile_backbone=policy >= RL2_POLICY_2026_12_20,",
                "decode_compile_backbone=False,",
            )
            stack.enter_context(mock.patch.object(rl_policy, "train_perf", fn))
        elif name == "rl2_leaks_to_12_18":
            fn = _mutated_fn(
                rl_policy,
                "train_perf",
                "sft_bmm_depformer=policy >= RL2_POLICY_2026_12_20,",
                "sft_bmm_depformer=True,",
            )
            stack.enter_context(mock.patch.object(rl_policy, "train_perf", fn))
        elif name == "sft_drops_rule":
            fn = _mutated_fn(
                sft_policy,
                "fast_train_hparams",
                "if _policy_applies(policy, RULE_SFT_BMM_TRITON_CE) and family in SFT_BMM_TRITON_CE_FAMILIES:",
                "if False:",
            )
            stack.enter_context(mock.patch.object(sft_policy, "fast_train_hparams", fn))
            stack.enter_context(mock.patch.object(runs, "fast_train_hparams", fn))
            stack.enter_context(mock.patch.object(track_persona, "fast_train_hparams", fn))
        elif name == "sft_leaks_to_12_14":
            fn = _mutated_fn(
                sft_policy,
                "fast_train_hparams",
                "if _policy_applies(policy, RULE_SFT_BMM_TRITON_CE) and family in SFT_BMM_TRITON_CE_FAMILIES:",
                "if family in SFT_BMM_TRITON_CE_FAMILIES:",
            )
            stack.enter_context(mock.patch.object(sft_policy, "fast_train_hparams", fn))
            stack.enter_context(mock.patch.object(runs, "fast_train_hparams", fn))
            stack.enter_context(mock.patch.object(track_persona, "fast_train_hparams", fn))
        elif name == "renderer_drops_key":
            kept = tuple(k for k in finetune_adapters.MOSHI_LIB_PERF_KEYS if k != "sft_bmm_depformer")
            stack.enter_context(mock.patch.object(finetune_adapters, "MOSHI_LIB_PERF_KEYS", kept))
        elif name == "launcher_guard_skips_bmm":  # the shared gate forgets one switch
            stack.enter_context(
                mock.patch.object(
                    tp_mod,
                    "apply_sft_knobs",
                    _mutated_fn(tp_mod, "apply_sft_knobs", "            knobs.sft_bmm_depformer,\n", ""),
                )
            )
        elif name == "knobs_drop_triton":  # the launchers' shared knob reader drops one switch
            src = textwrap.dedent(inspect.getsource(tp_mod.SftPerfKnobs.from_knobs))
            old = 'triton_stable_ce=bool(getattr(knobs, "triton_stable_ce", False)),'
            assert old in src, "anchor not found in SftPerfKnobs.from_knobs"
            g = dict(vars(tp_mod))
            exec(compile(src.replace(old, "", 1), "<mutant from_knobs>", "exec"), g)
            stack.enter_context(mock.patch.object(tp_mod.SftPerfKnobs, "from_knobs", g["from_knobs"]))
        else:
            raise ValueError(f"unknown mutant {name!r}")
        yield


def _rendered(job) -> dict:
    return yaml.safe_load(job.adapter.render_config(job, job.adapter.batch_size, 100))


def check_epochs() -> None:
    r_old, r_new = rl_policy.RL2_POLICY_2026_12_18, rl_policy.RL2_POLICY_2026_12_20
    assert r_old < r_new <= rl_policy.RL2_POLICY_LATEST, (r_old, r_new, rl_policy.RL2_POLICY_LATEST)
    assert rl_policy.RL2_POLICY_LATEST == max(rl_policy.KNOWN_POLICIES)
    assert {r_old, r_new} <= set(rl_policy.KNOWN_POLICIES)

    s_old, s_new = sft_policy.POLICY_2026_12_14, sft_policy.POLICY_2026_12_20
    assert s_old < s_new <= sft_policy.POLICY_LATEST, (s_old, s_new, sft_policy.POLICY_LATEST)
    assert sft_policy.POLICY_LATEST == max(sft_policy.KNOWN_POLICIES)
    assert {s_old, s_new} <= sft_policy.KNOWN_POLICIES
    assert sft_policy.RULE_SFT_BMM_TRITON_CE == s_new
    print("[1] ok epochs: rl2-12-18 < rl2-12-20 <= RL2_POLICY_LATEST; 12-14 < 12-20 <= POLICY_LATEST")


def check_rl2_policy() -> None:
    r_new = rl_policy.RL2_POLICY_2026_12_20
    perf_new = rl_policy.train_perf(r_new)
    assert len(RL2_1220_EXPECTED) == 14
    for field, want in RL2_1220_EXPECTED.items():
        got = getattr(perf_new, field)
        assert got == want, f"rl2-12-20 {field}: got {got!r}, want {want!r}"
    assert perf_new.parakeet_procs == 1, f"rl2-12-20 parakeet_procs: got {perf_new.parakeet_procs!r}, want 1"
    assert rl_presets.personaplex(r_new).perf == perf_new
    overridden = perf_new.replace(sft_bmm_depformer=False, parakeet_procs=2)
    assert overridden.sft_bmm_depformer is False and overridden.parakeet_procs == 2

    for pol in rl_policy.KNOWN_POLICIES:
        if pol < r_new:
            perf_old = rl_policy.train_perf(pol)
            for field, default_val in RL2_1220_DEFAULTS.items():
                got = getattr(perf_old, field)
                assert got == default_val, f"pre-12-20 policy {pol} leaked {field}={got!r} (default {default_val!r})"
    print("[2] ok rl2 train_perf: all 14 speedups on (parakeet_procs=1) at rl2-12-20, untouched at <= 12-18")


def check_sft_policy_hparams() -> None:
    s_new = sft_policy.POLICY_2026_12_20
    for fam in SUPPORTED_SFT:
        hp_new = sft_policy.fast_train_hparams(s_new, fam)
        for k in SFT_NEW_KEYS:
            assert hp_new.get(k) is True, f"{fam} at {s_new}: missing {k}=True ({hp_new})"
        for pol in sft_policy.KNOWN_POLICIES:
            if pol < s_new:
                hp_old = sft_policy.fast_train_hparams(pol, fam)
                for k in SFT_NEW_KEYS:
                    assert k not in hp_old, f"{fam} at {pol}: leaked {k}={hp_old[k]!r}"
    for fam in UNSUPPORTED_SFT:
        hp = sft_policy.fast_train_hparams(s_new, fam)
        for k in SFT_NEW_KEYS:
            assert k not in hp, f"unsupported family {fam} got {k}"
    print("[3] ok sft fast_train_hparams: 5 standalone SFT families get both keys from 12-20 only")


def _build_sft_jobs(policy: str) -> dict[str, object]:
    corpus = Corpus(mix=tk.Path("/dev/null/corpus", hash_overwrite="p1220_corpus"), duration_sec=60)
    ppx_data = tk.Path("/dev/null/ppx", hash_overwrite="p1220_ppx")
    suf = policy.replace("-", "")
    jobs = {}
    for fam, model in (("moshi_lib", MOSHI_LIB), ("moshi_lib_full", MOSHI_LIB_FULL), ("moshirag_lib", MOSHIRAG_LIB)):
        sisyphus.job.created_jobs.clear()
        jobs[fam] = runs.train(
            f"guard_1220_{fam}_{suf}",
            model=model,
            corpus=corpus,
            policy=policy,
            steps=100,
            extra_hparams={"grad_accum": 1, "per_gpu_batch": 4},
            evals=False,
            register=False,
        ).job
    # PersonaPlex LoRA and Full (minimal opt-outs so no full-graph corpus dependencies are needed)
    for fam, adapter in (
        ("personaplex_lib_lora", finetune.PERSONAPLEX_LIB_LORA_ADAPTER),
        ("personaplex_lib_full", finetune.PERSONAPLEX_LIB_FULL_ADAPTER),
    ):
        sisyphus.job.created_jobs.clear()
        jobs[fam] = track_persona._ppx_arm(
            f"guard_1220_{fam}_{suf}",
            ppx_data,
            extra_hparams={"grad_accum": 1},
            steps=100,
            benchmark=False,
            policy=policy,
            hparams=track_persona.P2_HPARAMS,
            adapter=adapter,
            compute={"gpu": 2 if fam.endswith("full") else 1, "rqmt_time_h": 1},
        )
    return jobs


def check_rendered_and_hashes() -> dict[str, dict]:
    s_old, s_new = sft_policy.POLICY_2026_12_14, sft_policy.POLICY_2026_12_20
    opt_tags = {
        f"guard_1220_{fam}_{pol.replace('-', '')}": "guard"
        for fam in ("personaplex_lib_lora", "personaplex_lib_full")
        for pol in (s_old, s_new)
    }
    with (
        mock.patch.object(track_persona, "PPX_KNOWLEDGE_OPT_OUT", opt_tags),
        mock.patch.object(track_persona, "PPX_EDGE_FILTER_OPT_OUT", opt_tags),
        mock.patch.object(track_persona, "PPX_LEXICON_FILTER_OPT_OUT", opt_tags),
        mock.patch.object(track_persona, "PPX_ROW_WEIGHT_OPT_OUT", opt_tags),
        mock.patch.object(track_persona, "PPX_WORDMASK_OPT_OUT", opt_tags),
        mock.patch.object(track_persona, "PPX_OPENYAP_MIX_OPT_OUT", opt_tags),
        mock.patch.object(track_persona, "PPX_INLOOP_EVAL_OPT_OUT", opt_tags),
        mock.patch.object(track_persona, "PPX_SPJ2_OPT_OUT", opt_tags),
    ):
        new_jobs = _build_sft_jobs(s_new)
        old_jobs = _build_sft_jobs(s_old)

    rendered_new = {}
    for fam in SUPPORTED_SFT:
        j_new, j_old = new_jobs[fam], old_jobs[fam]
        try:
            cfg_new = _rendered(j_new)
        except ValueError as e:
            raise AssertionError(f"{fam} failed to render at {s_new}: {e}") from e
        cfg_old = _rendered(j_old)
        rendered_new[fam] = cfg_new
        for k in SFT_NEW_KEYS:
            assert j_new.hparams.get(k) is True and cfg_new.get(k) is True, (
                fam,
                k,
                j_new.hparams.get(k),
                cfg_new.get(k),
            )
            assert k not in j_old.hparams and k not in cfg_old, (fam, k, "leaked to 12-14")
        assert j_new._sis_id() != j_old._sis_id(), f"{fam}: 12-20 and 12-14 hashed alike"

    # Explicit False opt-out still renders false
    sisyphus.job.created_jobs.clear()
    corpus = Corpus(mix=tk.Path("/dev/null/corpus", hash_overwrite="p1220_corpus"), duration_sec=60)
    opt_out = runs.train(
        "guard_1220_optout",
        model=MOSHI_LIB,
        corpus=corpus,
        policy=s_new,
        steps=100,
        extra_hparams={"grad_accum": 1, "per_gpu_batch": 4, "sft_bmm_depformer": False, "triton_stable_ce": False},
        evals=False,
        register=False,
    ).job
    cfg_opt = _rendered(opt_out)
    assert cfg_opt.get("sft_bmm_depformer") is False and cfg_opt.get("triton_stable_ce") is False
    print("[4] ok rendered YAML & hashes: all 5 standalone SFT families render at 12-20, absent at 12-14")
    return rendered_new


def _check_sft_knobs_wiring(fn, obj_name: str, label: str) -> None:
    """The launcher hands its knobs to ``apply_sft_knobs`` once; the shared gate fires for EACH new switch alone and
    forwards it to ``apply_train_perf``."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "apply_sft_knobs"]
    assert len(calls) == 1, f"{label}: expected 1 apply_sft_knobs call, found {len(calls)}"
    assert ast.unparse(calls[0].args[1]) == f"SftPerfKnobs.from_knobs({obj_name})", (
        f"{label}: apply_sft_knobs gets {ast.unparse(calls[0].args[1])!r}, not SftPerfKnobs.from_knobs({obj_name})"
    )
    direct = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "apply_train_perf"]
    assert not direct, f"{label}: calls apply_train_perf directly (it must go through the gate apply_sft_knobs)"


def check_sft_gate() -> None:
    """Each new switch alone, read from a launcher's knob object, reaches ``apply_train_perf`` as True (and only it)."""
    attrs = tuple(f.name for f in dataclasses.fields(tp_mod.SftPerfKnobs))
    calls: list[dict] = []
    with mock.patch.object(tp_mod, "apply_train_perf", lambda _m, **kw: calls.append(kw) or {}):
        for only_key in SFT_NEW_KEYS:
            calls.clear()
            obj = type("Knobs", (), {a: a == only_key for a in attrs})()
            tp_mod.apply_sft_knobs(object(), tp_mod.SftPerfKnobs.from_knobs(obj), lambda _s: None)
            assert len(calls) == 1 and calls[0].get(only_key) is True, (
                f"apply_sft_knobs did not forward {only_key}=True when it is the only switch: {calls}"
            )
        calls.clear()
        tp_mod.apply_sft_knobs(object(), tp_mod.SftPerfKnobs.from_knobs(type("Knobs", (), {})()), lambda _s: None)
        assert not calls, f"no switch set, yet apply_train_perf was called: {calls}"


def check_launchers(rendered_new: dict[str, dict]) -> None:
    # PersonaPlex: train_loader_args + read_knobs marks both read and parses True/False
    ppx_raw = rendered_new["personaplex_lib_lora"]
    cfg_ppx = _TrackingDict(dict(ppx_raw))
    la = ppx_l.train_loader_args(cfg_ppx)
    kp = ppx_l.read_knobs(cfg_ppx, la)
    assert kp.sft_bmm_depformer is True and kp.triton_stable_ce is True
    assert not (set(SFT_NEW_KEYS) & set(cfg_ppx.unread_keys())), cfg_ppx.unread_keys()
    cfg_ppx_off = _TrackingDict({k: v for k, v in ppx_raw.items() if k not in SFT_NEW_KEYS})
    kp_off = ppx_l.read_knobs(cfg_ppx_off, ppx_l.train_loader_args(cfg_ppx_off))
    assert kp_off.sft_bmm_depformer is False and kp_off.triton_stable_ce is False

    # Base Moshi: read_knobs
    cfg_m = _TrackingDict(dict(rendered_new["moshi_lib"]))
    km = moshi_l.read_knobs(cfg_m)
    assert km.sft_bmm_depformer is True and km.triton_stable_ce is True
    assert not (set(SFT_NEW_KEYS) & set(cfg_m.unread_keys())), cfg_m.unread_keys()
    cfg_m_off = _TrackingDict({k: v for k, v in rendered_new["moshi_lib"].items() if k not in SFT_NEW_KEYS})
    km_off = moshi_l.read_knobs(cfg_m_off)
    assert km_off.sft_bmm_depformer is False and km_off.triton_stable_ce is False

    # MoshiRAG: read_knobs
    cfg_r = _TrackingDict(dict(rendered_new["moshirag_lib"]))
    kr = moshirag_l.read_knobs(cfg_r)
    assert kr.sft_bmm_depformer is True and kr.triton_stable_ce is True
    assert not (set(SFT_NEW_KEYS) & set(cfg_r.unread_keys())), cfg_r.unread_keys()
    cfg_r_off = _TrackingDict({k: v for k, v in rendered_new["moshirag_lib"].items() if k not in SFT_NEW_KEYS})
    kr_off = moshirag_l.read_knobs(cfg_r_off)
    assert kr_off.sft_bmm_depformer is False and kr_off.triton_stable_ce is False

    # Guard + apply_train_perf wiring in all 3 launchers
    _check_sft_knobs_wiring(ppx_l._set_trainable, "knobs", "personaplex/finetune_launcher._set_trainable")
    _check_sft_knobs_wiring(moshi_l._load_model, "knobs", "moshi_finetune_launcher._load_model")
    _check_sft_knobs_wiring(moshirag_l.MoshiRagAdapter.trainable, "k", "moshirag_finetune_launcher.trainable")
    check_sft_gate()
    print("[5] ok standalone SFT launchers: PersonaPlex, Moshi, MoshiRAG read keys and forward to apply_train_perf")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=MUTANTS)
    args = p.parse_args()
    with _apply_mutant(args.mutant):
        check_epochs()
        check_rl2_policy()
        check_sft_policy_hparams()
        rendered_new = check_rendered_and_hashes()
        check_launchers(rendered_new)
    print("check_policy_2026_12_20 OK")


if __name__ == "__main__":
    main()
