"""Guard: an overlay checkpoint must resolve the layout its run ACTUALLY wrote.

The bug this exists for (2026-08-21). ``a11_full`` is a **full** finetune: its checkpoints hold
``consolidated/model.safetensors`` and nothing else. But ``resolve_lora`` hardcoded
``overlay_kind="lora"``, so ``attach_evals`` built a resolver that symlinked a ``lora.safetensors``
and a ``config.json`` the run never wrote.

``os.symlink`` creates a DANGLING link without complaining. So the resolver exited 0, Sisyphus
wrote its ``finished.tar.gz``, and the downstream ``SpeechInference`` was released -- where it died
with a bare::

    assert False, "Job isn't runnable, probably some inputs are not ready"

leaving an EMPTY ``error.run.1``, no ``log.run.1`` at all, and a SLURM state of ``COMPLETED`` in one
second. Nothing named the missing file or the job that wanted it, and because Sisyphus refuses to
run a graph containing errored jobs, the whole graph stalled for two weeks.

Two independent halves, because either alone is vacuous:
  * the resolver must REFUSE a target that does not exist (the silence is the bug, not the mismatch);
  * ``attach_evals`` must pass the run's real ``overlay_kind``, else the resolver is simply told to
    build the wrong thing correctly -- and the run's family's backend (MoshiRAG is "lora" too).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_overlay_resolution.py
"""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

from i6_experiments.users.dorian_koch.speech_llm.speech_inference import (  # noqa: E402
    ResolveOverlayCheckpoint,
)


class _Out:
    """Stand-in for a sisyphus output_path handle: all run() needs is .get()."""

    def __init__(self, p):
        self._p = str(p)

    def get(self):
        return self._p


def _run_resolver(run_dir: Path, overlay_kind: str, step: int, out: Path):
    """Drive the REAL ResolveOverlayCheckpoint.run() without constructing a Sisyphus job.

    Sisyphus's Job.__new__ intercepts construction (it is the unpickling hook), and the constructor
    calls self.output_path(), which needs a live graph. But run() only ever touches
    self.{run_dir,overlay_kind,step,out_weights,out_config,_link}, so we hand it a namespace with
    exactly those and call the real unbound method -- the code under test is the shipped run(), not
    a reimplementation of its rules.
    """
    weights_name = {"lora": "lora.safetensors", "full": "model.safetensors"}[overlay_kind]
    job = SimpleNamespace(
        run_dir=_Out(run_dir),
        overlay_kind=overlay_kind,
        step=step,
        out_weights=_Out(out / weights_name),
        out_config=_Out(out / "config.json") if overlay_kind == "lora" else None,
        # _link is a staticmethod, so this binds as a plain 2-arg function, exactly as run() calls it.
        _link=ResolveOverlayCheckpoint._link,
    )
    ResolveOverlayCheckpoint.run(job)


def _make_full_ft_checkpoint(root: Path, step: int) -> None:
    """A full finetune writes model.safetensors + trainer_state.pt. No config, no lora."""
    d = root / "checkpoints" / f"checkpoint_{step:06d}" / "consolidated"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"\0" * 16)
    (d / "trainer_state.pt").write_bytes(b"\0" * 16)


def check_wrong_kind_is_refused_not_dangled():
    """The exact a11_full failure: a full-FT checkpoint asked for the LoRA layout."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        run_dir = td / "run_dir"
        _make_full_ft_checkpoint(run_dir, 1250)
        out = td / "out"
        out.mkdir()
        try:
            _run_resolver(run_dir, "lora", 1250, out)
        except AssertionError as e:
            msg = str(e)
            assert "lora.safetensors" in msg or "config.json" in msg, msg
            assert "model.safetensors" in msg, (
                "the message must list what the checkpoint DOES hold -- that is the line that "
                f"turns this into a one-look diagnosis: {msg}"
            )
        else:
            # This is how it shipped: two dangling links and a successful exit.
            dangling = [p.name for p in out.iterdir() if p.is_symlink() and not p.exists()]
            raise SystemExit(
                f"FAIL: the resolver reported success with dangling symlinks {dangling}. "
                f"That silence is the bug -- it releases a downstream job that then fails with "
                f"no mention of this path."
            )
    print("PASS  a wrong overlay_kind is refused here, not left to dangle into a downstream job")


def check_right_kind_still_resolves():
    """Non-vacuity: the guard above must be rejecting the MISMATCH, not the resolver as such."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        run_dir = td / "run_dir"
        _make_full_ft_checkpoint(run_dir, 1250)
        out = td / "out"
        out.mkdir()
        _run_resolver(run_dir, "full", 1250, out)
        link = out / "model.safetensors"
        assert link.is_symlink(), "the resolver must produce a symlink"
        assert link.exists(), "...and it must not dangle"
        assert not (out / "config.json").exists(), (
            "a full finetune has no LoRA config; emitting one would put a file in the output that "
            "the offline driver would then try to parse"
        )
    print("PASS  the matching overlay_kind resolves to a live model.safetensors and no config")


def check_attach_evals_passes_the_runs_kind():
    """The resolver being right is useless if the caller keeps telling it 'lora'.

    That is precisely the original defect: `attach_evals` DID pass `lora_rank=None` to the backend
    spec (so the driver would not wrap LoRA), but the checkpoint resolver was still built with the
    hardcoded LoRA layout. Half-threaded is what made it look handled.

    Drives the real ``attach_evals`` per family, with ``attach_knowledge_evals`` captured: an overlay kind alone does
    not name the model, so MoshiRAG ("lora") went through the base-Moshi backend before the per-family dispatch
    (fixed 2026-12-23), and PersonaPlex heads have their own layout.
    """
    from speech_llm.full_duplex.sis_recipe.doriank import runs
    from i6_experiments.users.dorian_koch.speech_llm.lib import finetune_adapters as fa

    seen = {}
    real, runs.attach_knowledge_evals = runs.attach_knowledge_evals, lambda **kw: seen.update(kw) or {}
    try:

        def attach(adapter, rank=128, **caller):
            seen.clear()
            job = SimpleNamespace(adapter=adapter, out_rundir=f"run_dir_of_{adapter.name}", hparams={})
            runs.attach_evals(runs.FinetuneRun(tag="t", job=job, policy=runs.POLICY_LATEST, max_steps=1000,
                                               lora_rank=rank, eval_steps=(1000,)), **caller)  # fmt: skip
            return dict(seen)

        for adapter, backend, args in (
            (fa.MOSHI_LIB_ADAPTER, "moshi_family", ("--lora_rank", "128")),
            (fa.MOSHI_LIB_FULL_ADAPTER, "moshi_family", ()),
            (fa.PERSONAPLEX_LIB_LORA_ADAPTER, "personaplex_family", ("--lora_rank", "128")),
            (fa.PERSONAPLEX_LIB_FULL_ADAPTER, "personaplex_family", ()),
        ):
            kw = attach(adapter)
            name = adapter.name
            assert kw["moshi_checkpoint"] == f"run_dir_of_{name}", f"{name}: {kw}"
            assert kw["moshi_overlay_kind"] == adapter.overlay_kind, (
                f"{name}: knowledge_kwargs must pass the run's own overlay_kind, not rely on resolve_lora's default"
            )
            spec = kw["speech_backend"]
            assert spec.name.startswith(backend), f"{name}: evaluated through {spec.name!r}, its family is {backend!r}"
            has = " ".join(args) in " ".join(map(str, spec.offline_extra_args or ()))
            assert has if args else "--lora_rank" not in map(str, spec.offline_extra_args or ()), (
                f"{name}: the backend-spec half (LoRA rank {args or 'none'}) must stay too -- both are needed and "
                f"they are read by different jobs; got {spec.offline_extra_args}"
            )
        assert attach(fa.PERSONAPLEX_LIB_FULL_ADAPTER).get("code_version") == 2, "a PersonaPlex full FT re-embeds"
        assert attach(fa.MOSHI_LIB_FULL_ADAPTER)["code_version"] == 1, "a Moshi eval keeps the default code_version"
        for adapter in (fa.MOSHI_LIB_ADAPTER, fa.PERSONAPLEX_LIB_FULL_ADAPTER):  # a caller's explicit value wins
            assert attach(adapter, code_version=3)["code_version"] == 3, f"{adapter.name}: caller code_version lost"
        assert attach(fa.PERSONAPLEX_LIB_LORA_ADAPTER)["code_version"] == 1, "a PersonaPlex LoRA eval keeps the default"

        heads = attach(fa.PERSONAPLEX_LIB_ADAPTER)
        assert heads.get("pplex_checkpoint") == "run_dir_of_personaplex_lib" and "moshi_checkpoint" not in heads, heads
        assert heads["speech_backend"].name.startswith("personaplex_family"), heads

        for adapter in (fa.MOSHIRAG_LIB_ADAPTER, fa.HARU_LIB_ADAPTER):
            try:
                kw = attach(adapter)
            except AssertionError as e:
                assert adapter.name in str(e), e
            else:
                raise AssertionError(f"{adapter.name}: attach_evals wired it through {kw['speech_backend'].name!r}")
    finally:
        runs.attach_knowledge_evals = real

    # ...and resolve_lora must actually honour it rather than accept and ignore the argument.
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import resolve_lora

    import inspect

    sig = inspect.signature(resolve_lora)
    assert "overlay_kind" in sig.parameters, "resolve_lora must take an overlay_kind"
    assert sig.parameters["overlay_kind"].default == "lora", (
        "the default must stay 'lora' so every existing LoRA arm's ResolveOverlayCheckpoint hash "
        "is unchanged -- a re-hash here would orphan every benchmarked eval we already have"
    )
    print("PASS  attach_evals passes each family's checkpoint, overlay_kind and backend; unwired families raise")


def check_graph_resolvers_match_their_runs():
    """Every resolver in the graph resolves the layout its run writes (a benchmark copy that drops
    ``moshi_overlay_kind`` builds a LoRA resolver on a full finetune)."""
    import logging

    logging.disable(logging.WARNING)
    from sisyphus import tk
    from sisyphus.loader import config_manager

    os.chdir(SETUP)
    config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    n, bad = 0, []
    for j in tk.sis_graph.jobs():
        if not isinstance(j, ResolveOverlayCheckpoint):
            continue
        run = getattr(j.run_dir, "creator", None)
        kind = getattr(getattr(run, "adapter", None), "overlay_kind", None)
        # the lora/full mix-up only: Audex and PersonaPlex resolvers have their own layouts by design
        if kind not in ("lora", "full") or j.overlay_kind not in ("lora", "full"):
            continue
        n += 1
        if kind != j.overlay_kind:
            bad.append(f"{j._sis_id()}: resolves {j.overlay_kind!r}, its run writes {kind!r}")
    assert n > 10, f"only {n} resolvers with a known run layout: the graph scan is not seeing them"
    assert not bad, "\n".join(bad)
    print(f"PASS  all {n} graph resolvers match their run's overlay_kind")


if __name__ == "__main__":
    check_graph_resolvers_match_their_runs()
    check_wrong_kind_is_refused_not_dangled()
    check_right_kind_still_resolves()
    check_attach_evals_passes_the_runs_kind()
    print("ALL PASS")
