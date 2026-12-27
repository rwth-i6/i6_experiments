"""Guard: an adapter runs at the LoRA scaling it was trained at, unless a strength is chosen (state review 2026-11-07,
#4).

Training writes the adapter's scaling into ``config.json`` beside it (``{"lora": {"scaling": s}}``); every inference
CLI took ``--lora_scaling`` with default 2.0 and no loader compared the two, so an arm trained at another scaling would
have been evaluated at 2.0 without a word (latent: every arm so far trains at 2.0). Now ``build.check_lora_scaling``
runs in both overlay paths (``build.overlay_state_dict``: base Moshi, PersonaPlex, MoshiRAG;
``LoraOverlay.load_overlay``: Haru, Lychee, BayLing): at the default 2.0 the scaling must equal the saved one, or
``--allow_scaling_override``; a non-default scaling is a chosen adapter strength and is only logged, so the
adapter-strength sweep (``track_persona_interp``: ``--lora_scaling 2.0 * alpha`` in its hashed argv) runs unchanged
without the flag.

On CPU, with the real ``apply_lora_to`` / ``MoshiFamilyModel.apply_overlay`` / ``LoraOverlay.load_overlay`` and the
real ``offline_cli`` parser:

  [1] overlay_state_dict: default vs saved 2.0 passes; default vs saved 1.0 raises (CAN FAIL: the old loader took it);
      the override passes it; a chosen 1.5 vs saved 2.0 passes; no ``config.json`` passes; a link to an adapter reads
      the ``config.json`` beside its target (``ResolveOverlayCheckpoint``), or beside the link when the target's records
      no scaling; a refused adapter leaves the model's weights untouched; ``apply_lora``'s override counts; a torn
      ``config.json`` is not checked (the adapter loads)
  [2] LoraOverlay.load_overlay: the same check before the adapter is built (raises / passes with the override)
  [3] the CLI: ``--allow_scaling_override`` reaches ``LoraConfig.scaling_override`` (default off)
  [4] the sweep: every alpha's scaling is non-default, so its jobs pass against the arm's saved 2.0 with no new flag
      (their argv and hashes unchanged); alpha 1 would be the trained scaling itself
  3 mutants caught at landing: no check (the old loaders), the override ignored, every mismatch refused (breaks
  the sweep)

Run from the setup root (seconds, CPU):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_lora_scaling.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
sys.path.insert(0, str(SETUP / "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

import safetensors.torch as st  # noqa: E402
import torch  # noqa: E402

from speech_llm.full_duplex.common import offline_cli  # noqa: E402
from speech_llm.full_duplex.common.moshi_lib import build  # noqa: E402
from speech_llm.full_duplex.common.duplex.lora_overlay import LoraOverlay  # noqa: E402


def _adapter(d: Path, saved: float | None, *, rank: int = 2) -> str:
    """An adapter of ``_model()`` at ``rank`` in ``d`` (+ ``config.json`` with ``saved``, None = no config)."""
    m = _model()
    build.apply_lora_to(m, build.LoraConfig(rank=rank, scaling=1.0))
    d.mkdir(parents=True, exist_ok=True)
    st.save_file({k: v.contiguous() for k, v in m.state_dict().items() if "lora_" in k}, str(d / "lora.safetensors"))
    if saved is not None:
        (d / "config.json").write_text(
            json.dumps({"lora": {"enable": True, "rank": rank, "scaling": saved}, "step": 1})
        )
    return str(d / "lora.safetensors")


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))


def _overlay(path: str, scaling: float, override: bool = False) -> None:
    """``MoshiFamilyModel.from_pretrained``'s LoRA + overlay steps on a toy LM."""
    lora = build.LoraConfig(rank=2, scaling=scaling, scaling_override=override)
    mf = build.MoshiFamilyModel(lm=_model(), mimi=None, text_tokenizer=None, lora=lora)
    mf.apply_lora(lora)
    mf.apply_overlay(path)


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError as e:
        assert "--allow_scaling_override" in str(e), e
        return True
    return False


class _Toy(LoraOverlay):
    LORA_FAMILY = "toy"

    def __init__(self):
        self.model = _model()

    def _lora_target(self, **placement):
        return self.model


def main():
    D = build.LORA_SCALING_DEFAULT
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        same, other, none = _adapter(t / "a", 2.0), _adapter(t / "b", 1.0), _adapter(t / "c", None)
        _overlay(same, D)
        assert _raises(lambda: _overlay(other, D)), "an adapter trained at 1.0 loaded at the default 2.0"
        _overlay(other, D, override=True)
        _overlay(same, 1.5)  # a chosen strength
        _overlay(none, D)
        link_dir = t / "resolved"
        link_dir.mkdir()
        os.symlink(other, link_dir / "lora.safetensors")
        assert _raises(lambda: _overlay(str(link_dir / "lora.safetensors"), D)), "a link's target config not read"
        # a target directory whose config.json records no scaling: the one beside the link counts
        tgt = Path(_adapter(t / "plain", None))
        (tgt.parent / "config.json").write_text(json.dumps({"family": "x"}))
        beside = t / "beside"
        beside.mkdir()
        os.symlink(tgt, beside / "lora.safetensors")
        (beside / "config.json").write_text(json.dumps({"lora": {"scaling": 1.0}}))
        assert _raises(lambda: _overlay(str(beside / "lora.safetensors"), D)), "the link's own config.json not read"
        # a refused adapter never lands: the model keeps its weights
        lora = build.LoraConfig(rank=2, scaling=D)
        mf = build.MoshiFamilyModel(lm=_model(), mimi=None, text_tokenizer=None, lora=lora)
        mf.apply_lora(lora)
        before = {k: v.clone() for k, v in mf.lm.state_dict().items()}
        assert _raises(lambda: mf.apply_overlay(other))
        assert all(torch.equal(before[k], v) for k, v in mf.lm.state_dict().items()), "a refused adapter was loaded"
        # the override given through apply_lora on a model built without a LoRA config
        mf2 = build.MoshiFamilyModel(lm=_model(), mimi=None, text_tokenizer=None)
        mf2.apply_lora(build.LoraConfig(rank=2, scaling=D, scaling_override=True))
        mf2.apply_overlay(other)
        # a torn config.json beside an adapter: not checked (logged), the adapter still loads
        torn = Path(_adapter(t / "torn", None))
        (torn.parent / "config.json").write_text('{"lora": {"scal')
        _overlay(str(torn), D)
        print("  ok   [1] overlay_state_dict: default vs saved 1.0 raises (CAN FAIL: the old loader), passes with the "
              "override; equal, chosen 1.5, no config.json pass; a link reads its target's config.json")  # fmt: skip

        _Toy().load_overlay(same, rank=2, scaling=D)
        assert _raises(lambda: _Toy().load_overlay(other, rank=2, scaling=D))
        _Toy().load_overlay(other, rank=2, scaling=D, scaling_override=True)
        print("  ok   [2] LoraOverlay.load_overlay: the same check (raises; passes with the override)")

    p = offline_cli.build_parser("t", default_repo="x", lora=True)
    base = ["--in_dir", "i", "--out_dir", "o", "--lora_rank", "2"]
    try:
        a0, a1 = p.parse_args(base), p.parse_args([*base, "--allow_scaling_override"])
    except SystemExit:  # a parser that needs other arguments: only the flag matters here
        a0, a1 = p.parse_known_args(base)[0], p.parse_known_args([*base, "--allow_scaling_override"])[0]
    assert a0.lora_scaling == D and not offline_cli.lora_config(a0).scaling_override
    assert offline_cli.lora_config(a1).scaling_override
    print("  ok   [3] --allow_scaling_override reaches LoraConfig.scaling_override (default off)")

    from speech_llm.full_duplex.sis_recipe.doriank.tracks.archive.persona import track_persona_interp as interp

    with tempfile.TemporaryDirectory() as t:
        trained = _adapter(Path(t) / "arm", interp.TRAIN_LORA_SCALING)
        for alpha in interp.INTERP_ALPHAS:
            s = interp.TRAIN_LORA_SCALING * alpha
            assert s != D, (alpha, s)
            _overlay(trained, s)
    print(
        f"  ok   [4] the adapter-strength sweep (alphas {interp.INTERP_ALPHAS}) loads at its chosen scalings, no flag"
    )
    print("check_lora_scaling: all passed")


if __name__ == "__main__":
    main()
