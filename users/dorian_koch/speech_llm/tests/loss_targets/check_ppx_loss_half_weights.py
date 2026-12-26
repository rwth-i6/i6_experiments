"""Guard: PersonaPlex ``text_loss_weight`` / ``audio_loss_weight`` (each half's factor in the training objective; the
text-only / audio-only English-SFT arms, 2026-12-23) reach the gradient, and an arm without them is unchanged.

Driven through the real callers: an arm's hparams -> ``finetune_adapters._render_personaplex_lora_config`` (the YAML)
-> ``finetune_core.load_config`` + the launcher's ``train_loader_args`` / ``read_knobs`` -> the launcher's
``_make_loss_step`` on a tiny random PersonaPlex ``LMModel`` (real class) -> ``backward``.

  1. RENDER: a set key renders; with neither set the config is byte-identical to one rendered without the keys.
  2. READ: the launcher's knobs carry the rendered values; absent = 1.0.
  3. DEFAULT: the objective is text_loss + audio_loss (the old objective) and both heads get gradient.
  4. TEXT ONLY (audio 0): the objective is text_loss alone; the depformer gets no gradient, the text head does; the
     reported audio_loss stays unscaled (= the default's).
  5. AUDIO ONLY (text 0): the objective is audio_loss alone; the text head gets no gradient, the depformer does.
  CAN FAIL: ``--mutant read`` (the launcher ignores the keys) and ``--mutant render`` (the renderer drops them) must
  FAIL 2, 4 and 5.

CPU, < 1 min::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loss_targets/check_ppx_loss_half_weights.py \
        [--mutant read|render]'
"""

import argparse
import contextlib
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
for _p in (SETUP / "recipe", SETUP / "recipe" / "sisyphus", SETUP / "recipe" / "speech_llm" / "full_duplex"):
    sys.path.insert(0, str(_p))
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))  # the tests/ root: _guardlib, _tiny_ppx
os.environ.setdefault("CUDA_HOME", "/usr")  # settings.py refuses an unset one

import torch  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.lib import finetune_adapters  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex import finetune_launcher  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.finetune_core import load_config  # noqa: E402

from _guardlib import source_mutant  # noqa: E402
from _tiny_ppx import tiny_lm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mutant", choices=["read", "render"])
args = ap.parse_args()

B, T, DEP_Q = 2, 16, 16
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def render(hp: dict) -> str:
    """The real renderer on a stand-in job (only the attributes it reads)."""
    job = SimpleNamespace(hparams={"emit_epad": True, "text_epad_weight": 1.0, **hp}, train_data=tk.Path("/x/train"),
                          out_rundir=tk.Path("/x/run_dir"), duration_sec=60, lora_rank=4, seed=0,
                          eval_data=None)  # fmt: skip
    return finetune_adapters._render_personaplex_lora_config(job, 8, 10, hf_repo_id="nvidia/personaplex-7b-v1")


def knobs_of(yaml_text: str) -> SimpleNamespace:
    """The launcher's own config read of ``yaml_text``."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "config.yaml"
        path.write_text(yaml_text)
        cfg = load_config([None, str(path)])
    la = finetune_launcher.train_loader_args(cfg)
    return finetune_launcher.read_knobs(cfg, la)


g = torch.Generator().manual_seed(1)
CODES = torch.randint(0, 50, (B, 17, T), generator=g)
CODES[:, 0] = torch.randint(0, 100, (B, T), generator=g)
LOSS_MASK = torch.ones(B, T, dtype=torch.bool)


def step(knobs: SimpleNamespace) -> tuple[float, dict, float, float]:
    """The launcher's loss step on the tiny model -> (objective, components, |grad| text head, |grad| depformer)."""
    lm = tiny_lm()
    kw = {**vars(knobs), "model": finetune_launcher._ForwardTrain(lm), "core": lm, "device": "cpu", "dep_q": DEP_Q,
          "user_head": None, "user_capture": None, "stream": None, "ut_state": {"calls": 0}, "distill": None,
          "log": print}  # fmt: skip
    loss, comps = finetune_launcher._make_loss_step(**kw)((CODES, LOSS_MASK))
    loss.backward()

    def norm(prefixes) -> float:
        grads = [p.grad for n, p in lm.named_parameters() if n.startswith(prefixes) and p.grad is not None]
        return float(sum(gr.float().abs().sum() for gr in grads)) if grads else 0.0

    return loss.item(), comps, norm(("text_linear",)), norm(("depformer", "linears"))


def main() -> int:
    mutant = contextlib.nullcontext()
    if args.mutant == "read":  # the launcher reads both keys but keeps 1.0
        mutant = source_mutant(
            finetune_launcher,
            "_read_train_knobs",
            "audio_loss_weight = 1.0 if audio_loss_weight is None else float(audio_loss_weight)",
            "audio_loss_weight, text_loss_weight = 1.0, 1.0",
        )
    elif args.mutant == "render":
        mutant = source_mutant(
            finetune_adapters, "_ppx_loss_weight_yaml", 'out = f"{key}: {_yaml_float(hp[key])}\\n" + out', "pass"
        )
    with mutant:
        base_yaml = render({})
        cfgs = {"default": base_yaml, "text only": render({"audio_loss_weight": 0.0}),
                "audio only": render({"text_loss_weight": 0.0})}  # fmt: skip
        knobs = {k: knobs_of(v) for k, v in cfgs.items()}
    check("loss_weight" not in base_yaml, "1. neither key set: neither rendered (byte-identical config)")
    check("audio_loss_weight: 0.0" in cfgs["text only"] and "text_loss_weight: 0.0" in cfgs["audio only"],
          "1. a set key renders")  # fmt: skip
    got = {k: (n.text_loss_weight, n.audio_loss_weight) for k, n in knobs.items()}
    check(got == {"default": (1.0, 1.0), "text only": (1.0, 0.0), "audio only": (0.0, 1.0)},
          f"2. the launcher reads them (text, audio): {got}")  # fmt: skip
    res = {k: step(n) for k, n in knobs.items()}
    loss, c, g_text, g_dep = res["default"]
    t0, a0 = float(c["text_loss"]), float(c["audio_loss"])
    check(t0 > 0.5 and a0 > 0.5, f"3. both halves non-trivial (text {t0:.3f}, audio {a0:.3f})")
    check(abs(loss - (t0 + a0)) < 1e-4 * loss and g_text > 0 and g_dep > 0,
          f"3. default objective = text + audio ({loss:.5f} vs {t0 + a0:.5f}), both heads get gradient")  # fmt: skip
    loss, c, g_text, g_dep = res["text only"]
    check(abs(loss - float(c["text_loss"])) < 1e-6 * loss and g_dep == 0.0 and g_text > 0,
          f"4. text only: objective = text_loss ({loss:.5f}), depformer |grad| {g_dep:.2e}, "
          f"text head {g_text:.2e}")  # fmt: skip
    check(abs(float(c["audio_loss"]) - a0) < 1e-6 * a0, "4. text only: audio_loss reported unscaled")
    loss, c, g_text, g_dep = res["audio only"]
    check(abs(loss - float(c["audio_loss"])) < 1e-6 * loss and g_text == 0.0 and g_dep > 0,
          f"5. audio only: objective = audio_loss ({loss:.5f}), text head |grad| {g_text:.2e}, "
          f"depformer {g_dep:.2e}")  # fmt: skip
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
