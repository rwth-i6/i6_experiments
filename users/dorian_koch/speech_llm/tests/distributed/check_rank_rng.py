"""Guard: per-rank torch RNG in the finetune core (``rank_rng``; state review 2026-11-07, #19).

``finetune_core.init_distributed`` seeds torch with ``seed`` on every rank, so every DDP / FSDP rank drew the same
global-RNG samples: base Moshi's audio-token corruption (``corrupt_audio_tokens``) put the same mask on every GPU's
batch. With the launcher key ``rank_rng`` (base Moshi from ``POLICY_2026_12_05``, ``policies.RULE_RANK_RNG``)
``run_finetune`` reseeds each rank r > 0 from (seed, r, start step) after the model, optimizer and resume
(``finetune_core.seed_rank_rng``); rank 0 keeps its stream, so a one-GPU run is unchanged.

  [1] the real ``run_finetune`` with a fake adapter whose ``loss_step`` calls the real ``corrupt_audio_tokens``, run as
      rank 0 and rank 1 (``RANK``; one process each, no group): with the key the two ranks' masks differ, without it
      they are identical (CAN FAIL: the behaviour before), and rank 0's masks are the same with and without the key
  [2] a resume: rank 1 at start step 40 draws other masks than at step 0 (a resumed rank does not replay its
      first steps), rank 0 continues the sidecar's stream either way
  [3] base Moshi's ``read_knobs`` reads ``rank_rng`` (absent = off); ``launcher_fix_hparams`` adds it for base Moshi
      from ``POLICY_2026_12_05`` only (``{}`` change for every earlier epoch and other family); the base-Moshi
      renderer takes the key and renders ``rank_rng: true`` only when set
  4 mutants caught at landing: the key ignored (the old core), rank 0 reseeded too, ``seed + rank`` (moves rank 0),
  the start step left out of the seed

Run from the setup root (seconds, CPU):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/distributed/check_rank_rng.py
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
sys.path.insert(0, str(SETUP / "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

import tempfile  # noqa: E402

import torch  # noqa: E402

from speech_llm.full_duplex.moshi_family.training import finetune_core, train_loop  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.train_data_common import corrupt_audio_tokens  # noqa: E402

SEED, STEPS = 7, 3


class _Adapter(finetune_core.TrainAdapter):
    """No model: one trainable scalar; ``loss_step`` corrupts a fixed code batch as base Moshi's does."""

    tag = "rank-rng"

    def __init__(self, knobs, start_step: int, masks: list, own_rng: bool = False):
        super().__init__(knobs)
        self.start_step, self.masks, self.own_rng = start_step, masks, own_rng
        self.w = torch.nn.Parameter(torch.zeros(1))

    def load_model(self, dist, log):
        torch.nn.Linear(4, 4)  # a model build draws from the global RNG too (before the reseed: same on every rank)

    def trainable(self, dist, log):
        return finetune_core.Trainables(params=[self.w], groups=[self.w], base_lrs=[0.1], group_names=("w",), lr=0.1)

    def checkpoints(self, dist, optimizer, log):
        ck = SimpleNamespace(save=lambda step, final=False: None)

        def resume():
            if self.start_step and self.own_rng:  # ShardedFullCheckpoints: this rank's own saved stream
                torch.manual_seed(1234 + dist.rank)
                ck.rank_rng_restored = True
            elif self.start_step:  # a resumed sidecar restores rank 0's torch stream on every rank (train_loop)
                torch.manual_seed(1234)
            return self.start_step

        ck.resume = resume
        return ck

    def make_loader(self, skip_batches):
        return iter([torch.zeros(1, 17, 25, dtype=torch.long)] * STEPS)

    def loss_step(self, codes):
        out = corrupt_audio_tokens(codes, 0.3, cardinality=2048)
        self.masks.append((out != codes).flatten().tolist())
        return (self.w * 0).sum()

    def train_config(self):
        return None


def _masks(rank: int, rank_rng: bool, start_step: int = 0, own_rng: bool = False) -> list:
    masks: list = []
    knobs = SimpleNamespace(out_dir=tempfile.mkdtemp(), seed=SEED, grad_accum=1, resume_data_position=False,
                            **({"rank_rng": True} if rank_rng else {}))  # fmt: skip

    def fake_run_training(*, batch_iter, loss_step, **_):  # the micro-batches run_training would draw
        for b in batch_iter:
            loss_step(b)

    env = {"RANK": str(rank), "WORLD_SIZE": "1", "LOCAL_RANK": "0"}
    saved_env = {k: os.environ.get(k) for k in env}
    saved = train_loop.run_training, torch.cuda.set_device
    os.environ.update(env)
    train_loop.run_training, torch.cuda.set_device = fake_run_training, (lambda *_: None)
    try:
        finetune_core.run_finetune(_Adapter(knobs, start_step, masks, own_rng), {})
    finally:
        train_loop.run_training, torch.cuda.set_device = saved
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v
    assert len(masks) == STEPS and any(map(any, masks)), masks
    return masks


def main():
    on = {r: _masks(r, True) for r in (0, 1, 2)}
    off = {r: _masks(r, False) for r in (0, 1)}
    assert off[0] == off[1], "without rank_rng the ranks should draw alike (the behaviour of every run before)"
    assert on[0] != on[1] and on[1] != on[2] and on[0] != on[2], "rank_rng: the ranks drew the same masks"
    assert on[0] == off[0], "rank_rng changed rank 0's draws (a one-GPU run must stay as it was)"
    print("  ok   [1] rank_rng: ranks 0, 1, 2 draw different corruption masks; without it ranks 0 and 1 draw the same "
          "(CAN FAIL: the old behaviour); rank 0 unchanged")  # fmt: skip
    res1, res0 = _masks(1, True, start_step=40), _masks(0, True, start_step=40)
    assert res1 != on[1] and res1 != res0, "a resumed rank 1 replays its first steps or rank 0's stream"
    assert res0 == _masks(0, False, start_step=40), "rank_rng moved rank 0's resumed stream"
    assert _masks(1, True, 40, own_rng=True) == _masks(1, False, 40, own_rng=True), (
        "a rank's own saved stream clobbered"
    )
    print("  ok   [2] resume: rank 1 reseeded per start step, rank 0 continues the sidecar's stream; a rank that "
          "resumed "
          "its own saved stream (sharded layout) keeps it")  # fmt: skip

    from i6_experiments.users.dorian_koch.speech_llm import finetune
    from speech_llm.full_duplex.internal_models.moshi.finetune_launcher import _read_schedule_knobs
    from speech_llm.full_duplex.sis_recipe.doriank import policies as P

    assert _read_schedule_knobs({}, False)["rank_rng"] is False
    assert _read_schedule_knobs({"rank_rng": True}, False)["rank_rng"] is True
    for pol in sorted(P.KNOWN_POLICIES):
        for fam in ("moshi_lib", "moshi_lib_full", "personaplex_lib_lora", "moshirag_lib"):
            try:
                hp = P.launcher_fix_hparams(pol, fam)
            except KeyError:  # a family with no preset at this epoch: never base Moshi from the launcher-fix epoch on
                assert fam not in ("moshi_lib", "moshi_lib_full") or pol < P.RULE_LAUNCHER_FIXES, (pol, fam)
                continue
            want = pol >= P.POLICY_2026_12_05 and fam in ("moshi_lib", "moshi_lib_full")
            assert ("rank_rng" in hp) is want, (pol, fam, hp)
    sup = ("rank_rng",)
    assert finetune.render_launcher_fix_keys({}, sup, who="t") == ""
    assert finetune.render_launcher_fix_keys({"rank_rng": True}, sup, who="t").strip() == "rank_rng: true"
    src = (Path(finetune.__file__).parent / "lib" / "finetune_adapters.py").read_text()
    body = src[src.index("def _render_moshi_lib_config") :].split("\ndef ", 1)[0]
    assert '"rank_rng"' in body, "the base-Moshi renderer does not take rank_rng"
    print("  ok   [3] base-Moshi read_knobs reads rank_rng; launcher_fix_hparams adds it for base Moshi from "
          "POLICY_2026_12_05 only; rendered only when set")  # fmt: skip
    print("check_rank_rng: all passed")


if __name__ == "__main__":
    main()
