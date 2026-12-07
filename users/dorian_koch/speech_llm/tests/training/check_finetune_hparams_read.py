"""Guard: every hashed ``SpeechFinetune.hparams`` key is read by its adapter's renderer (or by the scheduler).

A key the renderer never reads still re-hashes the arm and configures nothing: "the knob that does nothing"
(``MOSHIRAG_LIB`` renders only ``loss_norm`` of the hparams ``train()`` emits; a base-Moshi arm ignores PersonaPlex-only
keys). RL has ``check_knobs_rendered`` for this; the SFT renderers had nothing. ``finetune.unread_hparams`` renders a
job's config with a dict that records reads. Checks:
  [1] the graph: no SpeechFinetune carries an unread key, except the arms already finished with one (``KNOWN``, frozen:
      never add to it; an arm there trained without that knob);
  [2] can fail: a base-Moshi arm with a PersonaPlex-only key is flagged; a key the renderer reads is not.
  [3] ``num_epochs`` sizes the run by ``adapter.batch_size``: it is refused where the rendered config trains another
      effective batch (a PersonaPlex LoRA arm: nominal 32, trains 1 x 4; base Moshi with grad_accum 8), accepted at
      base Moshi's default 1 x 16 = 16; the graph's ``num_epochs`` arms all build ([1] loads it). Can fail: without
      ``check_epoch_batch`` the PersonaPlex arm builds.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/training/check_finetune_hparams_read.py
"""

import logging
import os
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from sisyphus import tk  # noqa: E402
from sisyphus.loader import config_manager  # noqa: E402

from _guardlib import patched, raises  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import finetune  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.finetune import (  # noqa: E402
    MOSHI_LIB_ADAPTER,
    PERSONAPLEX_LIB_LORA_ADAPTER,
    SpeechFinetune,
    unread_hparams,
)

#: job id (Class.hash) -> its unread keys, when this guard was written. Frozen.
KNOWN: dict[str, tuple] = {}

print("[2] can fail")
data = tk.Path("/dev/null/hparams_read_guard", hash_overwrite="hparams_read_guard")
probe = SpeechFinetune(
    train_data=data, adapter=MOSHI_LIB_ADAPTER, venv_python_path=data, max_steps=10, lora_rank=128,
    hparams={"lr": 1e-6, "per_gpu_batch": 2, "swap_channels": True},
)  # fmt: skip
got = unread_hparams(probe, MOSHI_LIB_ADAPTER)
assert got == ["swap_channels"], got
print(f"  ok   a base-Moshi arm with a PersonaPlex-only key is flagged ({got}); lr and per_gpu_batch are read")

print("[3] num_epochs only where the config trains adapter.batch_size")


def epochs_arm(adapter, seed, hparams):
    return SpeechFinetune(train_data=data, adapter=adapter, venv_python_path=data, num_epochs=1, lora_rank=16,
                          seed=seed, hparams=hparams)  # fmt: skip


ppx = raises(lambda: epochs_arm(PERSONAPLEX_LIB_LORA_ADAPTER, 31, {}), ValueError, match="num_epochs")
accum = raises(lambda: epochs_arm(MOSHI_LIB_ADAPTER, 32, {"grad_accum": 8}), ValueError, match="num_epochs")
assert ppx and accum, (ppx, accum)
epochs_arm(MOSHI_LIB_ADAPTER, 33, {})  # 1 x 16 = MOSHI_LIB_ADAPTER.batch_size
with patched(finetune, "check_epoch_batch", lambda _job: None):
    epochs_arm(PERSONAPLEX_LIB_LORA_ADAPTER, 34, {})  # can fail: the old code sized it by 32
print(f"  ok   refused: PersonaPlex LoRA ({ppx}), base Moshi grad_accum 8; base Moshi 1 x 16 builds; can fail")

print("[1] the graph")
config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
bad, n, n_epochs, by_adapter = {}, 0, 0, {}
for j in tk.sis_graph.jobs():
    if not isinstance(j, SpeechFinetune):
        continue
    n += 1
    n_epochs += j.num_epochs is not None  # built, so check_epoch_batch passed
    keys = tuple(unread_hparams(j, j.adapter))
    if not keys:
        continue
    jid = f"{type(j).__name__}.{os.path.basename(j._sis_path()).split('.')[-1]}"
    by_adapter.setdefault(j.adapter.name, set()).update(keys)
    if KNOWN.get(jid) != keys:
        bad[jid] = (j.adapter.name, keys, j.get_aliases() if hasattr(j, "get_aliases") else None)
for name, keys in sorted(by_adapter.items()):
    print(f"  {name}: unread keys seen {sorted(keys)}")
for jid, (ad, keys, al) in sorted(bad.items()):
    print(f"  FAIL {jid} [{ad}] {list(keys)} {sorted(al or [])[:1]}")
if bad:
    raise SystemExit(
        f"check_finetune_hparams_read: {len(bad)} of {n} SpeechFinetune job(s) carry hparams no renderer reads"
    )
print(f"check_finetune_hparams_read: OK ({n} SpeechFinetune jobs, {n_epochs} sized by num_epochs, {len(KNOWN)} known)")
