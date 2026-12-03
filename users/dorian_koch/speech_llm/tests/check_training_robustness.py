"""Guard: four training/data robustness fixes, each through the real function.

1. ``train_loop.prune_optimizer_state`` ranks only checkpoints that hold a sidecar: a newer weights-only checkpoint
   must not cost the only resumable sidecar.
2. ``personaplex.finetune_launcher._HeadsCheckpoints`` resumes after the FINAL save (``trained_heads.safetensors``,
   no step in the name) instead of asserting.
3. ``train_data_common.NoisePool`` stages two different pools whose dirs share a basename (every ``DnsNoisePool``
   output dir is ``pool``) into different node-local dirs.
4. ``personaplex.censor_words._save_rows`` refuses a shard whose code count overflows the int32 list offsets.

Run from the setup root, no GPU needed:
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_training_robustness.py
"""

import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from moshi_family import train_data_common as tdc  # noqa: E402
from moshi_family.personaplex import censor_words  # noqa: E402
from moshi_family.personaplex.finetune_launcher import _HeadsCheckpoints  # noqa: E402
from moshi_family.train_loop import TRAINER_STATE_NAME, prune_optimizer_state  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="check-training-robustness-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)  # also after a failed assertion


def quiet(_msg):
    pass


# 1. prune: step 100 complete, step 200 weights only (killed before its sidecar). keep_last=1 keeps step 100's.
root = TMP / "prune"
# step 300: a sidecar without weights (also not resumable).
for step, weights, sidecar in ((100, True, True), (200, True, False), (300, False, True)):
    d = root / "checkpoints" / f"checkpoint_{step:06d}" / "consolidated"
    d.mkdir(parents=True)
    if weights:
        (d / "lora.safetensors").write_bytes(b"w")
    if sidecar:
        (d / TRAINER_STATE_NAME).write_bytes(b"s")
prune_optimizer_state(root, keep_last=1, log=quiet)
assert (root / "checkpoints" / "checkpoint_000100" / "consolidated" / TRAINER_STATE_NAME).exists(), (
    "prune deleted the only resumable sidecar because a newer weights-only checkpoint ranked first"
)
print("[ok] prune_optimizer_state keeps the only sidecar when a newer checkpoint has none")


# 2. _HeadsCheckpoints: a run whose only save is the final one resumes from it.
class Heads(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = torch.nn.Parameter(torch.randn(3, 3), requires_grad=False)
        self.head = torch.nn.Parameter(torch.randn(3, 3))


torch.manual_seed(0)
core = Heads()
opt = torch.optim.AdamW([core.head], lr=1e-3)
core.head.grad = torch.ones_like(core.head)
opt.step()
out = TMP / "heads"
names = {"head"}
_HeadsCheckpoints(core=core, opt=opt, out_dir=out, trainable_names=names, log=quiet).save(7, final=True)
saved = core.head.detach().clone()
assert not (out / "consolidated" / "trained_heads.step7.safetensors").exists()
core2 = Heads()
opt2 = torch.optim.AdamW([core2.head], lr=1e-3)
step = _HeadsCheckpoints(core=core2, opt=opt2, out_dir=out, trainable_names=names, log=quiet).resume()
assert step == 7, step
assert torch.equal(core2.head.detach(), saved), "resume did not load the final save's weights"
# ...and a sidecar whose step does not match the final file still refuses (no silent wrong weights)
(out / "consolidated" / "config.json").write_text(json.dumps({"step": 6, "final": True, "trained_keys": 1}))
try:
    _HeadsCheckpoints(core=Heads(), opt=opt2, out_dir=out, trainable_names=names, log=quiet).resume()
except AssertionError:
    pass
else:
    raise AssertionError("resume accepted a final file saved at another step")
print("[ok] _HeadsCheckpoints resumes after the final save, and refuses a mismatched one")


# 3. NoisePool: two different pools, both in a dir named "pool", same file name and size, in one job.
def make_pool(parent: Path, value: int) -> str:
    import pyarrow as pa

    d = parent / "pool"
    d.mkdir(parents=True)
    audio = pa.array([np.full(8, value, np.int16).tolist()], pa.list_(pa.int16()))
    with pa.ipc.new_file(str(d / "part_000.arrow"), pa.schema([("audio", audio.type)])) as w:
        w.write_table(pa.table({"audio": audio}))
    (d / "meta.json").write_text(json.dumps({"sample_rate": 24000, "n_clips": 1}))
    return str(d)


scratch = TMP / "node_local"
scratch.mkdir()
tdc._node_local_scratch = lambda: str(scratch)
pool_a = tdc.NoisePool(make_pool(TMP / "job_a" / "output", 1000), 24000)
pool_b = tdc.NoisePool(make_pool(TMP / "job_b" / "output", -1000), 24000)
assert pool_a[0][0] > 0 and pool_b[0][0] < 0, (pool_a[0][0], pool_b[0][0])
assert len(list(scratch.iterdir())) == 2, sorted(p.name for p in scratch.iterdir())
# a valid POSIX path with a non-UTF-8 byte still gets a label
assert tdc.noise_stage_label(os.fsdecode(b"/x/\xff/pool")).startswith("noise_pool_pool_")
print("[ok] NoisePool stages two pools named 'pool' into two node-local dirs")


# 4. censor_words: past 2**31 codes the offsets must not wrap.
class Huge:
    def __len__(self):
        return 2**30


rows = {"codes": [Huge(), Huge(), Huge()], "row": [0, 1, 2], "side": ["a"] * 3, "n_codebooks": [8] * 3,
        "n_frames": [1] * 3, "alignments": [[]] * 3}  # fmt: skip
try:
    censor_words._save_rows(rows, str(TMP / "censor"))
except ValueError as e:
    assert "int32" in str(e), e
else:
    raise AssertionError("_save_rows accepted int32-overflowing offsets")
print("[ok] censor_words._save_rows refuses an int32 offset overflow")
print("[ok] all four")
