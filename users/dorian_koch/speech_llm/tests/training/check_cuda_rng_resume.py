"""Guard: a resume on another number of visible GPUs than the saving run does not crash.

``restore_trainer_state`` called ``torch.cuda.set_rng_state_all`` with every saved per-device state; a run saved on 2
devices and resumed on 1 died with ``IndexError: tuple index out of range``. All resume paths now go through
``train_loop.restore_cuda_rng`` (first ``min(saved, visible)`` states, a warning when the counts differ). CPU-only: the
CUDA RNG functions are replaced by recorders that fail like the real ones on a missing device.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/training/check_cuda_rng_resume.py
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from _guardlib import patched, source_mutant

from moshi_family.training import finetune_core, train_loop

SAVED = [torch.tensor([1, 2], dtype=torch.uint8), torch.tensor([3, 4], dtype=torch.uint8)]
calls: list = []
visible = [2]


def fake_set(state, device=None):
    if device >= visible[0]:
        raise IndexError("tuple index out of range")
    calls.append((device, state.clone()))


def fake_set_all(states):  # the old call: indexes every saved state against the visible devices
    for i, s in enumerate(states):
        fake_set(s, i)


cuda = torch.cuda
env = [
    patched(cuda, "is_available", lambda: True),
    patched(cuda, "device_count", lambda: visible[0]),
    patched(cuda, "get_rng_state_all", lambda: list(SAVED)),
    patched(cuda, "set_rng_state", fake_set),
    patched(cuda, "set_rng_state_all", fake_set_all),
]


def restore(visible_n, fn):
    """Run ``fn`` with ``visible_n`` devices: (restored (device, state) list, warnings)."""
    visible[0] = visible_n
    calls.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return list(calls), [str(x.message) for x in w if "CUDA RNG" in str(x.message)]


def main():
    tmp_ctx = tempfile.TemporaryDirectory(prefix="cuda-rng-")  # removed when main() returns
    tmp = Path(tmp_ctx.name)
    path = train_loop.save_trainer_state(tmp, step=5, optimizer=opt)  # the saving run saw 2 devices
    assert len(torch.load(path, weights_only=False)["cuda_rng"]) == 2

    def real():
        train_loop.restore_trainer_state(path, optimizer=opt)

    got, warns = restore(1, real)
    assert [d for d, _ in got] == [0] and torch.equal(got[0][1], SAVED[0]), got
    assert len(warns) == 1 and "2" in warns[0] and "1" in warns[0], warns
    print("[ok] saved on 2 devices, resumed on 1: no crash, one warning, state 0 restored on device 0")

    got, warns = restore(2, real)
    assert [d for d, _ in got] == [0, 1] and all(torch.equal(s, SAVED[d]) for d, s in got) and not warns, (got, warns)
    print("[ok] equal counts: every state restored, no warning")

    got, warns = restore(3, real)
    assert [d for d, _ in got] == [0, 1] and len(warns) == 1, (got, warns)
    print("[ok] more visible devices than saved: the saved ones restored, warning")

    # the other resume paths share the helper
    got, warns = restore(1, lambda: finetune_core._set_rng_state({"torch": torch.get_rng_state(), "cuda": list(SAVED)}))
    assert [d for d, _ in got] == [0] and len(warns) == 1, (got, warns)
    print("[ok] finetune_core._set_rng_state: same behaviour")
    root = Path(train_loop.__file__).parents[1]
    left = [p.name for p in root.rglob("*.py") if "set_rng_state_all(" in p.read_text()]
    assert left == [], left
    print("[ok] no resume path in moshi_family calls set_rng_state_all any more")

    # can-fail: the old call inside restore_trainer_state crashes the 1-device resume
    with source_mutant(
        train_loop,
        "restore_trainer_state",
        'restore_cuda_rng(state["cuda_rng"])',
        'torch.cuda.set_rng_state_all(state["cuda_rng"])',
    ):
        try:
            restore(1, real)
        except IndexError:
            print("[ok] mutant (old set_rng_state_all call) fails with IndexError on the 1-device resume")
        else:
            raise SystemExit("FAIL: the guard did not catch the old call")
    print("\nCUDA RNG restore tolerates a different visible-device count")


model = torch.nn.Linear(2, 2)  # a real step before CUDA is faked: the optimizer's own CUDA health check needs a driver
opt = torch.optim.AdamW(model.parameters())
model(torch.randn(1, 2)).sum().backward()
opt.step()
for e in env:
    e.__enter__()
main()
