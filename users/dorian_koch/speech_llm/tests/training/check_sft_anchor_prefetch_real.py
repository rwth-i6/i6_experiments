"""Guard: the SFT anchor's stored-codes loader (``rl.sft_anchor.SftAnchorRt``: CPU tokenizer, one batch prefetched on a
thread) yields exactly the batches of the serial loader with the tokenizer on the GPU (the path every run before it
took, and the one a waveform corpus still takes), on a REAL stored-codes corpus: MT v9's English SFT anchor data
(``output/rl_v2/anchor_data/sft_en_codes``, ``SftDialogueCodes``), with the anchor's loss settings
(``track_rl_v2.SFT_ANCHOR_LOSS_0929``), stored user augmentation and ``item_rng="per_item_rank"``.

  [a] Fresh start: the first 4 batches (4 windows each) equal, tensor for tensor (values and dtypes; the prefetched
      ones on the CPU, the serial ones on the GPU), the prefetched loader a ``PrefetchIterator`` on a CPU tokenizer, the
      serial one a plain generator on a ``cuda`` tokenizer.
  [b] Resume (``start_step=2``, as ``RLTrainer`` resumes the anchor): the prefetched loader's first 2 batches equal the
      serial loader's batches 2 and 3.
  --mutant NAME: ``gpu_tok`` (the prefetched loader's tokenizer back on the GPU: [a]), ``no_skip`` (the resume's
  ``skip_batches`` dropped: [b]). The guard must FAIL.

GPU test node, ~2 min, from the setup root:
    ./hpc-run.py python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --testnode \\
        --only check_sft_anchor_prefetch_real
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "sisyphus"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _guardlib

import torch  # noqa: E402

from _guardlib import patched, source_mutant  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.eval import heldout_loss as hl  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.sft_anchor import SftAnchorRt  # noqa: E402
from speech_llm.full_duplex.moshi_family.training import train_data_common as tdc  # noqa: E402

if TYPE_CHECKING:
    from speech_llm.full_duplex.common.rl_spec.components import SftAnchor

assert torch.cuda.is_available(), "check_sft_anchor_prefetch_real needs a GPU"
DATA = Path("output/rl_v2/anchor_data/sft_en_codes")  # MT v9's English SFT anchor corpus (the recipe's output alias)
N = 4  # batches compared


def spec() -> SftAnchor:
    import importlib

    importlib.import_module("sisyphus.job")  # sisyphus before the recipe
    from speech_llm.full_duplex.common.rl_spec.components import SftAnchor
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl.track_rl_v2 import SFT_ANCHOR_LOSS_0929

    return SftAnchor(name="sft_en", data=str(DATA), weight=1.0, loss=SFT_ANCHOR_LOSS_0929, swap_channels=False,
                     batch=4, micro_batch=2, seed=1, item_rng="per_item_rank")  # fmt: skip


#: --mutant NAME -> the ``SftAnchorRt.__init__`` edit, applied to the prefetched loaders only (the serial reference
#: is already a source mutant of it; the two edits would not compose)
MUTANTS = {"gpu_tok": ('"cpu" if codes else ctx.device', "ctx.device"),
           "no_skip": ("skip_batches=start_step,", "skip_batches=0,")}  # fmt: skip


def loader(
    sp: SftAnchor, *, serial: bool, start_step: int = 0, mutant: str | None = None
) -> tuple[Iterator[tuple], list[str]]:
    """``SftAnchorRt``'s loader as built for ``sp`` -> (loader, tokenizer devices); ``serial``: as for a waveform corpus
    (tokenizer on ``ctx.device``, no prefetch: the path before the CPU prefetch)."""
    devs: list[str] = []
    orig_tok = hl.make_tokenizer

    def make_tokenizer(settings, device):
        devs.append(str(device))
        return orig_tok(settings, device)

    with contextlib.ExitStack() as st:
        st.enter_context(patched(hl, "make_tokenizer", make_tokenizer))
        st.enter_context(patched(hl, "make_loss_step", lambda *_a, **_k: None))  # the loss is not under test
        if serial:  # the waveform branch: only the anchor's own choice, the reader still sees a codes corpus
            choice = "codes = is_codes_table(read_arrow_table(str(spec.data)))"
            st.enter_context(source_mutant(SftAnchorRt, "__init__", choice, "codes = False"))
        elif mutant:
            st.enter_context(source_mutant(SftAnchorRt, "__init__", *MUTANTS[mutant]))
        ctx = SimpleNamespace(device="cuda:0", out_dir=Path(tempfile.mkdtemp(prefix="sftpf_")), log=print)
        rt = SftAnchorRt(sp, ctx, lm=SimpleNamespace(dep_q=16), start_step=start_step)
    return rt.loader, devs


def take(it: Iterator[tuple], n: int) -> list[tuple]:
    out = [next(it) for _ in range(n)]
    if hasattr(it, "close"):
        it.close()
    return out


def same(a: list[tuple], b: list[tuple], what: str) -> None:
    assert len(a) == len(b), (what, len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        assert len(x) == len(y), f"{what}: batch {i} has {len(x)} vs {len(y)} parts"
        for j, (u, v) in enumerate(zip(x, y)):
            if torch.is_tensor(u):
                assert u.dtype == v.dtype and u.shape == v.shape, (
                    f"{what}: batch {i} part {j}: {u.dtype} {u.shape} vs {v.dtype} {v.shape}"
                )
                assert torch.equal(u.cpu(), v.cpu()), (
                    f"{what}: batch {i} part {j}: {int((u.cpu() != v.cpu()).sum())} entries differ"
                )
            else:
                assert u == v, f"{what}: batch {i} part {j} differs"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=sorted(MUTANTS))
    args = p.parse_args()
    sp = spec()
    assert tdc.is_codes_table(tdc.read_arrow_table(str(DATA))), f"{DATA}: not a stored-codes corpus"
    if args.mutant:
        print(f"MUTANT {args.mutant}: the guard must fail")
    ref_it, ref_devs = loader(sp, serial=True)
    ref = take(ref_it, N)
    assert ref_devs == ["cuda:0"] and type(ref_it).__name__ != "PrefetchIterator", (ref_devs, type(ref_it))
    new_it, new_devs = loader(sp, serial=False, mutant=args.mutant)
    assert type(new_it).__name__ == "PrefetchIterator", type(new_it)
    assert new_devs == ["cpu"], f"prefetched loader's tokenizer on {new_devs}, expected cpu"
    same(take(new_it, N), ref, "[a] fresh")
    shapes = [tuple(t.shape) for t in ref[0] if torch.is_tensor(t)]
    print(f"[a] {N} batches (parts {shapes}): prefetched on the CPU tokenizer == serial on the GPU tokenizer")
    res_it, _ = loader(sp, serial=False, start_step=2, mutant=args.mutant)
    same(take(res_it, N - 2), ref[2:], "[b] resume")
    print(f"[b] resumed at step 2: prefetched batches == serial batches 2..{N - 1}")
    print("PASS")


if __name__ == "__main__":
    main()
