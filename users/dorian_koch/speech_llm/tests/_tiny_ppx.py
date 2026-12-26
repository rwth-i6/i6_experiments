"""The tiny random PersonaPlex ``LMModel`` the model_parity guards share, and the patch that makes the launcher's
``_load_model`` / ``load_policy`` build it in place of the released checkpoint. A guard imports it with
``from _tiny_ppx import install_tiny_loaders, tiny_lm`` once ``tests/`` and ``full_duplex/`` are on ``sys.path``."""

from __future__ import annotations


def tiny_lm():
    """A real ``LMModel`` (4 layers, dim 64, 16 depformer codebooks), CPU fp32, seed 0."""
    import torch

    from speech_llm.full_duplex.internal_models.personaplex.models import loaders
    from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm

    kw = dict(loaders._lm_kwargs)
    kw.update(dim=64, num_heads=4, num_layers=4, hidden_scale=2.0, text_card=100, context=64, depformer_dim=32,
              depformer_dim_feedforward=64, depformer_num_heads=2, depformer_num_layers=1, dep_q=16)  # fmt: skip
    torch.manual_seed(0)
    return ppx_lm.LMModel(device="cpu", dtype=torch.float32, **kw)


def install_tiny_loaders(*, patch_hf_download: bool = True) -> None:
    """Process-wide: ``loaders.get_moshi_lm`` returns ``tiny_lm()``, the checkpoint prefetch is a no-op and (default)
    ``hf_hub_download`` returns a dummy path. The real Mimi and tokenizer loads stay untouched."""
    import speech_llm.full_duplex.moshi_family.training.io_prefetch as io_prefetch
    from speech_llm.full_duplex.internal_models.personaplex.models import loaders

    if patch_hf_download:
        import huggingface_hub

        huggingface_hub.hf_hub_download = lambda *a, **kw: "unused"
    loaders.get_moshi_lm = lambda *a, **kw: tiny_lm()
    io_prefetch.prefetch = lambda *a, **kw: None
