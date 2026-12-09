"""
Fast-inference variant of greedy_bpe_ctc_quant_v1_dump: enables SynaptogenML's opt-in fast
inference path before the dump decoder's init hook runs (same pattern as greedy_bpe_ctc_quant_v1_fast).
"""

from .greedy_bpe_ctc_quant_v1_dump import forward_step, forward_finish_hook  # noqa: F401
from .greedy_bpe_ctc_quant_v1_dump import DecoderConfig, ExtraConfig, LOGPROBS_FILE  # noqa: F401
from .greedy_bpe_ctc_quant_v1_dump import forward_init_hook as _base_forward_init_hook
from .memristor_runtime import _synaptogen_pkg


def forward_init_hook(run_ctx, **kwargs):
    pkg = _synaptogen_pkg()
    assert hasattr(pkg, "set_fast_inference"), f"{pkg.__name__} pin has no set_fast_inference (needs v3+)"
    pkg.set_fast_inference(True)
    _base_forward_init_hook(run_ctx, **kwargs)
