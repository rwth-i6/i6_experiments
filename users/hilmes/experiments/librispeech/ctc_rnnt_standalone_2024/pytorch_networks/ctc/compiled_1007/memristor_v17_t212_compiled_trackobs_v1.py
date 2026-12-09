"""
memristor_v17_t212_compiled_v1 with weight observers that track the weights (2026-11-09, device_scaling_hypotheses.md E5):
every training forward sets the weight observer min / max to the CURRENT weight min / max (no running extremes), so the
range never goes stale. Activation observers stay running MinMax as in v17.
Checkpoints stay plain v17 checkpoints (same keys); recognition uses the v17 module with the last tracked range.
Check: test_compiled_trackobs_v1.py (CPU, eager).
"""

import torch
import torch._dynamo

from ..qat_0711.claude import memristor_v17_dynmic_prec as _v17
from ..qat_0711.claude.memristor_v17_dynmic_prec import *  # noqa: F401,F403
from ..qat_0711.claude.memristor_v17_dynmic_prec_modules import _fast_qparams
from ..graph_1006.traceable_quant_v1 import (
    make_traceable,
    seed_tiled_quantizers,
    fake_quant_per_tensor,
    TraceableWeightQuantizer,
)


class TrackingWeightQuantizer(TraceableWeightQuantizer):
    def forward(self, tensor: torch.Tensor):
        if self.training:
            min_val, max_val = torch.aminmax(tensor.detach().to(self.observer.min_val.dtype))
            self.observer.min_val.copy_(min_val)
            self.observer.max_val.copy_(max_val)
        scale, zero_point = _fast_qparams(
            self.observer.min_val,
            self.observer.max_val,
            self._quant_min_int,
            self._quant_max_int,
            self.observer.eps,
            self._symmetric,
        )
        return fake_quant_per_tensor(tensor, scale, zero_point, self._quant_min_int, self._quant_max_int)


def make_tracking(model: torch.nn.Module) -> int:
    """after make_traceable: scalar weight quantizers -> TrackingWeightQuantizer; returns their number"""
    count = 0
    for name, mod in model.named_modules():
        if type(mod) is TraceableWeightQuantizer:
            mod.__class__ = TrackingWeightQuantizer
            count += 1
    return count


class Model(_v17.Model):
    use_compile = True  # False only for test_compiled_trackobs_v1.py

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        make_traceable(self)
        assert make_tracking(self) > 0
        seed_tiled_quantizers(self)
        if self.use_compile:
            # as compiled_v1: a few graphs per submodule type (train/eval, first shape + dynamic)
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            for block in self.conformer.module_list:
                for sub in block.module_list:
                    sub.compile(dynamic=True)


def train_step(*, model: Model, data, run_ctx, **kwargs):
    return _v17.train_step(model=model, data=data, run_ctx=run_ctx, **kwargs)
