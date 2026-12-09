"""
memristor_v17_t212_compiled_v1 + the v15 UniformBitNoiseConfig (same formula and draw order, scalar weight precision only).
Checkpoints stay plain v17 checkpoints; recognition uses the v17 module without noise.

Differences to the v15 config class, both needed under torch.compile:
- the traceable quantizers do not store .scale, so it is computed from the observer here;
- no run-context read inside the compiled step (a guard on the epoch would recompile every sub-epoch), so start_epoch must be 1.
Check: test_compiled_unifbit_v1.py (CPU, eager = v15), H100: observations/chains/unifbit_compile_bench/
"""

from dataclasses import dataclass

import torch
import torch._dynamo

from ..qat_0711.claude import memristor_v17_dynmic_prec as _v17
from ..qat_0711.claude.memristor_v17_dynmic_prec import *  # noqa: F401,F403
from ..qat_0711.claude.memristor_v17_dynmic_prec_modules import _fast_qparams
from ..graph_1006.traceable_quant_v1 import make_traceable, seed_tiled_quantizers


@dataclass
class TraceableUniformBitNoise:
    """v15 UniformBitNoiseConfig.apply with start_epoch 1: per bit U(-a, a) * 2**i * scale; also active in dev eval."""

    bit_amplitude: float

    def apply(self, weight: torch.Tensor, weight_quantizer, weight_bit_prec: int, training: bool) -> torch.Tensor:
        observer = weight_quantizer.observer
        scale, _ = _fast_qparams(
            observer.min_val,
            observer.max_val,
            weight_quantizer._quant_min_int,
            weight_quantizer._quant_max_int,
            observer.eps,
            weight_quantizer._symmetric,
        )
        scale = scale.to(weight.device).to(torch.float32)
        for i in range(weight_bit_prec - 1):
            noise = torch.empty(weight.shape, dtype=torch.float32, device=weight.device).uniform_(
                -self.bit_amplitude, self.bit_amplitude
            ) * (2**i) * scale
            weight = weight + noise
        return weight


def install_unifbit(model: torch.nn.Module, noise_dict: dict) -> int:
    """set the noise on every module that applies one (built with weight_noise None); returns their number"""
    assert set(noise_dict) == {"bit_amplitude", "start_epoch"}, noise_dict
    assert noise_dict["start_epoch"] == 1, "no run-context read in the compiled step, see the module docstring"
    noise = TraceableUniformBitNoise(bit_amplitude=noise_dict["bit_amplitude"])
    count = 0
    for module in model.modules():
        if hasattr(module, "noise_config"):
            assert module.noise_config is None, module
            module.noise_config = noise
            if hasattr(module, "weight_quantizer"):
                assert not getattr(module.weight_quantizer, "is_tiled", False), "scalar weight precision only"
                count += 1
    return count


class Model(_v17.Model):
    use_compile = True  # False only for test_compiled_unifbit_v1.py

    def __init__(self, model_config_dict, **kwargs):
        noise_dict = model_config_dict["weight_noise"]
        assert noise_dict is not None, "use memristor_v17_t212_compiled_v1 without noise"
        super().__init__({**model_config_dict, "weight_noise": None}, **kwargs)
        install_unifbit(self, noise_dict)
        make_traceable(self)
        seed_tiled_quantizers(self)
        if self.use_compile:
            # as compiled_v1: a few graphs per submodule type (train/eval, first shape + dynamic)
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            for block in self.conformer.module_list:
                for sub in block.module_list:
                    sub.compile(dynamic=True)


def train_step(*, model: Model, data, run_ctx, **kwargs):
    return _v17.train_step(model=model, data=data, run_ctx=run_ctx, **kwargs)
