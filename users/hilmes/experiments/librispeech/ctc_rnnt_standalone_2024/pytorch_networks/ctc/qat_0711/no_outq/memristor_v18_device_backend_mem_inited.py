"""
no_outq variant of claude/memristor_v18_device_backend_mem_inited: identical model, distinct module name,
with the activation output quantizers (*_out_quant) replaced by nn.Identity -- like the input
quantizers already are in the _mem_inited modules.

Recognition only: run_memristor_cycle_eval(no_outq=True) with recog_network_module
"ctc.qat_0711.claude.memristor_v18_device_backend" resolves to this file, while the conversion and
prior jobs keep the plain v18 module and stay cached. The converted_model.pt is loaded as-is; the
out-quant observer keys become unexpected keys, which MiniReturnn tolerates (strict=False).
"""

from ..claude.memristor_v18_device_backend_mem_inited import *  # noqa: F401,F403
from ..claude.memristor_v18_device_backend_mem_inited import Model as _BaseModel
from ._strip import strip_output_quantizers


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        strip_output_quantizers(self)
