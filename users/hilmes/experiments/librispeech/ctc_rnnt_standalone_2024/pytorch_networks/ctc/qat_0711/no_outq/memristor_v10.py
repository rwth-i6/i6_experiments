"""
no_outq variant of the DIGITAL memristor_v10 model (QAT forward, no prep_quant): the activation output
quantizers (*_out_quant) are replaced by nn.Identity, see memristor_v11_mem_inited.py in this folder.

Recognition only (recog_network_module, no "_mem_inited" suffix since the digital eval has no split
init): gives the digital no-out-quant reference for the readout_test no_outq device rows. The
training checkpoint is loaded as-is (out-quant observer keys are tolerated, strict=False).
"""

from ..memristor_v10 import *  # noqa: F401,F403
from ..memristor_v10 import Model as _BaseModel
from ._strip import strip_output_quantizers


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        strip_output_quantizers(self)
