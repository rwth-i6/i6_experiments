"""
no_outq variant of q_front_0726.memristor_quant_front_v3_mem_inited (see memristor_v16_mem_inited.py
in this folder): same model, activation output quantizers replaced by nn.Identity. Lives here
because run_memristor_cycle_eval derives the no_outq module as ctc.qat_0711.no_outq.<name>.
"""

from ...q_front_0726.memristor_quant_front_v3_mem_inited import *  # noqa: F401,F403
from ...q_front_0726.memristor_quant_front_v3_mem_inited import Model as _BaseModel
from ._strip import strip_output_quantizers


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        strip_output_quantizers(self)
