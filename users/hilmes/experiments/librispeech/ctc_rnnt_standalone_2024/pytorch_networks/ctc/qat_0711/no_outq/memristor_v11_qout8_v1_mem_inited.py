"""no_outq variant of claude/memristor_v11_qout8_v1_mem_inited (quant_output study), see memristor_v11_mem_inited.py here."""
from ..claude.memristor_v11_qout8_v1_mem_inited import *  # noqa: F401,F403
from ..claude.memristor_v11_qout8_v1_mem_inited import Model as _BaseModel
from ._strip import strip_output_quantizers


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        strip_output_quantizers(self)
