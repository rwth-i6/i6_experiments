"""
memristor_v15_mem_inited for memristor_v15_qout_v1 conversions: output precision OUTPUT_BITS and the
initialized flag on the memristor output linear (see qout_v1.py).
"""
from ..memristor_v15_mem_inited import *  # noqa: F401,F403
from ..memristor_v15_mem_inited import Model as _BaseModel
from .qout_v1 import set_mem_output_bits, mark_output_initialized


class Model(_BaseModel):
    OUTPUT_BITS = None  # None = weight_bit_prec of the body

    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        assert self.train_config.quantize_output is True, "qout module needs quantize_output=True"
        if self.OUTPUT_BITS is not None:
            set_mem_output_bits(self, self.OUTPUT_BITS)

    def prep_quant(self):
        super().prep_quant()
        mark_output_initialized(self)
