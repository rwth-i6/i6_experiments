"""
no_outq variant of memristor_v11_seeded_fast_mem_inited (fast path + fixed RNG seed at import), see
memristor_v11_mem_inited.py in this folder. Used by the readout_test ideal-programming rows.
"""

from ..memristor_v11_seeded_fast_mem_inited import *  # noqa: F401,F403
from ..memristor_v11_seeded_fast_mem_inited import Model as _BaseModel
from ._strip import strip_output_quantizers


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        strip_output_quantizers(self)
