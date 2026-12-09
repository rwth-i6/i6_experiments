"""Recognition variant of .memristor_v17_dynmic_prec_mem_inited: arrays / bit lines marked by the "bitline" conversion are not read; output quantizers stripped.

Same model and state-dict keys, distinct module name (= hash carrier); see claude/skip_empty_readout.py.
"""
from .memristor_v17_dynmic_prec_mem_inited import *  # noqa: F401,F403
from .memristor_v17_dynmic_prec_mem_inited import Model as _BaseModel
from .skip_empty_readout import install_skip_empty


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        from ..no_outq._strip import strip_output_quantizers

        strip_output_quantizers(self)
        self.skip_empty_states = install_skip_empty(self)
