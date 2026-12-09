# Port of librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/qat_0711/claude/memristor_v16_skip_bitlines_mem_inited.py (copied 2026-12-01 by energy-loq).
# Only package-relative imports are changed; keep in sync with the source by re-copying.
"""Recognition variant of ..memristor_v16_mem_inited: arrays / bit lines marked by the "bitline" conversion are not read.

Same model and state-dict keys, distinct module name (= hash carrier); see claude/skip_empty_readout.py.
"""
from .memristor_v16_mem_inited import *  # noqa: F401,F403
from .memristor_v16_mem_inited import Model as _BaseModel
from .skip_empty_readout import install_skip_empty


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        self.skip_empty_states = install_skip_empty(self)
