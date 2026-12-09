# Port of librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/qat_0711/claude/memristor_v16_skip_bitlines.py (copied 2026-12-01 by energy-loq).
# Only package-relative imports are changed; keep in sync with the source by re-copying.
"""Conversion variant of ..memristor_v16: empty crossbars are marked as not programmed (granularity "bitline").

Same model and state-dict keys, distinct module name (= hash carrier). Use as recog_network_module of
run_memristor_cycle_eval (the prior keeps the plain module); see claude/skip_empty_readout.py.
"""
from .memristor_v16 import *  # noqa: F401,F403
from .memristor_v16 import Model as _BaseModel
from .skip_empty_readout import mark_empty_arrays


class Model(_BaseModel):
    def prep_quant(self):
        self.skip_empty_counts = {}
        with mark_empty_arrays("bitline", self.skip_empty_counts):
            super().prep_quant()
        print(f"skip_empty (bitline): {self.skip_empty_counts}")
