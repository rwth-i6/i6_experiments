"""
memristor_v15 with a quantized output layer that maps onto the memristor (quant_output study, 2026-12-01):
fixed output conversion in prep_quant + optional output precision OUTPUT_BITS (see qout_v1.py).
"""
from ..memristor_v15 import *  # noqa: F401,F403
from ..memristor_v15 import Model as _BaseModel, LinearQuant
from .qout_v1 import replace_train_output_linear, convert_output_to_memristor


class Model(_BaseModel):
    OUTPUT_BITS = None  # None = weight_bit_prec of the body

    def __init__(self, model_config_dict, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        cfg = self.train_config
        assert cfg.quantize_output is True, "qout module needs quantize_output=True"
        if self.OUTPUT_BITS is not None:
            replace_train_output_linear(self, LinearQuant(
                in_features=cfg.conformer_size,
                out_features=cfg.label_target_size + 1,
                weight_bit_prec=self.OUTPUT_BITS,
                weight_quant_dtype=cfg.weight_quant_dtype,
                weight_quant_method=cfg.weight_quant_method,
                bias=True,
                noise_config=cfg.weight_noise,
                pruning_config=cfg.weight_pruning,
            ))

    def prep_quant(self):
        print("Simulating Model with Memristor Hardware (qout_v1 output conversion)")
        convert_output_to_memristor(self)
        self.conformer.prep_quant()
