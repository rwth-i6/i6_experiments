"""
Recognition-only config extensions for q_front_0726.memristor_quant_front_v3 (hash guard: the two-field
QuantModelTrainConfigV11Recog in memristor_quant_front_v3_cfg already has jobs; new knobs are added here).
"""

from dataclasses import dataclass
from typing import Optional

from .memristor_quant_front_v3_cfg import QuantModelTrainConfigV11Recog


@dataclass
class QuantModelTrainConfigV11RecogTiling(QuantModelTrainConfigV11Recog):
    encoder_tiling: Optional[int] = None  # rows per crossbar tile for the encoder linears/convs, None = 128
    frontend_digital: bool = False  # keep the (fake-quant) frontend off the crossbar
