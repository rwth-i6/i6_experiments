"""memristor_v10_qout_v1 with an 8-bit output layer (body keeps weight_bit_prec)."""
from .memristor_v10_qout_v1 import *  # noqa: F401,F403
from .memristor_v10_qout_v1 import Model as _QoutModel


class Model(_QoutModel):
    OUTPUT_BITS = 8
