"""memristor_v11_qout_v1_mem_inited with an 8-bit output layer."""
from .memristor_v11_qout_v1_mem_inited import *  # noqa: F401,F403
from .memristor_v11_qout_v1_mem_inited import Model as _QoutModel


class Model(_QoutModel):
    OUTPUT_BITS = 8
