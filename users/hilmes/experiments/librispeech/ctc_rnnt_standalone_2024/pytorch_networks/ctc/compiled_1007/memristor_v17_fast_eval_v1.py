"""
Recognition / prior module of the fast_frontend trainings (memristor_v17_fast_train_v1): same classes and state dict,
nothing compiled (old torch-2.4 image) and attention always RoPE SDPA on the padded batch (no flash varlen).
"""

from .memristor_v17_fast_train_v1 import *  # noqa: F401,F403
from . import memristor_v17_fast_train_v1 as _train


class Model(_train.FastModel):
    def __init__(self, model_config_dict, fast_opts=None, **kwargs):
        fast_opts = dict(fast_opts or {}, compile="none")
        super().__init__(model_config_dict=model_config_dict, fast_opts=fast_opts, **kwargs)

    def make_att_ctx(self, raw_audio_len, n_samples, device):
        return None


def train_step(*, model, data, run_ctx, **kwargs):
    raise NotImplementedError("eval module, train with memristor_v17_fast_train_v1")
