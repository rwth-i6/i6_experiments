"""
v17 (qat_0711/claude/memristor_v17_dynmic_prec) with traceable quantizers (graph_1006/traceable_quant_v1) and every
conformer submodule (ff/mhsa/conv) compiled with torch.compile(dynamic=True); VGG, features, SpecAugment and loss eager.
Needs torch >= 2.12 (Inductor of the old torch-2.4 image is broken) -> train in the torch-2.12 image (hpc_image="t212").
Observers stay unmasked (= v17); state_dict keys are unchanged, so checkpoints are plain v17 checkpoints and
recognition uses the v17 module. H100: 181 -> 147 ms/step; numbers in observations/training_speed_cuda_graph_observations.md
"""

import torch
import torch._dynamo

from ..qat_0711.claude import memristor_v17_dynmic_prec as _v17
from ..qat_0711.claude.memristor_v17_dynmic_prec import *  # noqa: F401,F403
from ..graph_1006.traceable_quant_v1 import make_traceable, seed_tiled_quantizers


class Model(_v17.Model):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        make_traceable(self)
        seed_tiled_quantizers(self)
        # dynamic shapes: a few graphs per submodule type (train/eval, first shape + dynamic)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        for block in self.conformer.module_list:
            for sub in block.module_list:
                sub.compile(dynamic=True)


def train_step(*, model: Model, data, run_ctx, **kwargs):
    return _v17.train_step(model=model, data=data, run_ctx=run_ctx, **kwargs)
