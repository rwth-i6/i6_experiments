"""
CUDA-graph capture of the v17 encoder (VGG frontend + conformer blocks, forward and backward) per static shape.
Batches are padded to shape buckets (pad_to_bucket); one graph per bucket, all graphs share one memory pool.
Observers only see real frames (traceable_quant_v1.set_observer_mask). Feature extraction, SpecAugment,
output layer, CTC loss and optimizer stay eager.
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from .traceable_quant_v1 import set_observer_mask


class EncoderRunner(nn.Module):
    """frontend + conformer blocks of a v17 model as one module (shares the model's parameters)"""

    def __init__(self, frontend: nn.Module, blocks: nn.ModuleList):
        super().__init__()
        self.frontend = frontend
        self.blocks = blocks

    def forward(self, features: torch.Tensor, feature_mask: torch.Tensor):
        x, mask = self.frontend(features, feature_mask)
        set_observer_mask(mask)
        for block in self.blocks:
            x = block(x, mask)
        set_observer_mask(None)
        return x, mask


def pad_to_bucket(raw_audio: torch.Tensor, raw_audio_len: torch.Tensor, len_step: int, batch_step: int):
    """zero-pad [B,T,1] audio to T = ceil(T/len_step)*len_step, B to a multiple of batch_step (len-0 dummies)"""
    b, t = raw_audio.shape[:2]
    t_new = -(-t // len_step) * len_step
    b_new = -(-b // batch_step) * batch_step
    if (b_new, t_new) == (b, t):
        return raw_audio, raw_audio_len
    out = raw_audio.new_zeros((b_new, t_new, *raw_audio.shape[2:]))
    out[:b, :t] = raw_audio
    lens = raw_audio_len.new_zeros((b_new,))
    lens[:b] = raw_audio_len
    return out, lens


class GraphedEncoder:
    """lazily captures one CUDA graph (fwd+bwd) of the runner per input shape"""

    def __init__(self, runner: EncoderRunner, num_warmup_iters: int = 3):
        self.runner = runner
        self.num_warmup_iters = num_warmup_iters
        self.graphs: Dict[Tuple, callable] = {}
        self.pool = torch.cuda.graph_pool_handle()

    def _capture(self, features: torch.Tensor, feature_mask: torch.Tensor):
        # warmup inside make_graphed_callables runs the module -> keep observer buffers unchanged
        saved = [(buf, buf.detach().clone()) for buf in self.runner.buffers()]
        sample = (features.detach().clone(), feature_mask.detach().clone())
        # make_graphed_callables patches the passed module's forward -> one fresh wrapper per shape
        runner = EncoderRunner(self.runner.frontend, self.runner.blocks)
        # allow_unused_input: v17 has dead params (ConformerMHSAQuant.layernorm is never called)
        graphed = torch.cuda.make_graphed_callables(
            runner, sample, num_warmup_iters=self.num_warmup_iters, allow_unused_input=True, pool=self.pool
        )
        with torch.no_grad():
            for buf, value in saved:
                buf.copy_(value)
        return graphed

    def __call__(self, features: torch.Tensor, feature_mask: torch.Tensor):
        key = (tuple(features.shape), tuple(feature_mask.shape), features.dtype)
        if key not in self.graphs:
            self.graphs[key] = self._capture(features, feature_mask)
        return self.graphs[key](features, feature_mask)
