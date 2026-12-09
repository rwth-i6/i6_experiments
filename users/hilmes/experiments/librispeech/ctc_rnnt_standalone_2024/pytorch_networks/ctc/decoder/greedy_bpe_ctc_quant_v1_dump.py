"""
Greedy CTC decoder that additionally dumps the per-frame output distributions.

Same recognition as greedy_bpe_ctc_quant_v1 (search_out.py is written by the base hooks from the
same forward pass), plus logprobs.npz with the log-softmax output of every frame, padding removed:
    logprobs  float16 [sum_T, C]  all sequences concatenated
    seq_lens  int32   [N]
    seq_tags  str     [N]
The job must declare logprobs.npz as additional output file. Used by the outdist study
(experiments/ctc_bpe/outdist.py) to compare digital and on-device distributions.
"""

import numpy as np

from . import greedy_bpe_ctc_quant_v1 as _base
from .greedy_bpe_ctc_quant_v1 import DecoderConfig, ExtraConfig  # noqa: F401

LOGPROBS_FILE = "logprobs.npz"


class _CaptureModel:
    """Callable stand-in for the model that keeps the output of the single forward call."""

    def __init__(self, model):
        self.model = model
        self.output = None

    def __call__(self, **kwargs):
        self.output = self.model(**kwargs)
        return self.output


def forward_init_hook(run_ctx, **kwargs):
    _base.forward_init_hook(run_ctx, **kwargs)
    run_ctx.dump_logprobs = []
    run_ctx.dump_seq_lens = []
    run_ctx.dump_seq_tags = []


def forward_step(*, model, data, run_ctx, **kwargs):
    capture = _CaptureModel(model)
    _base.forward_step(model=capture, data=data, run_ctx=run_ctx, **kwargs)

    logprobs, audio_features_len = capture.output
    if isinstance(logprobs, list):
        assert len(logprobs) == 1
        logprobs = logprobs[0]
    logprobs = logprobs.detach().float().cpu().numpy()
    for lp, length, tag in zip(logprobs, audio_features_len, data["seq_tag"]):
        length = int(length)
        run_ctx.dump_logprobs.append(lp[:length].astype(np.float16))
        run_ctx.dump_seq_lens.append(length)
        run_ctx.dump_seq_tags.append(str(tag))


def forward_finish_hook(run_ctx, **kwargs):
    np.savez(
        LOGPROBS_FILE,
        logprobs=np.concatenate(run_ctx.dump_logprobs, axis=0),
        seq_lens=np.asarray(run_ctx.dump_seq_lens, dtype=np.int32),
        seq_tags=np.asarray(run_ctx.dump_seq_tags),
    )
    _base.forward_finish_hook(run_ctx, **kwargs)
