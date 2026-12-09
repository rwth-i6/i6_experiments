"""
Greedy CTC decoder that additionally dumps the input of the (digital) output layer per frame.

Same recognition as greedy_bpe_ctc_quant_v1 (search_out.py), plus encoder.npz, padding removed:
    encoder     float16 [sum_T, D]  input of final_linear[0] (encoder output incl. any out-quantizer)
    seq_lens    int32   [N]
    seq_tags    str     [N]
    out_weight  float32 [C, D], out_bias float32 [C]  (log-probs = log_softmax(encoder @ W.T + b))
    max_abs_logprob_diff float  float16-encoder log-probs vs the model's log-probs (first batch)
Requires a plain nn.Linear output layer (quantize_output=False). Used by the outdist corrector study.
"""

import numpy as np
import torch

from . import greedy_bpe_ctc_quant_v1 as _base
from .greedy_bpe_ctc_quant_v1 import DecoderConfig, ExtraConfig  # noqa: F401
from .greedy_bpe_ctc_quant_v1_dump import _CaptureModel

ENCODER_FILE = "encoder.npz"


def forward_init_hook(run_ctx, **kwargs):
    _base.forward_init_hook(run_ctx, **kwargs)
    run_ctx.dump_encoder = []
    run_ctx.dump_seq_lens = []
    run_ctx.dump_seq_tags = []
    run_ctx.dump_out_layer = None
    run_ctx.dump_max_diff = None


def forward_step(*, model, data, run_ctx, **kwargs):
    if run_ctx.dump_out_layer is None:
        lin = model.final_linear[0]
        assert isinstance(lin, torch.nn.Linear), f"output layer must be a plain nn.Linear, got {type(lin)}"
        run_ctx.dump_out_layer = lin
        run_ctx.dump_capture = {}
        lin.register_forward_pre_hook(lambda mod, args: run_ctx.dump_capture.__setitem__("x", args[0].detach()))
    capture = _CaptureModel(model)
    _base.forward_step(model=capture, data=data, run_ctx=run_ctx, **kwargs)

    logprobs, audio_features_len = capture.output
    if isinstance(logprobs, list):
        assert len(logprobs) == 1
        logprobs = logprobs[0]
    enc = run_ctx.dump_capture.pop("x").float()
    if run_ctx.dump_max_diff is None:
        lin = run_ctx.dump_out_layer
        re = torch.log_softmax(torch.nn.functional.linear(enc.half().float(), lin.weight.float(), lin.bias.float()), -1)
        mask = torch.arange(enc.shape[1], device=enc.device)[None] < audio_features_len.to(enc.device)[:, None]
        run_ctx.dump_max_diff = float((re - logprobs.float()).abs().amax(-1)[mask].max())
        print(f"encoder dump: max |log-prob diff| float16 encoder vs model output: {run_ctx.dump_max_diff:.4g}")
    enc = enc.cpu().numpy()
    for e, length, tag in zip(enc, audio_features_len, data["seq_tag"]):
        length = int(length)
        run_ctx.dump_encoder.append(e[:length].astype(np.float16))
        run_ctx.dump_seq_lens.append(length)
        run_ctx.dump_seq_tags.append(str(tag))


def forward_finish_hook(run_ctx, **kwargs):
    lin = run_ctx.dump_out_layer
    np.savez(
        ENCODER_FILE,
        encoder=np.concatenate(run_ctx.dump_encoder, axis=0),
        seq_lens=np.asarray(run_ctx.dump_seq_lens, dtype=np.int32),
        seq_tags=np.asarray(run_ctx.dump_seq_tags),
        out_weight=lin.weight.detach().float().cpu().numpy(),
        out_bias=lin.bias.detach().float().cpu().numpy(),
        max_abs_logprob_diff=np.float64(run_ctx.dump_max_diff),
    )
    _base.forward_finish_hook(run_ctx, **kwargs)
