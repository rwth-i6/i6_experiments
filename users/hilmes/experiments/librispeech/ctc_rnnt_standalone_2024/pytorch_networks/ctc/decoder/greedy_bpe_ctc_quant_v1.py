"""
Greedy CTC decoder without any extras

v3: add config objects
then moved to v1 quant
v1: adds option for quant
"""
from dataclasses import dataclass
import time
import torch
from typing import Union
from sisyphus import tk

@dataclass
class DecoderConfig:
    returnn_vocab: Union[str, tk.Path]
    turn_off_quant: Union[
        bool, str
    ] = False  # parameter for sanity checks, call self.prep_dequant instead of self.prep_quant


@dataclass
class ExtraConfig:
    # used for RTF logging
    print_rtf: bool = True
    sample_rate: int = 16000

    # Hypothesis logging
    print_hypothesis: bool = True


def forward_init_hook(run_ctx, **kwargs):
    # we are storing durations, but call it output.hdf to match
    # the default output of the ReturnnForwardJob
    from .memristor_runtime import apply_readout_noise_model, apply_linear_iv

    apply_readout_noise_model(kwargs)  # no-op unless the eval sets readout_noise
    apply_linear_iv(kwargs)  # no-op unless the eval sets linear_iv
    config = DecoderConfig(**kwargs["config"])
    extra_config_dict = kwargs.get("extra_config", {})
    extra_config = ExtraConfig(**extra_config_dict)

    run_ctx.recognition_file = open("search_out.py", "wt")
    run_ctx.recognition_file.write("{\n")

    from returnn.datasets.util.vocabulary import Vocabulary

    vocab = Vocabulary.create_vocab(vocab_file=config.returnn_vocab, unknown_label=None)
    run_ctx.labels = vocab.labels

    run_ctx.print_rtf = extra_config.print_rtf
    if run_ctx.print_rtf:
        run_ctx.running_audio_len_s = 0
        run_ctx.total_time = 0

    run_ctx.print_hypothesis = extra_config.print_hypothesis

    if config.turn_off_quant is False:
        print("Run Prep quantization")
        run_ctx.engine._model.prep_quant()
    elif config.turn_off_quant == "torch":
        print("Run Torch Quantization")
        run_ctx.engine._model.prep_torch_quant()
    elif config.turn_off_quant == "decomposed":
        run_ctx.engine._model.prep_quant(decompose=True)
        print("Use decomposed version, should match training")
    elif config.turn_off_quant == "leave_as_is":
        print("Use same version as in training")
    else:
        raise NotImplementedError
        run_ctx.engine._model.prep_dequant()  # TODO: needs fix
    run_ctx.engine._model.to(device=run_ctx.device)

def forward_finish_hook(run_ctx, **kwargs):
    run_ctx.recognition_file.write("}\n")
    run_ctx.recognition_file.close()

    print("Total-time: %.2f, Batch-RTF: %.3f" % (run_ctx.total_time, run_ctx.total_time / run_ctx.running_audio_len_s))


def forward_step(*, model, data, run_ctx, **kwargs):
    raw_audio = data["raw_audio"]  # [B, T', F]
    raw_audio_len = data["raw_audio:size1"]  # [B]

    audio_len_batch = torch.sum(raw_audio_len).detach().cpu().numpy() / 16000

    if run_ctx.print_rtf:
        run_ctx.running_audio_len_s += audio_len_batch
        am_start = time.time()

    logprobs, audio_features_len = model(
        raw_audio=raw_audio,
        raw_audio_len=raw_audio_len,
    )
    if not isinstance(logprobs, list):
        logprobs_cpu = logprobs.cpu()
    else:
        assert len(logprobs) == 1
        logprobs_cpu = logprobs[0].cpu()
    batch_indices = []
    for lp, l in zip(logprobs_cpu, audio_features_len):
        batch_indices.append(torch.unique_consecutive(torch.argmax(lp[:l], dim=-1), dim=0).detach().cpu().numpy())

    if run_ctx.print_rtf:
        am_time = time.time() - am_start
        run_ctx.total_time += am_time
        print("Batch-time: %.2f, Batch-RTF: %.3f" % (am_time, am_time / audio_len_batch))

    tags = data["seq_tag"]

    for indices, tag in zip(batch_indices, tags):
        sequence = [run_ctx.labels[idx] for idx in indices if idx < len(run_ctx.labels)]
        sequence = [s for s in sequence if (not s.startswith("<") and not s.startswith("["))]
        text = " ".join(sequence).replace("@@ ", "")
        if run_ctx.print_hypothesis:
            print(text)
        run_ctx.recognition_file.write("%s: %s,\n" % (repr(tag), repr(text)))
