"""
Greedy CTC sensitivity forward (2026-11-09, observations/device_scaling_hypotheses.md E1), digital model only.

Per batch: one clean forward (written to search_out.py as greedy_bpe_ctc_quant_v1 does), then one forward per
(noise scale c, draw) with N(0, c x device_rel_sigma x observer range) added to the output of every weight quantizer
(after fake-quant, as the device error). Noise is fixed per draw (same z for every batch and every c).
sensitivity.json: per setting mean KL(clean || noisy) per frame, argmax flip rate, greedy WER vs the bliss reference.
"""
import gzip
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Union

import torch
from sisyphus import tk


@dataclass
class DecoderConfig:
    returnn_vocab: Union[str, tk.Path]
    reference_bliss: Union[str, tk.Path]
    noise_scales: List[float] = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0])
    device_rel_sigma: float = 0.033  # device error per weight / observer range (hypotheses doc section 1)
    num_draws: int = 3
    seed: int = 0
    turn_off_quant: Union[bool, str] = "leave_as_is"


def _read_bliss(path):
    """{seq tag corpus/recording/segment: orth}"""
    refs, stack = {}, []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(str(path), "rb") as f:
        for event, elem in ET.iterparse(f, events=("start", "end")):
            if elem.tag in ("corpus", "recording", "segment"):
                if event == "start":
                    stack.append(elem.attrib.get("name"))
                else:
                    if elem.tag == "segment":
                        orth = elem.find("orth")
                        refs["/".join(stack)] = " ".join((orth.text or "").split()) if orth is not None else ""
                    stack.pop()
                    elem.clear()
    return refs


def _word_errors(ref: str, hyp: str):
    ref_words, hyp_words = ref.lower().split(), hyp.lower().split()
    prev = list(range(len(hyp_words) + 1))
    for i, ref_word in enumerate(ref_words, 1):
        cur = [i] + [0] * len(hyp_words)
        for j, hyp_word in enumerate(hyp_words, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ref_word != hyp_word))
        prev = cur
    return prev[-1], len(ref_words)


def _install_noise_hooks(model, run_ctx):
    quantizers = [(n, m) for n, m in model.named_modules() if n.endswith("weight_quantizer")]
    assert quantizers, "no weight quantizers found"
    run_ctx.noise_setting = None  # (scale, draw) or None = clean

    def _make_hook(index):
        def _hook(module, inputs, output):
            if run_ctx.noise_setting is None:
                return None
            scale, draw = run_ctx.noise_setting
            obs = module.observer
            obs_range = torch.maximum(obs.min_val.abs(), obs.max_val.abs()).to(output.device, torch.float32)
            generator = torch.Generator(device=output.device).manual_seed(
                run_ctx.config.seed + 100003 * (draw + 1) + index
            )
            z = torch.randn(output.shape, generator=generator, device=output.device, dtype=torch.float32)
            return output + (z * (scale * run_ctx.config.device_rel_sigma) * obs_range).to(output.dtype)

        return _hook

    for index, (name, module) in enumerate(quantizers):
        assert hasattr(module, "observer"), name
        module.register_forward_hook(_make_hook(index))
    return len(quantizers)


def forward_init_hook(run_ctx, **kwargs):
    config = DecoderConfig(**kwargs["config"])
    run_ctx.config = config
    run_ctx.recognition_file = open("search_out.py", "wt")
    run_ctx.recognition_file.write("{\n")

    from returnn.datasets.util.vocabulary import Vocabulary

    vocab = Vocabulary.create_vocab(vocab_file=config.returnn_vocab, unknown_label=None)
    run_ctx.labels = vocab.labels
    assert config.turn_off_quant == "leave_as_is", "digital fake-quant model only"
    model = run_ctx.engine._model
    model.to(device=run_ctx.device)
    run_ctx.num_noised = _install_noise_hooks(model, run_ctx)
    run_ctx.settings = [(scale, draw) for scale in config.noise_scales for draw in range(config.num_draws)]
    run_ctx.stats = {s: {"kl": 0.0, "flips": 0, "frames": 0, "hyps": {}} for s in run_ctx.settings}
    run_ctx.clean_hyps = {}
    run_ctx.total_time = 0.0
    run_ctx.audio_s = 0.0
    print(f"sensitivity: {run_ctx.num_noised} weight quantizers, {len(run_ctx.settings)} noisy settings", flush=True)


def _logprobs(model, raw_audio, raw_audio_len):
    logprobs, lengths = model(raw_audio=raw_audio, raw_audio_len=raw_audio_len)
    if isinstance(logprobs, list):
        assert len(logprobs) == 1
        logprobs = logprobs[0]
    return torch.log_softmax(logprobs.float(), dim=-1), lengths


def _greedy_texts(run_ctx, logprobs, lengths):
    texts = []
    for lp, length in zip(logprobs, lengths):
        indices = torch.unique_consecutive(torch.argmax(lp[:length], dim=-1), dim=0).cpu().numpy()
        sequence = [run_ctx.labels[i] for i in indices if i < len(run_ctx.labels)]
        sequence = [s for s in sequence if not s.startswith("<") and not s.startswith("[")]
        texts.append(" ".join(sequence).replace("@@ ", ""))
    return texts


def forward_step(*, model, data, run_ctx, **kwargs):
    raw_audio, raw_audio_len = data["raw_audio"], data["raw_audio:size1"]
    tags = data["seq_tag"]
    start = time.time()
    run_ctx.noise_setting = None
    clean, lengths = _logprobs(model, raw_audio, raw_audio_len)
    lengths = lengths.to(clean.device)
    mask = torch.arange(clean.shape[1], device=clean.device)[None, :] < lengths[:, None]
    clean_argmax = clean.argmax(dim=-1)
    for tag, text in zip(tags, _greedy_texts(run_ctx, clean, lengths)):
        run_ctx.clean_hyps[tag] = text
        run_ctx.recognition_file.write("%s: %s,\n" % (repr(tag), repr(text)))
    for setting in run_ctx.settings:
        run_ctx.noise_setting = setting
        noisy, _ = _logprobs(model, raw_audio, raw_audio_len)
        stats = run_ctx.stats[setting]
        kl = (clean.exp() * (clean - noisy)).sum(dim=-1)
        stats["kl"] += float(kl[mask].sum())
        stats["flips"] += int((noisy.argmax(dim=-1) != clean_argmax)[mask].sum())
        stats["frames"] += int(mask.sum())
        for tag, text in zip(tags, _greedy_texts(run_ctx, noisy, lengths)):
            stats["hyps"][tag] = text
    run_ctx.noise_setting = None
    run_ctx.total_time += time.time() - start
    run_ctx.audio_s += float(raw_audio_len.sum()) / 16000


def _wer(refs, hyps):
    errors = words = 0
    for tag, hyp in hyps.items():
        e, n = _word_errors(refs[tag], hyp)
        errors, words = errors + e, words + n
    return 100.0 * errors / max(words, 1)


def forward_finish_hook(run_ctx, **kwargs):
    run_ctx.recognition_file.write("}\n")
    run_ctx.recognition_file.close()
    refs = _read_bliss(run_ctx.config.reference_bliss)
    missing = [tag for tag in run_ctx.clean_hyps if tag not in refs]
    assert not missing, f"{len(missing)} tags not in the reference, e.g. {missing[:3]}"
    result = {
        "num_noised_weight_tensors": run_ctx.num_noised,
        "device_rel_sigma": run_ctx.config.device_rel_sigma,
        "num_seqs": len(run_ctx.clean_hyps),
        "clean_wer": _wer(refs, run_ctx.clean_hyps),
        "settings": [],
        "by_scale": {},
    }
    for (scale, draw), stats in run_ctx.stats.items():
        assert len(stats["hyps"]) == len(run_ctx.clean_hyps)
        result["settings"].append({
            "scale": scale,
            "draw": draw,
            "rel_sigma": scale * run_ctx.config.device_rel_sigma,
            "kl_per_frame": stats["kl"] / max(stats["frames"], 1),
            "frame_flip_rate": stats["flips"] / max(stats["frames"], 1),
            "wer": _wer(refs, stats["hyps"]),
        })
    for scale in run_ctx.config.noise_scales:
        rows = [row for row in result["settings"] if row["scale"] == scale]
        result["by_scale"][str(scale)] = {
            key: sum(row[key] for row in rows) / len(rows) for key in ("kl_per_frame", "frame_flip_rate", "wer")
        }
    with open("sensitivity.json", "wt") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result["by_scale"], indent=1))
    print("Total-time: %.2f, RTF: %.3f" % (run_ctx.total_time, run_ctx.total_time / max(run_ctx.audio_s, 1e-6)))
