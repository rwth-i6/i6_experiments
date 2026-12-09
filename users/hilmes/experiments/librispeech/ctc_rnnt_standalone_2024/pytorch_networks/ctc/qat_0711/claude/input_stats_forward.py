"""
Calibration forward for the input-weighted tile criterion (TilePruningConfigV3 "inw", 2026-10-24).

Runs the digital model over the forward dataset and records, for every LinearQuant of the conformer, the mean
|x_j| per input column j of the tensor the layer actually multiplies (i.e. after the activation/DAC input
quantizer). Padded frames are masked out. Writes input_stats.json: {<module name>: [in_features floats]}
plus "__meta__" (frames, seqs, checkpoint); the module names are the keys LinearQuant passes to the criterion.
"""
import json

import torch

STATS_FILE = "input_stats.json"


def forward_init_hook(run_ctx, **kwargs):
    run_ctx.stats_sum = {}
    run_ctx.stats_count = {}
    run_ctx.stats_capture = {}
    run_ctx.stats_hooked = False
    run_ctx.stats_frames = 0
    run_ctx.stats_seqs = 0


def _hook_linears(model, run_ctx):
    from ..memristor_v16_modules import LinearQuant
    for name, module in model.named_modules():
        if isinstance(module, LinearQuant) and name.startswith("conformer."):
            module.register_forward_pre_hook(
                lambda mod, args, _name=name: run_ctx.stats_capture.__setitem__(_name, args[0].detach())
            )
    run_ctx.stats_hooked = True


def forward_step(*, model, data, run_ctx, **kwargs):
    if not run_ctx.stats_hooked:
        _hook_linears(model, run_ctx)
    raw_audio = data["raw_audio"]  # [B, T', 1]
    raw_audio_len = data["raw_audio:size1"]  # [B]
    with torch.no_grad():
        _, out_lens = model(raw_audio=raw_audio, raw_audio_len=raw_audio_len)
        num_frames = int(out_lens.max())
        frame_mask = torch.arange(num_frames, device=out_lens.device)[None, :] < out_lens[:, None]  # [B, T]
        for name, x in run_ctx.stats_capture.items():
            if x.dim() == 3 and x.shape[1] == num_frames:  # [B, T, F]: drop padded frames
                x = x[frame_mask.to(x.device)]
            x = x.reshape(-1, x.shape[-1]).float()  # pos-enc projection [1, 2T-1, 1, F]: every position counts
            run_ctx.stats_sum[name] = run_ctx.stats_sum.get(name, 0) + x.abs().sum(dim=0, dtype=torch.float64)
            run_ctx.stats_count[name] = run_ctx.stats_count.get(name, 0) + x.shape[0]
        run_ctx.stats_capture.clear()
        run_ctx.stats_frames += int(out_lens.sum())
        run_ctx.stats_seqs += int(out_lens.numel())


def forward_finish_hook(run_ctx, **kwargs):
    stats = {name: (run_ctx.stats_sum[name] / run_ctx.stats_count[name]).cpu().tolist() for name in sorted(run_ctx.stats_sum)}
    stats["__meta__"] = {
        "frames": run_ctx.stats_frames,
        "seqs": run_ctx.stats_seqs,
        "counts": {name: int(run_ctx.stats_count[name]) for name in sorted(run_ctx.stats_count)},
    }
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f)
    print(f"input statistics for {len(run_ctx.stats_sum)} linears over {run_ctx.stats_seqs} seqs / {run_ctx.stats_frames} frames")
