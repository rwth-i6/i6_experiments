"""Gradient calibration for the L1 / group-lasso lambda grid of the regularised w8 bases (2026-10-24, energy-pruning).

Run from the repo root (CPU, ~10 min):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 recipe/.../ctc/qat_0711/claude/calib_grad_l1.py

Loads the finished v10 w8 base (100 passes) into the v16 model (train mode: dropout on, specaug off at epoch 1 < 11,
fp32), pulls real training batches from the train-other-960 ogg zip (OggZipDataset, no speed perturbation, laplace
order replaced by random), backward of the CTC loss normalised per label as RETURNN's total_loss does, and reports
median / p90 of |dL/dw| over the conformer LinearQuant weights (all and per matrix type) and of ||g_tile||_F / 128
over the 128x128 tiles (= the lambda scale of the group-lasso term 128 * ||W_tile||_F). With RAdam a loss-form L1
acts like a soft threshold: weights with |g| below lambda drift to zero, so the lambda grid should bracket the median.
Also prints, for the proposed grid, the fraction of weights with |g| < lambda and of tiles with ||g||/128 < lambda.
Writes observations/chains/energy-pruning.l1_calibration.json.
"""
import ast
import json
import sys
import time
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[11]  # .../experiments/asr_2023
for p in [_exp_root / "recipe", _exp_root / "i6_models_full", Path("/u/hilmes/src/MiniReturnn")]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib
import numpy as np
import torch

torch.set_num_threads(8)
_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc.qat_0711"
model_mod = importlib.import_module(f"{_pkg}.memristor_v16")
modules = importlib.import_module(f"{_pkg}.memristor_v16_modules")

ALIAS = _exp_root / "alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
CHECKPOINT = ALIAS / "ctc.qat_0711.memristor_v10_100eps_512dim_w8_a8_seed_0/training/output/models/epoch.1000.pt"
RETURNN_CONFIG = (
    ALIAS / "pruning/long_newobs/structured/ctc.qat_0711.memristor_v16_ft100eps_from100eps_newobs_tiles0.4_beforequant_512dim_w8_a8_seed_0"
    / "training/output/returnn.config"
)
WORK = _exp_root / "work/i6_core"
OGG_ZIP = WORK / "returnn/oggzip/BlissToOggZipJob.mNyFEqof29Q5/output/out.ogg.zip"
BPE = WORK / "text/label/subword_nmt/train/ReturnnTrainBpeJob.rare7WnsaN1m/output"
OUT_JSON = _exp_root / "observations/chains/energy-pruning.l1_calibration.json"
GRID = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
NUM_BATCHES, BATCH_SECONDS, MAX_SECONDS, TILE = 4, 200, 35, 128
TYPES = ("linear_ff", "linear_out", "qkv_proj", "out_proj", "linear_pos", "pointwise_conv1", "pointwise_conv2")


def model_config_dict_from_returnn_config(path):
    text = path.read_text()
    start = text.index('"model_config_dict": {') + len('"model_config_dict": ')
    depth, end = 0, start
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            break
    return ast.literal_eval(text[start : end + 1])


def batches(num_batches, seconds):
    from returnn.datasets.audio import OggZipDataset
    ds = OggZipDataset(
        path=str(OGG_ZIP),
        audio={"features": "raw", "peak_normalization": True, "preemphasis": 0.97},
        targets={"class": "BytePairEncoding", "bpe_file": str(BPE / "bpe.codes"), "vocab_file": str(BPE / "bpe.vocab"),
                 "unknown_label": None},
        partition_epoch=1,
        seq_ordering="random",
    )
    ds.init_seq_order(epoch=1)
    seq_idx, out = 0, []
    while len(out) < num_batches:
        audios, labels = [], []
        while sum(len(a) for a in audios) < seconds * 16000:
            ds.load_seqs(seq_idx, seq_idx + 1)
            a, c = ds.get_data(seq_idx, "data"), ds.get_data(seq_idx, "classes")
            seq_idx += 1
            if len(a) > MAX_SECONDS * 16000:  # max_seq_length of the training
                continue
            audios.append(np.asarray(a, dtype=np.float32).reshape(-1, 1))
            labels.append(np.asarray(c, dtype=np.int64))
        raw = torch.zeros(len(audios), max(len(a) for a in audios), 1)
        lab = torch.zeros(len(labels), max(len(l) for l in labels), dtype=torch.int64)
        for i, (a, l) in enumerate(zip(audios, labels)):
            raw[i, : len(a)] = torch.from_numpy(a)
            lab[i, : len(l)] = torch.from_numpy(l)
        out.append((raw, torch.tensor([len(a) for a in audios]), lab, torch.tensor([len(l) for l in labels])))
        print(f"  batch {len(out)}: {len(audios)} seqs, {sum(len(a) for a in audios) / 16000:.0f} s audio, "
              f"{int(sum(len(l) for l in labels))} labels", flush=True)
    return out


def quantiles(x, qs=(0.5, 0.9)):
    x = x.flatten().float()
    if x.numel() > 8_000_000:
        x = x[torch.randperm(x.numel())[:8_000_000]]
    return [float(v) for v in torch.quantile(x, torch.tensor(qs))]


def main():
    from returnn.torch.context import init_train_step_run_ctx
    cfg = model_config_dict_from_returnn_config(RETURNN_CONFIG)
    cfg["weight_pruning"] = None
    model = model_mod.Model(cfg, epoch=1, step=0)
    missing, unexpected = model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu")["model"], strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model.train()
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, modules.LinearQuant) and n.startswith("conformer.")]
    print(f"{len(linears)} conformer LinearQuants, {sum(m.weight.numel() for _, m in linears) / 1e6:.1f} M weights")
    for n, m in linears:
        assert m.weight.shape[0] % TILE == 0 and m.weight.shape[1] % TILE == 0, (n, m.weight.shape)

    print("loading batches")
    data = batches(NUM_BATCHES, BATCH_SECONDS)
    blank = model.train_config.label_target_size
    g_abs = {t: [] for t in TYPES}  # per matrix type, all batches
    g_tile = []  # ||g_tile||_F / TILE over all tiles and batches
    w_abs = torch.cat([m.weight.detach().abs().flatten() for _, m in linears])
    w_tile = torch.cat([
        (m.weight.detach().float().reshape(m.weight.shape[0] // TILE, TILE, -1, TILE).pow(2).sum((1, 3)).sqrt() / TILE).flatten()
        for _, m in linears
    ])
    for b, (raw, raw_len, lab, lab_len) in enumerate(data):
        t0 = time.time()
        model.zero_grad(set_to_none=True)
        logprobs_list, feat_len = model(raw_audio=raw, raw_audio_len=raw_len)
        loss = 0.0
        for logprobs, scale in zip(logprobs_list, model.scales):
            ctc = torch.nn.functional.ctc_loss(logprobs.permute(1, 0, 2), lab, input_lengths=feat_len, target_lengths=lab_len,
                                               blank=blank, reduction="sum", zero_infinity=True)
            loss = loss + scale * ctc / lab_len.sum()  # RETURNN total_loss: scale * loss / inv_norm_factor
        loss.backward()
        for n, m in linears:
            g = m.weight.grad.detach().float()
            g_abs[n.split(".")[-1]].append(g.abs().flatten())
            g_tile.append((g.reshape(g.shape[0] // TILE, TILE, -1, TILE).pow(2).sum((1, 3)).sqrt() / TILE).flatten())
        print(f"  batch {b + 1}: loss/label {float(loss):.3f}, {time.time() - t0:.0f} s", flush=True)

    all_g = torch.cat([x for v in g_abs.values() for x in v])
    all_t = torch.cat(g_tile)
    res = {
        "setting": {"batches": NUM_BATCHES, "seconds_per_batch": BATCH_SECONDS, "mode": "train (dropout on, specaug off), fp32 CPU",
                    "checkpoint": str(CHECKPOINT), "normalisation": "ctc sum / num labels", "tile": TILE},
        "grad_abs_median_p90": quantiles(all_g),
        "grad_abs_per_type_median_p90": {t: quantiles(torch.cat(v)) for t, v in g_abs.items()},
        "tile_grad_norm_over_128_median_p90": quantiles(all_t),
        "weight_abs_median_p90": quantiles(w_abs),
        "tile_weight_norm_over_128_median_p90": quantiles(w_tile),
        "grid": GRID,
        "frac_weights_grad_below_lambda": {f"{lam:g}": float((all_g < lam).float().mean()) for lam in GRID},
        "frac_tiles_gradnorm_over_128_below_lambda": {f"{lam:g}": float((all_t < lam).float().mean()) for lam in GRID},
    }
    OUT_JSON.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
