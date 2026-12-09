# Port of librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/qat_0711/claude/memristor_v17_dynmic_prec_learnbits.py (copied 2026-12-01 by energy-loq).
# Only package-relative imports are changed; keep in sync with the source by re-copying.
"""Learned per-tile bit widths for the v17 per-tile QAT module (2026-10-20).

Opt-in through the model config ``learn_bits={"candidates": [3, 4, 5], "lambda": 0.05, "harden_at_subepoch": 125}``
(InitVar on QuantModelTrainConfigV16, hash-neutral like ``tile_observers_from_weights``). Touchpoints in the model file:
``enable_learned_bits(self)`` in ``Model.__init__`` after the conformer is built, and in ``train_step`` before the
forward ``harden_if_due(model, run_ctx.epoch)`` plus ``run_ctx.mark_as_loss("bits_penalty", expected_mean_bits(model),
scale=model.learn_bits["lambda"])`` after the CTC losses.

Soft phase: every exactly tiled LinearQuant of the conformer gets a LearnedBitsTiledWeightQuantizer. Its forward is the
softmax(bit_logits)-weighted sum of the candidate fake quantisations of each tile, all from the same tile observer
(scale_k = max|range| / (2^(k-1) - 1)), one fake_quantize_per_channel_affine per candidate over all tiles. Gradients
reach the weights (STE through every candidate) and the per-tile logits. The penalty is the expected bit width
averaged over all learned weights, so lambda is in "loss per bit of mean width". 2026-11-05: optional ``"target_bits"``
turns the penalty into lambda * (mean bits - target)^2 (budget variant; the 10/30/100 decade collapsed to all-3-bit).

Hardening: at the first train step with sub-epoch >= harden_at_subepoch every tile takes its argmax, the quantizer
turns into a plain per-tile TiledWeightQuantizer (chosen grid kept in the persistent ``chosen_bits`` buffer, so a
resumed checkpoint re-hardens itself on load, logits frozen) and ``learned_spec.json`` is written to the cwd
(the training job's ``work`` dir). Its ``weight_bit_prec`` entry is the per-layer list the recipe passes to the eval
models; the eval ``Model`` then loads the hardened checkpoint with only ``bit_logits`` / ``chosen_bits`` as
unexpected keys (MiniReturnn prints those as a note, see returnn/torch/engine.py load_state_dict(strict=False)).
"""

import copy
import json
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from .memristor_v17_dynmic_prec_cfg import SubMatrixPrecision, _ALLOWED_PRECISIONS
from .memristor_v17_dynmic_prec_modules import (
    LinearQuant,
    TiledWeightQuantizer,
    get_quantization_range_from_bit_precision,
)

LEARNED_SPEC_FILENAME = "learned_spec.json"
# state-dict keys a learned quantizer adds to the v17 layout (prefix: <LinearQuant>.weight_quantizer.)
EXTRA_STATE_KEYS = ("bit_logits", "chosen_bits")


def check_learn_bits_config(learn_bits: dict) -> dict:
    """Validate and normalise the learn_bits dict: distinct integer candidates (2..8), lambda >= 0, harden >= 1."""
    # assert isinstance(learn_bits, dict) and set(learn_bits) == {"candidates", "lambda", "harden_at_subepoch"}, (
    assert isinstance(learn_bits, dict) and {"candidates", "lambda", "harden_at_subepoch"} <= set(learn_bits) <= {
        "candidates", "lambda", "harden_at_subepoch", "target_bits"}, (
        f"learn_bits must be a dict with keys candidates / lambda / harden_at_subepoch [/ target_bits], got {learn_bits!r}"
    )
    cands = list(learn_bits["candidates"])
    assert len(cands) >= 2 and len(set(cands)) == len(cands), f"need >= 2 distinct candidates, got {cands}"
    assert all(isinstance(c, int) and 2 <= c <= 8 and c in _ALLOWED_PRECISIONS for c in cands), (
        f"candidates must be integer bit widths in 2..8, got {cands}"
    )
    lam = float(learn_bits["lambda"])
    harden = int(learn_bits["harden_at_subepoch"])
    assert lam >= 0.0 and harden >= 1, f"lambda must be >= 0 and harden_at_subepoch >= 1, got {learn_bits!r}"
    # return {"candidates": sorted(cands), "lambda": lam, "harden_at_subepoch": harden}
    out = {"candidates": sorted(cands), "lambda": lam, "harden_at_subepoch": harden}
    if learn_bits.get("target_bits") is not None:  # 2026-11-05 budget variant
        target = float(learn_bits["target_bits"])
        assert min(cands) <= target <= max(cands), f"target_bits {target} outside the candidates {cands}"
        out["target_bits"] = target
    return out


class LearnedBitsTiledWeightQuantizer(TiledWeightQuantizer):
    """TiledWeightQuantizer with a learned bit width per tile (exactly tiled matrices only).

    Soft phase: forward = sum_k softmax(bit_logits)[:, k] * fakequant_k(tile) with the k-th candidate's range and
    the tile's own min/max. Hardened: the plain v17 forward on the chosen grid, ``bit_logits`` frozen. The state dict
    is the v17 layout plus ``bit_logits`` [num_tiles, K] and ``chosen_bits`` [num_tiles] (-1 = soft). Loading a plain
    v17 / v16 checkpoint (finetune preload) works: the two keys are filled in by a load pre-hook when absent.
    """

    def __init__(self, sub_matrix_precision: SubMatrixPrecision, dtype: torch.dtype, method: str, candidates: List[int]):
        cands = sorted(int(c) for c in candidates)
        smp = sub_matrix_precision
        # children start at the top candidate; harden() rebuilds them with the chosen bits
        init_grid = [[cands[-1]] * smp.num_col_tiles for _ in range(smp.num_row_tiles)]
        super().__init__(
            SubMatrixPrecision(init_grid, smp.out_features, smp.in_features, name=smp.name, tile_size=smp.tile_size),
            dtype=dtype,
            method=method,
        )
        assert self._exact_tiling, f"learned bit widths need an exactly tiled matrix ({smp.name})"
        self.candidates = cands
        self.num_tiles = smp.num_row_tiles * smp.num_col_tiles
        self.weights_per_tile = smp.tile_size * smp.tile_size
        self.bit_logits = nn.Parameter(torch.zeros(self.num_tiles, len(cands)))
        self.register_buffer("chosen_bits", torch.full((self.num_tiles,), -1, dtype=torch.long))
        ranges = [get_quantization_range_from_bit_precision(c, dtype) for c in cands]
        self._cand_qmin = [int(qmin) for qmin, _ in ranges]
        self._cand_qmax = [int(qmax) for _, qmax in ranges]
        self.register_buffer("_cand_bits", torch.tensor([float(c) for c in cands]), persistent=False)
        self.register_buffer(
            "_cand_half", torch.tensor([(qmax - qmin) / 2.0 for qmin, qmax in zip(self._cand_qmin, self._cand_qmax)]),
            persistent=False,
        )
        self.register_buffer("_cand_full", self._cand_half * 2.0, persistent=False)
        self.register_buffer("_cand_qmins_f", torch.tensor([float(q) for q in self._cand_qmin]), persistent=False)
        self.register_buffer("_cand_qmaxs_f", torch.tensor([float(q) for q in self._cand_qmax]), persistent=False)
        self._hardened = False
        if hasattr(self, "register_load_state_dict_pre_hook"):
            self.register_load_state_dict_pre_hook(LearnedBitsTiledWeightQuantizer._fill_missing_keys_hook)
        else:  # older torch: private API with the same signature
            self._register_load_state_dict_pre_hook(LearnedBitsTiledWeightQuantizer._fill_missing_keys_hook, with_module=True)
        self.register_load_state_dict_post_hook(LearnedBitsTiledWeightQuantizer._harden_load_hook)

    # ---- state dict -------------------------------------------------------------------------------------------
    @staticmethod
    def _fill_missing_keys_hook(module, state_dict, prefix, *args):
        # plain v16/v17 checkpoints (finetune preload) carry no logits / choice: keep the module's own init values
        for name in EXTRA_STATE_KEYS:
            if f"{prefix}{name}" not in state_dict:
                state_dict[f"{prefix}{name}"] = getattr(module, name).detach().clone()

    @staticmethod
    def _harden_load_hook(module, incompatible_keys):
        # runs after TiledWeightQuantizer._load_hook (packed state seeded); re-apply a saved hardening
        chosen = module.chosen_bits
        if bool((chosen >= 0).all()):
            module._apply_hardening()
        else:
            assert bool((chosen < 0).all()), f"chosen_bits must be all set or all -1 ({module.sub_matrix_precision.name})"

    # ---- soft forward -----------------------------------------------------------------------------------------
    def _candidate_scales_zps(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """(scales, zero points) per candidate and tile, each [K, num_tiles]; same formulas as the v17 forward."""
        min_neg = torch.clamp(self._packed_min, max=0.0)
        max_pos = torch.clamp(self._packed_max, min=0.0)
        if self._symmetric:
            max_pos = torch.maximum(-min_neg, max_pos)
            scales = torch.maximum(max_pos[None, :] / self._cand_half[:, None], self._eps)
            zps = self._zp_zeros[None, :].expand(len(self.candidates), -1)
        else:
            scales = torch.maximum((max_pos - min_neg)[None, :] / self._cand_full[:, None], self._eps)
            zps = torch.clamp(
                self._cand_qmins_f[:, None] - torch.round(min_neg[None, :] / scales),
                self._cand_qmins_f[:, None],
                self._cand_qmaxs_f[:, None],
            ).to(torch.int32)
        return scales, zps

    def forward(self, tensor: torch.Tensor):
        if self._hardened:
            return super().forward(tensor)
        smp = self.sub_matrix_precision
        assert tensor.shape == (smp.out_features, smp.in_features), (
            f"weight shape {tuple(tensor.shape)} does not match the precision grid for a "
            f"{smp.out_features}x{smp.in_features} matrix ({smp.name})"
        )
        if not self._packed_seeded:
            self._seed_packed_from_observers()
        num_rows, num_cols, ts = smp.num_row_tiles, smp.num_col_tiles, smp.tile_size
        flat = tensor.reshape(num_rows, ts, num_cols, ts).permute(0, 2, 1, 3).reshape(num_rows * num_cols, ts * ts)
        if self.training:
            mn, mx = torch.aminmax(flat.detach(), dim=1)
            torch.minimum(self._packed_min, mn, out=self._packed_min)
            torch.maximum(self._packed_max, mx, out=self._packed_max)
        scales, zps = self._candidate_scales_zps()
        probs = torch.softmax(self.bit_logits, dim=1)  # [num_tiles, K]
        mixed = None
        for k, (qmin, qmax) in enumerate(zip(self._cand_qmin, self._cand_qmax)):
            term = probs[:, k : k + 1] * torch.fake_quantize_per_channel_affine(flat, scales[k], zps[k], 0, qmin, qmax)
            mixed = term if mixed is None else mixed + term
        return mixed.reshape(num_rows, num_cols, ts, ts).permute(0, 2, 1, 3).reshape(smp.out_features, smp.in_features)

    # ---- penalty ----------------------------------------------------------------------------------------------
    def expected_bits(self) -> torch.Tensor:
        """[num_tiles] softmax(bit_logits) @ candidates (elementwise, autocast-safe); the chosen bits once hardened."""
        if self._hardened:
            return self.chosen_bits.to(torch.float32)
        return (torch.softmax(self.bit_logits, dim=1) * self._cand_bits).sum(dim=1)

    # ---- hardening --------------------------------------------------------------------------------------------
    def chosen_grid(self) -> List[List[int]]:
        assert self._hardened, f"not hardened yet ({self.sub_matrix_precision.name})"
        C = self.sub_matrix_precision.num_col_tiles
        bits = [int(b) for b in self.chosen_bits.tolist()]
        return [bits[r * C : (r + 1) * C] for r in range(self.sub_matrix_precision.num_row_tiles)]

    def harden(self) -> List[List[int]]:
        """Fix every tile to its argmax candidate; from now on the forward is the plain v17 per-tile forward."""
        if not self._hardened:
            with torch.no_grad():
                self.chosen_bits.copy_(self._cand_bits[self.bit_logits.argmax(dim=1)].to(torch.long))
            self._apply_hardening()
        return self.chosen_grid()

    def _apply_hardening(self):
        if not self._packed_seeded:
            self._seed_packed_from_observers()
        smp = self.sub_matrix_precision
        C = smp.num_col_tiles
        bits = [int(b) for b in self.chosen_bits.tolist()]
        assert all(b in self.candidates for b in bits), f"chosen bits {sorted(set(bits))} outside {self.candidates}"
        grid = [bits[r * C : (r + 1) * C] for r in range(smp.num_row_tiles)]
        # take the grid state (children, ranges, fake-quant groups) from a plain per-tile quantizer of that grid
        fresh = TiledWeightQuantizer(
            SubMatrixPrecision(grid, smp.out_features, smp.in_features, name=smp.name, tile_size=smp.tile_size),
            dtype=self.dtype,
            method=self.method,
        )
        device = self._packed_min.device
        self.sub_matrix_precision = fresh.sub_matrix_precision
        self.quantizers = fresh.quantizers.to(device)
        for name in ("_half_ranges", "_full_ranges", "_qmins_f", "_qmaxs_f", "_order", "_inv_order"):
            setattr(self, name, getattr(fresh, name).to(device))
        self._groups = fresh._groups
        self._sync_observers_from_packed()
        self.bit_logits.requires_grad_(False)
        self._hardened = True

    @property
    def is_hardened(self) -> bool:
        return self._hardened


# ---- model-level helpers (touchpoints) --------------------------------------------------------------------------
def enable_learned_bits(model, learn_bits: Optional[dict] = None) -> int:
    """Swap the weight quantizer of every exactly tiled conformer LinearQuant for a LearnedBitsTiledWeightQuantizer.

    Touchpoint: ``Model.__init__`` right after ``self.conformer = ...`` when ``train_config.learn_bits`` is set.
    Stores the normalised config as ``model.learn_bits``; returns the number of learned matrices.
    """
    if learn_bits is None:
        learn_bits = getattr(model.train_config, "learn_bits", None)
    cfg = check_learn_bits_config(learn_bits)
    model.learn_bits = cfg
    n_learned, n_ragged = 0, 0
    for module in model.conformer.modules():
        if not isinstance(module, LinearQuant) or not getattr(module.weight_quantizer, "is_tiled", False):
            continue
        old = module.weight_quantizer
        if isinstance(old, LearnedBitsTiledWeightQuantizer):
            continue
        if not old._exact_tiling:
            n_ragged += 1
            continue
        module.weight_quantizer = LearnedBitsTiledWeightQuantizer(
            old.sub_matrix_precision, dtype=old.dtype, method=old.method, candidates=cfg["candidates"]
        )
        n_learned += 1
    assert n_learned > 0, "learn_bits is set but no exactly tiled per-tile weight_bit_prec entries exist in the config"
    print(f"learn_bits: {n_learned} matrices learn their tile bit widths from {cfg['candidates']}, "
          f"lambda {cfg['lambda']}, harden at sub-epoch {cfg['harden_at_subepoch']}"
          + (f", budget penalty (mean bits - {cfg['target_bits']})^2" if "target_bits" in cfg else "")
          + (f" ({n_ragged} ragged matrices keep their fixed grid)" if n_ragged else ""))
    return n_learned


def learned_quantizers(model) -> List[Tuple[int, str, str, LearnedBitsTiledWeightQuantizer]]:
    """(layer, block key ff1/ff2/mhsa/conv, matrix key, quantizer) for every learned quantizer, in model order."""
    out = []
    for layer_idx, block in enumerate(model.conformer.module_list):
        ff_count = 0
        for sub in block.module_list:
            if hasattr(sub, "linear_ff"):
                ff_count += 1
                key, mats = f"ff{ff_count}", [("lin_1", sub.linear_ff), ("lin_2", sub.linear_out)]
            elif hasattr(sub, "mhsa"):
                key, mats = "mhsa", [("W_i", sub.mhsa.qkv_proj), ("W_o", sub.mhsa.out_proj), ("learn_emb", sub.mhsa.linear_pos)]
            elif hasattr(sub, "pointwise_conv1"):
                key, mats = "conv", [("pconv_1", sub.pointwise_conv1), ("pconv_2", sub.pointwise_conv2)]
            else:
                raise NotImplementedError(f"unknown conformer sub-module {type(sub).__name__}")
            for mat_key, lin in mats:
                q = getattr(lin, "weight_quantizer", None)
                if isinstance(q, LearnedBitsTiledWeightQuantizer):
                    out.append((layer_idx, key, mat_key, q))
    return out


def expected_mean_bits(model) -> Optional[torch.Tensor]:
    """Penalty: expected bit width averaged over all learned weights (per tile softmax @ candidates, weighted by the
    tile's weight count). Hardened quantizers contribute their chosen bits (constant). None without learned tiles."""
    qs = getattr(model, "_learned_bits_quantizers", None)
    if qs is None:
        qs = [q for *_, q in learned_quantizers(model)]
        model._learned_bits_quantizers = qs
    if not qs:
        return None
    total = sum(q.num_tiles * q.weights_per_tile for q in qs)
    acc = None
    for q in qs:
        term = q.expected_bits().sum() * q.weights_per_tile
        acc = term if acc is None else acc + term
    return acc / total


def bits_penalty_term(model) -> Optional[torch.Tensor]:
    """The value the train_step marks as loss "bits_penalty" (scaled by lambda): the expected mean bits, or with
    ``target_bits`` set (2026-11-05 budget variant) the squared deviation (mean bits - target)^2."""
    mean_bits = expected_mean_bits(model)
    target = (getattr(model, "learn_bits", None) or {}).get("target_bits")
    if mean_bits is None or target is None:
        return mean_bits
    return (mean_bits - target) ** 2


def _normalize_layer_entry(entry) -> dict:
    """One config weight_bit_prec layer entry as {"ff1", "ff2", "mhsa", "conv"} (deep copy)."""
    if isinstance(entry, dict):
        return {
            "ff1": copy.deepcopy(entry.get("ff1", entry.get("ff"))),
            "ff2": copy.deepcopy(entry.get("ff2", entry.get("ff"))),
            "mhsa": copy.deepcopy(entry["mhsa"]),
            "conv": copy.deepcopy(entry["conv"]),
        }
    return {"ff1": entry, "ff2": entry, "mhsa": entry, "conv": entry}


def learned_spec(model) -> dict:
    """The hardened per-layer ``weight_bit_prec`` (config entries with the learned grids filled in) plus summaries."""
    tc = model.train_config
    layer_entries = tc.weight_bit_prec if isinstance(tc.weight_bit_prec, list) else [tc.weight_bit_prec] * tc.num_layers
    per_layer = [_normalize_layer_entry(e) for e in layer_entries]
    per_matrix: Dict[str, dict] = {}
    total_bits, total_weights = 0, 0
    for layer_idx, key, mat_key, q in learned_quantizers(model):
        grid = q.chosen_grid()
        assert isinstance(per_layer[layer_idx][key], dict), f"learned matrix under a scalar config entry (layer {layer_idx} {key})"
        per_layer[layer_idx][key][mat_key] = grid
        flat = [b for row in grid for b in row]
        per_matrix[f"layer{layer_idx}.{key}.{mat_key}"] = {
            "mean_bits": sum(flat) / len(flat),
            "tiles": len(flat),
            "counts": {str(c): flat.count(c) for c in q.candidates},
        }
        total_bits += sum(flat) * q.weights_per_tile
        total_weights += len(flat) * q.weights_per_tile
    for entry in per_layer:  # back to the config's key set: "ff" when both feed-forwards agree
        if entry["ff1"] == entry["ff2"]:
            entry["ff"] = entry.pop("ff1")
            entry.pop("ff2")
        else:  # Model._make_block_cfg evaluates `.get("ff1", wbp["ff"])` eagerly, so "ff" must exist (= ff1)
            entry["ff"] = entry["ff1"]
    assert total_weights > 0, "no hardened learned quantizers found"
    return {
        "weight_bit_prec": per_layer,
        "mean_bits": total_bits / total_weights,
        "num_learned_weights": total_weights,
        "num_learned_matrices": len(per_matrix),
        "learn_bits": model.learn_bits,
        "per_matrix": per_matrix,
    }


def write_learned_spec(model, path: str = LEARNED_SPEC_FILENAME) -> dict:
    spec = learned_spec(model)
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
    return spec


def harden_if_due(model, epoch: int) -> Optional[dict]:
    """Touchpoint for ``train_step`` (before the forward): at the first step with ``epoch`` >= harden_at_subepoch
    harden all learned quantizers and write learned_spec.json to the cwd. Returns the spec when it hardened."""
    cfg = model.learn_bits
    if epoch < cfg["harden_at_subepoch"]:
        return None
    qs = learned_quantizers(model)
    if not qs or all(q.is_hardened for *_, q in qs):
        return None
    for *_, q in qs:
        q.harden()
    spec = write_learned_spec(model)
    print(f"learn_bits: hardened {len(qs)} matrices at sub-epoch {epoch}, mean bits {spec['mean_bits']:.3f}, "
          f"wrote {LEARNED_SPEC_FILENAME}")
    return spec
