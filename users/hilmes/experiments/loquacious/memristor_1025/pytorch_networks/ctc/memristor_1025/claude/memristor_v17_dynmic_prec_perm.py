# Port of librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/qat_0711/claude/memristor_v17_dynmic_prec_perm.py (copied 2026-12-01 by energy-loq).
# Only package-relative imports are changed; keep in sync with the source by re-copying.
"""Importance-sorted re-tiling for the v17 per-tile QAT module (2026-10-21).

Periodically permutes the INNER units of every Conformer layer so that the units with the largest first-order
Taylor importance land in the top rows of the producing matrix, i.e. in the top (highest-bit) band of tapered
per-tile layouts. Every permutation is exactly equivariant: the fp32 network function is unchanged, only the
tile membership (and thereby the per-tile ranges) of the weights changes.

Permuted parameters per layer (``conformer.module_list.<l>.module_list.<i>``):
  FF    linear_ff.{weight rows, bias}, linear_out.weight columns
  MHSA  within every head (D = 64 of 8): q and k rows of mhsa.qkv_proj.{weight, bias} with ONE permutation per
        head together with mhsa.linear_pos.weight rows and mhsa.pos_bias_u / pos_bias_v[h]; v rows of qkv_proj
        with a second per-head permutation together with mhsa.out_proj.weight columns.
        Cross-head moves are not equivariant for q/k/v rows (softmax is per head); whole heads could be swapped
        as blocks, which is NOT done here (scoped-down spec). Note: a within-head permutation never changes
        tile membership (a head = 64 rows, a tile = 128 rows), so for MHSA only the observer refresh has an effect.
  Conv  pointwise_conv1 GLU pairs (value row c and gate row C + c; F.glu(dim=-1) = first half * sigmoid(second
        half)) incl. bias, depthwise_conv.{weight channels, bias}, norm.{weight, bias} (LayerNormNC; BatchNorm
        running stats handled too), pointwise_conv2.weight columns.

Importance of a unit = sum over the producing row(s) of |sum_steps w * dL/dw| (per-element accumulation since the
last permutation, abs, then row sum); q/k unit = q row + k row, conv channel = value row + gate row. Without
gradient statistics (first permutation right after a (re)start) the L2 norm of the fake-quantized row is used.
The accumulation runs in ``register_post_accumulate_grad_hook`` on the producing weights (MiniReturnn:
train_step -> backward -> clip -> optimizer.step -> zero_grad, so .grad is gone by the next train_step); with
``torch_amp_options`` the engine always uses a GradScaler, the hook divides by its scale.

After a permutation the per-tile weight observers of every permuted TILED matrix are reset to the min/max of the
new tile weights (packed buffers + per-tile observer children), the LinearQuant eval cache is dropped, and the
optimizer state tensors of the permuted parameters (RAdam exp_avg / exp_avg_sq, anything with the parameter's
shape) are permuted along with the parameter. Per-tensor weight observers (linear_pos, depthwise conv) and all
activation observers are per-tensor min/max, which is permutation invariant, so they stay untouched.

Checkpoint format is unchanged: the state lives in ``model._perm_state`` (plain python object, no module, no
buffers), so the saved checkpoint is an ordinary per-tile checkpoint.

Touchpoints (not part of this file): ``QuantModelTrainConfigV16`` gets the InitVar fields
``perm_every_subepochs`` (0 = off) and ``perm_until_subepoch`` (last sub-epoch at which a permutation may happen),
and ``train_step`` calls ``maybe_permute(model, run_ctx)`` first thing. ``maybe_permute`` reads the fields with
getattr defaults, so it is a no-op until the config carries them.
"""

import time
from typing import Callable, Dict, List, Optional

import torch
from torch import nn

from .memristor_v17_dynmic_prec_modules import ActivationQuantizer, LinearQuant, TiledWeightQuantizer


# ----------------------------------------------------------------------------------------------------------------
# parameter / observer helpers
# ----------------------------------------------------------------------------------------------------------------


def _permute_param(param: Optional[nn.Parameter], fn: Callable[[torch.Tensor], torch.Tensor], optimizer):
    """Replace ``param`` by ``fn(param)`` in place and apply ``fn`` to every optimizer state tensor of its shape."""
    if param is None:
        return
    with torch.no_grad():
        param.copy_(fn(param))
        state = optimizer.state.get(param) if optimizer is not None else None  # defaultdict.get: no insert
        if state:
            for value in state.values():
                if torch.is_tensor(value) and value.shape == param.shape:
                    value.copy_(fn(value))


def _rows(idx: torch.Tensor):
    return lambda t: t.index_select(0, idx)


def _cols(idx: torch.Tensor):
    return lambda t: t.index_select(1, idx)


def _flat(idx: torch.Tensor):
    return lambda t: t.reshape(-1).index_select(0, idx).view_as(t)


def reset_tile_observers(lin: LinearQuant, mode: str = "per_tile"):
    """Set the tile observers of a tiled LinearQuant from its current (pruned) weights.

    mode "per_tile": every tile gets min/max of its own weights (what a permutation needs);
    mode "global": every tile gets the min/max of the whole matrix (test helper: makes the fake-quant function
    permutation invariant). Per-tensor quantizers are left alone (their min/max is permutation invariant).
    """
    quantizer = lin.weight_quantizer
    lin._eval_weight_cache = None
    if not getattr(quantizer, "is_tiled", False):
        return
    assert isinstance(quantizer, TiledWeightQuantizer)
    with torch.no_grad():
        weight = lin.weight.detach().float()
        if lin.pruning_config is not None:
            weight = lin.pruning_config.apply(weight, training=False)
        smp = quantizer.sub_matrix_precision
        if mode == "global":
            num_tiles = smp.num_row_tiles * smp.num_col_tiles
            mins = weight.min().expand(num_tiles).clone()
            maxs = weight.max().expand(num_tiles).clone()
        elif quantizer._exact_tiling:
            R, C, ts = smp.num_row_tiles, smp.num_col_tiles, smp.tile_size
            flat = weight.reshape(R, ts, C, ts).permute(0, 2, 1, 3).reshape(R * C, ts * ts)
            mins, maxs = torch.aminmax(flat, dim=1)
        else:
            mins = torch.stack([weight[rs, cs].min() for _, _, rs, cs, _ in smp.iter_tiles()])
            maxs = torch.stack([weight[rs, cs].max() for _, _, rs, cs, _ in smp.iter_tiles()])
        quantizer._packed_min.copy_(mins)
        quantizer._packed_max.copy_(maxs)
        quantizer._packed_seeded = True
        quantizer._sync_observers_from_packed()


def _quantized_weight_rows_l2(lin: LinearQuant) -> torch.Tensor:
    with torch.no_grad():
        return lin.quantize_and_prune(lin.weight.detach(), training=False).float().pow(2).sum(dim=1)


def _check_per_tensor_activation_quantizers(module: nn.Module, name: str):
    for sub_name, sub in module.named_modules():
        if isinstance(sub, ActivationQuantizer):
            assert getattr(sub, "_fast_path", False), (
                f"{name}.{sub_name}: per-channel activation observers would need permuting, not supported"
            )


# ----------------------------------------------------------------------------------------------------------------
# permutation groups
# ----------------------------------------------------------------------------------------------------------------


class _Group:
    """One equivariant permutation group; ``producing`` is the weight whose rows define the units."""

    kind = ""

    def __init__(self, name: str, module: nn.Module):
        self.name = name
        self.module = module
        self.producing: nn.Parameter = None
        self.last_perm: Optional[torch.Tensor] = None
        self.last_tile_change: float = 0.0

    def importance(self, acc: Optional[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def apply(self, importance: torch.Tensor, optimizer):
        raise NotImplementedError

    def tiled_linears(self) -> List[LinearQuant]:
        raise NotImplementedError

    def finish(self, optimizer):
        for lin in self.tiled_linears():
            reset_tile_observers(lin, mode="per_tile")


def _argsort_desc(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.argsort(x, dim=dim, descending=True, stable=True)


def _tile_change(perm: torch.Tensor, tile_size: int = 128) -> float:
    """fraction of units whose row tile changes under ``perm`` (new position i holds old unit perm[i])"""
    pos = torch.arange(perm.numel(), device=perm.device)
    return float((perm // tile_size != pos // tile_size).float().mean())


class FFGroup(_Group):
    kind = "ff"

    def __init__(self, name, module):
        super().__init__(name, module)
        self.lin_1: LinearQuant = module.linear_ff
        self.lin_2: LinearQuant = module.linear_out
        self.producing = self.lin_1.weight
        _check_per_tensor_activation_quantizers(module, name)

    def importance(self, acc):
        if acc is None:
            return _quantized_weight_rows_l2(self.lin_1)
        return acc.abs().sum(dim=1)

    def apply(self, importance, optimizer):
        perm = _argsort_desc(importance)
        _permute_param(self.lin_1.weight, _rows(perm), optimizer)
        _permute_param(self.lin_1.bias, _rows(perm), optimizer)
        _permute_param(self.lin_2.weight, _cols(perm), optimizer)
        self.last_perm = perm
        self.last_tile_change = _tile_change(perm)
        self.finish(optimizer)

    def tiled_linears(self):
        return [self.lin_1, self.lin_2]


class MHSAGroup(_Group):
    kind = "mhsa"
    _warned_qk = False

    def __init__(self, name, module):
        super().__init__(name, module)
        self.mhsa = module.mhsa
        self.qkv: LinearQuant = self.mhsa.qkv_proj
        self.out: LinearQuant = self.mhsa.out_proj
        self.producing = self.qkv.weight
        self.H = self.mhsa.num_heads
        self.D = self.mhsa.embed_dim_per_head
        self.E = self.mhsa.embed_dim
        _check_per_tensor_activation_quantizers(module, name)
        # q/k rows pair with the pos-enc per head: permutable only with a per-head pos projection / embedding
        cfg = self.mhsa.cfg
        self.qk_ok = cfg.separate_pos_emb_per_head and (cfg.with_linear_pos or self.mhsa.learnable_pos_emb)
        if not self.qk_ok and not MHSAGroup._warned_qk:
            print(f"perm: {name}: q/k rows not permutable with this pos-enc config, only v rows are permuted")
            MHSAGroup._warned_qk = True

    def _split(self, rows: torch.Tensor):
        E = self.E
        return rows[:E].view(self.H, self.D), rows[E : 2 * E].view(self.H, self.D), rows[2 * E :].view(self.H, self.D)

    def importance(self, acc):
        if acc is None:
            rows = _quantized_weight_rows_l2(self.qkv)
            q, k, v = self._split(rows)
            return torch.stack([(q + k).sqrt(), v.sqrt()])  # [2, H, D]
        q, k, v = self._split(acc.abs().sum(dim=1))
        return torch.stack([q + k, v])  # [2, H, D]

    def apply(self, importance, optimizer):
        H, D, E = self.H, self.D, self.E
        device = self.producing.device
        base = torch.arange(H, device=device)[:, None] * D
        perm_qk = _argsort_desc(importance[0], dim=1)  # [H, D] within head
        perm_v = _argsort_desc(importance[1], dim=1)
        if not self.qk_ok:
            perm_qk = torch.arange(D, device=device).expand(H, D)
        q_idx = (base + perm_qk).reshape(-1)
        v_idx = (base + perm_v).reshape(-1)
        rows = torch.cat([q_idx, E + q_idx, 2 * E + v_idx])
        _permute_param(self.qkv.weight, _rows(rows), optimizer)
        _permute_param(self.qkv.bias, _rows(rows), optimizer)
        _permute_param(self.out.weight, _cols(v_idx), optimizer)
        if self.qk_ok:
            if self.mhsa.cfg.with_linear_pos:
                _permute_param(self.mhsa.linear_pos.weight, _rows(q_idx), optimizer)
            else:
                _permute_param(self.mhsa.rel_pos_embeddings, _cols(q_idx), optimizer)
            _permute_param(self.mhsa.pos_bias_u, _flat(q_idx), optimizer)
            _permute_param(self.mhsa.pos_bias_v, _flat(q_idx), optimizer)
        self.last_perm = rows
        self.last_tile_change = _tile_change(rows)  # always 0 within heads (64 rows per head, 128 per tile)
        self.finish(optimizer)

    def tiled_linears(self):
        lins = [self.qkv, self.out]
        if isinstance(self.mhsa.linear_pos, LinearQuant):
            lins.append(self.mhsa.linear_pos)
        return lins


class ConvGroup(_Group):
    kind = "conv"

    def __init__(self, name, module):
        super().__init__(name, module)
        self.pconv_1: LinearQuant = module.pointwise_conv1
        self.pconv_2: LinearQuant = module.pointwise_conv2
        self.dconv = module.depthwise_conv
        self.norm = module.norm
        self.producing = self.pconv_1.weight
        self.C = self.pconv_2.in_features
        assert self.pconv_1.out_features == 2 * self.C and self.dconv.weight.shape[0] == self.C
        assert isinstance(self.norm, (nn.LayerNorm, nn.modules.batchnorm._BatchNorm)), type(self.norm)
        _check_per_tensor_activation_quantizers(module, name)

    def importance(self, acc):
        C = self.C
        if acc is None:
            rows = _quantized_weight_rows_l2(self.pconv_1)
            return (rows[:C] + rows[C:]).sqrt()
        rows = acc.abs().sum(dim=1)
        return rows[:C] + rows[C:]

    def apply(self, importance, optimizer):
        perm = _argsort_desc(importance)
        pair_rows = torch.cat([perm, self.C + perm])  # GLU pairs: value row c and gate row C + c move together
        _permute_param(self.pconv_1.weight, _rows(pair_rows), optimizer)
        _permute_param(self.pconv_1.bias, _rows(pair_rows), optimizer)
        _permute_param(self.dconv.weight, _rows(perm), optimizer)
        _permute_param(self.dconv.bias, _rows(perm), optimizer)
        _permute_param(self.norm.weight, _rows(perm), optimizer)
        _permute_param(self.norm.bias, _rows(perm), optimizer)
        if isinstance(self.norm, nn.modules.batchnorm._BatchNorm):
            with torch.no_grad():
                self.norm.running_mean.copy_(self.norm.running_mean[perm])
                self.norm.running_var.copy_(self.norm.running_var[perm])
        _permute_param(self.pconv_2.weight, _cols(perm), optimizer)
        self.last_perm = perm
        self.last_tile_change = _tile_change(perm)
        self.finish(optimizer)

    def tiled_linears(self):
        return [self.pconv_1, self.pconv_2]


def collect_groups(model: nn.Module) -> List[_Group]:
    """One group per FF / MHSA / conv module of every Conformer block (duck-typed, any module_list order)."""
    groups = []
    for l, block in enumerate(model.conformer.module_list):
        for i, sub in enumerate(block.module_list):
            name = f"conformer.module_list.{l}.module_list.{i}"
            if hasattr(sub, "linear_ff"):
                groups.append(FFGroup(name, sub))
            elif hasattr(sub, "mhsa"):
                groups.append(MHSAGroup(name, sub))
            elif hasattr(sub, "pointwise_conv1"):
                groups.append(ConvGroup(name, sub))
            else:
                raise NotImplementedError(f"{name}: unknown Conformer sub-module {type(sub).__name__}")
    return groups


# ----------------------------------------------------------------------------------------------------------------
# training-time state: importance accumulation + trigger
# ----------------------------------------------------------------------------------------------------------------


class PermState:
    """Lives on ``model._perm_state``: groups, importance accumulators (plain tensors), grad hooks, trigger state."""

    def __init__(self, model: nn.Module, optimizer=None, grad_scaler=None):
        self.model = model
        self.optimizer = optimizer
        self.grad_scaler = grad_scaler
        self.groups = collect_groups(model)
        self.acc: Dict[int, torch.Tensor] = {}
        self.has_stats = False
        self.hooks = []
        self.seen_epoch: Optional[int] = None
        self.last_perm_epoch: Optional[int] = None
        self.num_perms = 0
        self.last_perm_seconds = 0.0

    # -- importance accumulation --
    def attach_hooks(self):
        if self.hooks:
            return
        for group in self.groups:
            param = group.producing
            self.acc[id(param)] = torch.zeros_like(param, dtype=torch.float32)
            hook = self._make_hook(id(param))
            if hasattr(param, "register_post_accumulate_grad_hook"):
                self.hooks.append(param.register_post_accumulate_grad_hook(hook))
            else:  # torch < 2.1: tensor hook sees the (unaccumulated) grad, identical for accum_grad 1
                self.hooks.append(param.register_hook(lambda grad, p=param, h=hook: h(p, grad)))

    def _make_hook(self, key: int):
        def hook(param, grad=None):
            grad = param.grad if grad is None else grad
            if grad is None:
                return
            acc = self.acc[key]
            scale = getattr(self.grad_scaler, "_scale", None)  # GradScaler: grads are scaled during backward
            g = grad.float()
            if scale is not None:
                g = g / scale.to(g.device)
            g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)  # dropped (overflow) steps contribute nothing
            acc.addcmul_(param.detach().float(), g)
            self.has_stats = True

        return hook

    def detach_hooks(self):
        for handle in self.hooks:
            handle.remove()
        self.hooks = []
        self.acc = {}
        self.has_stats = False

    def reset_importance(self):
        for acc in self.acc.values():
            acc.zero_()
        self.has_stats = False

    # -- permutation --
    def permute_all(self, use_stats: Optional[bool] = None) -> Dict[str, float]:
        """Permute every group (importance sort), reset tile observers, permute optimizer state. Returns stats."""
        use_stats = self.has_stats if use_stats is None else use_stats
        t0 = time.time()
        device_type = self.groups[0].producing.device.type if self.groups else "cpu"
        changes = {}
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
            for group in self.groups:
                acc = self.acc.get(id(group.producing)) if use_stats else None
                group.apply(group.importance(acc), self.optimizer)
                changes.setdefault(group.kind, []).append(group.last_tile_change)
        self.last_perm_seconds = time.time() - t0
        self.num_perms += 1
        stats = {kind: sum(v) / len(v) for kind, v in changes.items()}
        stats["seconds"] = self.last_perm_seconds
        stats["from_grad_stats"] = float(use_stats)
        return stats


def _optimizer_and_scaler(run_ctx):
    updater = getattr(getattr(run_ctx, "engine", None), "_updater", None)
    return getattr(updater, "optimizer", None), getattr(updater, "_grad_scaler", None)


def maybe_permute(model: nn.Module, run_ctx) -> Optional[Dict[str, float]]:
    """Call first thing in train_step. Permutes once at the first step of sub-epochs k * perm_every_subepochs
    (<= perm_until_subepoch), accumulates importance in between, and is a no-op when the fields are 0 / absent."""
    cfg = model.train_config
    every = int(getattr(cfg, "perm_every_subepochs", 0) or 0)
    until = int(getattr(cfg, "perm_until_subepoch", 0) or 0)
    if every <= 0:
        return None
    epoch = int(run_ctx.epoch)
    state: Optional[PermState] = getattr(model, "_perm_state", None)
    if epoch > until:
        if state is not None:
            state.detach_hooks()  # frozen: no more accumulation, ordinary training from here on
        return None
    if state is None:
        optimizer, scaler = _optimizer_and_scaler(run_ctx)
        state = PermState(model, optimizer=optimizer, grad_scaler=scaler)
        model._perm_state = state
    if state.optimizer is None:
        state.optimizer, state.grad_scaler = _optimizer_and_scaler(run_ctx)
    state.attach_hooks()
    if state.seen_epoch == epoch:
        return None
    state.seen_epoch = epoch  # first train step of this sub-epoch
    if epoch % every != 0 or state.last_perm_epoch == epoch:
        return None
    stats = state.permute_all()
    state.last_perm_epoch = epoch
    state.reset_importance()
    print(
        f"perm: sub-epoch {epoch}: re-tiled {len(state.groups)} groups in {stats['seconds']:.2f}s "
        f"({'grad stats' if stats['from_grad_stats'] else 'L2 fallback'}); tile change "
        + ", ".join(f"{k} {v:.2f}" for k, v in stats.items() if k not in ("seconds", "from_grad_stats"))
    )
    return stats
