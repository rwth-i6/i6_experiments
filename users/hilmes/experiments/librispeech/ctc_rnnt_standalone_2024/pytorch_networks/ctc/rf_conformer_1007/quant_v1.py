"""
RF (RETURNN frontend, mainline) port of the v17 per-tensor QAT quantizers, scalar bit width, symmetric qint8:
MinMax observer (cumulative, train-flag gated) + fake-quant with STE (gradient = in-range mask).

Native reference: qat_0711/claude/memristor_v17_dynmic_prec_modules.py (ActivationQuantizer, WeightQuantizer,
_fast_qparams); plain-op formulas as in graph_1006/traceable_quant_v1.py. Verification + rationale:
observations/chains/rf_port_m3_quant_state.md, tests in test_quant_v1.py.

Packed / graph capture:
- observer reductions run over ALL dims of the input, so packed gaps / bound-buffer junk are masked by the packed
  backend (neutral fill) and padded frames by the padded masking: observers see real frames only (per-sequence).
- state = auxiliary rf.Parameter (torch buffers) updated via Parameter.assign: allowed under static tracing.
- no host syncs, no python branches on device values.

State dict (RF module -> native, per quantizer `q`):
  q.observer.min_val -> <native q>.observer.min_val   (fp32, shape ())
  q.observer.max_val -> <native q>.observer.max_val   (fp32, shape ())
  (none)             -> <native q>.observer.eps = torch.tensor([OBSERVER_EPS])  (constant, shape [1])
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

from returnn.tensor import Tensor, Dim
import returnn.frontend as rf

__all__ = [
    "OBSERVER_EPS",
    "quant_range",
    "symmetric_scale",
    "fake_quant_per_tensor",
    "MinMaxObserverV1",
    "FakeQuantPerTensorV1",
    "ActivationQuantizerV1",
    "WeightQuantizerV1",
    "rel_pos_observer_mask",
]

OBSERVER_EPS = 2.0**-23  # = torch.finfo(torch.float32).eps = native observer.eps


def quant_range(bit_prec: int) -> Tuple[int, int]:
    """qint8 symmetric range as native get_quantization_range_from_bit_precision, e.g. 8 -> (-127, 127)"""
    assert isinstance(bit_prec, int) and 2 <= bit_prec <= 8, f"integer bit precision 2..8 (qint8), got {bit_prec!r}"
    return -(2 ** (bit_prec - 1)) + 1, 2 ** (bit_prec - 1) - 1


def symmetric_scale(min_val: Tensor, max_val: Tensor, quant_min: int, quant_max: int) -> Tensor:
    """= native _fast_qparams, symmetric branch (zero point is 0)"""
    min_neg = rf.minimum(min_val, 0.0)
    max_pos = rf.maximum(max_val, 0.0)
    max_pos = rf.maximum(-min_neg, max_pos)
    return rf.maximum(max_pos / (float(quant_max - quant_min) / 2), OBSERVER_EPS)


def fake_quant_per_tensor(source: Tensor, scale: Tensor, quant_min: int, quant_max: int) -> Tensor:
    """
    = torch.fake_quantize_per_tensor_affine with zero point 0:
    round_half_even(x * (1/scale)), clamp, * scale; gradient = in-range mask (STE)
    """
    x = rf.stop_gradient(source)
    scale = rf.stop_gradient(scale)
    q = rf.round(x * (1.0 / scale))
    out = rf.clip_by_value(q, float(quant_min), float(quant_max)) * scale
    in_range = rf.logical_and(q >= float(quant_min), q <= float(quant_max))
    # forward value: out + 0 (also maps -0.0 to +0.0, as the int cast in the aten op does)
    return out + (source - x) * rf.cast(in_range, source.dtype)


class MinMaxObserverV1(rf.Module):
    """
    = torch.ao MinMaxObserver (per tensor, no moving average): cumulative running min/max, fp32.
    Initial min_val=+inf, max_val=-inf (an unobserved quantizer then has scale = eps, as native).
    """

    def __init__(self):
        super().__init__()
        self.min_val = rf.Parameter((), dtype="float32", auxiliary=True)
        self.min_val.initial = float("inf")
        self.max_val = rf.Parameter((), dtype="float32", auxiliary=True)
        self.max_val.initial = float("-inf")

    def update(self, source: Tensor, *, mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """
        Observe source (all dims; padded/packed frames excluded), assign the new running min/max and return them.

        :param mask: optional bool, dims a subset of source.dims, True = observe; replaces the default seq masking
        """
        x = rf.cast(rf.stop_gradient(source), "float32")
        if mask is None:
            cur_min = rf.reduce_min(x, axis=x.dims)
            cur_max = rf.reduce_max(x, axis=x.dims)
        else:
            cur_min = rf.reduce_min(rf.where(mask, x, float("inf")), axis=x.dims, use_mask=False)
            cur_max = rf.reduce_max(rf.where(mask, x, float("-inf")), axis=x.dims, use_mask=False)
        new_min = rf.minimum(cur_min, self.min_val)
        new_max = rf.maximum(cur_max, self.max_val)
        self.min_val.assign(new_min)
        self.max_val.assign(new_max)
        return new_min, new_max


class FakeQuantPerTensorV1(rf.Module):
    """
    Per-tensor symmetric qint8 fake-quant with MinMax observer (native ActivationQuantizer / WeightQuantizer with
    method "per_tensor_symmetric", moving_avrg None). Output float32 (input cast first, as native under autocast).
    The observer updates iff the run ctx train flag is set (native: module.training).
    """

    def __init__(self, *, bit_prec: int = 8):
        super().__init__()
        self.bit_prec = bit_prec
        self.quant_min, self.quant_max = quant_range(bit_prec)
        self.observer = MinMaxObserverV1()

    def scale(self) -> Tensor:
        """scale from the current observer state (no update)"""
        return symmetric_scale(self.observer.min_val, self.observer.max_val, self.quant_min, self.quant_max)

    def __call__(self, source: Tensor, *, observer_mask: Optional[Tensor] = None) -> Tensor:
        source = rf.cast(source, "float32")
        train_flag = rf.get_run_ctx().is_train_flag_enabled(func=FakeQuantPerTensorV1.__call__)
        min_val, max_val = rf.cond(
            train_flag,
            lambda: self.observer.update(source, mask=observer_mask),
            lambda: (self.observer.min_val, self.observer.max_val),
        )
        scale = symmetric_scale(min_val, max_val, self.quant_min, self.quant_max)
        return fake_quant_per_tensor(source, scale, self.quant_min, self.quant_max)


class ActivationQuantizerV1(FakeQuantPerTensorV1):
    """native ActivationQuantizer (*_quant modules, e.g. lin_1_in_quant); observer_mask for REL (learn_emb_out)"""


class WeightQuantizerV1(FakeQuantPerTensorV1):
    """native WeightQuantizer (LinearQuant / Conv1dQuant .weight_quantizer); input = the fp32 master weight"""

    def __call__(self, source: Tensor, *, observer_mask: Optional[Tensor] = None) -> Tensor:
        assert observer_mask is None, "weights are observed fully"
        return super().__call__(source)


def rel_pos_observer_mask(
    rel_dim: Dim, seq_lens: Union[Tensor, Dim, int], *, device: Optional[str] = None
) -> Tensor:
    """
    For the learn_emb_out observer: rows of a centered rel-pos layout (rel_dim = 2N-1 rows, distance 0 in the middle,
    N = max len eager or capacity under capture) with |distance| < max(seq_lens), as the native 2T-1 rows.
    Pure device ops (no host sync).

    :param rel_dim: the rel-pos dim (odd size)
    :param seq_lens: [batch] lens of the encoder time dim, or that Dim, or a static int
    :return: bool [rel_dim]
    """
    if device is None:
        device = rf.get_default_device()
    idx = rf.range_over_dim(rel_dim, dtype="int32", device=device)
    last = rf.reduce_max(idx, axis=rel_dim, use_mask=False)  # 2N-2, device scalar
    two_dist = rf.abs(idx * 2 - last)  # 2 * |row - center|
    if isinstance(seq_lens, Dim):
        seq_lens = seq_lens.dyn_size_ext if seq_lens.dyn_size_ext is not None else seq_lens.dimension
    if isinstance(seq_lens, int):
        max_len = rf.convert_to_tensor(seq_lens, dtype="int32", device=device)
    else:
        max_len = rf.reduce_max(seq_lens, axis=seq_lens.dims, use_mask=False) if seq_lens.dims else seq_lens
        max_len = rf.copy_to_device(rf.cast(max_len, "int32"), device)
    return two_dist < max_len * 2
