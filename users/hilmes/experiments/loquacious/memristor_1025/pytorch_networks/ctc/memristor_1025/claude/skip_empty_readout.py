# Port of librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/qat_0711/claude/skip_empty_readout.py (copied 2026-12-01 by energy-loq).
# Only package-relative imports are changed; keep in sync with the source by re-copying.
"""Empty crossbars are neither programmed-as-weights nor read (2026-11-18), without touching SynaptogenML.

A bit-slice array pair whose cells are all in the high-resistance state carries no weight, but the
stock ``TiledMemristorLinear.forward`` still reads and ADC-converts it, so its cell mismatch,
readout noise and ADC rounding are added to the layer output (weighted by 2^bit).

Conversion (``mark_empty_arrays``): wraps ``TiledMemristorLinear.init_from_linear_quant`` and sets
the cell states of every array that the mapping leaves empty to the marker ``UNPROGRAMMED_R``
(exactly 1.0, a value real programming never produces for a whole bit line). Emptiness is decided
from the integer weight levels, i.e. at mapping time; the cell states themselves cannot tell
(about 1.3e-5 of the HRS cells end below r = 0.5). Granularity:
  "tile":    all bit slices of a 128x128 tile whose weights are all zero (tile removed by the mask)
  "array":   every single bit-slice array pair without a programmed cell (e.g. empty top slices)
  "bitline": additionally single bit lines (one output of one array) without a programmed cell
Recognition (``install_skip_empty``): wraps ``forward`` of the array pairs (the stock loop calls
``self.memristors[i].forward`` explicitly), returns an exact zero for marked arrays and zeroes
marked bit lines. Covers the legacy and the fast-inference path, the per-channel subclass and
``MixedPrecisionTiledMemristorLinear`` (one TiledMemristorLinear per tile). No new state-dict keys.
With nothing marked the output is bit-identical to the stock module (same random draws).
Notes: observations/chains/energy-pruning.device_gap.md
"""
import contextlib
from typing import Dict, List

import torch

GRANULARITIES = ("tile", "array", "bitline")
UNPROGRAMMED_R = 1.0


def _mark(mem_lin: torch.nn.Module, levels_abs: torch.Tensor, granularity: str) -> Dict[str, int]:
    """levels_abs: [out, in] non-negative integer levels as programmed by init_from_linear_quant."""
    num_bits = mem_lin.weight_precision - 1
    n_in, n_out = mem_lin.memristor_inputs, mem_lin.memristor_outputs
    lv = torch.nn.functional.pad(
        levels_abs.t().long().cpu(),
        (0, mem_lin.output_tiling * n_out - levels_abs.shape[0], 0, mem_lin.input_tiling * n_in - levels_abs.shape[1]),
    )  # [in, out], padded like the stock mapping
    count = {"arrays": 0, "arrays_marked": 0, "bitlines_marked": 0}
    for j in range(mem_lin.input_tiling):
        for k in range(mem_lin.output_tiling):
            tile = lv[j * n_in : (j + 1) * n_in, k * n_out : (k + 1) * n_out]
            tile_used = bool(tile.any())
            for i, bit in enumerate(reversed(range(num_bits))):
                bitline_used = ((tile >> bit) & 1).any(dim=0)  # [O]
                array_used = bool(bitline_used.any())
                pair = mem_lin.memristors[mem_lin.get_memristor_index(i, j, k)]
                count["arrays"] += 1
                if not (tile_used if granularity == "tile" else array_used):
                    pair.pos.r.data.fill_(UNPROGRAMMED_R)
                    pair.neg.r.data.fill_(UNPROGRAMMED_R)
                    count["arrays_marked"] += 1
                elif granularity == "bitline" and not bool(bitline_used.all()):
                    pair.pos.r.data[..., ~bitline_used] = UNPROGRAMMED_R
                    pair.neg.r.data[..., ~bitline_used] = UNPROGRAMMED_R
                    count["bitlines_marked"] += int((~bitline_used).sum())
    return count


@contextlib.contextmanager
def mark_empty_arrays(granularity: str, counts: Dict[str, int] = None):
    """Inside the context every TiledMemristorLinear conversion marks its empty arrays."""
    assert granularity in GRANULARITIES, granularity
    from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear

    original = TiledMemristorLinear.init_from_linear_quant

    def init_from_linear_quant(self, activation_quant, linear_quant, num_cycles_init, correction_settings):
        original(
            self,
            activation_quant=activation_quant,
            linear_quant=linear_quant,
            num_cycles_init=num_cycles_init,
            correction_settings=correction_settings,
        )
        # same expression as the stock mapping, so the levels are exactly the programmed ones
        quant = linear_quant.weight_quantizer(linear_quant.weight).detach()
        levels_abs = torch.round(torch.absolute(quant / linear_quant.weight_quantizer.scale)).to(torch.int32)
        result = _mark(self, levels_abs, granularity)
        if counts is not None:
            for key, value in result.items():
                counts[key] = counts.get(key, 0) + value

    TiledMemristorLinear.init_from_linear_quant = init_from_linear_quant
    try:
        yield
    finally:
        TiledMemristorLinear.init_from_linear_quant = original


class _SkipState:
    """Per TiledMemristorLinear: lazily read markers, shared by the wrapped array forwards."""

    def __init__(self, owner: torch.nn.Module):
        self.owner = owner
        self.array_read: List[bool] = []
        self.bitline_mask: Dict[int, torch.Tensor] = {}
        self.ready = False

    def prepare(self):
        self.array_read, self.bitline_mask = [], {}
        for index, pair in enumerate(self.owner.memristors):
            marked = (pair.pos.r.detach() == UNPROGRAMMED_R) & (pair.neg.r.detach() == UNPROGRAMMED_R)  # [..., I, O]
            marked = marked.reshape(-1, marked.shape[-2], marked.shape[-1]).all(dim=0).all(dim=0)  # [O]
            self.array_read.append(not bool(marked.all()))
            if self.array_read[-1] and bool(marked.any()):
                self.bitline_mask[index] = ~marked
        self.ready = True

    def stats(self) -> Dict[str, int]:
        if not self.ready:
            self.prepare()
        return {
            "arrays": len(self.array_read),
            "arrays_read": sum(self.array_read),
            "bitlines_masked": int(sum((~m).sum().item() for m in self.bitline_mask.values())),
        }


def _wrap_pair(pair: torch.nn.Module, index: int, state: _SkipState):
    original_forward = pair.forward
    out_features = pair.pos.r.shape[-1]

    def forward(inputs: torch.Tensor, _orig=original_forward, _idx=index, _state=state, _out=out_features):
        if not _state.ready:
            _state.prepare()
        if not _state.array_read[_idx]:
            # not read: no current, no noise draw, the ADC converts an exact zero
            return torch.zeros(inputs.shape[:-1] + (_out,), dtype=inputs.dtype, device=inputs.device)
        out = _orig(inputs)
        mask = _state.bitline_mask.get(_idx)
        if mask is not None:
            out = out * mask.to(device=out.device, dtype=out.dtype)
        return out

    pair.forward = forward


def install_skip_empty(model: torch.nn.Module) -> List[_SkipState]:
    """Wrap all array pairs of all TiledMemristorLinear modules in ``model``; returns the states."""
    states = []
    for module in model.modules():
        # duck-typed: works for every SynaptogenML pin and the per-channel subclass
        if not (type(module).__name__.endswith("TiledMemristorLinear") and hasattr(module, "get_memristor_index")):
            continue
        assert not getattr(module, "_skip_empty_installed", False), "install_skip_empty called twice"
        state = _SkipState(module)
        for index, pair in enumerate(module.memristors):
            _wrap_pair(pair, index, state)
        module._skip_empty_installed = True
        states.append(state)
    assert states, "no TiledMemristorLinear found -- is this a *_mem_inited model?"
    return states


def skip_summary(states: List[_SkipState]) -> Dict[str, int]:
    total = {"arrays": 0, "arrays_read": 0, "bitlines_masked": 0}
    for state in states:
        for key, value in state.stats().items():
            total[key] += value
    return total
