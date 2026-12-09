"""
v17 (integer weight precision) + one weight regulariser on the fp latent weights of the conformer LinearQuants
(2026-10-24, energy-pruning: regularised w8 bases for easier pruning).

Training module only: ``Model`` pops ``weight_regularizer`` from the model_config_dict (hashed; the rest is the
plain v17 config, so prior / recognition / conversion run the base ``memristor_v17_dynmic_prec`` on the stripped
dict and the state dict is unchanged = strict preload into the v16 pruning finetunes). ``train_step`` adds
``scale * value`` via run_ctx.mark_as_loss (no inv_norm_factor); the logged loss is the raw regulariser value.
  weight_regularizer = {"kind": "l1", "scale": lambda}           value = sum |w|
  weight_regularizer = {"kind": "grouplasso", "scale": lambda, "tile_size": 128}
                                                                 value = sum_tiles sqrt(n_tile) * ||W_tile||_F
Regularised: every LinearQuant below ``conformer.`` (FF lin_1/lin_2, MHSA W_i/W_o/pos, pconv_1/pconv_2 of all
blocks); frontend, final linear, biases and norms are not. All these matrices are exact multiples of 128 at dim 512
(asserted), so there are no ragged remainder tiles.
"""
import torch

from .memristor_v17_dynmic_prec import Model as _BaseModel, train_step as _base_train_step
from .memristor_v17_dynmic_prec_modules import LinearQuant

REG_KEY = "weight_regularizer"
EPS = 1e-12  # inside the sqrt: finite gradient for an all-zero tile


class Model(_BaseModel):
    def __init__(self, model_config_dict, **kwargs):
        d = dict(model_config_dict)
        reg = d.pop(REG_KEY)
        assert reg["kind"] in ("l1", "grouplasso"), reg
        super().__init__(d, **kwargs)
        self.weight_regularizer = reg
        self.regularized = [(n, m) for n, m in self.named_modules() if isinstance(m, LinearQuant) and n.startswith("conformer.")]
        assert self.regularized, "no conformer LinearQuant found"
        if reg["kind"] == "grouplasso":
            ts = reg["tile_size"]
            for n, m in self.regularized:
                assert m.weight.shape[0] % ts == 0 and m.weight.shape[1] % ts == 0, f"{n}: {tuple(m.weight.shape)} not tiled by {ts}"


def regularizer_value(model) -> torch.Tensor:
    """sum |w| (l1) or sum_tiles sqrt(n_tile) ||W_tile||_F (grouplasso) over the regularised weights, fp32"""
    reg = model.weight_regularizer
    total = torch.zeros((), device=model.regularized[0][1].weight.device)
    for _, m in model.regularized:
        w = m.weight.float()
        if reg["kind"] == "l1":
            total = total + w.abs().sum()
        else:
            ts = reg["tile_size"]
            norms = w.reshape(w.shape[0] // ts, ts, w.shape[1] // ts, ts).pow(2).sum(dim=(1, 3)).add(EPS).sqrt()
            total = total + ts * norms.sum()  # sqrt(n_tile) = ts for square tiles
    return total


def train_step(*, model: Model, data, run_ctx, **kwargs):
    _base_train_step(model=model, data=data, run_ctx=run_ctx, **kwargs)
    reg = model.weight_regularizer
    run_ctx.mark_as_loss(name=f"reg_{reg['kind']}", loss=regularizer_value(model), scale=reg["scale"])
