"""Tiny CPU check: single converted linear, device vs digital output, per checkpoint."""
import sys, time, torch, numpy as np
import synaptogen_ml
from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear
from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings

if hasattr(synaptogen_ml, "set_readout_noise_model"):
    synaptogen_ml.set_readout_noise_model("legacy")
hs = DacAdcHardwareSettings(input_bits=8, output_precision_bits=4, output_range_bits=4,
                            hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0)
LAYERS = [("0.module_list.0", "linear_ff", "lin_1_in_quant"), ("0.module_list.1", "mhsa.out_proj", "mhsa.out_proj_in_quant"),
          ("5.module_list.0", "linear_ff", "lin_1_in_quant"), ("5.module_list.1", "mhsa.out_proj", "mhsa.out_proj_in_quant")]

class Shim: pass

for tag, path in [a.split("=") for a in sys.argv[1:]]:
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    for blk, lin, inq in LAYERS:
        p = f"conformer.module_list.{blk}."
        w = sd[p + lin + ".weight"].float(); b = sd.get(p + lin + ".bias")
        wmin, wmax = sd[p + lin + ".weight_quantizer.observer.min_val"], sd[p + lin + ".weight_quantizer.observer.max_val"]
        amin, amax = sd[p + inq + ".observer.min_val"], sd[p + inq + ".observer.max_val"]
        ws = (torch.maximum(-wmin, wmax) / 127.0).float()
        a_s = (torch.maximum(-amin, amax) / 127.0).float()
        wq_fn = lambda t, ws=ws: torch.clamp(torch.round(t / ws), -127, 127) * ws
        lq = Shim(); lq.weight = w; lq.bias = None; lq.weight_quantizer = Shim.__new__(Shim)
        class WQ:
            scale = ws
            def __call__(self, t): return wq_fn(t)
        lq.weight_quantizer = WQ()
        aq = Shim(); aq.scale = a_s; aq.quant_max = 127
        torch.manual_seed(0); np.random.seed(0)
        mem = TiledMemristorLinear(w.shape[1], w.shape[0], 8, hs, 128, 128, bias=False)
        t0 = time.time()
        mem.init_from_linear_quant(aq, lq, num_cycles_init=1, correction_settings=None)
        torch.manual_seed(1)
        res = []
        for std in (1.0, 3.0):
            x = torch.randn(100, w.shape[1]) * std
            xq = torch.clamp(torch.round(x / a_s), -127, 127) * a_s
            with torch.no_grad():
                dig = torch.nn.functional.linear(xq, wq_fn(w))
                dev = mem(xq)
            res.append((dig.pow(2).mean().sqrt().item(), ((dev - dig).pow(2).mean().sqrt() / dig.pow(2).mean().sqrt()).item(),
                        torch.corrcoef(torch.stack([dig.flatten(), dev.flatten()]))[0, 1].item()))
        lv = torch.round(w / ws)
        print(f"{tag:10s} {blk}.{lin:14s} in_range {a_s.item()*127:6.1f} nz {100*(lv!=0).float().mean():5.1f}% rms_lvl {lv.pow(2).mean().sqrt():5.1f} | "
              + " | ".join(f"dig_rms {r[0]:6.3f} relerr {r[1]:6.3f} corr {r[2]:5.3f}" for r in res) + f" ({time.time()-t0:.0f}s)", flush=True)
