"""CPU smoke test of the v17 skip shims (memristor_v17_dynmic_prec_skip_{tiles,arrays}); helpers from the v16 test.

Run: PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 -m <pkg>.qat_0711.claude.test_skip_empty_readout_v17
"""
import importlib
import sys

import torch

_pkg = __spec__.name.rsplit(".qat_0711", 1)[0]
t = importlib.import_module(f"{_pkg}.qat_0711.claude.test_skip_empty_readout")
skip = t.skip
_c = f"{_pkg}.qat_0711.claude."
GRANS = tuple(sys.argv[1:]) or ("tiles", "arrays", "bitlines")


def test_model_v17():
    from returnn.torch.context import init_forward_step_run_ctx

    cfg_mod = importlib.import_module(_c + "memristor_v17_dynmic_prec_cfg")
    plain_conv = importlib.import_module(_c + "memristor_v17_dynmic_prec")
    base_mod = importlib.import_module(_c + "memristor_v17_dynmic_prec_mem_inited")
    init_forward_step_run_ctx(device="cpu", engine=None, epoch=1)
    audio, lens = torch.randn(2, 16000, 1), torch.tensor([16000, 12000])
    for pname, pruning in [
        ("tiles0.4", cfg_mod.TilePruningConfig(start_epoch=1, tile_fraction=0.4, prune_before_quant=True)),
        ("unpruned", None),
    ]:
        cfg = t._make_config_dict(pruning)
        sd_plain, _ = t._convert(cfg, audio, lens, plain_conv)
        for gran in GRANS:
            conv_mod = importlib.import_module(_c + f"memristor_v17_dynmic_prec_skip_{gran}")
            sd, counts = t._convert(cfg, audio, lens, conv_mod)
            assert list(sd) == list(sd_plain)
            changed = [k for k in sd if not torch.equal(sd[k], sd_plain[k])]
            assert all(k.endswith(".r") for k in changed), changed[:5]
            for suffix in ("", "_no_outq"):
                rec_mod = importlib.import_module(_c + f"memristor_v17_dynmic_prec_skip_{gran}{suffix}_mem_inited")
                rec = rec_mod.Model(cfg, epoch=1, step=0)
                missing, unexpected = rec.load_state_dict(sd, strict=False)
                assert not missing, missing[:10]
                assert all("_out_quant" in k for k in unexpected) and (suffix or not unexpected), unexpected[:10]
                rec.prep_quant()
                rec.eval()
                with torch.no_grad():
                    log_probs, _ = rec(audio, lens)
                assert torch.isfinite(log_probs[0]).all()
                st = skip.skip_summary(rec.skip_empty_states)
                assert st["arrays"] - st["arrays_read"] == counts["arrays_marked"], (st, counts)
                print(f"v17 {pname} skip_{gran}{suffix}: marks {counts}, reads {st['arrays_read']}/{st['arrays']}")
        # unmarked conversion through the shim == plain v17 recognition module
        base = base_mod.Model(cfg, epoch=1, step=0)
        base.load_state_dict(sd_plain, strict=True)
        base.prep_quant()
        base.eval()
        rec = importlib.import_module(_c + "memristor_v17_dynmic_prec_skip_arrays_mem_inited").Model(cfg, epoch=1, step=0)
        rec.load_state_dict(sd_plain, strict=True)
        rec.prep_quant()
        rec.eval()
        torch.manual_seed(7)
        with torch.no_grad():
            ref, _ = base(audio, lens)
        torch.manual_seed(7)
        with torch.no_grad():
            out, _ = rec(audio, lens)
        assert torch.equal(ref[0], out[0]), (ref[0] - out[0]).abs().max()
        print(f"v17 {pname}: unmarked conversion through the shim bit-identical to the plain module")


if __name__ == "__main__":
    test_model_v17()
    print("OK")
