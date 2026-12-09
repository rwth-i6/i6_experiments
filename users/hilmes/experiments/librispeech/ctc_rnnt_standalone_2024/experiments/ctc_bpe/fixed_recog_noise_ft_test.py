"""
CPU test of the noise_ft group in fixed_recog.py (no manager, no job is run, job dirs are only read).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/fixed_recog_noise_ft_test.py \
      [--only SUBSTR] [--skip-recipe-check]

0. recipe check: the noise_ft builder on the noise study's base (width/w8_512) gives the noise study's finetune hashes.
Per noise_ft training, from the exact returnn config the experiment builds:
1. preload opts: ignore_missing False, init_for_train, filename = the base job's final checkpoint (read-only).
2. MiniReturnn preload logic (strict=False + missing-key assert) and a full strict=True load into the v15 model.
3. nonoise row: eval-mode log-probs of the v15 finetune model == the v10 base model on the same checkpoint
   (w4: v15 quantizes MHSA q/k at activation_bit_prec 8, v10 at weight_bit_prec 4 -> equal once those are swapped).
4. train-mode forward + backward: finite loss and grads, non-zero grads on >= 98 % of the quantized weights.
5. noise active only in (a): dropout-free train-mode forwards differ between seeds in (a), are identical in (b).
6. v15 no_outq recognition shim builds for the row's recog config, keys = v15_mem_inited keys minus *_out_quant.
"""
import argparse
import copy
import gc
import importlib
import os
import sys
import time

import torch

_FR = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.fixed_recog"
_NET = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks"


def _model_import(job):
    """(module path, net_args) of the get_model PartialImport in the job's returnn config"""
    for collection in job.returnn_config.python_epilog:
        for obj in getattr(collection, "serializer_objects", []):
            if getattr(obj, "import_as", None) == "get_model":
                from i6_core.util import instanciate_delayed
                # delayed values (vocab size) resolved as when the returnn.config is written
                return obj.module, instanciate_delayed(copy.deepcopy(obj.hashed_arguments))
    raise AssertionError("no get_model import in returnn config")


def _no_dropout(cfg_dict):
    cfg = copy.deepcopy(cfg_dict)
    for k in ("att_weights_dropout", "conv_dropout", "ff_dropout", "mhsa_dropout", "final_dropout"):
        cfg[k] = 0.0
    return cfg


def _audio(seed=0):
    g = torch.Generator().manual_seed(seed)
    audio = torch.randn(2, 16000, 1, generator=g) * 0.1
    return audio, torch.tensor([16000, 12000])


def _quant_weights(model):
    return [(n, p) for n, p in model.named_parameters() if p.dim() >= 2 and "conformer.module_list" in n]


def _recipe_check(fr):
    fr.NOISE_FT_BASES = ("width/w8_512",)
    fr.NOISE_FT_UNIFBIT = {8: 0.1}
    jobs = fr.bpe_ls960_1015_fixed_recog(check_only=True)
    got = {k: j._sis_id().split(".")[-1] for k, j in jobs.items() if k.startswith("noise_ft/")}
    want = {"noise_ft/width_w8_512_unifbit0.1_ep1": "LHMh1h5QmXfn", "noise_ft/width_w8_512_nonoise": "VZ3EmleKiMda"}
    assert got == want, (got, want)
    print(f"[0] recipe check OK: builder on width/w8_512 = noise study finetunes {sorted(want.values())}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None)
    parser.add_argument("--skip-recipe-check", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    from returnn.torch.context import init_train_step_run_ctx

    fr = importlib.import_module(_FR)
    if not args.skip_recipe_check:
        _recipe_check(fr)
        fr = importlib.reload(fr)
    jobs = fr.bpe_ls960_1015_fixed_recog(check_only=True)
    ft_keys = [k for k in jobs if k.startswith("noise_ft/") and (args.only is None or args.only in k)]
    assert args.only or len(ft_keys) == 12, ft_keys
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    shim_mod = importlib.import_module(f"{_NET}.ctc.qat_0711.no_outq.memristor_v15_mem_inited")
    mem_mod = importlib.import_module(f"{_NET}.ctc.qat_0711.memristor_v15_mem_inited")
    v10_cache = {}
    n_ok = 0

    for key in ft_keys:
        job = jobs[key]
        is_noise = not key.endswith("_nonoise")
        base_key = next(b for b in fr.NOISE_FT_BASES if key.startswith("noise_ft/" + b.replace("/", "_") + "_"))
        print(f"\n=== {key} ({job._sis_id()}), base {base_key} ({jobs[base_key]._sis_id()})")
        # [1] preload opts
        preload = job.returnn_config.config["preload_from_files"]["model"]
        assert preload["ignore_missing"] is False and preload["init_for_train"] is True, preload
        assert set(preload) == {"filename", "init_for_train", "ignore_missing"}, preload
        ckpt = getattr(preload["filename"], "path", preload["filename"])  # PtCheckpoint -> tk.Path
        ckpt_path = ckpt.get_path()
        base_job = jobs[base_key]
        assert ckpt.creator is base_job, "preload is not the base training's checkpoint"
        assert ckpt_path.endswith(f"epoch.{base_job.returnn_config.config['learning_rates'].__len__():03d}.pt"), ckpt_path
        assert os.path.isfile(ckpt_path), ckpt_path
        module, net_args = _model_import(job)
        assert module.endswith("ctc.qat_0711.memristor_v15"), module
        cfg = net_args["model_config_dict"]
        assert cfg["module_list"] == ["ff", "mhsa", "conv", "ff"], cfg["module_list"]
        assert (cfg["weight_noise"] is not None) == is_noise, cfg["weight_noise"]
        print(f"[1] preload OK: {ckpt_path} (dim {cfg['conformer_size']}, {cfg['num_layers']} layers, "
              f"w{cfg['weight_bit_prec']}, noise {cfg['weight_noise']})")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]

        # [3, base side] v10 base model on the same checkpoint, eval mode
        base_module, base_net_args = _model_import(base_job)
        assert base_module.endswith("ctc.qat_0711.memristor_v10"), base_module
        if not is_noise:
            v10 = importlib.import_module(base_module).Model(base_net_args["model_config_dict"], epoch=1, step=0)
            v10.load_state_dict(state, strict=True)
            v10.eval()
            with torch.no_grad():
                ref_out, ref_len = v10(*_audio())
            v10_cache[key] = (ref_out[0].clone(), ref_len.clone())
            del ref_out
            if cfg["weight_bit_prec"] == cfg["activation_bit_prec"]:
                del v10
            gc.collect()

        # [2] MiniReturnn preload logic, then strict
        mod = importlib.import_module(module)
        model = mod.Model(cfg, epoch=1, step=0)
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not missing, f"missing keys (ignore_missing=False would crash): {missing[:10]}"
        assert not unexpected, f"unexpected keys: {unexpected[:10]}"
        model.load_state_dict(state, strict=True)
        print(f"[2] strict load OK: {len(state)} tensors, 0 missing, 0 unexpected")

        # [3] functional equivalence v10 base vs v15 finetune start (noise off only)
        if not is_noise:
            model.eval()
            with torch.no_grad():
                out, out_len = model(*_audio())
            ref_out, ref_len = v10_cache.pop(key)
            diff = (out[0] - ref_out).abs().max().item()
            assert torch.equal(out_len, ref_len)
            if cfg["weight_bit_prec"] == cfg["activation_bit_prec"]:
                assert diff < 1e-4, diff
                print(f"[3] v15 finetune start == v10 base: max |dlogp| = {diff:.2e}")
            else:
                # v10 quantizes MHSA q/k with weight_bit_prec, v12+ with activation_bit_prec: swap them back
                mods10, mods15 = dict(v10.named_modules()), dict(model.named_modules())
                swapped = [n for n in mods15 if n.endswith(("mhsa.q_quantizer", "mhsa.k_quantizer"))]
                orig = {n: mods15[n] for n in swapped}
                for n in swapped:
                    parent, attr = n.rsplit(".", 1)
                    setattr(mods15[parent], attr, mods10[n])
                with torch.no_grad():
                    out_sw, _ = model(*_audio())
                diff_sw = (out_sw[0] - ref_out).abs().max().item()
                for n, m in orig.items():
                    parent, attr = n.rsplit(".", 1)
                    setattr(mods15[parent], attr, m)
                del v10, out_sw
                assert diff_sw < 1e-4, diff_sw
                print(f"[3] v15 finetune start vs v10 base: max |dlogp| = {diff:.2e} (q/k dot quant w{cfg['weight_bit_prec']} -> "
                      f"a{cfg['activation_bit_prec']}); with v10's {len(swapped)} q/k quantizers swapped in: {diff_sw:.2e}")

        # [4] train-mode forward + backward
        model.train()
        torch.manual_seed(0)
        out, out_len = model(*_audio())
        labels = torch.randint(0, cfg["label_target_size"], (2, 5))
        loss = torch.nn.functional.ctc_loss(
            out[0].permute(1, 0, 2), labels, input_lengths=out_len, target_lengths=torch.tensor([5, 4]),
            blank=cfg["label_target_size"], reduction="sum", zero_infinity=True,
        )
        loss.backward()
        assert torch.isfinite(loss), loss
        weights = _quant_weights(model)
        bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        zero = [n for n, p in weights if p.grad is None or p.grad.abs().sum() == 0]
        # random audio can leave a whole quantized FF input at 0 (dim 1536 l5 ff2); a detached graph zeroes all
        assert not bad and len(zero) <= 0.02 * len(weights), (bad[:5], zero[:5])
        print(f"[4] fwd+bwd OK: loss {loss.item():.1f}, {len(weights)} quantized weights, all grads finite, "
              f"{len(weights) - len(zero)} non-zero" + (f" (zero: {zero})" if zero else ""))
        del out, loss, weights
        model = None  # free before the dropout-free copy (dim 1536 on a 32 GB node)
        gc.collect()

        # [5] noise activity: dropout-free model, same input, different seeds
        model_nd = mod.Model(_no_dropout(cfg), epoch=1, step=0)
        model_nd.load_state_dict(state, strict=True)
        del state
        gc.collect()
        model_nd.train()
        with torch.no_grad():
            model_nd(*_audio())  # observers settle
            outs = []
            for seed in (1, 2):
                torch.manual_seed(seed)
                outs.append(model_nd(*_audio())[0][0])
        differs = not torch.equal(outs[0], outs[1])
        assert differs == is_noise, (key, differs)
        print(f"[5] train-mode outputs {'differ' if differs else 'identical'} across seeds "
              f"(max diff {(outs[0] - outs[1]).abs().max().item():.2e}) -> noise {'ON' if is_noise else 'OFF'}")
        del model_nd, outs
        gc.collect()

        # [6] no_outq recognition shim on the recog (noise-free) config
        recog_cfg = copy.deepcopy(cfg)
        recog_cfg["weight_noise"] = None
        # one model at a time: the tiled mem_inited model is large at dim 1536
        base_keys = set(mem_mod.Model(recog_cfg, epoch=1, step=0).state_dict())
        gc.collect()
        shim = shim_mod.Model(recog_cfg, epoch=1, step=0)
        assert isinstance(shim, mem_mod.Model)
        expect = {k for k in base_keys if not any(p.endswith("_out_quant") for p in k.split("."))}
        assert set(shim.state_dict()) == expect, sorted(set(shim.state_dict()) ^ expect)[:10]
        print(f"[6] no_outq shim OK: {len(expect)} keys = v15_mem_inited {len(base_keys)} minus {len(base_keys) - len(expect)} out-quant")
        del shim
        gc.collect()
        n_ok += 1

    print(f"\n{n_ok}/{len(ft_keys)} noise_ft trainings OK, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
