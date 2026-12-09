"""
CPU test of quant_output.py and the claude/memristor_v{10,11,15}_qout{,8}_v1 modules (no manager, no job is run).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/quant_output_test.py [--full]

1. Graph (check_only): 8 trainings, all on the HPC path, none started; configs: quantize_output, learning-rate
   lengths, strict preloads, noise only in training.
2. Per arm (2-layer models): output-layer bits; the scratch state loads strictly into its v15 finetune module.
3. Retrofit: the float v10 w8 100p checkpoint -> QuantizeOutputInitJob transform -> strict load into v15 qout.
4. Device path per arm: conversion module prep_quant -> converted state loads into the no_outq _mem_inited module
   without missing keys -> prep_quant + forward give [B, T, 185] log-probs (output layer on the memristor).
5. (--real) Real weights: retrofit w8 (12 layers) digital vs device log-probs on random audio (finite, close).
--full: also builds the eval graph (check_only=False) and counts the jobs that do not exist yet.
--arms=w4_qout8,...: run step 2/4 only for these arms (the CPU memristor forward is slow); default all.
"""
import copy
import importlib
import os
import sys
from dataclasses import asdict

import torch

_QO = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.quant_output"
_NET = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks."
_W8_FLOAT_CKPT = "/work/asr4/hilmes/sis_work_folder/asr_2023/i6_core/returnn/training/ReturnnTrainingJob.b4JUc3ZKBZ4S/output/models/epoch.1000.pt"


class _NoTorchMemristor:
    """the cluster has only the SynaptogenML pin; locally recipe/torch_memristor would win the try-import"""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == "torch_memristor" or name.startswith("torch_memristor."):
            raise ModuleNotFoundError(name)
        return None


def _block_torch_memristor():
    for name in [n for n in sys.modules if n == "torch_memristor" or n.startswith("torch_memristor.")]:
        del sys.modules[name]
    sys.meta_path.insert(0, _NoTorchMemristor)


def _module(name):
    return importlib.import_module(_NET + name)


def _cfg(model_config_dict, num_layers=None):
    from i6_core.util import instanciate_delayed

    cfg = instanciate_delayed(copy.deepcopy(model_config_dict))
    for key in ("att_weights_dropout", "conv_dropout", "ff_dropout", "mhsa_dropout", "final_dropout"):
        cfg[key] = 0.0
    if num_layers is not None:
        cfg["num_layers"] = num_layers
    return cfg


def _recog_cfg(row, num_layers=None):
    """as run_memristor_cycle_eval (cycle 1): recog config class, recog DAC settings"""
    from i6_core.util import instanciate_delayed
    from synaptogen_ml.memristor_modules import DacAdcHardwareSettings

    d = dict(row["model_config"].__dict__)
    d.pop("pos_enc_converter_hardware_settings", None)
    cfg = row["recog_config_class"](**d, pos_enc_converter_hardware_settings=None)
    cfg.converter_hardware_settings = DacAdcHardwareSettings(
        input_bits=8, output_precision_bits=4, output_range_bits=4, hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )
    cfg.num_cycles = 1
    cfg.pos_enc_converter_hardware_settings = DacAdcHardwareSettings(
        input_bits=8, output_precision_bits=1, output_range_bits=7, hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )
    return _cfg(instanciate_delayed(asdict(cfg)), num_layers)


def _audio(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, 16000, 1, generator=generator) * 0.1, torch.tensor([16000, 12000])


def _calibrate(model, passes=2):
    model.train()
    with torch.no_grad():
        for seed in range(passes):
            model(*_audio(seed))
    model.eval()


def _log_probs(model):
    with torch.no_grad():
        out, _ = model(*_audio(7))
    return out[-1] if isinstance(out, (list, tuple)) else out


def _device_path(row, state, num_layers, label):
    """conversion module prep_quant -> no_outq mem_inited module; returns device log-probs"""
    recog_cfg = _recog_cfg(row, num_layers)
    conv = _module(row["recog_module"]).Model(copy.deepcopy(recog_cfg), epoch=1, step=0)
    missing, unexpected = conv.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (label, missing, unexpected)
    conv.eval()
    conv.prep_quant()
    converted = conv.state_dict()
    shim = "ctc.qat_0711.no_outq." + row["recog_module"].split(".")[-1] + "_mem_inited"
    mem = _module(shim).Model(copy.deepcopy(recog_cfg), epoch=1, step=0)
    missing, unexpected = mem.load_state_dict(converted, strict=False)
    assert not missing, (label, missing)
    assert all("_out_quant" in key or key.startswith("final_linear.0.2.") for key in unexpected), (label, unexpected)
    mem.prep_quant()
    mem.eval()
    assert type(mem.final_linear[0][2]).__name__ == "Identity", "output out-quant not stripped"
    return mem, _log_probs(mem)


def main():
    from returnn.torch.context import init_train_step_run_ctx
    from i6_experiments.users.hilmes.tools.checkpoint_transforms import float_output_to_quant_output

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    study = importlib.import_module(_QO)
    jobs, rows, fixed_jobs = study.bpe_ls960_1201_quant_output(check_only=True)

    # ---- 1. graph + configs ----
    assert sorted(jobs) == sorted(
        [f"scratch/w{b}_{study._qout_suffix(o)}" for b, o in study.SCRATCH_ARMS]
        + [f"noise_ft/w{b}_{study._qout_suffix(o)}" for b, o in study.SCRATCH_ARMS]
        + [f"retrofit/w{b}" for b in study.RETROFIT_BITS]
    ), sorted(jobs)
    for key, job in jobs.items():
        row = rows[key]
        cfg = row["train_args"]["net_args"]["model_config_dict"]
        train_config = row["train_args"]["config"]
        assert cfg["quantize_output"] is True and row["model_config"].quantize_output is True, key
        assert len(train_config["learning_rates"]) == row["epochs"], (key, len(train_config["learning_rates"]))
        assert getattr(job, "move_to_hpc", False) and getattr(job, "use_new_partition", False), key
        if key.startswith("scratch"):
            assert "preload_from_files" not in train_config, key
        else:
            preload = train_config["preload_from_files"]["model"]
            assert preload["ignore_missing"] is False and preload["init_for_train"] is True, key
            assert cfg["weight_noise"] is not None and row["model_config"].weight_noise is None, key
            assert row["digital_train_args"]["net_args"]["model_config_dict"]["weight_noise"] is None, key
        print(f"    {key:<20} {job._sis_id().split('.')[-1]}  {row['train_args']['network_module']:<45} "
              f"time {job.rqmt['time']} h  dir exists: {os.path.isdir(job._sis_path())}")
    print(f"[1] graph + configs OK ({len(jobs)} trainings)")
    _block_torch_memristor()

    # ---- 2. + 4. per arm, 2-layer models ----
    arms = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--arms=")), None)
    for body_bits, output_bits in study.SCRATCH_ARMS:
        suffix = study._qout_suffix(output_bits)
        if arms is not None and f"w{body_bits}_{suffix}" not in arms:
            continue
        scratch_row, ft_row = rows[f"scratch/w{body_bits}_{suffix}"], rows[f"noise_ft/w{body_bits}_{suffix}"]
        scratch = _module(scratch_row["train_args"]["network_module"]).Model(
            _cfg(scratch_row["train_args"]["net_args"]["model_config_dict"], 2), epoch=1, step=0)
        assert scratch.lin_out[0].weight_bit_prec == (output_bits or body_bits), (suffix, scratch.lin_out[0].weight_bit_prec)
        _calibrate(scratch)
        digital = _log_probs(scratch)
        ft = _module(ft_row["train_args"]["network_module"]).Model(
            _cfg(ft_row["train_args"]["net_args"]["model_config_dict"], 2), epoch=1, step=0)
        ft.load_state_dict(scratch.state_dict(), strict=True)
        assert ft.lin_out[0].weight_bit_prec == (output_bits or body_bits)
        mem, device = _device_path(scratch_row, scratch.state_dict(), 2, f"scratch w{body_bits} {suffix}")
        assert mem.lin_out.weight_precision == (output_bits or body_bits), mem.lin_out.weight_precision
        assert device.shape == digital.shape and device.shape[-1] == scratch.lin_out[0].out_features and torch.isfinite(device).all(), device.shape
        mem_ft, device_ft = _device_path(ft_row, ft.state_dict(), 2, f"noise_ft w{body_bits} {suffix}")
        assert mem_ft.lin_out.weight_precision == (output_bits or body_bits)
        assert device_ft.shape[-1] == ft.lin_out[0].out_features and torch.isfinite(device_ft).all()
        print(f"[2/4] w{body_bits} {suffix}: output bits {output_bits or body_bits}, strict v10 -> v15, device path OK "
              f"(scratch + noise_ft), log-probs {tuple(device.shape)}")

    # ---- 3. + 5. retrofit with real weights ----
    row = rows["retrofit/w8"]
    state = torch.load(_W8_FLOAT_CKPT, map_location="cpu", weights_only=False)["model"]
    info = float_output_to_quant_output(state)
    model = _module(row["train_args"]["network_module"]).Model(_cfg(row["digital_train_args"]["net_args"]["model_config_dict"]),
                                                               epoch=1, step=0)
    model.load_state_dict(state, strict=True)
    print(f"[3] retrofit transform -> strict v15 qout load OK ({info['renamed']})")
    if "--real" in sys.argv:
        # 12-layer memristor forward on CPU: >30 min with all cores, so opt-in and limited to 4 threads
        torch.set_num_threads(4)
        _calibrate(model)
        digital = _log_probs(model)
        _, device = _device_path(row, model.state_dict(), None, "retrofit w8 real")
        agree = (digital.argmax(-1) == device.argmax(-1)).float().mean().item()
        corr = torch.corrcoef(torch.stack([digital.flatten(), device.flatten()]))[0, 1].item()
        print(f"[5] real w8 weights, digital vs device: argmax agreement {agree:.3f}, log-prob corr {corr:.3f}, "
              f"mean |diff| {(digital - device).abs().mean():.3f}")
        assert torch.isfinite(device).all() and corr > 0.9, (agree, corr)

    if "--full" in sys.argv:
        from collections import defaultdict
        from sisyphus import graph

        study.bpe_ls960_1201_quant_output(check_only=False)
        seen, stack, new = {}, [], defaultdict(int)
        for target in graph.graph.targets:
            stack += [p.creator for p in target.required if getattr(p, "creator", None) is not None]
        while stack:
            job = stack.pop()
            if job is None or job._sis_id() in seen:
                continue
            seen[job._sis_id()] = job
            if not any(os.path.isfile(os.path.join(job._sis_path(), m)) for m in ("finished", "finished.tar.gz")):
                new[type(job).__name__] += 1
            if type(job).__name__ == "ReturnnTrainingJob":
                continue
            stack += [i.creator for i in job._sis_inputs if getattr(i, "creator", None) is not None]
        print(f"[full] {len(seen)} jobs reachable, not finished yet per class: {dict(new)}")
    print("RESULT OK")


if __name__ == "__main__":
    main()
