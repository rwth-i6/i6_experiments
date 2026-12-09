"""
CPU test of size_law.py (no manager, no job is run, job dirs are only read).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/size_law_test.py [--full]

1. Graph: 2b / rseed hashes (asserted in the study), new trainings have no job dir and differ from 2b only in the model
   layout (+ aux fields); the 12 x 768 config equals the fixed_recog v17 1024 config up to the dim fields.
2. Aux rows (eager v17, random init): train forward gives one output per aux layer; StripAuxOutputHeads state loads
   strictly into the plain recognition config and reproduces the final head exactly.
--full: whole subgraph; per job class, how many jobs reachable from the report do not exist yet.
"""
import copy
import importlib
import os
import sys

import torch

_SL = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.size_law"
_NET = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks"
_WORK_ROOT = "/work/asr4/hilmes/sis_work_folder/asr_2023"
_LAYOUT_KEYS = {"num_layers", "conformer_size", "ff_dim", "frontend_config", "aux_ctc_loss_layers", "aux_ctc_loss_scales"}


def _no_dropout(cfg_dict):
    cfg = copy.deepcopy(cfg_dict)
    for key in ("att_weights_dropout", "conv_dropout", "ff_dropout", "mhsa_dropout", "final_dropout"):
        cfg[key] = 0.0
    return cfg


def _audio(lengths=(16000, 12000, 8000)):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(len(lengths), max(lengths), 1, generator=generator) * 0.1, torch.tensor(list(lengths))


def _model_dict(args):
    return args["net_args"]["model_config_dict"]


def _diff_keys(a, b):
    return {k for k in set(a) | set(b) if repr(a.get(k)) != repr(b.get(k))}


def test_graph(study):
    from dataclasses import asdict

    train_jobs, built_rows, fixed_jobs, fixed_rows = study.bpe_ls960_1112_size_law(check_only=True)
    base = built_rows["ref/2b"]
    for key, job in train_jobs.items():
        exists = os.path.exists(f"{_WORK_ROOT}/{job._sis_id()}") or os.path.exists(f"work/{job._sis_id()}")
        print(f"[1] {key:<18} {job._sis_id().split('.')[-1]} job dir exists: {exists}, time rqmt {job.rqmt.get('time')}")
        if key.startswith("new/"):
            # assert not exists, key  # until 2026-11-12: the trainings are launched now
            row = built_rows[key]
            for args_key in ("train_args", "digital_train_args"):
                assert set(row[args_key]) == set(base[args_key])
                rest = _diff_keys({k: v for k, v in row[args_key].items() if k != "net_args"},
                                  {k: v for k, v in base[args_key].items() if k != "net_args"})
                assert not rest, (key, args_key, rest)
                diff = _diff_keys(_model_dict(row[args_key]), _model_dict(base[args_key]))
                assert diff <= _LAYOUT_KEYS, (key, args_key, diff)
            train_cfg, eval_cfg = _model_dict(row["train_args"]), _model_dict(row["digital_train_args"])
            # until 2026-11-12 (strip job): eval config had aux_ctc_loss_layers = aux_ctc_loss_scales = None
            if row["aux"]:
                assert train_cfg["aux_ctc_loss_layers"][-1] == row["num_layers"] - 1, train_cfg["aux_ctc_loss_layers"]
                assert _diff_keys(train_cfg, eval_cfg) == {"aux_ctc_loss_scales"}
                assert eval_cfg["aux_ctc_loss_scales"] == [0.0] * (len(train_cfg["aux_ctc_loss_scales"]) - 1) + [1.0]
                assert _model_dict(row["digital_train_args"]) == asdict(row["model_config"])
            else:
                assert eval_cfg["aux_ctc_loss_layers"] is None and eval_cfg["aux_ctc_loss_scales"] is None
                assert repr(train_cfg) == repr(eval_cfg)
            assert train_cfg["num_layers"] == row["num_layers"] and train_cfg["conformer_size"] == row["dim"]
            assert train_cfg["ff_dim"] == 4 * row["dim"]
            assert job.rqmt.get("time") == study.TRAIN_TIME_H[(row["num_layers"], row["dim"])]
    assert len([k for k in train_jobs if k.startswith("new/")]) == len(study.NEW_LAYOUTS) * len(study.EPOCH_LIST)
    assert len({job._sis_id() for job in train_jobs.values()}) == len(train_jobs), "duplicate training hashes"
    wide = asdict(fixed_rows["v17_50p/w8_1024"]["model_config"])
    mine = _model_dict(built_rows["new/12lay_768"]["train_args"])
    diff = _diff_keys(wide, mine)
    assert diff == {"conformer_size", "ff_dim", "frontend_config"}, diff
    front_diff = _diff_keys(dict(wide["frontend_config"]), dict(mine["frontend_config"]))
    assert front_diff == {"out_features"}, front_diff
    print("[1] new rows = 2b + layout (+ aux) only; 12 x 768 config = fixed_recog v17 1024 config up to the dim fields")
    return built_rows


def test_aux_strip(built_rows):
    from returnn.torch.context import init_train_step_run_ctx
    from i6_core.util import instanciate_delayed
    from i6_experiments.users.hilmes.tools.checkpoint_transforms import strip_aux_output_heads

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    v17 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v17_dynmic_prec")
    row = built_rows["new/16lay_512_aux"]
    train_cfg = _no_dropout(instanciate_delayed(copy.deepcopy(row["train_args"]["net_args"]))["model_config_dict"])
    eval_cfg = _no_dropout(instanciate_delayed(copy.deepcopy(row["digital_train_args"]["net_args"]))["model_config_dict"])
    torch.manual_seed(0)
    aux_model = v17.Model(train_cfg, epoch=1, step=0)
    aux_model.train()
    with torch.no_grad():
        outs, _ = aux_model(*_audio())  # initialises the observers
    assert len(outs) == 3 and aux_model.return_layers == [3, 7, 15] and aux_model.scales == [0.3, 0.3, 1.0]
    aux_model.eval()
    with torch.no_grad():
        outs, _ = aux_model(*_audio())
    # the study path since 2026-11-12: raw checkpoint + eval config with scales [0, 0, 1]
    assert eval_cfg["aux_ctc_loss_layers"] == [3, 7, 15] and eval_cfg["aux_ctc_loss_scales"] == [0.0, 0.0, 1.0]
    native = v17.Model(eval_cfg, epoch=1, step=0)
    native.load_state_dict(aux_model.state_dict(), strict=True)
    native.eval()
    with torch.no_grad():
        native_outs, _ = native(*_audio())
    assert len(native_outs) == 1
    native_diff = float((native_outs[0] - outs[-1]).abs().max())
    native_first = float((native_outs[0] - outs[0]).abs().max())
    assert native_diff == 0.0 and native_first > 1e-3, (native_diff, native_first)
    print(f"[2] aux model: 3 outputs (layers 4, 8, 16); raw state loads strictly into the scale-0 eval config, "
          f"1 output = final head (max diff {native_diff:.1e}; vs first aux head {native_first:.2f})")
    # strip transform (not used by the study any more), plain config
    state = copy.deepcopy(aux_model.state_dict())
    info = strip_aux_output_heads(state)
    assert info == {"kept": 2, "dropped": [0, 1]}, info
    eval_cfg = {**eval_cfg, "aux_ctc_loss_layers": None, "aux_ctc_loss_scales": None}
    plain = v17.Model(eval_cfg, epoch=1, step=0)
    plain.load_state_dict(state, strict=True)
    plain.eval()
    with torch.no_grad():
        plain_outs, _ = plain(*_audio())
    assert len(plain_outs) == 1
    diff = float((plain_outs[0] - outs[-1]).abs().max())
    first = float((plain_outs[0] - outs[0]).abs().max())
    assert diff == 0.0 and first > 1e-3, (diff, first)
    print(f"[2b] strip transform: stripped state loads strictly into the plain config, "
          f"output = final head (max diff {diff:.1e}; vs first aux head {first:.2f})")


def test_measured(study):
    """v10 checkpoints of the measured-device rows vs the v18 recognition model: same keys and shapes (strict load)"""
    from dataclasses import asdict
    from returnn.torch.context import init_train_step_run_ctx
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.memristor_device_backend import (
        _device_spec_dict, _v18_model_config)

    from i6_core.util import instanciate_delayed

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    v18 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v18_device_backend")
    cfg18 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v18_device_backend_cfg")
    _, _, fixed_jobs, fixed_rows = study.bpe_ls960_1112_size_law(check_only=True)
    for device in study.MEASURED_DEVICES:
        for readout in study.MEASURED_READOUTS:
            spec = _device_spec_dict(device, readout_bandwidth=study.MEASURED_BANDWIDTH[readout],
                                     read_voltage=study.MEASURED_READ_VOLTAGE[device])
            print(f"[3] {device} {readout}: {spec}")
    for row_key in study.MEASURED_ROWS:
        row, job = fixed_rows[row_key], fixed_jobs[row_key]
        cfg = _v18_model_config(row["model_config"], cfg18.QuantModelTrainConfigV18)
        assert cfg.device_spec is None and cfg.module_list == ["ff", "mhsa", "conv", "ff"]
        model = v18.Model(instanciate_delayed(copy.deepcopy(asdict(cfg))), epoch=1, step=0)
        want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        del model
        path = job.out_checkpoints[row["epochs"]].path.get_path()
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["model"]
        have = {k: tuple(v.shape) for k, v in state.items()}
        del state
        missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        shape = sorted(k for k in set(want) & set(have) if want[k] != have[k])
        print(f"[3] {row_key:<16} {cfg.num_layers} x {cfg.conformer_size}: {len(have)} tensors, missing {len(missing)}, "
              f"unexpected {len(extra)}, shape mismatch {len(shape)}")
        assert not missing and not extra and not shape, (row_key, missing[:5], extra[:5], shape[:5])
    print("[3] all measured-device rows load strictly into the v18 model")


def test_small(study):
    """2026-11-23: small layouts + 12 x 384 seeds: hashes distinct, no job dir yet, eager v17 train + eval forward on CPU"""
    from returnn.torch.context import init_train_step_run_ctx
    from i6_core.util import instanciate_delayed

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    v17 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v17_dynmic_prec")
    train_jobs, built_rows, _, _ = study.bpe_ls960_1112_size_law(check_only=True)
    keys = [key for key in built_rows if key.startswith("small/")]
    assert len(keys) == len(study.SMALL_LAYOUTS) and len({train_jobs[k]._sis_id() for k in keys}) == len(keys)
    for key in keys:
        row, job = built_rows[key], train_jobs[key]
        cfg = _no_dropout(instanciate_delayed(copy.deepcopy(row["train_args"]["net_args"]))["model_config_dict"])
        seed = row["train_config"].get("random_seed")
        line = f"[4] {key:<24} {job._sis_id().split('.')[-1]} job dir {os.path.isdir(job._sis_path())} random_seed {seed}"
        if "rseed" not in key:  # seed rows share the layout of their base row
            torch.manual_seed(0)
            model = v17.Model(cfg, epoch=1, step=0)
            model.train()
            with torch.no_grad():
                model(*_audio())
            model.eval()
            with torch.no_grad():
                outs, _ = model(*_audio())
            out = outs[-1] if isinstance(outs, (list, tuple)) else outs
            params = sum(p.numel() for p in model.parameters())
            assert torch.isfinite(out).all() and cfg["num_layers"] == row["num_layers"] and cfg["conformer_size"] == row["dim"]
            line += f" params {params / 1e6:.1f} M, out {tuple(out.shape)}"
            if key in study.MEASURED_SMALL_ROWS:  # W / Ta arms: the v18 recognition model must take this state strictly
                line += f", v18 keys {_v18_key_diff(row, model.state_dict())}"
            del model
        print(line)
    # the compiled recipe on a real checkpoint (small ones do not exist yet): 2b vs the v18 model
    row, job = built_rows["ref/2b"], train_jobs["ref/2b"]
    state = torch.load(job.out_checkpoints[row["epochs"]].path.get_path(), map_location="cpu", weights_only=False, mmap=True)["model"]
    print(f"[4] ref/2b real checkpoint ({len(state)} tensors): v18 keys {_v18_key_diff(row, state)}")


def _v18_key_diff(row, state):
    """'ok' if the v18 recognition model of this row has exactly the keys and shapes of state"""
    from dataclasses import asdict
    from i6_core.util import instanciate_delayed
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.memristor_device_backend import _v18_model_config

    v18 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v18_device_backend")
    cfg18 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v18_device_backend_cfg")
    cfg = _v18_model_config(row["model_config"], cfg18.QuantModelTrainConfigV18)
    model = v18.Model(instanciate_delayed(copy.deepcopy(asdict(cfg))), epoch=1, step=0)
    want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    have = {k: tuple(v.shape) for k, v in state.items()}
    missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
    shape = sorted(k for k in set(want) & set(have) if want[k] != have[k])
    assert not missing and not extra and not shape, (missing[:5], extra[:5], shape[:5])
    return "ok"


def full_graph(study):
    from collections import defaultdict
    from sisyphus import graph

    study.bpe_ls960_1112_size_law()
    seen, stack, new = {}, [], defaultdict(int)
    for target in graph.graph.targets:
        stack += [p.creator for p in target.required if getattr(p, "creator", None) is not None]
    while stack:
        job = stack.pop()
        if job is None or job._sis_id() in seen:
            continue
        seen[job._sis_id()] = job
        # if not any(os.path.isfile(os.path.join(job._sis_path(), m)) for m in ("finished", "finished.tar.gz")):
        #     new[type(job).__name__] += 1  # pre-2026-11-23: serial stats, > 1 h on the loaded NFS
        if type(job).__name__ == "ReturnnTrainingJob":
            continue
        stack += [i.creator for i in job._sis_inputs if getattr(i, "creator", None) is not None]
    per_class = defaultdict(int)
    for job in seen.values():
        per_class[type(job).__name__] += 1
    print(f"[full] graph built: {len(seen)} jobs reachable, per class: {dict(per_class)}", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def _unfinished(job):
        return not any(os.path.isfile(os.path.join(job._sis_path(), m)) for m in ("finished", "finished.tar.gz"))

    with ThreadPoolExecutor(64) as pool:
        for job, pending in zip(seen.values(), pool.map(_unfinished, seen.values())):
            if pending:
                new[type(job).__name__] += 1
    print(f"[full] {len(seen)} jobs reachable, not finished yet per class: {dict(new)}")


def main():
    study = importlib.import_module(_SL)
    if "--full" in sys.argv:
        full_graph(study)
        print("RESULT OK")
        return
    if "--small" in sys.argv:
        test_small(study)
        print("RESULT OK")
        return
    if "--measured" in sys.argv:
        test_measured(study)
        print("RESULT OK")
        return
    built_rows = test_graph(study)
    test_aux_strip(built_rows)
    print("RESULT OK")


if __name__ == "__main__":
    main()
