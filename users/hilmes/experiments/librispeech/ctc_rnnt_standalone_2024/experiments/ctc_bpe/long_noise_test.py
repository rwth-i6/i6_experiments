"""
CPU test of long_noise.py (no manager, no job is run, job dirs are only read).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/long_noise_test.py [--full]

1. Hashes: rebuilt recipes = TyFRwQRQDh4p + 9n356cw6hwgO (asserted in the study), new jobs have no job dir yet.
2. Configs: preload strict, learning-rate lengths, noise on training and off for recognition.
3. A compiled v17 checkpoint (row 2, 12 layers) loads strictly into v15 and gives the same eval log-probs as v17.
4. The 16-layer compiled base and its v15 finetune have identical state dict keys + shapes; v15 trains with noise.
5. Range stats on real checkpoints.
--full: whole subgraph; per job class, how many jobs reachable from the report do not exist yet.
"""
import copy
import importlib
import os
import sys

import torch

_LN = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.long_noise"
_NET = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks"
_WORK = "/work/asr4/hilmes/sis_work_folder/asr_2023/i6_core/returnn/training"
_ROW2_CKPT = f"{_WORK}/ReturnnTrainingJob.4JBWVKqo1ktt/output/models/epoch.500.pt"


def _model_import(job):
    from i6_core.util import instanciate_delayed

    for collection in job.returnn_config.python_epilog:
        for obj in getattr(collection, "serializer_objects", []):
            if getattr(obj, "import_as", None) == "get_model":
                return obj.module, instanciate_delayed(copy.deepcopy(obj.hashed_arguments))
    raise AssertionError("no get_model import in returnn config")


def _no_dropout(cfg_dict):
    cfg = copy.deepcopy(cfg_dict)
    for key in ("att_weights_dropout", "conv_dropout", "ff_dropout", "mhsa_dropout", "final_dropout"):
        cfg[key] = 0.0
    return cfg


def _audio():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, 16000, 1, generator=generator) * 0.1, torch.tensor([16000, 12000])


def main():
    from returnn.torch.context import init_train_step_run_ctx

    study = importlib.import_module(_LN)
    jobs, rows, fixed_jobs = study.bpe_ls960_1105_long_noise(check_only=True)
    print(f"[1] hash guards OK ({len(jobs)} trainings)")
    existing = 0
    for key, job in jobs.items():
        exists = os.path.isdir(job._sis_path())
        existing += exists
        print(f"    {key:<46} {job._sis_id().split('.')[-1]}  rqmt time {job.rqmt.get('time')} "
              f"hpc {getattr(job, 'move_to_hpc', False)} image {getattr(job, 'hpc_image', None)}  dir exists {exists}")
    hashes = [j._sis_id() for j in jobs.values()]
    assert len(set(hashes)) == len(hashes), "two rows share a job"
    # only the re-built +25p unifbit0.1 row may exist already
    assert existing <= 1, existing

    for key, job in jobs.items():
        config = job.returnn_config.config
        module, net_args = _model_import(job)
        cfg = net_args["model_config_dict"]
        assert len(config["learning_rates"]) == rows[key]["epochs"], key
        if "memristor_v15" in module:
            preload = config["preload_from_files"]["model"]
            assert preload["ignore_missing"] is False and preload["init_for_train"] is True, key
            assert cfg["weight_noise"] is not None, key
            assert cfg["module_list"] == ["ff", "mhsa", "conv", "ff"], key
            assert rows[key]["model_config"].weight_noise is None, key  # recognition without the training noise
        print(f"[2] {key}: {module.split('.')[-1]}, {cfg['num_layers']} layers, noise {cfg['weight_noise']}, "
              f"{len(config['learning_rates'])} LRs")

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    v15 = importlib.import_module(f"{_NET}.ctc.qat_0711.memristor_v15")
    v17 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v17_dynmic_prec")

    # [3] 12-layer v15 (nonoise for eval) vs. v17 on the finished compiled row 2 checkpoint
    state = torch.load(_ROW2_CKPT, map_location="cpu", weights_only=False)["model"]
    _, ft_args = _model_import(jobs["noise_length/unifbit0.1_250"])
    base_cfg_12 = ft_args["model_config_dict"]
    nonoise_12 = {**_no_dropout(base_cfg_12), "weight_noise": None}
    v15_12 = v15.Model(nonoise_12, epoch=1, step=0)
    missing = v15_12.load_state_dict(state, strict=True)
    print(f"[3] compiled v17 checkpoint strict into v15: {missing}")
    _, deep_args = _model_import(jobs["deep_long/16lay_2000"])
    v17_cfg_12 = {**_no_dropout(deep_args["model_config_dict"]), "num_layers": 12}
    v17_12 = v17.Model(v17_cfg_12, epoch=1, step=0)
    v17_12.load_state_dict(state, strict=True)
    v15_12.eval()
    v17_12.eval()
    with torch.no_grad():
        out_15, len_15 = v15_12(*_audio())
        out_17, len_17 = v17_12(*_audio())
    assert torch.equal(len_15, len_17)
    diff = float((out_15[0] - out_17[0]).abs().max())
    print(f"[3] eval log-probs v15 vs v17: max abs diff {diff:.3e}")
    assert diff < 1e-3, diff
    del v15_12, v17_12, state, out_15, out_17

    # [4] 16-layer key identity + one noisy train step
    v17_16 = v17.Model(_no_dropout(deep_args["model_config_dict"]), epoch=1, step=0)
    _, deep_ft_args = _model_import(jobs["deep_long/16lay_2000_unifbit0.1_250"])
    v15_16 = v15.Model(_no_dropout(deep_ft_args["model_config_dict"]), epoch=1, step=0)
    shapes_17 = {k: tuple(v.shape) for k, v in v17_16.state_dict().items()}
    shapes_15 = {k: tuple(v.shape) for k, v in v15_16.state_dict().items()}
    assert shapes_17 == shapes_15, set(shapes_17) ^ set(shapes_15)
    print(f"[4] 16 layers: state dict keys + shapes identical ({len(shapes_17)})")
    v15_16.load_state_dict(v17_16.state_dict(), strict=True)
    v15_16.train()
    torch.manual_seed(1)
    out_a, _ = v15_16(*_audio())
    torch.manual_seed(2)
    out_b, _ = v15_16(*_audio())
    assert not torch.equal(out_a[0], out_b[0]), "noise inactive"
    loss = out_a[0].sum()
    loss.backward()
    grads = [p.grad for n, p in v15_16.named_parameters() if p.dim() >= 2 and "conformer.module_list" in n]
    non_zero = sum(g is not None and bool(g.abs().sum() > 0) for g in grads)
    assert torch.isfinite(loss) and non_zero >= 0.98 * len(grads), (float(loss), non_zero, len(grads))
    print(f"[4] v15 16 layers: noise active, finite loss, non-zero grads {non_zero}/{len(grads)}")
    del v17_16, v15_16, out_a, out_b, loss, grads

    # [5] range stats on real checkpoints
    from i6_experiments.users.hilmes.tools.checkpoint_ranges import checkpoint_range_stats, format_range_table

    stats = {}
    for name, key, epoch in study.RANGE_CHECKPOINTS:
        path = fixed_jobs[key].out_checkpoints[epoch].path.get_path()
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)["model"]
        stats[name] = checkpoint_range_stats(checkpoint, 8)
        assert stats[name]["weights"] and stats[name]["activations"], name
        del checkpoint
    print("[5]\n" + format_range_table(stats))

    if "--full" in sys.argv:
        print("[full] building the whole subgraph")
        from collections import defaultdict
        from sisyphus import graph

        study = importlib.reload(study)
        study.bpe_ls960_1105_long_noise()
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
