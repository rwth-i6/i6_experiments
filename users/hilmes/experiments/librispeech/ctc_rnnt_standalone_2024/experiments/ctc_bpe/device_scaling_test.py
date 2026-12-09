"""
CPU test of device_scaling.py (no manager, no job is run, job dirs are only read).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/device_scaling_test.py [--full]

1. Graph: 2b hash (asserted in the study), new trainings have no job dir, seed rows differ from 2b only in random_seed +
   the train dataset random_seed_offset, tracking row only in the network module.
2. Checkpoint transforms on real checkpoints: retighten -> observer range = max |w|, model loads strictly + finite output;
   gauss -> noise std / range = 0.033, seeds differ, same seed same noise.
3. Sensitivity decoder on the real 300p model (CPU, 3 short random-audio seqs with real tags): hooks on every weight
   quantizer, clean pass unchanged by the hooks, KL grows with the noise scale, sensitivity.json written.
4. Tracking observer module (eager): weight observers = current min / max after a train forward and follow a weight
   change; grads non-zero; strict load into plain v17 with identical eval output.
--full: whole subgraph; per job class, how many jobs reachable from the report do not exist yet.
"""
import copy
import importlib
import json
import os
import sys
import tempfile

import torch

_DS = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.device_scaling"
_NET = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks"
_WORK_ROOT = "/work/asr4/hilmes/sis_work_folder/asr_2023"
_V17_CKPT = f"{_WORK_ROOT}/i6_core/returnn/training/ReturnnTrainingJob.4JBWVKqo1ktt/output/models/epoch.500.pt"
_SCRATCH = os.environ.get("DS_TEST_DIR", tempfile.gettempdir())


def _ckpt(job, epoch):
    path = f"{_WORK_ROOT}/{job._sis_id()}/output/models/epoch.{epoch}.pt"
    assert os.path.exists(path), path
    return path


def _no_dropout(cfg_dict):
    cfg = copy.deepcopy(cfg_dict)
    for key in ("att_weights_dropout", "conv_dropout", "ff_dropout", "mhsa_dropout", "final_dropout"):
        cfg[key] = 0.0
    return cfg


def _audio(lengths=(16000, 12000, 8000)):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(len(lengths), max(lengths), 1, generator=generator) * 0.1, torch.tensor(list(lengths))


def _model(row, state):
    module_name = row.get("digital_train_args", row["train_args"])["network_module"]
    module = importlib.import_module(f"{_NET}.{module_name}")
    from i6_core.util import instanciate_delayed

    cfg = instanciate_delayed(copy.deepcopy(row["train_args"]["net_args"]["model_config_dict"]))
    model = module.Model(_no_dropout(cfg), epoch=1, step=0)
    model.load_state_dict(state, strict=True)
    return model.eval()


def _dataset_dict(job):
    return copy.deepcopy(job.returnn_config.config["train"])


def test_graph(study):
    train_jobs, built_rows, fixed_jobs, transform_jobs = study.bpe_ls960_1109_device_scaling(check_only=True)
    for key, job in train_jobs.items():
        exists = os.path.exists(f"{_WORK_ROOT}/{job._sis_id()}") or os.path.exists(f"work/{job._sis_id()}")
        print(f"[1] {key:<20} {job._sis_id().split('.')[-1]} job dir exists: {exists}")
        if key != "seeds/2b":
            assert not exists, key
    base_cfg = train_jobs["seeds/2b"].returnn_config.config
    base_train = _dataset_dict(train_jobs["seeds/2b"])
    for seed in study.SEEDS:
        job = train_jobs[f"seeds/rseed{seed}"]
        cfg = job.returnn_config.config
        assert cfg["random_seed"] == seed and "random_seed" not in base_cfg
        train = _dataset_dict(job)
        zip_opts = train["datasets"]["zip_dataset"]
        assert zip_opts.pop("random_seed_offset") == study.SEED_OFFSET_STEP * seed
        assert repr(train) == repr(base_train), "seed row: train dataset differs beyond the offset"
        assert repr(cfg["dev"]) == repr(base_cfg["dev"])
        rest = {k: v for k, v in cfg.items() if k not in ("random_seed", "train")}
        base_rest = {k: v for k, v in base_cfg.items() if k != "train"}
        assert repr(rest) == repr(base_rest), [k for k in rest if repr(rest[k]) != repr(base_rest.get(k))]
    print(f"[1] seed rows = 2b + random_seed + train random_seed_offset only; dev data unchanged")
    track = built_rows["track_obs/w8_512"]
    assert track["train_args"]["network_module"] == study.NETWORK_MODULE_TRACK
    assert track["digital_train_args"]["network_module"] == "ctc.qat_0711.claude.memristor_v17_dynmic_prec"
    assert repr(train_jobs["track_obs/w8_512"].returnn_config.config) == repr(base_cfg)
    print(f"[1] tracking row: same config as 2b, network module {study.NETWORK_MODULE_TRACK}, recognition on plain v17")
    print(f"[1] transforms: {len(transform_jobs)} jobs ({', '.join(sorted(transform_jobs))[:120]} ...)")
    return train_jobs, built_rows, fixed_jobs


def test_transforms(study, fixed_jobs, fixed_rows):
    from i6_experiments.users.hilmes.tools.checkpoint_transforms import (
        retighten_weight_observers, add_gaussian_weight_noise, _weight_names,
    )

    for row_key in study.RETIGHTEN_ROWS:
        row = fixed_rows[row_key]
        state = torch.load(_ckpt(fixed_jobs[row_key], row["epochs"]), map_location="cpu", weights_only=False)["model"]
        stale = retighten_weight_observers(state)
        for name in _weight_names(state):
            obs = name + ".weight_quantizer.observer."
            obs_range = max(abs(float(state[obs + "min_val"])), abs(float(state[obs + "max_val"])))
            assert abs(obs_range - float(state[name + ".weight"].abs().max())) < 1e-7, name
        median = sorted(stale.values())[len(stale) // 2]
        model = _model(row, state)
        with torch.no_grad():
            out, _ = model(*_audio())
        out = out[0] if isinstance(out, list) else out
        assert torch.isfinite(out).all()
        print(f"[2] retighten {row_key:<42} {len(stale)} tensors, median stale before {median:.3f}, strict load + finite eval")
        del state, model
    for row_key in study.GAUSS_ROWS[:1]:
        row = fixed_rows[row_key]
        path = _ckpt(fixed_jobs[row_key], row["epochs"])
        clean = torch.load(path, map_location="cpu", weights_only=False)["model"]
        states = {}
        for seed in [0, 0, 1]:
            state = copy.deepcopy(clean)
            sigmas = add_gaussian_weight_noise(state, study.GAUSS_REL_SIGMA, seed)
            states.setdefault(seed, []).append(state)
        name = max(sigmas, key=lambda n: clean[n + ".weight"].numel())
        diff0 = states[0][0][name + ".weight"] - clean[name + ".weight"]
        obs = name + ".weight_quantizer.observer."
        obs_range = max(abs(float(clean[obs + "min_val"])), abs(float(clean[obs + "max_val"])))
        ratio = float(diff0.std()) / obs_range
        assert abs(ratio - 0.033) < 0.001, ratio
        assert torch.equal(states[0][0][name + ".weight"], states[0][1][name + ".weight"])
        assert not torch.equal(states[0][0][name + ".weight"], states[1][0][name + ".weight"])
        assert all(torch.equal(clean[k], states[0][0][k]) for k in clean if not k.endswith(".weight") or k[:-7] not in sigmas)
        _model(row, states[0][0])
        print(f"[2] gauss {row_key}: {len(sigmas)} tensors, std/range {ratio:.4f} on {name}, seed 0 reproducible, "
              f"seed 1 differs, other keys untouched, strict load")


def test_sensitivity(study, fixed_jobs, fixed_rows):
    from types import SimpleNamespace
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.data.common import (
        DatasetSettings, build_test_dataset,
    )
    from i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.data.bpe import (
        build_bpe_training_datasets,
    )
    decoder = importlib.import_module(f"{_NET}.ctc.decoder.greedy_sensitivity_v1")

    settings = DatasetSettings(preemphasis=0.97, peak_normalization=True, train_partition_epoch=10,
                               train_seq_ordering="laplace:.1000")
    data = build_bpe_training_datasets(prefix=study.BASE_PREFIX, librispeech_key="train-other-960", bpe_size=128,
                                       settings=settings, use_postfix=False)
    vocab = os.path.abspath(data.datastreams["labels"].vocab.get_path())
    bliss = os.path.abspath(build_test_dataset(dataset_key="dev-other", settings=settings)[1].get_path())
    assert os.path.exists(vocab) and os.path.exists(bliss), (vocab, bliss)
    refs = decoder._read_bliss(bliss)
    assert len(refs) == 2864, len(refs)
    assert decoder._word_errors("a b c", "a x c d") == (2, 3)
    tags = sorted(refs)[:3]

    row_key = "length/w8_300p"
    row = fixed_rows[row_key]
    state = torch.load(_ckpt(fixed_jobs[row_key], row["epochs"]), map_location="cpu", weights_only=False)["model"]
    model = _model(row, state)
    audio, audio_len = _audio()
    with torch.no_grad():
        reference, _ = model(raw_audio=audio, raw_audio_len=audio_len)
    reference = reference[0] if isinstance(reference, list) else reference

    run_ctx = SimpleNamespace(engine=SimpleNamespace(_model=model), device="cpu")
    config = {"returnn_vocab": vocab, "reference_bliss": bliss, "noise_scales": [0.5, 1.0, 2.0], "num_draws": 2}
    cwd = os.getcwd()
    workdir = tempfile.mkdtemp(dir=_SCRATCH)
    os.chdir(workdir)
    try:
        with torch.no_grad():
            decoder.forward_init_hook(run_ctx, config=config)
            n_obs = sum(1 for k in state if k.endswith(".weight_quantizer.observer.max_val"))
            assert run_ctx.num_noised == n_obs, (run_ctx.num_noised, n_obs)
            run_ctx.noise_setting = None
            clean, _ = model(raw_audio=audio, raw_audio_len=audio_len)
            clean = clean[0] if isinstance(clean, list) else clean
            assert torch.equal(clean, reference), "hooks change the clean pass"
            decoder.forward_step(model=model, data={"raw_audio": audio, "raw_audio:size1": audio_len, "seq_tag": tags},
                                 run_ctx=run_ctx)
            decoder.forward_finish_hook(run_ctx)
        with open("sensitivity.json") as f:
            result = json.load(f)
        assert os.path.exists("search_out.py")
    finally:
        os.chdir(cwd)
    kl = {float(c): v["kl_per_frame"] for c, v in result["by_scale"].items()}
    flips = {float(c): v["frame_flip_rate"] for c, v in result["by_scale"].items()}
    assert kl[0.5] < kl[1.0] < kl[2.0] and kl[0.5] > 0, kl
    draws = [row for row in result["settings"] if row["scale"] == 1.0]
    assert draws[0]["kl_per_frame"] != draws[1]["kl_per_frame"], "draws identical"
    print(f"[3] sensitivity: {run_ctx.num_noised} hooks = weight observers, clean pass unchanged, KL by c {kl}, "
          f"flips {flips}, json in {workdir}")


def test_trackobs():
    from returnn.torch.context import init_train_step_run_ctx
    from i6_core.util import instanciate_delayed

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    v17 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v17_dynmic_prec")
    new = importlib.import_module(f"{_NET}.ctc.compiled_1007.memristor_v17_t212_compiled_trackobs_v1")
    new.Model.use_compile = False
    study = importlib.import_module(_DS)
    _, built_rows, _, _ = study.bpe_ls960_1109_device_scaling(check_only=True)
    cfg = _no_dropout(instanciate_delayed(copy.deepcopy(built_rows["track_obs/w8_512"]["train_args"]["net_args"]))["model_config_dict"])
    state = torch.load(_V17_CKPT, map_location="cpu", weights_only=False)["model"]
    model = new.Model(cfg, epoch=1, step=0)
    model.load_state_dict(state, strict=True)
    tracked = [(n, m) for n, m in model.named_modules() if type(m) is new.TrackingWeightQuantizer]
    params = dict(model.named_parameters())
    stale_before = []
    for name, mod in tracked:
        weight = params[name[: -len(".weight_quantizer")] + ".weight"]
        obs_range = max(float(mod.observer.min_val.abs()), float(mod.observer.max_val.abs()))
        stale_before.append(obs_range / float(weight.abs().max()))
    model.train()
    out, _ = model(*_audio())
    for name, mod in tracked:
        weight = params[name[: -len(".weight_quantizer")] + ".weight"]
        assert float(mod.observer.max_val) == float(weight.max()) and float(mod.observer.min_val) == float(weight.min()), name
    print(f"[4] {len(tracked)} tracking weight quantizers; stale before {min(stale_before):.3f}-{max(stale_before):.3f}, "
          f"after one train forward = 1 exactly")
    name0, mod0 = tracked[0]
    weight0 = params[name0[: -len(".weight_quantizer")] + ".weight"]
    with torch.no_grad():
        weight0.mul_(0.5)
    model(*_audio())
    assert float(mod0.observer.max_val) == float(weight0.max()), "observer does not follow a shrinking weight"
    print(f"[4] observer follows a weight scaled by 0.5 ({name0})")
    model.zero_grad()
    out, _ = model(*_audio())
    out = out[0] if isinstance(out, list) else out
    out.sum().backward()
    grads = [p.grad for n, p in model.named_parameters() if p.dim() >= 2 and "conformer.module_list" in n]
    non_zero = sum(g is not None and bool(g.abs().sum() > 0) for g in grads)
    assert non_zero >= 0.98 * len(grads), (non_zero, len(grads))
    print(f"[4] grads non-zero {non_zero}/{len(grads)}")
    plain = v17.Model(cfg, epoch=1, step=0)
    plain.load_state_dict(model.state_dict(), strict=True)
    model.eval(), plain.eval()
    with torch.no_grad():
        a, _ = model(*_audio())
        b, _ = plain(*_audio())
    a = a[0] if isinstance(a, list) else a
    b = b[0] if isinstance(b, list) else b
    diff = float((a - b).abs().max())
    assert diff < 1e-5, diff
    print(f"[4] strict load into plain v17, eval output max diff {diff:.2e}")


def full_graph(study):
    """as long_noise_test --full: jobs reachable from the report targets that are not finished yet, per class"""
    from collections import defaultdict
    from sisyphus import graph

    study.bpe_ls960_1109_device_scaling()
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


def main():
    from returnn.torch.context import init_train_step_run_ctx

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)  # the model forwards read the run context
    study = importlib.import_module(_DS)
    if "--full" in sys.argv:
        full_graph(study)
        print("RESULT OK")
        return
    _, _, fixed_jobs = test_graph(study)
    fixed_rows = {}
    importlib.import_module(
        "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.fixed_recog"
    ).bpe_ls960_1015_fixed_recog(check_only=True, rows_out=fixed_rows)
    test_transforms(study, fixed_jobs, fixed_rows)
    test_sensitivity(study, fixed_jobs, fixed_rows)
    test_trackobs()
    print("RESULT OK")


if __name__ == "__main__":
    main()
