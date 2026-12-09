"""
CPU test of energy_transfer.py (no manager, no job is run, job dirs are only read).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/loquacious/memristor_1025/experiments/ctc_bpe/energy_transfer_test.py [--full]

1. Graph: the base training keeps its hash (job dir exists), 15 finetunes with distinct hashes, HPC chain flags set.
2. Preload: the 8-bit base checkpoint goes through the pinned MiniReturnn preload rules (ignore_params_prefixes,
   allowed_missing_suffix, ignore_missing False) into every finetune model; train + eval forward on random audio.
3. Evals: the eval / device configs of every row build their models; the skip and energy modules import.
--full: whole subgraph; reachable jobs per class and how many of them are not finished yet.
"""
import copy
import importlib
import os
import sys
from collections import Counter, defaultdict

import torch

_ET = "i6_experiments.users.hilmes.experiments.loquacious.memristor_1025.experiments.ctc_bpe.energy_transfer"
_NET = "i6_experiments.users.hilmes.experiments.loquacious.memristor_1025.pytorch_networks"
_BASE_HASH = "DgqvoEA78hJ3"  # ctc.memristor_1025.memristor_v9_40eps_8_8_seed_0
_BASE_ROWS = ("base/w8_base40eps", "base/w4_base40eps")  # re-evaluation rows of the from-scratch bases
_EXPECTED_ROWS = 15


def _audio(lengths=(16000, 12000)):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(len(lengths), max(lengths), 1, generator=generator) * 0.1, torch.tensor(list(lengths))


def _cfg_dict(args):
    from i6_core.util import instanciate_delayed

    return instanciate_delayed(copy.deepcopy(args["net_args"]))["model_config_dict"]


def _preload(model, state, opts):
    """the preload of the pinned MiniReturnn (0dc69329, engine.py): returns (#ignored, missing after the rules, unexpected)"""
    assert opts["ignore_missing"] is False and opts["init_for_train"] is True
    state = dict(state)
    ignored = [k for k in state if any(k.startswith(p) for p in opts.get("ignore_params_prefixes", []))]
    for key in ignored:
        state.pop(key)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if k not in ignored]
    missing = [k for k in missing if not any(s in k for s in opts.get("allowed_missing_suffix", []))]
    return ignored, missing, list(unexpected)


def test_graph(study):
    train_jobs, rows = study.bpe_loq_medium_1201_energy_transfer(check_only=True)
    base, base_w4 = train_jobs.pop("base/w8"), train_jobs.pop("base/w4")
    assert base._sis_id().endswith(_BASE_HASH), base._sis_id()
    for job in (base, base_w4):
        assert os.path.exists(f"{job._sis_path()}/finished.run.1"), ("base job dir not found", job._sis_id())
    print(f"[1] bases w8 {base._sis_id().split('.')[-1]}, w4 {base_w4._sis_id().split('.')[-1]}: finished job dirs")
    assert all(rows[k]["base_job"] is j for k, j in zip(_BASE_ROWS, (base, base_w4)))
    finetune_rows = {k: r for k, r in rows.items() if "train_args" in r}
    assert set(finetune_rows) == set(train_jobs) and len(train_jobs) == _EXPECTED_ROWS, sorted(train_jobs)
    assert len({j._sis_id() for j in train_jobs.values()}) == len(train_jobs), "duplicate training hashes"
    for key, job in sorted(train_jobs.items()):
        row = rows[key]
        epochs = job.returnn_config.post_config["num_epochs"]
        assert epochs == row["passes"] * study.PARTITION_EPOCH and epochs in study.TRAIN_TIME_H
        exists = os.path.isdir(job._sis_path())
        if not os.path.exists(f"{job._sis_path()}/finished.run.1"):
            assert job.move_to_hpc and job.use_new_partition and job.rqmt["time"] == study.TRAIN_TIME_H[epochs]
        opts = row["train_args"]["config"]["preload_from_files"]["model"]
        assert opts["ignore_missing"] is False and opts["filename"].path.creator is base
        print(f"[1] {key:<38} {job._sis_id().split('.')[-1]} {epochs:>3} sub-epochs = {row['passes']:>2} passes, "
              f"job dir exists: {exists}\n      {row['training_name']}")
    assert Counter(r["passes"] for r in finetune_rows.values()) == {4: 14, 10: 1}
    return base, train_jobs, rows


def test_preload_and_forward(study, base, rows):
    from returnn.torch.context import init_train_step_run_ctx

    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    state = torch.load(base.out_checkpoints[study.BASE_EPOCHS].path.get_path(), map_location="cpu",
                       weights_only=False, mmap=True)["model"]
    print(f"[2] base checkpoint: {len(state)} tensors")
    for key, row in sorted(rows.items()):
        if "train_args" not in row:
            continue
        module = importlib.import_module(f"{_NET}.{row['network_module']}")
        opts = row["train_args"]["config"]["preload_from_files"]["model"]
        torch.manual_seed(0)
        model = module.Model(_cfg_dict(row["train_args"]), epoch=1, step=0)
        ignored, missing, unexpected = _preload(model, state, opts)
        assert not missing, (key, len(missing), missing[:6])
        # 12 layers x 2 ff blocks x 6 quantizers x 3 buffers; anything else means the key order moved
        assert len(ignored) == 432 and all(".module_list.0." in k or ".module_list.3." in k for k in ignored), (key, len(ignored))
        kinds = Counter(k.split(".weight_quantizer.")[-1] if ".weight_quantizer." in k else k for k in unexpected)
        assert all(".weight_quantizer." in k for k in unexpected), (key, [k for k in unexpected if ".weight_quantizer." not in k][:6])
        loaded = sum(1 for k in model.state_dict() if k in state and k not in ignored)
        model.train()
        with torch.no_grad():
            model(*_audio())
        model.eval()
        with torch.no_grad():
            outs, _ = model(*_audio())
        out = outs[-1] if isinstance(outs, (list, tuple)) else outs
        assert torch.isfinite(out).all(), key
        # the eval config (no tile_clip) must take the trained state strictly
        eval_model = module.Model(_cfg_dict(row["eval_train_args"]), epoch=1, step=0)
        eval_missing, eval_unexpected = eval_model.load_state_dict(model.state_dict(), strict=False)
        assert not eval_missing and not eval_unexpected, (key, eval_missing[:4], eval_unexpected[:4])
        print(f"[2] {key:<38} loaded {loaded}, reset (ignored) {len(ignored)}, base-only keys {len(unexpected)} "
              f"{dict(kinds)}, out {tuple(out.shape)}, eval config strict: ok")
        del model, eval_model


def test_base_rows(study, rows):
    """the v9 base checkpoints load strictly (no rule, no exclude) into the v16 config of their re-evaluation row"""
    v16 = importlib.import_module(f"{_NET}.{study.NETWORK_MODULE_V16}")
    for key in _BASE_ROWS:
        row = rows[key]
        assert row["network_module"] == study.NETWORK_MODULE_V16 and row["passes"] == 40
        state = torch.load(row["base_job"].out_checkpoints[study.BASE_EPOCHS].path.get_path(), map_location="cpu",
                           weights_only=False, mmap=True)["model"]
        cfg = _cfg_dict(row["eval_train_args"])
        model = v16.Model(cfg, epoch=1, step=0)
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not missing and not unexpected, (key, missing[:4], unexpected[:4])
        model.eval()
        with torch.no_grad():
            outs, _ = model(*_audio())
        out = outs[-1] if isinstance(outs, (list, tuple)) else outs
        assert torch.isfinite(out).all(), key
        print(f"[2b] {key:<22} weight bits {cfg['weight_bit_prec']}: {len(state)} tensors load strictly, out {tuple(out.shape)}\n"
              f"      {row['training_name']}")
        del model


def test_eval_modules(study, rows):
    for name in ["memristor_v16_mem_inited", "memristor_v17_dynmic_prec_mem_inited", "energy_measure"] + [
        f"memristor_v16_skip_{g}{s}" for g in ("tiles", "arrays", "bitlines") for s in ("", "_mem_inited")
    ]:
        importlib.import_module(f"{_NET}.ctc.memristor_1025.claude.{name}")
    decoder = importlib.import_module(f"{_NET}.{study.ENERGY_DECODER_MODULE}")
    assert all(hasattr(decoder, f) for f in ("forward_init_hook", "forward_step", "forward_finish_hook", "DecoderConfig"))
    skips = {key: row["skips"] for key, row in rows.items() if row.get("skips")}
    print(f"[3] skip / mem_inited / energy modules import; skip rows: {skips}")


def full_graph(study):
    from concurrent.futures import ThreadPoolExecutor
    from sisyphus import graph

    study.bpe_loq_medium_1201_energy_transfer(check_only=True)
    seen, stack, new = {}, [], defaultdict(int)
    for target in graph.graph.targets:
        stack += [p.creator for p in target.required if getattr(p, "creator", None) is not None]
    while stack:
        job = stack.pop()
        if job is None or job._sis_id() in seen:
            continue
        seen[job._sis_id()] = job
        if type(job).__name__ == "ReturnnTrainingJob":
            continue
        stack += [i.creator for i in job._sis_inputs if getattr(i, "creator", None) is not None]
    per_class = Counter(type(job).__name__ for job in seen.values())
    print(f"[full] {len(seen)} jobs reachable, per class: {dict(per_class)}", flush=True)

    def _unfinished(job):
        return not any(os.path.isfile(os.path.join(job._sis_path(), m)) for m in ("finished", "finished.tar.gz"))

    with ThreadPoolExecutor(32) as pool:
        for job, pending in zip(seen.values(), pool.map(_unfinished, seen.values())):
            if pending:
                new[type(job).__name__] += 1
    print(f"[full] not finished yet per class: {dict(new)}")


def main():
    study = importlib.import_module(_ET)
    if "--full" in sys.argv:
        full_graph(study)
        print("RESULT OK")
        return
    base, _, rows = test_graph(study)
    test_preload_and_forward(study, base, rows)
    test_base_rows(study, rows)
    test_eval_modules(study, rows)
    print("RESULT OK")


if __name__ == "__main__":
    main()
