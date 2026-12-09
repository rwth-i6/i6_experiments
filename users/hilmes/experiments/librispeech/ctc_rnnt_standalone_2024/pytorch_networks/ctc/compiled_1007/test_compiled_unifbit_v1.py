"""
CPU test of memristor_v17_t212_compiled_unifbit_v1 in eager mode, against v15 on a real checkpoint (compile itself: H100 job).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/compiled_1007/test_compiled_unifbit_v1.py

1. The same modules carry noise as in v15.
2. Same seed, train and eval mode, 0.1 and 0.05: output equal to v15 (same noise draws on the same quantized weights).
3. Observers after a train forward equal to v15; noise active; grads non-zero; state dict loads into plain v17.
"""
import copy
import importlib

import torch

_NET = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks"
_LN = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.long_noise"
_CKPT = "/work/asr4/hilmes/sis_work_folder/asr_2023/i6_core/returnn/training/ReturnnTrainingJob.4JBWVKqo1ktt/output/models/epoch.500.pt"


def _model_import(job):
    from i6_core.util import instanciate_delayed

    for collection in job.returnn_config.python_epilog:
        for obj in getattr(collection, "serializer_objects", []):
            if getattr(obj, "import_as", None) == "get_model":
                return instanciate_delayed(copy.deepcopy(obj.hashed_arguments))["model_config_dict"]
    raise AssertionError("no get_model import")


def _no_dropout(cfg):
    cfg = copy.deepcopy(cfg)
    for key in ("att_weights_dropout", "conv_dropout", "ff_dropout", "mhsa_dropout", "final_dropout"):
        cfg[key] = 0.0
    return cfg


def _audio():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, 16000, 1, generator=generator) * 0.1, torch.tensor([16000, 12000])


def main():
    from returnn.torch.context import init_train_step_run_ctx

    study = importlib.import_module(_LN)
    jobs, _, _ = study.bpe_ls960_1105_long_noise(check_only=True)
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    v15 = importlib.import_module(f"{_NET}.ctc.qat_0711.memristor_v15")
    v17 = importlib.import_module(f"{_NET}.ctc.qat_0711.claude.memristor_v17_dynmic_prec")
    new = importlib.import_module(f"{_NET}.ctc.compiled_1007.memristor_v17_t212_compiled_unifbit_v1")
    new.Model.use_compile = False
    state = torch.load(_CKPT, map_location="cpu", weights_only=False)["model"]
    cfg_15 = _no_dropout(_model_import(jobs["noise_length/unifbit0.1_250"]))
    cfg_17 = _no_dropout(_model_import(jobs["deep_long/16lay_2000"]))
    cfg_17["num_layers"] = 12

    for amplitude in [0.1, 0.05]:
        noise = {"bit_amplitude": amplitude, "start_epoch": 1}
        model_15 = v15.Model({**cfg_15, "weight_noise": noise}, epoch=1, step=0)
        model_new = new.Model({**cfg_17, "weight_noise": noise}, epoch=1, step=0)
        model_15.load_state_dict(state, strict=True)
        model_new.load_state_dict(state, strict=True)
        noised_15 = {n for n, m in model_15.named_modules() if getattr(m, "noise_config", None) and hasattr(m, "weight_quantizer")}
        noised_new = {n for n, m in model_new.named_modules() if getattr(m, "noise_config", None) and hasattr(m, "weight_quantizer")}
        assert noised_15 == noised_new, noised_15 ^ noised_new
        print(f"[1] amplitude {amplitude}: {len(noised_new)} noised modules, same as v15")
        for mode in ["train", "eval"]:
            model_15.train(mode == "train")
            model_new.train(mode == "train")
            torch.manual_seed(3)
            out_15, _ = model_15(*_audio())
            torch.manual_seed(3)
            out_new, _ = model_new(*_audio())
            diff = float((out_15[0] - out_new[0]).abs().max())
            print(f"[2] amplitude {amplitude} {mode}: max abs diff to v15 {diff:.3e}")
            assert diff < 1e-3, diff
        state_15, state_new = model_15.state_dict(), model_new.state_dict()
        for key in state_15:
            if key.endswith(("min_val", "max_val")):
                assert torch.equal(state_15[key], state_new[key]), key
        print(f"[3] observers equal after train forward ({len(state_15)} keys compared by name)")

    model_new.train()
    torch.manual_seed(1)
    out_a, _ = model_new(*_audio())
    torch.manual_seed(2)
    out_b, _ = model_new(*_audio())
    assert not torch.equal(out_a[0], out_b[0]), "noise inactive"
    loss = out_a[0].sum()
    loss.backward()
    grads = [p.grad for n, p in model_new.named_parameters() if p.dim() >= 2 and "conformer.module_list" in n]
    non_zero = sum(g is not None and bool(g.abs().sum() > 0) for g in grads)
    assert torch.isfinite(loss) and non_zero >= 0.98 * len(grads), (float(loss), non_zero, len(grads))
    print(f"[3] noise active, finite loss, non-zero grads {non_zero}/{len(grads)}")
    plain = v17.Model(cfg_17 | {"weight_noise": None}, epoch=1, step=0)
    plain.load_state_dict(model_new.state_dict(), strict=True)
    print("[3] state dict loads strictly into plain v17 (recognition module)")
    print("RESULT OK")


if __name__ == "__main__":
    main()
