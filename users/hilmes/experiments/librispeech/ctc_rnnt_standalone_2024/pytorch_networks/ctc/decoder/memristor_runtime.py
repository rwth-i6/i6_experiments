"""
Runtime switches of the memristor simulator, applied from the decoders' forward_init_hook.

Recipe side: run_memristor_cycle_eval(readout_noise=...) puts {"readout_noise_model": ...}
into the decoder args only for non-default values, so existing job hashes are unchanged.
"""


def _synaptogen_pkg():
    # same import order as the memristor network modules, so the switch reaches
    # the package the model actually runs on
    try:
        import torch_memristor as pkg
    except ModuleNotFoundError:
        import synaptogen_ml as pkg
    return pkg


def apply_readout_noise_model(decoder_kwargs: dict) -> None:
    """Set the readout-noise model if the decoder args request one; no-op otherwise."""
    model = decoder_kwargs.get("readout_noise_model")
    if model is None:
        return
    pkg = _synaptogen_pkg()
    if not hasattr(pkg, "set_readout_noise_model"):
        raise RuntimeError(
            f"readout_noise_model={model!r} requested, but {pkg.__name__} ({pkg.__file__}) has no "
            "set_readout_noise_model; the job runs on a SynaptogenML pin without the API"
        )
    pkg.set_readout_noise_model(model)
    print(f"memristor readout noise model: {pkg.readout_noise_model()}", flush=True)


def apply_linear_iv(decoder_kwargs: dict) -> None:
    """Enable the linear I-V oracle readout if the decoder args request it; no-op otherwise."""
    if not decoder_kwargs.get("linear_iv"):
        return
    pkg = _synaptogen_pkg()
    if not hasattr(pkg, "set_linear_iv"):
        raise RuntimeError(
            f"linear_iv requested, but {pkg.__name__} ({pkg.__file__}) has no set_linear_iv; "
            "the job runs on a SynaptogenML pin without the API"
        )
    pkg.set_linear_iv(True)
    print(f"memristor linear I-V oracle: {pkg.is_linear_iv()}", flush=True)
