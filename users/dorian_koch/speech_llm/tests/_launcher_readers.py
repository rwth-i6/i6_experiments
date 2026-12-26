"""Where a launcher reads its config, for the guards that inspect launcher source.

A launcher reads every knob in ``main()`` or in module-level reader functions that ``main()`` calls up front,
unconditionally (``check_launcher_config_reads`` holds the readers to main()'s rules).
Guards looking for config reads or the code around them use these names instead of ``main`` alone.
"""

from __future__ import annotations

import ast
from typing import Callable

#: Module-level functions whose ``cfg`` reads count as main()'s (any launcher).
CFG_READERS = frozenset(
    {
        "main",
        # PersonaPlex: the loader knobs, shared with the replay scripts
        "train_loader_args",
        "make_train_loader",
        # PersonaPlex
        "_read_train_knobs",
        "_read_user_text_knobs",
        "_read_eval_knobs",
        # base Moshi
        "read_knobs",
        "_read_data_knobs",
        "_read_model_knobs",
        "_read_schedule_knobs",
        "_make_loader_factory",
    }
)


def factory_defaults(tree: ast.Module, name: str = "_make_loss_step") -> dict:
    """``{parameter: default}`` of the factory ``name`` (parameters with a default only). A guard that execs the source
    of the closure the factory returns (``loss_step``) seeds its namespace with these first, so a parameter added to the
    factory with a default cannot turn into a ``NameError`` in the guard; one added without a default still does."""
    a = function_named(tree, name).args
    pos = a.posonlyargs + a.args
    out = {p.arg: ast.literal_eval(d) for p, d in zip(pos[len(pos) - len(a.defaults) :], a.defaults)}
    out.update({p.arg: ast.literal_eval(d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    return out


def reader_functions(tree: ast.Module) -> list[ast.FunctionDef]:
    """The module-level reader functions of a parsed launcher, in source order."""
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CFG_READERS]


def function_named(tree: ast.Module, name: str) -> ast.FunctionDef:
    """The one function called ``name`` anywhere in the module (nested in a factory or main included)."""
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, f"expected one function {name!r}, found {len(found)}"
    return found[0]


def ppx_loss_names(
    *,
    loss_fn: Callable | None = None,
    loss_norm: str = "weight",
    emit_epad: bool = True,
    text_pad_weight: float = 0.3,
    text_epad_weight: float | None = 1.0,
    user_semantic_weight: float | None = None,
) -> dict:
    """The loss names the PersonaPlex launcher's ``loss_step`` closure reads from its factory (``_make_loss_step``), for
    a guard that execs its source: ``weights`` (``personaplex_ce_weights`` of these keys), ``FrameWeights`` and the
    loss, ``loss_fn`` (a mutant with ``duplex_ce_loss``'s signature) or the real one."""
    from speech_llm.full_duplex.internal_models.personaplex.train_data import personaplex_ce_weights
    from speech_llm.full_duplex.moshi_family.training.train_data_common import FrameWeights, duplex_ce_loss

    weights = personaplex_ce_weights(
        loss_norm=loss_norm,
        emit_epad=emit_epad,
        text_pad_weight=text_pad_weight,
        text_epad_weight=text_epad_weight,
        user_semantic_weight=user_semantic_weight,
    )
    return {"weights": weights, "FrameWeights": FrameWeights, "duplex_ce_loss": loss_fn or duplex_ce_loss}
