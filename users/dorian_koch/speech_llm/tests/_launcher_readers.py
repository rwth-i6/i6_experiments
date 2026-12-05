"""Where a launcher reads its config, for the guards that inspect launcher source.

A launcher reads every knob in ``main()`` or in module-level reader functions that ``main()`` calls up front,
unconditionally (``check_launcher_config_reads`` holds the readers to main()'s rules).
Guards looking for config reads or the code around them use these names instead of ``main`` alone.
"""

import ast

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
