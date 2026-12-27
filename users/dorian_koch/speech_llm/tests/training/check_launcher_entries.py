"""Guard: every ``launcher_module="<dotted module>"`` string is also an ``if TYPE_CHECKING:`` import of that module's
entry function, and its line says ``# entry: <function>``.

``launch_training`` runs the string as ``torchrun -m <module>``, so go-to-definition ends at the string. The import
(never executed: the manager must not import torch) gives the IDE the way to the launcher's entry; this check keeps
string, import, comment and the launcher's actual ``def`` equal. It also fails an import no string uses.

Run from the setup root, no GPU needed:
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/training/check_launcher_entries.py
Mutants (each must be caught) run after the real check.
"""

import ast
import re
import sys
from pathlib import Path

# Walk up the UNRESOLVED path (recipe/* are symlinks into projects/).
SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
LIB = SETUP / "recipe" / "speech_llm" / "full_duplex"
RECIPES = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "speech_llm"
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import framework_roots  # noqa: E402

SCAN_ROOTS = [*framework_roots(str(SETUP)), RECIPES]
sys.path.append(str(SETUP / "recipe"))
from speech_llm.full_duplex.legacy_names import full_name  # noqa: E402


def module_file(module: str) -> Path:
    """The source file of a dotted launcher module (its full name: the recipe root imports it)."""
    return SETUP / "recipe" / (module.replace(".", "/") + ".py")


def check_text(text: str) -> list[str]:
    """Problems in one source text: each ``launcher_module`` string vs its TYPE_CHECKING import, comment, ``def``."""
    tree = ast.parse(text)
    lines = text.splitlines()
    imported: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        is_guard = isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
        if is_guard:
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                    imported.setdefault(stmt.module, []).extend(a.name for a in stmt.names)
    sites = [
        (full_name(node.value.value), node.value.lineno)  # a hashed string may keep the old top-level name
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword) and node.arg == "launcher_module" and isinstance(node.value, ast.Constant)
    ]
    strings = {module for module, _ in sites}
    errors = []
    for module, lineno in sorted(sites, key=lambda site: site[1]):  # every site, not one per module
        names = imported.get(module, [])
        if len(names) != 1:
            errors.append(f"line {lineno}: launcher_module {module!r}: need one TYPE_CHECKING import, got {names}")
            continue
        entry = names[0]
        m = re.search(r"# entry: (\w+)\s*$", lines[lineno - 1])
        if not m or m.group(1) != entry:
            errors.append(f"line {lineno}: {module!r}: the line must end with '# entry: {entry}'")
        launcher = ast.parse(module_file(module).read_text())
        if not any(isinstance(n, ast.FunctionDef) and n.name == entry for n in launcher.body):
            errors.append(f"line {lineno}: {module!r} defines no top-level function {entry!r}")
    errors += [f"TYPE_CHECKING import of {m!r} matches no launcher_module string" for m in imported if m not in strings]
    return errors


def files_with_launcher_module() -> list[Path]:
    """Every non-test recipe or library file that sets ``launcher_module=``."""
    found = []
    for root in SCAN_ROOTS:
        for path in root.rglob("*.py"):
            if "tests" in path.parts:
                continue
            if "launcher_module=" in path.read_text():
                found.append(path)
    return found


def main() -> None:
    paths = files_with_launcher_module()
    failed = False
    for path in paths:
        for err in check_text(path.read_text()):
            print(f"FAIL {path.relative_to(SETUP)}: {err}")
            failed = True
    assert len(paths) >= 4, f"expected the adapters in at least 4 files, found {paths}"
    # mutants on the real adapters file: each must produce an error
    adapters = RECIPES / "lib" / "finetune_adapters.py"
    text = adapters.read_text()
    pp = 'launcher_module="moshi_family.personaplex.finetune_launcher",  # entry: main'
    assert text.count(pp) == 3, "expected 3 PersonaPlex adapters"
    third = text.rindex(pp)  # the last PersonaPlex adapter
    haru = 'launcher_module="moshi_family.haru.finetune_launcher",  # entry: main'
    imp = "from speech_llm.full_duplex.internal_models.haru.finetune_launcher import main as haru_main"
    # name -> (mutated text, substring the error that catches it must contain)
    mutants = {
        "string points at another launcher": (
            text.replace(haru, haru.replace("haru.finetune_launcher", "moshi_finetune_launcher"), 1),
            "matches no launcher_module string",  # the haru import is now unused
        ),
        "import dropped": (text.replace("    " + imp + "  # noqa: F401\n", "", 1), "need one TYPE_CHECKING import"),
        "launcher lacks the function (import and comment renamed together)": (
            text.replace(imp, imp.replace("import main", "import nope"), 1).replace(
                haru, haru.replace("main", "nope"), 1
            ),
            "defines no top-level function",
        ),
        "comment names another function": (text.replace(haru, haru.replace("main", "run"), 1), "must end with"),
        "stale import": (
            text.replace(
                imp,
                "from speech_llm.full_duplex.internal_models.audex.finetune_launcher import "
                "main as audex_main\n    " + imp,
                1,
            ),
            "matches no launcher_module string",
        ),
        "later adapter's comment removed": (
            text[:third] + pp.replace("  # entry: main", "") + text[third + len(pp) :],
            "must end with",
        ),
        "later adapter's comment names run": (
            text[:third] + pp.replace("main", "run") + text[third + len(pp) :],
            "must end with",
        ),
    }
    for name, (mutated, expected) in mutants.items():
        errors = check_text(mutated)
        fired = [e for e in errors if expected in e]
        print(f"mutant {name!r}: {'caught by ' + repr(expected) if fired else 'SURVIVED'}")
        failed |= not fired
    if failed:
        sys.exit(1)
    print(f"OK: {len(paths)} files, every launcher_module has its entry import; {len(mutants)} mutants caught")


if __name__ == "__main__":
    main()
