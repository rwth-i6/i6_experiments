"""Guard: no copied functions in our production code; every copy that must stay is listed here with its reason.

A copied function drifts: one copy gets a fix, the other keeps the bug. Scope: ``speech_llm/full_duplex/`` and
``i6_experiments/users/dorian_koch/``, without vendored upstream snapshots, other users' directories, the frozen
MoshiRAG reference copy and tests (``OUT_OF_SCOPE``). Every function and method, nested ones included, of at least
``MIN_LINES`` normalised lines is compared with every other:

  * exact: the same AST after dropping docstrings, comments, formatting, annotations, the function's name and its
    function-level ``import`` statements;
  * renamed: the same after also renaming its parameters and local variables consistently.

A group of such copies FAILS unless ``ALLOWLIST`` names exactly that group (a third copy fails again) with the reason it
must stay. Not counted as copies:
  * groups across modules where a global the body uses is a different module-level function / class / mutable
    container in each (``get_conditioner`` of two loaders, each guard's own ``FAIL`` list): same text, other behaviour;
  * ``IDIOMS``: Sisyphus boilerplate whose only difference is a constant.
An allowlist entry that no longer matches a group fails too (stale: the copy was consolidated, remove the entry).

CAN FAIL (self-test): a function copied into another module, the same copy with its locals renamed, a recursive
function copied, a copy beside a same-text pair over different helpers, a third copy of an allowlisted pair and a
stale allowlist entry must each be flagged.

Run from the setup root, CPU, ~10 s:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_no_duplicate_functions.py [-v]
``-v`` also lists the groups not counted; ``--tests`` reports copies among the tests (informational, never fails).
"""

import argparse
import ast
import builtins
import copy
import itertools
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
RECIPE = SETUP / "recipe"
ROOTS = ("speech_llm/full_duplex", "i6_experiments/users/dorian_koch")
#: path fragments (relative to recipe/) not scanned, with why
OUT_OF_SCOPE = {
    "/haru/models/": "upstream Haru snapshot",
    "/haru/codec_triton/": "upstream Haru snapshot",
    "/haru/audio.py": "upstream Haru snapshot",
    "/haru/config.py": "upstream Haru snapshot",
    "/haru/prompt.py": "upstream Haru snapshot",
    "/haru/sampling.py": "upstream Haru snapshot",
    "/haru/session.py": "upstream Haru snapshot",
    "/bayling/runtime/": "upstream BayLing runtime",
    "/lychee/upstream/": "upstream Lychee runtime",
    "/full_duplex/external_models/flmaudio/": "upstream FLM-Audio snapshot",
    "/openaudiobench/upstream.py": "upstream OpenAudioBench grading code, generated verbatim (gen_upstream.py)",
    "/full_duplex/model/": "another user's directory",
    "/sis_recipe/schmitt/": "another user's directory",
    "/sis_recipe/datasets/": "another user's directory",
    "/sis_recipe/train/": "another user's directory",
    "/moshirag/tests/moshirag_reference/": "frozen pre-dedup MoshiRAG copy, the old side of a parity guard",
}
MIN_LINES = 5
BUILTINS = set(dir(builtins))

#: name -> (template, why): a group of methods of this name all equal to the template up to constants is not a copy
IDIOMS = {
    "hash": (
        "@classmethod\ndef hash(cls, parsed_args):\n    d = dict(**parsed_args)\n    d['__version'] = 1\n"
        "    return super().hash(d)",
        "Sisyphus version bump: each Job's own constant, one line of logic",
    ),
}

#: frozenset of "path:qualname" (path relative to recipe/) -> why these copies stay
FD = "speech_llm/full_duplex/"
DK = "i6_experiments/users/dorian_koch/"
_CROSS_REPO = (
    "two repos, two run environments: the i6 copy serves standalone worker scripts whose job venv sees only their own "
    "directory, the speech_llm copy serves code that runs without i6_experiments on its path"
)
ALLOWLIST = {
    **{
        frozenset({f"{DK}speech_llm/workers/clip_codec.py:{fn}", f"{FD}common/clip_codec.py:{fn}"}): _CROSS_REPO
        + "; the whole module is byte-identical, pinned by check_clip_codec.py"
        for fn in ("decode_row", "encode_exact", "wav_to_flac")
    },
    frozenset({f"{DK}speech_llm/workers/worker_io.py:read_msg", f"{FD}common/rl/asr/asr_worker.py:read"}): _CROSS_REPO
    + " (worker_io: speech_annotate / ru_stress / qwen3_tts workers; asr_worker: itself, parakeet_worker and "
    "interaction_bench.asr, which load it by path)",
    frozenset({f"{DK}speech_llm/workers/worker_io.py:write_msg", f"{FD}common/rl/asr/asr_worker.py:write"}): _CROSS_REPO
    + " (as read_msg)",
    frozenset(
        {f"{DK}speech_llm/row_filters.py:merge_runs", f"{FD}data/ingest/openyap_common.py:turn_stats.merge"}
    ): _CROSS_REPO + " (openyap_common: loaded by path in the Open Yap workers, stdlib + numpy only)",
    frozenset(
        {
            f"{DK}speech_llm/lib/personaplex_engine.py:PersonaPlexModel.set_voice",
            f"{FD}internal_models/personaplex/engine.py:PersonaPlexModel.set_voice",
        }
    ): "the legacy fork-based PersonaPlex engine (personaplex_offline_inference.py backend) runs in PersonaPlex's fork "
    "venv and is loaded by path without moshi_family; its moshi_family port is the other copy",
    frozenset(
        {f"{FD}data/ingest/openyap_ingest_main.py:zero_lag_xcorr", f"{FD}data/ingest/podcast_episode_main.py:xcorr"}
    ): (
        "openyap_ingest_main.py waits for its pending conversion (not touched until then); "
        "pinned numerically by check_worker_copies.py"
    ),
}


def in_scope(rel: str) -> bool:
    return not any(frag in "/" + rel for frag in OUT_OF_SCOPE)


def is_test(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return "/tests/" in "/" + rel or name.startswith(("check_", "test_")) or name == "conftest.py"


def sources() -> dict:
    out = {}
    for root in ROOTS:
        for p in sorted((RECIPE / root).rglob("*.py")):
            rel = p.relative_to(RECIPE).as_posix()
            if in_scope(rel):
                out[rel] = p.read_text()
    return out


def _strip_doc(body: list) -> list:
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        body = body[1:]
    return body or [ast.Pass()]


def normalise(fn):
    """The function as compared, in place: no docstrings, name, annotations or function-level imports."""
    own = fn.name
    fn.name, fn.returns = "f", None
    for n in ast.walk(fn):  # a recursive call by the function's own name
        if isinstance(n, ast.Name) and n.id == own:
            n.id = "f"
    fn.body = _strip_doc([s for s in fn.body if not isinstance(s, (ast.Import, ast.ImportFrom))])
    for n in ast.walk(fn):
        if isinstance(n, ast.arg):
            n.annotation = None
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not fn:
            n.body = _strip_doc(n.body)
    return fn


def local_names(fn) -> set:
    names = {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
    names |= {h.name for h in ast.walk(fn) if isinstance(h, ast.ExceptHandler) and h.name}
    return names | {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}


class _Rename(ast.NodeTransformer):
    def __init__(self, local):
        self.local, self.map = local, {}

    def _n(self, x):
        return self.map.setdefault(x, f"_v{len(self.map)}") if x in self.local else x

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        return node

    def visit_ExceptHandler(self, node):
        if node.name:
            node.name = self._n(node.name)
        self.generic_visit(node)
        return node


class _Consts(ast.NodeTransformer):
    def visit_Constant(self, node):
        return ast.Constant(value=None)


def renamed(norm):
    """``norm`` with its parameters and locals renamed in order of appearance (in place)."""
    return _Rename(local_names(norm)).visit(norm)


def _fresh(lines: list, node):
    """A private copy of ``node`` (re-parsed from its source: much faster than deepcopy)."""
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    try:
        return ast.parse(textwrap.dedent("\n".join(lines[start - 1 : node.end_lineno]))).body[0]
    except SyntaxError:  # a multi-line string at column 0 keeps the method indented
        return copy.deepcopy(node)


def module_bindings(tree) -> dict:
    """Module-level names bound to an object of this module: a def / class (its AST dump), or "mutable"."""
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = ast.dump(n)  # two modules' identical defs are one behaviour
        elif isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            mutable = isinstance(n.value, (ast.List, ast.Dict, ast.Set)) or (
                isinstance(n.value, ast.Call) and ast.unparse(n.value.func) in ("list", "dict", "set", "defaultdict")
            )
            if mutable:
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    out.update({x.id: "mutable" for x in ast.walk(t) if isinstance(x, ast.Name)})
    return out


def units(rel: str, src: str) -> tuple:
    """Each big enough function as (member id, renamed dump, exact dump, free globals, lines, renamed AST), and the
    module's own bindings."""
    tree = ast.parse(src)
    lines, out = src.splitlines(), []

    def walk(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if ch.end_lineno - ch.lineno + 1 + len(ch.decorator_list) >= MIN_LINES:
                    norm = normalise(_fresh(lines, ch))
                    nlines = len(ast.unparse(norm).splitlines())
                    if nlines >= MIN_LINES:
                        exact = ast.dump(norm)
                        free = {n.id for n in ast.walk(norm) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                        free -= local_names(norm) | BUILTINS
                        ren = renamed(norm)
                        out.append((f"{rel}:{prefix}{ch.name}", ast.dump(ren), exact, free, nlines, ren))
                walk(ch, f"{prefix}{ch.name}.")
            elif isinstance(ch, ast.ClassDef):
                walk(ch, f"{prefix}{ch.name}.")
            else:
                walk(ch, prefix)

    walk(tree, "")
    return out, module_bindings(tree)


_IDIOM_DUMPS = {
    name: ast.dump(_Consts().visit(renamed(normalise(ast.parse(t).body[0])))) for name, (t, _why) in IDIOMS.items()
}


def groups(srcs: dict, cache: dict) -> tuple[dict, dict]:
    """Copy groups: {frozenset(member ids): (kind, lines)}, and the groups not counted: {members: why}."""
    by_key, binds = defaultdict(list), {}
    for rel, src in srcs.items():
        key = (rel, hash(src))
        if key not in cache:
            cache[key] = units(rel, src)
        us, binds[rel] = cache[key]
        for u in us:
            by_key[u[1]].append(u)
    found, skipped = {}, {}
    for us in by_key.values():
        if len(us) < 2:
            continue
        members = frozenset(u[0] for u in us)
        kind = "exact" if len({u[2] for u in us}) == 1 else "renamed"
        names = {u[0].rsplit(":", 1)[1].rsplit(".", 1)[-1] for u in us}
        name = next(iter(names))
        if names <= set(IDIOMS) and all(ast.dump(_Consts().visit(u[5])) == _IDIOM_DUMPS[name] for u in us):
            skipped[members] = f"idiom: {IDIOMS[name][1]}"
            continue
        copies = {a[0] for a, b in itertools.permutations(us, 2) if _same_globals(a, b, binds)}
        if len(copies) < len(us):
            own = sorted({g for u in us for g in u[3] if g in binds[_file(u)] and g != _own_name(u)})
            skipped[frozenset(m for m in members if m not in copies)] = (
                f"different module-level {', '.join(own)} per module"
            )
        if copies:
            found[frozenset(copies)] = (kind, us[0][4])
    return found, skipped


def _file(u) -> str:
    return u[0].split(":", 1)[0]


def _own_name(u) -> str:
    return u[0].rsplit(":", 1)[1].rsplit(".", 1)[-1]


def _same_globals(a, b, binds) -> bool:
    """Whether two same-text functions use the same objects: no global they read is a different module-level def /
    class / mutable container in each module (a function's own name, a recursive call, aside)."""
    fa, fb = _file(a), _file(b)
    if fa == fb:
        return True
    shared = (a[3] - {_own_name(a)}) & (b[3] - {_own_name(b)})
    return not any(
        g in binds[fa]
        and g in binds[fb]
        and ("mutable" in (binds[fa][g], binds[fb][g]) or binds[fa][g] != binds[fb][g])
        for g in shared
    )


def check(srcs: dict, cache: dict, allow: dict) -> list:
    found, _ = groups(srcs, cache)
    bad = []
    for members, (kind, n) in sorted(found.items(), key=lambda kv: sorted(kv[0])):
        if members not in allow:
            bad.append(f"{kind} copy ({n} lines): " + " == ".join(sorted(members)))
    bad += [f"stale allowlist entry (not a copy group any more): {sorted(m)}" for m in allow if m not in found]
    return bad


class _RenameTo(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):
        node.id = self.mapping.get(node.id, node.id)
        return node


def _source(src: str, qual: str) -> str:
    """A function's source with its decorators, dedented to module level."""
    node = ast.parse(src)
    for part in qual.split("."):
        node = next(n for n in ast.walk(node) if getattr(n, "name", None) == part and n is not node)
    lines = src.splitlines()[min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1 : node.end_lineno]
    return textwrap.dedent("\n".join(lines))


_RECURSIVE = """
def flatten_depth(x, depth=0):
    if not isinstance(x, list):
        return [(x, depth)]
    out = []
    for y in x:
        out += flatten_depth(y, depth + 1)
    return out
"""
_WRAPPER = """
def shout_all(items):
    out = []
    for it in items:
        out.append(helper(it).upper())
    return out
"""

_EXCEPT = """
def parse_or_none(text):
    try:
        v = int(text)
    except ValueError as e:
        print(e)
        return None
    return v
"""


def self_test(srcs: dict, cache: dict) -> bool:
    host, other, third = (
        FD + "common/scoring/dialogue_text.py",
        FD + "data/transcript_util.py",
        FD + "common/rl_metric_names.py",
    )
    copied = _source(srcs[FD + "common/scoring/text_scoring.py"], "wilson_bounds")
    renamed_copy = ast.unparse(_RenameTo({"p": "frac", "c": "centre"}).visit(ast.parse(copied)))
    helper = "\ndef helper(x):\n    return str(x)\n"
    cases = [
        ("a function copied into another module", {host: copied}, ALLOWLIST, "exact copy"),
        ("the same copy with its locals renamed", {host: renamed_copy}, ALLOWLIST, "renamed copy"),
        ("a stale allowlist entry", {}, {**ALLOWLIST, frozenset({host + ":nothing"}): "x"}, "stale allowlist"),
        ("a recursive function in two modules", {host: _RECURSIVE, other: _RECURSIVE}, ALLOWLIST, "exact copy"),
        (
            "a renamed recursive copy",
            {host: _RECURSIVE, other: _RECURSIVE.replace("flatten_depth", "flatten_new")},
            ALLOWLIST,
            "copy (",
        ),
        (
            "a copy with its identical small helper",
            {host: helper + _WRAPPER, other: helper + _WRAPPER},
            ALLOWLIST,
            "copy (",
        ),
        (
            "a copy renaming its except variable",
            {host: _EXCEPT, other: _EXCEPT.replace("as e:", "as exc:").replace("print(e)", "print(exc)")},
            ALLOWLIST,
            "copy (",
        ),
        (
            "a copy beside a same-text pair over other helpers",
            {
                host: helper + _WRAPPER,
                other: helper.replace("str(x)", "repr(x)") + _WRAPPER,
                third: "\nfrom dialogue_text import helper\n" + _WRAPPER,
            },
            ALLOWLIST,
            "exact copy",
        ),
    ]
    if ALLOWLIST:
        rel, qual = sorted(next(iter(ALLOWLIST)))[0].split(":")
        cases.append(("a third copy of an allowlisted pair", {host: _source(srcs[rel], qual)}, ALLOWLIST, "copy ("))
    ok = True
    for what, extra, allow, expect in cases:
        bad = check({**srcs, **{f: srcs[f] + "\n\n" + x + "\n" for f, x in extra.items()}}, cache, allow)
        got = [b for b in bad if expect in b and host in b]
        ok &= bool(got)
        print(f"[{'ok' if got else 'FAIL'}] can fail: {what:48s} -> {(got or ['NOT flagged'])[0][:100]}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", action="store_true", help="also list the groups not counted as copies")
    ap.add_argument("--tests", action="store_true", help="report copies among the tests (informational)")
    args = ap.parse_args()
    srcs, cache = sources(), {}
    prod = {r: s for r, s in srcs.items() if not is_test(r)}
    bad = check(prod, cache, ALLOWLIST)
    found, skipped = groups(prod, cache)
    print(
        f"[{'ok' if not bad else 'FAIL'}] {len(prod)} files: {len(found)} copy groups, all {len(ALLOWLIST)} allowlisted"
        if not bad
        else f"[FAIL] {len(prod)} files: {len(bad)} problem(s)"
    )
    for b in bad:
        print(f"   - {b}")
    if args.v:
        for m, why in sorted(skipped.items(), key=lambda kv: sorted(kv[0])):
            print(f"   not counted ({why}): {' == '.join(sorted(m))}")
    if args.tests:
        tfound, _ = groups({r: s for r, s in srcs.items() if is_test(r)}, cache)
        print(f"\n[info] {len(tfound)} copy groups among the tests:")
        for m, (kind, n) in sorted(tfound.items(), key=lambda kv: sorted(kv[0])):
            print(f"   {kind} ({n} lines): {' == '.join(sorted(m))}")
    ok = self_test(prod, cache)
    if bad or not ok:
        sys.exit(1)
    print("\nno unlisted copied functions")


if __name__ == "__main__":
    main()
