"""Edit ``guards_manifest.json``. Every write goes through ``write_manifest`` (indent 2, sorted keys, one trailing
newline), so a diff is only the lines you changed. Never edit the file by hand or with an ad-hoc ``json.dump``.

    python3 guards_manifest.py [--manifest FILE] <command>
      fmt                                    rewrite canonically
      check                                  exit 1 if not canonical, has duplicate keys or an invalid entry
      add GUARD [--env setup|module|login] [--venv NAME] [--gpu] [--gpus N] [--timeout S] [--graph]
          [--shared-graph CONFIG] [--pythonpath] [--sisyphus] [--arg A]... [--mutant M]...
      remove GUARD
      rename OLD NEW
      set GUARD FIELD JSON [--spec I]        FIELD=JSON; JSON ``null`` deletes the field
      add-mutant GUARD NAME... [--spec I]    appends (the list order is the run order)
      remove-mutant GUARD NAME... [--spec I]

GUARD is the setup-root path as in the manifest. An entry is a spec dict, or a list of them (one guard run several
ways, e.g. plain and ``--graph``): ``--spec I`` picks the list item (default 0; required to be 0 for a dict)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_guards  # noqa: E402

MANIFEST = os.path.join(HERE, "guards_manifest.json")
#: field -> accepted type; the fields ``run_guards`` reads
FIELDS = {
    "env": str,
    "args": list,
    "mutants": list,
    "all_mutants": bool,
    "gpu": bool,
    "gpus": int,
    "timeout": int,
    "graph": bool,
    "shared_graph": str,
    "pythonpath": bool,
    "sisyphus": bool,
}


def render(m: dict) -> str:
    return json.dumps(m, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_manifest(m: dict, path: str = MANIFEST) -> None:
    validate(m)
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(m))


def specs(entry) -> list:
    return entry if isinstance(entry, list) else [entry]


def validate(m: dict) -> list:
    """The problems of ``m`` against the spec schema ``run_guards`` reads (empty = fine)."""
    bad = []
    for path, entry in m.items():
        if not path.endswith(".py"):
            bad.append(f"{path}: not a .py path")
        if isinstance(entry, list) and not entry:
            bad.append(f"{path}: empty spec list")
        for s in specs(entry):
            if not isinstance(s, dict):
                bad.append(f"{path}: spec is not an object")
                continue
            env = s.get("env")
            if not isinstance(env, str) or not (env in ("setup", "module", "login") or env.startswith("venv:")):
                bad.append(f"{path}: env {env!r} must be setup, module, login or venv:<name>")
            for k, v in s.items():
                t = FIELDS.get(k)
                if t is None:
                    bad.append(f"{path}: unknown field {k!r}")
                elif not isinstance(v, t) or (t is int and isinstance(v, bool)):
                    bad.append(f"{path}: field {k!r} must be {t.__name__}, got {v!r}")
            if s.get("shared_graph") and (env != "setup" or not s.get("graph") or s.get("all_mutants")):
                bad.append(f"{path}: shared_graph needs env setup and graph, and no all_mutants (its own mutants)")
            if len(set(s.get("mutants", []))) != len(s.get("mutants", [])):
                bad.append(f"{path}: duplicate mutant names")
    return bad


def shared_problems(m: dict, root: str) -> list:
    """``shared_graph`` guards whose source (under ``root``) takes ``load_configs`` by name (an import, or an alias of
    the attribute) instead of calling ``config_manager.load_configs``: in a graph-server fork only that attribute is
    replaced, a by-name one is the original and loads the config again."""

    def by_name(node) -> bool:
        if isinstance(node, ast.ImportFrom):  # Sisyphus's: another module's load_configs is no business of the server
            sis = (node.module or "").split(".")[0] == "sisyphus"
            return sis and any(a.name == "load_configs" for a in node.names)
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute)):
            return False
        owner = node.value.value  # config_manager.load_configs or <...>.config_manager.load_configs
        name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", "")
        return node.value.attr == "load_configs" and name == "config_manager"

    bad = []
    for path, entry in m.items():
        f = os.path.join(root, path)
        if any(isinstance(s, dict) and s.get("shared_graph") for s in specs(entry)) and os.path.isfile(f):
            with open(f, encoding="utf-8") as fh:
                if any(by_name(n) for n in ast.walk(ast.parse(fh.read()))):
                    bad.append(f"{path}: shared_graph, but takes load_configs by name (call config_manager's)")
    return bad


def problems(path: str = MANIFEST, root: str | None = None) -> list:
    """Why ``check`` fails for the file at ``path`` (empty = fine); guard paths are under ``root`` (the setup's)."""
    try:
        m = run_guards._load_json_no_dup_keys(path)  # refuses duplicate keys
    except ValueError as e:
        return [str(e)]
    out = validate(m) + shared_problems(m, root or run_guards.setup_root())
    with open(path, encoding="utf-8") as f:
        if f.read() != render(m):
            out.append(f"{path} is not canonical: run guards_manifest.py fmt")
    return out


def _load(path: str) -> dict:
    return run_guards._load_json_no_dup_keys(path)


def _spec(m: dict, guard: str, i: int) -> dict:
    if guard not in m:
        raise SystemExit(f"no such guard in the manifest: {guard}")
    ss = specs(m[guard])
    if not 0 <= i < len(ss):
        raise SystemExit(f"{guard}: --spec {i} out of range (has {len(ss)})")
    return ss[i]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=MANIFEST)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fmt")
    sub.add_parser("check")
    p = sub.add_parser("add")
    p.add_argument("guard")
    p.add_argument("--env", default="setup", choices=["setup", "module", "login"])
    p.add_argument("--venv", help="venv:<NAME> instead of --env")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--gpus", type=int)
    p.add_argument("--timeout", type=int)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--shared-graph", metavar="CONFIG", dest="shared_graph", help="the config the guard loads")
    p.add_argument("--pythonpath", action="store_true")
    p.add_argument("--sisyphus", action="store_true")
    p.add_argument("--arg", action="append", default=[], dest="args")
    p.add_argument("--mutant", action="append", default=[], dest="mutants")
    p = sub.add_parser("remove")
    p.add_argument("guard")
    p = sub.add_parser("rename")
    p.add_argument("old")
    p.add_argument("new")
    p = sub.add_parser("set")
    p.add_argument("guard")
    p.add_argument("field")
    p.add_argument("value", help="JSON; null deletes the field")
    p.add_argument("--spec", type=int, default=0)
    for name in ("add-mutant", "remove-mutant"):
        p = sub.add_parser(name)
        p.add_argument("guard")
        p.add_argument("names", nargs="+")
        p.add_argument("--spec", type=int, default=0)
    a = ap.parse_args(argv)

    if a.cmd == "check":
        bad = problems(a.manifest)
        print("\n".join(bad) if bad else "guards_manifest: ok")
        return 1 if bad else 0
    m = _load(a.manifest)
    if a.cmd == "add":
        if a.guard in m:
            raise SystemExit(f"already in the manifest: {a.guard}")
        s = {"env": f"venv:{a.venv}" if a.venv else a.env}
        for k in ("gpus", "timeout", "args", "mutants", "shared_graph"):
            if getattr(a, k):
                s[k] = getattr(a, k)
        for k in ("gpu", "graph", "pythonpath", "sisyphus"):
            if getattr(a, k):
                s[k] = True
        if a.gpus:
            s["gpu"] = True
        m[a.guard] = s
    elif a.cmd == "remove":
        if m.pop(a.guard, None) is None:
            raise SystemExit(f"no such guard in the manifest: {a.guard}")
    elif a.cmd == "rename":
        if a.old not in m or a.new in m:
            raise SystemExit(f"rename needs {a.old} present and {a.new} absent")
        m[a.new] = m.pop(a.old)
    elif a.cmd == "set":
        s = _spec(m, a.guard, a.spec)
        v = json.loads(a.value)
        if v is None:
            s.pop(a.field, None)
        else:
            s[a.field] = v
    elif a.cmd in ("add-mutant", "remove-mutant"):
        s = _spec(m, a.guard, a.spec)
        have = s.get("mutants", [])
        if a.cmd == "add-mutant":
            have = have + [n for n in dict.fromkeys(a.names) if n not in have]
        else:
            missing = [n for n in a.names if n not in have]
            if missing:
                raise SystemExit(f"{a.guard}: no mutant {missing}")
            have = [n for n in have if n not in a.names]
        if have:
            s["mutants"] = have
        else:
            s.pop("mutants", None)
    bad = validate(m)
    if bad:
        raise SystemExit("invalid manifest, nothing written:\n" + "\n".join(bad))
    write_manifest(m, a.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
