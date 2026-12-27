"""Load the recipe config once, then run each ``shared_graph`` guard in a fork of this process (``run_guards``).

A graph guard spends ~35 s building the 17k-job graph before it checks anything; a fork starts with it built, and its
own ``config_manager.load_configs`` of the same config is a no-op. Only a guard that changes nothing before it loads
the config may share it (a spy patched in before the load would see no call). One connection per guard: the client
sends one JSON line ``{"argv", "env", "out"}``, the server answers ``{"pid"}`` when the guard starts and ``{"code"}``
when it exits; the guard's output goes to the file ``out``.

    <setup>/.venv/bin/python graph_server.py SOCKET [CONFIG...]     # prints "ready" once loaded
"""

import atexit
import contextlib
import json
import os
import runpy
import signal
import socket
import sys
import threading
import traceback
import warnings


#: the interpreter's own ``sys.path`` (stdlib, site-packages): without this script's dir and ``$PYTHONPATH``
BASE_PATH = [p for p in sys.path[1:] if os.path.abspath(p) not in
             {os.path.abspath(q) for q in os.environ.get("PYTHONPATH", "").split(os.pathsep) if q}]  # fmt: skip


#: the warning filters before ``main`` added its own (a guard gets these)
FILTERS = list(warnings.filters)
#: the running forks (pids = their process groups), killed when the server goes
FORKS, LOCK = set(), threading.Lock()


def _shutdown(*_) -> None:
    """Kill every running fork and exit: on SIGINT / SIGTERM and when run_guards is gone (stdin EOF)."""
    with LOCK:
        for pid in FORKS:
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGKILL)
    os._exit(1)


def _guard(req: dict, fds: list) -> None:
    """In the fork: run the guard as ``python <argv>`` would, then exit with its code (1 if anything here fails)."""
    code = 1
    try:
        os.setsid()  # its own process group: a timeout kills the guard and every child it started
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        for fd in fds:
            os.close(fd)
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        out = os.open(req["out"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.dup2(out, 1)
        os.dup2(out, 2)
        os.environ.clear()
        os.environ.update(req["env"])
        sys.argv = list(req["argv"])
        pythonpath = [os.path.abspath(p) for p in req["env"].get("PYTHONPATH", "").split(os.pathsep) if p]
        sys.path[:] = [os.path.dirname(os.path.abspath(sys.argv[0])), *pythonpath, *BASE_PATH]
        atexit._clear()  # the server's exit hooks are not the guard's
        warnings.filters[:] = FILTERS  # without the server's fork-warning filter
        graph = sys.modules.get("sisyphus.graph")
        if graph is not None:  # its ThreadPool's threads are not in the fork: graph.jobs() would wait for them forever
            if not hasattr(graph.graph, "_pool"):
                raise RuntimeError("sisyphus.graph.graph has no _pool (renamed?): a fork cannot reset its threads")
            graph.graph._pool = None
        code = _run(sys.argv[0])
    except BaseException:
        traceback.print_exc()
    finally:
        os._exit(code)


def _run(path: str) -> int:
    """``path`` as ``__main__``: its exit code, as the interpreter would give it."""
    code = 0
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        code = e.code if isinstance(e.code, int) else int(e.code is not None)
    except BaseException:
        sys.stdout.flush()  # the traceback last, as the interpreter prints it
        traceback.print_exc()
        code = 1
    for t in threading.enumerate():  # as the interpreter's shutdown does
        if t is not threading.current_thread() and not t.daemon:
            t.join()
    atexit._run_exitfuncs()
    sys.stdout.flush()
    sys.stderr.flush()
    return code


def shared_load(configs: list):
    """``config_manager.load_configs`` in a fork of a server that loaded ``configs``: those again are a no-op;
    another config is refused (its jobs would land in the shared graph: that guard must not be ``shared_graph``)."""
    loaded = [os.path.abspath(c) for c in configs]

    def load_configs(filenames=None):
        names = [filenames] if isinstance(filenames, str) else list(filenames or [])
        if [os.path.abspath(c) for c in names] != loaded:
            raise RuntimeError(f"a shared_graph guard loads {names}, the graph server loaded {configs}")

    return load_configs


def _serve(conn: socket.socket, srv: socket.socket) -> None:
    with conn, conn.makefile("rw") as f:
        req = json.loads(f.readline())
        sys.stdout.flush()
        sys.stderr.flush()
        with LOCK:  # no _shutdown between the fork and recording it
            pid = os.fork()
            if pid == 0:
                _guard(req, [srv.fileno(), conn.fileno()])
            FORKS.add(pid)
        f.write(json.dumps({"pid": pid}) + "\n")
        f.flush()
        _, status = os.waitpid(pid, 0)
        with LOCK:
            FORKS.discard(pid)
        f.write(json.dumps({"code": os.waitstatus_to_exitcode(status)}) + "\n")
        f.flush()


def main() -> None:
    sock, configs = sys.argv[1], sys.argv[2:]
    if configs:
        sys.path[:0] = ["recipe", "recipe/sisyphus"]
        from sisyphus.loader import config_manager

        config_manager.load_configs(configs)
        # the forks' own load_configs of the same config must not build the graph again: replaced in this process
        config_manager.load_configs = shared_load(configs)
    # fork() of a process with threads warns (the threads are not in the fork; _guard resets sisyphus' pool)
    warnings.filterwarnings("ignore", message="This process .* is multi-threaded", category=DeprecationWarning)
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    threading.Thread(target=lambda: (sys.stdin.read(), _shutdown()), daemon=True).start()
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(sock)
    srv.listen(64)
    print("ready", flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=_serve, args=(conn, srv), daemon=True).start()


if __name__ == "__main__":
    main()
