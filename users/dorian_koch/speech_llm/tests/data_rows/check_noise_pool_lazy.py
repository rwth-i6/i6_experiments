"""Guard: ``train_data_common.NoisePool``'s lazy reader (``LazyNoiseReader``: one ``pread`` per clip, the pool copied
to node-local scratch in the background) returns exactly what the memory-mapped arrow column returns, so every
draw and every augmented sample is unchanged, and it never waits for the copy.

[1] the REAL DNS pool (``output/noise/dns5_24000``, every job's pool): clip count and every clip's length equal the
    arrow column's; 300 seeded clips across all files read identically (float32 values) by the lazy reader and by the
    memory map (``stage=False``, the reads of the code before 2026-12-04); [2] on a real 512-clip sample (two files):
    every clip identical, ``build_noise_track`` (the web channel's ``noise`` stage, the RL partner augmentation and the
    SFT augmentation all build their noise with it; 12 seeds) and ``apply_augment`` with noise (6 draws) identical;
    [3] staging: an open does not wait for the copy (a 1.5 s copy; reads during it identical), then node-local reads,
    identical; a second open finds the copies; a file rebuilt at the same path with the same size never reads the
    stale copy; a copy vanishing before its size check or open keeps the shared reads; a path replaced before the copy
    starts still stages the file the reader indexed; a reader closed during its copy opens nothing after; a failed copy
    leaves no partial file; a process exiting mid-copy leaves no partial file; discarded readers close their
    descriptors; a file that fails to index leaves no closed descriptor numbers behind; no scratch = no staging; two
    files with one basename (other dirs, same size and mtime) are refused: their staged copies would share a name;
    [4] mutants, each must fail: synchronous staging, a size-only copy name, the open unguarded, copy from the path,
    the switch ignoring close, no tmp cleanup, no exit cleanup, ``close`` a no-op, the index shifted one sample, clip
    order swapped, no basename check (both files staged to one copy).

Run from the setup root (or a worktree view), no GPU:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/data_rows/check_noise_pool_lazy.py
"""

import atexit
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(__file__).rsplit("/recipe/", 1)[0]
FD = os.path.join(ROOT, "recipe", "speech_llm", "full_duplex")
sys.path.insert(0, os.path.dirname(os.path.dirname(FD)))  # speech_llm's parent

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402

from speech_llm.full_duplex.moshi_family.training import train_data_common as tdc  # noqa: E402

SR = 24000
REAL_POOL = os.path.join(ROOT, "output", "noise", "dns5_24000")
FAIL: list = []
REAL_READER = tdc.LazyNoiseReader
REAL_CLOSE = tdc.LazyNoiseReader.close
REAL_POOL_CLS = tdc.NoisePool


def _disk_tmp() -> str:
    """A temp dir ``_node_local_scratch`` accepts (not tmpfs): $TMPDIR, /tmp, /var/tmp or the setup root."""
    for base in (os.environ.get("TMPDIR"), "/tmp", "/var/tmp", ROOT):
        if base and os.path.isdir(base):
            d = tempfile.mkdtemp(prefix="check-noise-pool-lazy-", dir=base)
            old = os.environ.get("TMPDIR")
            os.environ["TMPDIR"] = d
            good = tdc._node_local_scratch() == d
            if old is None:
                os.environ.pop("TMPDIR")
            else:
                os.environ["TMPDIR"] = old
            if good:
                return d
            os.rmdir(d)
    raise RuntimeError("no disk-backed temp dir for the staging checks")


TMP = _disk_tmp()
atexit.register(shutil.rmtree, TMP, ignore_errors=True)


def ok(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}".rstrip(), flush=True)
    if not cond:
        FAIL.append(name)
    return cond


def make_source(dst: str) -> str:
    """The first record batch of the real pool's last two files, as a DnsNoisePool-shaped dir."""
    os.makedirs(dst)
    n = 0
    for p in sorted(glob.glob(os.path.join(REAL_POOL, "*.arrow")))[-2:]:
        with pa.OSFile(p) as f:
            r = pa.ipc.open_file(f)
            b = r.get_batch(0)
            with pa.OSFile(os.path.join(dst, os.path.basename(p)), "wb") as s, pa.ipc.new_file(s, r.schema) as w:
                w.write_batch(b)
            n += b.num_rows
    with open(os.path.join(dst, "meta.json"), "w") as f:
        json.dump({"sample_rate": SR, "n_clips": n, "hours": 0.0}, f)
    return dst


def same_clips(a, b) -> bool:
    return (len(a) == len(b) and np.array_equal(a.lengths(), b.lengths())
            and all(np.array_equal(a[i], b[i]) and a[i].dtype == b[i].dtype for i in range(len(a))))  # fmt: skip


def same_draws(a, b) -> bool:
    cfg = tdc.UserAugmentCfg(noise_prob=1.0)
    good, noisy = True, 0
    for seed in range(12):
        n = int(np.random.default_rng(seed).integers(SR, 90 * SR))
        ta = tdc.build_noise_track(n, SR, a, np.random.default_rng(seed), cfg)
        tb = tdc.build_noise_track(n, SR, b, np.random.default_rng(seed), cfg)
        good &= bool(np.array_equal(ta, tb))
        noisy += bool(np.any(ta))
    return good and noisy >= 10  # a short track can draw only silence (seed 11)


def same_augment(a, b) -> bool:
    cfg = tdc.UserAugmentCfg(noise_prob=1.0, gain_prob=0.5, echo_reverb_prob=0.3)
    x = (np.random.default_rng(7).standard_normal(20 * SR) * 0.05).astype(np.float32)
    y = (np.random.default_rng(8).standard_normal(20 * SR) * 0.05).astype(np.float32)
    good = True
    for seed in range(6):
        d = tdc.sample_augment(np.random.default_rng(seed), cfg)
        assert d.noise_db is not None
        good &= bool(np.array_equal(tdc.apply_augment(x, y, SR, d, cfg, a), tdc.apply_augment(x, y, SR, d, cfg, b)))
    return good


def _mutant_class(old: str, new: str):
    """``tdc.LazyNoiseReader`` with one source line replaced (asserted present once)."""
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(REAL_READER))
    assert src.count(old) == 1, old
    ns: dict = {}
    exec(compile(src.replace(old, new), "<mutant>", "exec"), vars(tdc), ns)
    return ns["LazyNoiseReader"]


def _join(pool):
    st = pool._lazy._stager
    if st is not None and st.ident is not None:  # started (a synchronous mutant's thread never is)
        st.join(60)
    pool._lazy._next_check = 0.0
    pool[0]  # a read triggers the switch check


def staging_cases(old, src: str, tag: str) -> dict:
    """Every staging property on its own fresh scratch; ``{case: passed}``."""
    res = {}
    real_copy = shutil.copyfileobj

    def scratch(name):
        d = os.path.join(TMP, f"scratch_{tag}_{name}")
        os.makedirs(d)
        os.environ["TMPDIR"] = d
        return d

    def slow_copy(a, b, *k):
        time.sleep(1.5)
        return real_copy(a, b, *k)

    # no wait: a slow copy runs while the open returns and reads stay identical
    d = scratch("nowait")
    shutil.copyfileobj = slow_copy
    try:
        t0 = time.time()
        st = tdc.NoisePool(src, SR)
        opened = time.time() - t0
        during = not any(st._lazy._local) and all(np.array_equal(old[i], st[i]) for i in range(0, len(old), 25))
        _join(st)
    finally:
        shutil.copyfileobj = real_copy
    local = list(st._lazy._local)
    res["open does not wait; reads during the copy identical; then node-local, identical"] = (
        opened < 1.2 and during and all(p and p.startswith(d) for p in local) and same_clips(old, st)
    )
    res["a second open finds the copies ready"] = tdc.NoisePool(src, SR)._lazy._local == local

    # stale copy: a file rebuilt at the same path, same size, one sample changed
    scratch("stale")
    src2 = os.path.join(TMP, f"rebuilt_{tag}", "pool")
    shutil.copytree(src, src2)
    a = tdc.NoisePool(src2, SR)
    _join(a)
    k, off = int(a._lazy._fid[5]), int(a._lazy._offset[5])
    time.sleep(0.01)
    with open(a._lazy.files[k], "r+b") as f:
        f.seek(off)
        v = f.read(2)
        f.seek(off)
        f.write(bytes([v[0] ^ 1, v[1]]))
    b = tdc.NoisePool(src2, SR)
    want = np.frombuffer(bytes([v[0] ^ 1, v[1]]), dtype="<i2").astype(np.float32)[0] / 32768.0
    res["a rebuilt file (same size) never reads the stale copy"] = (b._lazy._local[k] != a._lazy._local[k]
                                                                   and b[5][0] == want)  # fmt: skip
    _join(b)

    # the copy vanishes before its size check / its open
    scratch("vanish")
    c = tdc.NoisePool(src, SR)
    _join(c)
    real_open, real_size = os.open, os.path.getsize
    staged = set(c._lazy._staged)

    def no_staged(p, *a, **kw):
        if p in staged:
            raise FileNotFoundError(p)
        return real_open(p, *a, **kw)

    def no_size(p):
        if p in staged:
            raise FileNotFoundError(p)
        return real_size(p)

    vanished = True
    for mod, attr, fake, real in ((os, "open", no_staged, real_open), (os.path, "getsize", no_size, real_size)):
        c._lazy._local = [None] * len(c._lazy.files)
        c._lazy._cur = list(c._lazy._fds)
        c._lazy._next_check = 0.0
        setattr(mod, attr, fake)
        try:
            vanished &= np.array_equal(c[3], old[3]) and not any(c._lazy._local)
        except OSError:
            vanished = False
        finally:
            setattr(mod, attr, real)
    res["a copy vanishing before its size check or open keeps the shared reads"] = vanished

    # a path replaced (same size) before the copy starts: the copy holds the file the reader indexed
    src3 = os.path.join(TMP, f"replaced_{tag}", "pool")
    shutil.copytree(src, src3)
    scratch("replaced")
    import fcntl
    import threading

    go, real_flock = threading.Event(), fcntl.flock

    def held_flock(f, op):
        go.wait(5)  # long enough for the replacement below; a synchronous mutant waits only this
        return real_flock(f, op)

    fcntl.flock = held_flock
    try:
        g = tdc.NoisePool(src3, SR)
        k = int(g._lazy._fid[7])
        path = g._lazy.files[k]
        shutil.copyfile(path, path + ".new")
        with open(path + ".new", "r+b") as f:
            f.seek(int(g._lazy._offset[7]))
            f.write(b"\x55\x55")
        os.replace(path + ".new", path)
        go.set()
        _join(g)
    finally:
        fcntl.flock = real_flock
    res["a replaced path: the copy holds the file the reader indexed"] = (all(g._lazy._local)
                                                                         and np.array_equal(g[7], old[7]))  # fmt: skip

    # a reader closed while its copy runs opens nothing afterwards
    scratch("closed")
    shutil.copyfileobj = slow_copy
    try:
        h = tdc.NoisePool(src, SR)
        time.sleep(0.3)
        h._lazy.close()
        if h._lazy._stager is not None and h._lazy._stager.ident is not None:
            h._lazy._stager.join(60)
    finally:
        shutil.copyfileobj = real_copy
    res["a reader closed during its copy opens no descriptor after"] = h._lazy._fds == [] and h._lazy._extra == []

    # a failed copy leaves no partial file
    def fail_copy(a, b, *k):
        b.write(b"x" * 4096)
        b.flush()
        raise OSError(28, "No space left on device")

    d = scratch("fail")
    shutil.copyfileobj = fail_copy
    try:
        e = tdc.NoisePool(src, SR)
        _join(e)
    finally:
        shutil.copyfileobj = real_copy
    left = [f for f in glob.glob(os.path.join(d, "*", "*")) if not f.endswith(".lock")]
    res["a failed copy leaves no partial file; reads stay shared"] = (left == [] and not any(e._lazy._local)
                                                                      and np.array_equal(e[1], old[1]))  # fmt: skip

    # descriptors: 40 discarded readers leave none open
    os.environ.pop("TMPDIR", None)
    n0 = len(os.listdir("/proc/self/fd"))
    for _ in range(40):
        tdc.NoisePool(src, SR)[0]
    import gc

    gc.collect()
    res["discarded readers close their descriptors"] = len(os.listdir("/proc/self/fd")) <= n0 + 2
    res["no scratch: no staging"] = tdc.NoisePool(src, SR)._lazy._stager is None
    return res


EXIT_MID_COPY = """
import atexit, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(sys.argv[1])))  # speech_llm's parent
from speech_llm.full_duplex.moshi_family.training import train_data_common as tdc
def started(a, b, *k):
    b.write(b"x" * 4096)
    b.flush()
    open(sys.argv[4], "w").close()  # the copy is under way
    time.sleep(30)
shutil.copyfileobj = started
if sys.argv[3] == "mutant":
    atexit.register = lambda f, *a, **k: f
tdc.NoisePool(sys.argv[2], 24000)
for _ in range(100):
    if os.path.exists(sys.argv[4]):
        break
    time.sleep(0.05)
sys.exit(0 if os.path.exists(sys.argv[4]) else 3)  # a normal exit while the copy runs
"""


def exit_mid_copy_leaves(src: str, mode: str):
    """Partial files left in scratch by a process that exits while its background copy runs; None = the child did
    not exit normally with its copy under way (the case was not exercised)."""
    d = os.path.join(TMP, f"scratch_exit_{mode}")
    os.makedirs(d)
    env = {**os.environ, "TMPDIR": d}
    mark = os.path.join(TMP, f"exit_{mode}.started")
    r = subprocess.run([sys.executable, "-c", EXIT_MID_COPY, FD, src, mode, mark], env=env, capture_output=True,
                       check=False)  # fmt: skip
    if r.returncode != 0 or not os.path.exists(mark):
        return None
    return [f for f in glob.glob(os.path.join(d, "*", "*")) if f.endswith(".tmp")]


WORKER = """
import os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(sys.argv[1])))  # speech_llm's parent
from speech_llm.full_duplex.moshi_family.training import train_data_common as tdc
real = shutil.copyfileobj
def counted(a, b, *k):
    with open(sys.argv[3], "a") as f:
        f.write("copy\\n")
    time.sleep(0.5)
    return real(a, b, *k)
shutil.copyfileobj = counted
if sys.argv[4] == "mutant":
    import inspect, textwrap
    src = textwrap.dedent(inspect.getsource(tdc.LazyNoiseReader)).replace("fcntl.flock(lock, fcntl.LOCK_EX)", "pass")
    ns = {}
    exec(compile(src, "<mutant>", "exec"), vars(tdc), ns)
    tdc.LazyNoiseReader = ns["LazyNoiseReader"]
p = tdc.NoisePool(sys.argv[2], 24000)
if p._lazy._stager is not None:
    p._lazy._stager.join(60)
p._lazy._next_check = 0.0
p[0]
sys.exit(0 if all(p._lazy._local) else 4)
"""


def copies_by_workers(src: str, mode: str, n: int = 6):
    """``n`` worker processes (as the Haru SFT item pool spawns) open the pool on one node scratch at once: how many
    file copies ran (None = a worker failed or did not end node-local)."""
    d = os.path.join(TMP, f"scratch_workers_{mode}")
    os.makedirs(d)
    log = os.path.join(TMP, f"copies_{mode}.log")
    env = {**os.environ, "TMPDIR": d}
    procs = [subprocess.Popen([sys.executable, "-c", WORKER, FD, src, log, mode], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) for _ in range(n)]  # fmt: skip
    if any(p.wait(120) != 0 for p in procs):
        return None
    with open(log) as f:
        return len(f.read().split())


def fork_with_lock_held(src: str, forget: bool) -> bool:
    """A fork while a thread holds the reader's lock: the child still reads (and checks for copies) without hanging."""
    import signal

    os.environ.pop("TMPDIR", None)
    p = tdc.NoisePool(src, SR)
    p._lazy._stager = object()  # as with a copy in flight: reads check for finished copies (take the lock)
    if forget:  # mutant: the reader is not reset after the fork
        tdc._LAZY_READERS.discard(p._lazy)
    p._lazy._lock.acquire()
    pid = os.fork()
    if pid == 0:
        signal.alarm(5)
        p._lazy._next_check = 0.0
        p[1]
        os._exit(0)
    p._lazy._lock.release()
    _, status = os.waitpid(pid, 0)
    return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def check_open_failures(src: str) -> None:
    """An unwritable scratch reads shared; a clip-count mismatch closes what it opened; a non-list<int16> column is
    refused. Each with a mutant."""

    def unwritable() -> bool:
        d = os.path.join(TMP, f"ro_{time.time_ns()}")
        os.makedirs(d)
        os.chmod(d, 0o500)
        os.environ["TMPDIR"] = d
        try:
            p = tdc.NoisePool(src, SR)
            return p._lazy._stager is None and p[2].size > 0
        except OSError:
            return False
        finally:
            os.environ.pop("TMPDIR")
            os.chmod(d, 0o700)

    def mismatch_closes() -> bool:
        bad = os.path.join(TMP, f"mismatch_{time.time_ns()}", "pool")
        shutil.copytree(src, bad)
        with open(os.path.join(bad, "meta.json")) as f:
            m = json.load(f)
        m["n_clips"] += 1
        with open(os.path.join(bad, "meta.json"), "w") as f:
            json.dump(m, f)
        made = []
        cls = tdc.LazyNoiseReader

        class Rec(cls):
            def __init__(self, *a, **k):
                made.append(self)
                super().__init__(*a, **k)

        tdc.LazyNoiseReader = Rec
        try:
            tdc.NoisePool(bad, SR)
            return False
        except ValueError:
            pass
        finally:
            tdc.LazyNoiseReader = cls
        return len(made) == 1 and made[0]._closed and made[0]._fds == []

    def index_failure_forgets_fds() -> bool:
        """A file that fails to index: the reader closes what it opened AND forgets the numbers, so its later
        ``close()`` (``__del__``) cannot close a descriptor that reuses one of them (2026-12-05 review)."""
        d = os.path.join(TMP, f"badindex_{time.time_ns()}")
        os.makedirs(d)
        good = sorted(glob.glob(os.path.join(src, "*.arrow")))[0]
        bad = os.path.join(d, "b.arrow")
        with open(bad, "wb") as f:
            f.write(b"not an arrow file")
        made = []
        cls = tdc.LazyNoiseReader

        class Rec(cls):
            def __init__(self, *a, **k):
                made.append(self)
                super().__init__(*a, **k)

        try:
            Rec([good, bad], "badindex", stage=False)
            return False
        except Exception:  # pyarrow's error for a non-arrow file
            pass
        return len(made) == 1 and made[0]._fds == []

    def wrong_type_refused() -> bool:
        d = os.path.join(TMP, f"large_{time.time_ns()}", "pool")
        os.makedirs(d)
        audio = pa.array([[1, 2, 3, 4]] * 4, pa.large_list(pa.int16()))
        with (
            pa.OSFile(os.path.join(d, "a.arrow"), "wb") as s,
            pa.ipc.new_file(s, pa.schema([("audio", audio.type)])) as w,
        ):
            w.write_table(pa.table({"audio": audio}))
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"sample_rate": SR, "n_clips": 4}, f)
        try:
            tdc.NoisePool(d, SR)
            return False
        except ValueError as e:
            return "list<int16>" in str(e)

    import gc

    os.environ.pop("TMPDIR", None)
    gc.collect()
    cases = {"unwritable scratch: shared reads, no staging": unwritable,
             "a clip-count mismatch closes its descriptors": mismatch_closes,
             "a file that fails to index: its closed descriptors are forgotten": index_failure_forgets_fds,
             "a large_list column is refused": wrong_type_refused}  # fmt: skip
    for k, fn in cases.items():
        ok(f"[3] {k}", fn())
    n_files = len(glob.glob(os.path.join(src, "*.arrow")))
    real_n, mut_n = copies_by_workers(src, "real"), copies_by_workers(src, "mutant")
    ok("[3] 6 worker processes on one node share ONE copy per file (flock)", real_n == n_files,
       f"({real_n} copies of {n_files} files)")  # fmt: skip
    ok("[4] mutant caught: no flock (every worker copies)", mut_n is not None and mut_n > n_files, f"({mut_n})")
    ok("[3] a fork while the reader's lock is held: the child reads, no hang", fork_with_lock_held(src, False))
    ok("[4] mutant caught: reader not reset after the fork (the child hangs)", not fork_with_lock_held(src, True))
    real_index = tdc.noise_clip_index
    for name, case, on, off in (
        ("makedirs unguarded", "unwritable scratch: shared reads, no staging",
         lambda: setattr(tdc, "LazyNoiseReader", _mutant_class(
             "except OSError as e:  # unwritable scratch: read the shared files, as with no scratch",
             "except ZeroDivisionError as e:")), lambda: setattr(tdc, "LazyNoiseReader", REAL_READER)),
        ("mismatch leaves descriptors open", "a clip-count mismatch closes its descriptors",
         lambda: setattr(tdc, "NoisePool", _mutant_fn(REAL_POOL_CLS, "                self._lazy.close()\n", "")),
         lambda: setattr(tdc, "NoisePool", REAL_POOL_CLS)),
        ("no column type check", "a large_list column is refused",
         lambda: setattr(tdc, "noise_clip_index", _mutant_fn(real_index, "if audio.type != pa.list_(pa.int16()):",
                                                             "if False:")),
         lambda: setattr(tdc, "noise_clip_index", real_index)),
    ):  # fmt: skip
        on()
        try:
            caught, how = not cases[case](), "case failed"
        except Exception as e:  # a mutant that crashes the reader is caught too
            caught, how = True, f"raised {type(e).__name__}"
        finally:
            off()
            gc.collect()
        ok(f"[4] mutant caught: {name}", caught, f"({how})")


def _mutant_fn(fn, old: str, new: str):
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, old
    ns: dict = {}
    exec(compile(src.replace(old, new), "<mutant>", "exec"), vars(tdc), ns)
    return ns[fn.__name__]


def check_staging(old, src: str) -> None:
    """[3] each staging case, then [4] each case's mutant must fail."""
    for k, v in staging_cases(old, src, "real").items():
        ok(f"[3] {k}", v)
    left = exit_mid_copy_leaves(src, "real")
    ok(
        "[3] a process exiting mid-copy leaves no partial file",
        left == [],
        f"({'not exercised' if left is None else left})",
    )
    left = exit_mid_copy_leaves(src, "mutant")
    ok("[4] mutant caught: no exit cleanup", left is not None and left != [])
    check_open_failures(src)

    def swap(old_line, new_line):
        return (lambda: setattr(tdc, "LazyNoiseReader", _mutant_class(old_line, new_line)),
                lambda: setattr(tdc, "LazyNoiseReader", REAL_READER))  # fmt: skip

    mutants = [
        ("synchronous staging", "open does not wait; reads during the copy identical; then node-local, identical",
         swap("self._stager.start()", "self._stager.run()")),
        ("copy named by size only", "a rebuilt file (same size) never reads the stale copy",
         swap('tag = hashlib.sha256(f"{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]',
              'tag = str(st.st_size)')),
        ("open of the copy unguarded", "a copy vanishing before its size check or open keeps the shared reads",
         swap("except OSError:  # not there (yet), or vanished since the check: keep reading the shared file",
              "except ZeroDivisionError:")),
        ("copy from the path", "a replaced path: the copy holds the file the reader indexed",
         swap("src_fd = os.dup(self._fds[k])", "src_fd = os.open(self.files[k], os.O_RDONLY)")),
        ("switch ignores close", "a reader closed during its copy opens no descriptor after",
         swap("if self._closed or self._local[k] is not None or not p:", "if self._local[k] is not None or not p:")),
        ("no tmp cleanup", "a failed copy leaves no partial file; reads stay shared",
         swap("                                os.remove(path)", "                                pass")),
        ("close a no-op", "discarded readers close their descriptors",
         (lambda: setattr(tdc.LazyNoiseReader, "close", lambda self: None),
          lambda: setattr(tdc.LazyNoiseReader, "close", REAL_CLOSE))),
    ]  # fmt: skip
    for i, (name, case, (on, off)) in enumerate(mutants):
        on()
        try:
            caught, how = not staging_cases(old, src, f"m{i}")[case], "case failed"
        except Exception as e:  # a mutant that crashes the reader is caught too
            caught, how = True, f"raised {type(e).__name__}"
        finally:
            off()
        ok(f"[4] mutant caught: {name}", caught, f"({how})")


def check_duplicate_basenames(src: str) -> None:
    """[3] two files with one basename, size and mtime in two dirs are refused; [4] without the check both are staged
    to ONE node-local copy (``NoisePool`` globs one flat dir, so this never happened in a run)."""
    base = os.path.join(TMP, f"dupname_{time.time_ns()}")
    one = sorted(glob.glob(os.path.join(src, "*.arrow")))[0]
    files = []
    for sub in ("a", "b"):
        os.makedirs(os.path.join(base, sub))
        files.append(shutil.copy2(one, os.path.join(base, sub)))  # copy2 keeps the mtime
    os.makedirs(os.path.join(base, "scratch"))
    os.environ["TMPDIR"] = os.path.join(base, "scratch")
    try:
        try:
            tdc.LazyNoiseReader(files, "dupname")
            err = ""
        except ValueError as e:
            err = str(e)
        ok("[3] two noise files with one basename are refused", "same basename" in err, f"({err[:80]})")
        mutant = _mutant_class('raise ValueError(f"{label}: noise files with the same basename', 'print(f"{label}: '
                               'noise files with the same basename')  # fmt: skip
        r = mutant(files, "dupname")
        if r._stager is not None and r._stager.ident is not None:
            r._stager.join(60)
        r.close()
        ok("[4] mutant caught: no basename check (both files staged to one copy)",
           r._staged[0] is not None and r._staged[0] == r._staged[1], f"({r._staged[0]})")  # fmt: skip
    finally:
        os.environ.pop("TMPDIR")


def check_real_pool() -> None:
    """[1] the real pool: lengths of every clip, 300 seeded clips' values, lazy vs memory map."""
    os.environ.pop("TMPDIR", None)  # no scratch: the lazy reader reads the shared files, nothing is copied
    t0 = time.time()
    lazy = tdc.NoisePool(REAL_POOL, SR)
    opened = time.time() - t0
    mm = tdc.NoisePool(REAL_POOL, SR, stage=False)
    ids = np.random.default_rng(20261204).choice(len(mm), 300, replace=False)
    ok(
        "[1] real DNS pool: clip count and every clip's length == the arrow column's",
        len(lazy) == len(mm) and np.array_equal(lazy.lengths(), mm.lengths()),
        f"({len(mm)} clips, open {opened:.1f} s)",
    )
    ok("[1] real DNS pool: 300 seeded clips identical (lazy pread vs memory map)",
       all(np.array_equal(lazy[int(i)], mm[int(i)]) for i in ids)
       and len(set(lazy._lazy._fid[ids].tolist())) == len(lazy._lazy.files))  # fmt: skip


def main():
    check_real_pool()
    src = make_source(os.path.join(TMP, "src", "pool"))
    os.environ.pop("TMPDIR", None)
    old = tdc.NoisePool(src, SR, stage=False)
    new = tdc.NoisePool(src, SR)
    ok("[2] sample: every clip's float32 values identical (lazy vs memory map)", new._lazy is not None
       and same_clips(old, new) and np.array_equal(new[-1], old[-1]))  # fmt: skip
    ok("[2] same draws: build_noise_track for 12 seeds", same_draws(old, new))
    ok("[2] same draws: apply_augment with noise for 6 draws", same_augment(old, new))
    check_staging(old, src)
    check_duplicate_basenames(src)

    shifted = tdc.NoisePool(src, SR)
    shifted._lazy._offset = shifted._lazy._offset + 2
    ok("[4] mutant caught: index shifted by one sample", not same_clips(old, shifted) and not same_draws(old, shifted))
    swapped = tdc.NoisePool(src, SR)  # every adjacent pair swapped: the draws must hit one
    for name in ("_offset", "_n", "_fid"):
        setattr(swapped._lazy, name, getattr(swapped._lazy, name).copy().reshape(-1, 2)[:, ::-1].reshape(-1))
    ok("[4] mutant caught: clip order swapped pairwise", not same_draws(old, swapped))

    if FAIL:
        print("FAILED: " + "; ".join(FAIL))
        sys.exit(1)
    print("check_noise_pool_lazy: all passed")


if __name__ == "__main__":
    main()
