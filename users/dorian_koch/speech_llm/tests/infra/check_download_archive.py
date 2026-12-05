"""Guard: ``DownloadArchive`` resumes and finishes against a real HTTP range server.

The bug this exists for (2026-12-05 review): a task preempted after the transfer completed but before the
``.part`` -> output move resumed with ``curl -fL -C -`` on a COMPLETE ``.part``. The server answers the range past
the end with HTTP 416, ``curl -f`` exits 22 on every attempt, and the job failed after ``attempts`` retries
although the bytes on disk were correct (curl 7.76 on the login nodes; measured: exit 22).

Drives the REAL ``DownloadArchive.run`` (cwd = a temp "work" dir, the output a temp path) against a local
``http.server`` that honours ``Range: bytes=N-`` (206, or 416 past the end), with the system ``curl``:
  [1] a fresh download lands, checksum OK
  [2] a half ``.part`` resumes to the full file
  [3] a complete ``.part`` (preempted before the move) finishes without a new transfer
  [4] a ``.part`` with the right size but wrong bytes still fails (``run()`` raises) and is NOT moved into the output
      (the 416 shortcut checks the checksum)
  [5] the shortcut's checksum is keyed on the ``.part`` size, not done once per run: a transient refusal (HTTP 403 ->
      exit 22, nothing transferred) on a half ``.part``, then a transfer that delivers the rest but ends in a curl
      error, then the 416 on the now complete ``.part`` -> done. Before (2026-12-05 re-review) the first 22 used up the
      one check and every later 416 was retried until ``attempts`` ran out.
  [6] the retry-exhaustion error names the server, never the URL's path / query (a vendor URL carries its token
      there): the token is in no exception text and nothing the job prints (its stdout / stderr, curl's included).
  [7] a URL that curl rejects itself (a ``[`` in it: exit 3, curl prints the whole URL): curl's stderr reaches the
      log only with the URL scrubbed. [8] one that ``urlsplit`` cannot parse either: the scrubbing does not raise.

Run from the setup root, CPU, seconds:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_download_archive.py
"""

import hashlib
import http.server
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.chdir(SETUP)  # sisyphus loads ./settings.py
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.jobs.download import DownloadArchive  # noqa: E402

PAYLOAD = os.urandom(300_000)
SHA = hashlib.sha256(PAYLOAD).hexdigest()
TOKEN = "sekrit0token0" + os.urandom(4).hex()
FAILS = []
#: [5]: what the server does on the next requests ("403": refuse, "short": send the rest with a too-long
#: Content-Length and close -> curl exit 18 after writing every byte); empty = honest
SCRIPT = []


class RangeHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 -- http.server's API
        if TOKEN in self.path:  # [6]: the token-carrying URL does not exist
            self.send_error(404)
            return
        mode = SCRIPT.pop(0) if SCRIPT else ""
        if mode == "403":
            self.send_error(403)
            return
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=", 1)[1].split("-", 1)[0])
            if start >= len(PAYLOAD):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(PAYLOAD)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}")
        else:
            self.send_response(200)
        body = PAYLOAD[start:]
        self.send_header("Content-Length", str(len(body) + (1000 if mode == "short" else 0)))
        self.end_headers()
        self.wfile.write(body)
        if mode == "short":
            self.close_connection = True

    def log_message(self, *a):
        pass


def run_job(url, part_bytes, attempts=3):
    """The real ``run()`` in a temp work dir -> (exception or None, the output's bytes or None, what it printed: the
    process's stdout + stderr at the fd level, so curl's own messages are in it too)."""
    tmp = Path(tempfile.mkdtemp(prefix="dl_guard_"))
    work, final = tmp / "work", tmp / "output" / "archive" / "f.bin"
    work.mkdir()
    if part_bytes is not None:
        (work / "f.bin.part").write_bytes(part_bytes)
    # a fresh job per case: url / attempts are not hashed, so without its own hash Sisyphus hands back the FIRST
    # case's job object (its url and attempts)
    job = DownloadArchive(url=url, sha256=SHA, filename="f.bin", attempts=attempts, retry_sleep_sec=0,
                          hash_overwrite=f"dl_guard_{os.urandom(6).hex()}")  # fmt: skip
    job.out_file = tk.Path(str(final))
    cwd = os.getcwd()
    os.chdir(work)
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    with open(tmp / "printed", "w") as cap:
        os.dup2(cap.fileno(), 1)
        os.dup2(cap.fileno(), 2)
        try:
            job.run()
            err = None
        except RuntimeError as e:
            err = e
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd, keep in ((1, saved[0]), (2, saved[1])):
                os.dup2(keep, fd)
                os.close(keep)
            os.chdir(cwd)
    printed = (tmp / "printed").read_text(errors="replace")
    got = final.read_bytes() if final.is_file() else None
    shutil.rmtree(tmp, ignore_errors=True)
    return err, got, printed


def report(name, good, detail=""):
    print(f"[{'ok' if good else 'FAIL'}] {name}{'' if good else f'  ({detail})'}", flush=True)
    if not good:
        FAILS.append(name)


def run_case(name, part_bytes, expect_ok, url, attempts=3):
    err, got, _ = run_job(url, part_bytes, attempts)
    # a failure must raise AND must not publish the bad bytes as the output
    good = (err is None and got == PAYLOAD) if expect_ok else (err is not None and got is None)
    report(name, good, f"run raised {err!r}, output {'missing' if got is None else f'{len(got)} bytes'}")


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/f.bin"
    try:
        run_case("[1] a fresh download lands, checksum OK", None, True, url)
        run_case("[2] a half .part resumes to the full file", PAYLOAD[: len(PAYLOAD) // 2], True, url)
        run_case(
            "[3] a complete .part (preempted before the move) finishes: HTTP 416 is not a failure", PAYLOAD, True, url
        )
        bad = bytes(len(PAYLOAD))
        run_case("[4] a full-size .part with wrong bytes still fails: run() raises, nothing published", bad, False, url)
        SCRIPT[:] = ["403", "short"]
        run_case(
            "[5] 403 on a half .part, then the rest with a curl error, then 416: the grown .part is checked again",
            PAYLOAD[: len(PAYLOAD) // 2],
            True,
            url,
            attempts=4,
        )
        SCRIPT.clear()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        err, got, printed = run_job(f"{base}/dl/{TOKEN}/f.bin?key={TOKEN}", None, attempts=2)
        report(
            "[6] a failed download names the server only: the URL's token is in no error text and nothing printed",
            err is not None
            and got is None
            and TOKEN not in str(err)
            and TOKEN not in printed
            and "127.0.0.1" in str(err),
            f"error {err!s:.200}; printed {printed[-300:]!r}",
        )
        err, got, printed = run_job(f"{base}/dl/{TOKEN}/f.bin?key={TOKEN}&name=[", None, attempts=1)
        report(
            "[7] a URL curl rejects itself (exit 3 prints it whole): the token is in nothing the job prints",
            err is not None and got is None and TOKEN not in printed and "curl: (3)" in printed,
            f"printed {printed[-300:]!r}",
        )
        try:
            err, got, printed = run_job(f"http://[bad/dl/{TOKEN}/f.bin?key={TOKEN}", None, attempts=1)
        except Exception as e:  # noqa: BLE001 -- the redaction itself raising (urlsplit on an unmatched "[")
            err, got, printed = e, None, ""
        report(
            "[8] a URL Python cannot parse either: the job still fails with its own error, the token printed nowhere",
            isinstance(err, RuntimeError) and TOKEN not in str(err) and TOKEN not in printed,
            f"error {err!r:.200}; printed {printed[-300:]!r}",
        )
    finally:
        srv.shutdown()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
