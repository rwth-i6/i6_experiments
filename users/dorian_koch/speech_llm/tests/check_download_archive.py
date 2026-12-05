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
  [4] a ``.part`` with the right size but wrong bytes still fails and is NOT moved into the output (the 416
      shortcut checks the checksum)

Run from the setup root, CPU, seconds:
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_download_archive.py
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
FAILS = []


class RangeHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 -- http.server's API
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
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def run_case(name, part_bytes, expect_ok, url):
    tmp = Path(tempfile.mkdtemp(prefix="dl_guard_"))
    work, final = tmp / "work", tmp / "output" / "archive" / "f.bin"
    work.mkdir()
    if part_bytes is not None:
        (work / "f.bin.part").write_bytes(part_bytes)
    job = DownloadArchive(url=url, sha256=SHA, filename="f.bin", attempts=3, retry_sleep_sec=0)
    job.out_file = tk.Path(str(final))
    cwd = os.getcwd()
    os.chdir(work)
    try:
        job.run()
        err = None
    except RuntimeError as e:
        err = e
    finally:
        os.chdir(cwd)
    ok = err is None and final.is_file() and final.read_bytes() == PAYLOAD
    if not expect_ok and final.exists():  # a failure must not publish the bad bytes as the output
        ok = True
    shutil.rmtree(tmp, ignore_errors=True)
    good = ok == expect_ok
    print(f"[{'ok' if good else 'FAIL'}] {name}{'' if good else f'  (run raised {err!r})'}", flush=True)
    if not good:
        FAILS.append(name)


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
        run_case("[4] a full-size .part with wrong bytes still fails", bad, False, url)
    finally:
        srv.shutdown()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
