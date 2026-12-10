"""How far are the RLFinetuneV2 runs: one row per job of the user in squeue (running and pending).

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tools/rl_progress.py [--all DAYS] [--user U]

Columns: job (hash, SLURM id), state, step/max_steps (a pending job: its last attempt's),
trainer ETA (the last ``[rl-grpo-v2] step N/M ... eta Xh`` line of the newest ``log.run.*``),
elapsed / time limit / time left (squeue ``%M %l %L``),
the newest checkpoint released to evals (``consolidated/config.json``, written last)
and the newest one a resume can start from (weights + trainer-state sidecar, the rule of ``find_latest_checkpoint``),
whether a RUNNING job hits its limit before finishing (ETA > time left), and the arm.
``--all DAYS`` adds the RL jobs that ended in the last DAYS days (sacct).
Run from the setup root; dependency-free (the login node's python3, 3.9), reads files only, no torch.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time

__all__ = ["main"]

JOB_DIR = "work/speech_llm/full_duplex/rl_spec/job"
JOB_NAME_RE = re.compile(r"\.RLFinetuneV2\.(\w+)\.run$")
STEP_RE = re.compile(r"\[rl-grpo-v2\] step (\d+)/(\d+) .* eta ([\d.]+)h")
#: train_loop.TRAINER_STATE_NAME / LEGACY_STATE_NAME (that module imports torch; the guard checks they match)
#: sacct states of an ended job (after :func:`state_name`)
TERMINAL = (
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE",
)  # fmt: skip
STATE_FILES = ("trainer_state.pt", "optim.pt")
LOG_TAIL_BYTES = 1 << 20
STALE_LOG_S = 15 * 60


def seconds(text: str) -> int | None:
    """Slurm ``[D-][[HH:]MM:]SS`` as seconds; None for ``UNLIMITED`` / ``INVALID`` / ``N/A``.

    :param text: a squeue ``%M`` / ``%l`` / ``%L`` field.
    :return: whole seconds, or None when it is not a duration.
    """
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text.strip())
    if not m:
        return None
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def state_name(raw: str) -> str:
    """A sacct state without its decoration: ``CANCELLED by 1234`` -> ``CANCELLED``, ``CANCELLED+`` -> ``CANCELLED``."""
    words = raw.split()
    return words[0].rstrip("+") if words else ""


def hours(sec: float | None) -> str:
    """:return: ``1d02h`` / ``3.5h`` / ``12m`` style text, ``-`` for None."""
    if sec is None:
        return "-"
    sec = abs(sec) if sec < 0 else sec
    if sec >= 86400:
        return f"{int(sec // 86400)}d{int(sec % 86400 // 3600):02d}h"
    if sec >= 3600:
        return f"{sec / 3600:.1f}h"
    return f"{int(sec // 60)}m"


def arm_name(job: str) -> str:
    """The arm of a job dir: first entry of its experiment card's ``evals`` (the way ``hpc-jobinfo`` reads it).

    :param job: the job dir (``work/.../RLFinetuneV2.<hash>``).
    :return: the arm name; ``(no card evals)`` when the card is missing or has none.
    """
    try:
        with open(os.path.join(job, "output", "experiment_card.json")) as f:
            ev = str(json.load(f).get("evals") or "").split(";")[0].strip()
    except (OSError, ValueError, AttributeError):
        ev = ""
    return (ev.split("/")[-1] if ev.startswith("output/") else ev) or "(no card evals)"


def newest_log(job: str) -> str | None:
    """:return: the ``log.run.*`` of the job dir with the newest mtime, or None."""
    logs = [os.path.join(job, n) for n in os.listdir(job) if n.startswith("log.run.")] if os.path.isdir(job) else []
    return max(logs, key=os.path.getmtime) if logs else None


def last_step(log: str) -> tuple[int, int, float] | None:
    """The last trainer progress line in the tail of a log.

    :param log: path of a ``log.run.*``.
    :return: ``(step, max_steps, eta_hours)``, or None when the tail has no such line.
    """
    with open(log, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - LOG_TAIL_BYTES))
        text = f.read().decode("utf-8", "replace")
    found = STEP_RE.findall(text)
    return (int(found[-1][0]), int(found[-1][1]), float(found[-1][2])) if found else None


def checkpoints(job: str) -> tuple[int | None, int | None]:
    """Newest checkpoint steps under ``output/run_dir/checkpoints``.

    :param job: the job dir.
    :return: ``(released, resumable)``: released = ``consolidated/config.json`` exists (evals may start on it);
        resumable = weights and a trainer-state sidecar exist (older sidecars are pruned: usually the newest only).
    """
    root = os.path.join(job, "output", "run_dir", "checkpoints")
    released: list[int] = []
    resumable: list[int] = []
    for name in os.listdir(root) if os.path.isdir(root) else []:
        m = re.fullmatch(r"checkpoint_(\d+)", name)
        cdir = os.path.join(root, name, "consolidated")
        if not m or not os.path.isdir(cdir):
            continue
        files = os.listdir(cdir)
        if "config.json" in files:
            released.append(int(m.group(1)))
        if any(x.endswith(".safetensors") for x in files) and any(x in files for x in STATE_FILES):
            resumable.append(int(m.group(1)))
    return max(released, default=None), max(resumable, default=None)


def squeue_lines(user: str) -> list[str]:
    """:return: ``id|name|state|elapsed|limit|left`` lines of ``squeue`` for the user."""
    out = subprocess.run(
        ["squeue", "-u", user, "-h", "-o", "%i|%j|%T|%M|%l|%L"], capture_output=True, text=True, check=True
    ).stdout
    return [x for x in out.splitlines() if x.strip()]


def sacct_lines(user: str, days: int) -> list[str]:
    """:return: ``id|name|state|elapsed|limit`` sacct lines of the user's jobs that ended in the last ``days`` days."""
    start = time.strftime("%Y-%m-%d", time.localtime(time.time() - days * 86400))
    out = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-u", user, "-S", start, "--format=JobID,JobName%100,State,Elapsed,Timelimit"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [x for x in out.splitlines() if "RLFinetuneV2" in x and not re.search(r"\|(RUNNING|PENDING)\|", x)]


def row(fields: list[str], setup: str, finished: bool) -> dict:
    """Everything shown for one job.

    :param fields: ``id, name, state, elapsed, limit[, left]`` of a squeue/sacct line (name matches ``JOB_NAME_RE``).
    :param setup: the setup root holding ``work/``.
    :param finished: an ended job (from sacct): no time left, no verdict.
    :return: the row's cells as a dict of strings.
    """
    jid, name, state, elapsed, limit = fields[:5]
    left = None if finished else seconds(fields[5]) if len(fields) > 5 else None
    h = JOB_NAME_RE.search(name).group(1)
    job = os.path.join(setup, JOB_DIR, f"RLFinetuneV2.{h}")
    log = newest_log(job)
    prog = last_step(log) if log else None
    rel, res = checkpoints(job)
    verdict = "-"
    if state == "RUNNING" and prog and left is not None:
        over = prog[2] * 3600 - left
        verdict = f"LIMIT HIT, {hours(over)} short" if over > 0 else f"ok, {hours(-over)} spare"
    if state == "RUNNING" and log and time.time() - os.path.getmtime(log) > STALE_LOG_S:
        verdict += f" (log silent {hours(time.time() - os.path.getmtime(log))})"
    return {
        "arm": arm_name(job),
        "state": state,
        "step": f"{prog[0]}/{prog[1]}" if prog else "-",
        "eta": hours(prog[2] * 3600) if prog and state == "RUNNING" else "-",
        "elapsed": elapsed,
        "limit": limit,
        "left": hours(left),
        "released": str(rel) if rel is not None else "-",
        "resumable": str(res) if res is not None else "-",
        "verdict": verdict,
        "job": f"{h} ({jid})",
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    :param argv: arguments (default ``sys.argv``).
    :return: the exit code (0).
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default=getpass.getuser())
    ap.add_argument("--setup", default=".", help="the setup root (default: the current directory)")
    ap.add_argument("--all", type=int, metavar="DAYS", help="also the RL jobs that ended in the last DAYS days")
    args = ap.parse_args(argv)

    todo = [(x.split("|"), False) for x in squeue_lines(args.user)]
    if args.all:
        seen = {m.group(1) for f, _ in todo if (m := JOB_NAME_RE.search(f[1]))}  # a live job's past attempts: skipped
        for x in reversed(sacct_lines(args.user, args.all)):  # newest first: one row per job dir
            f = x.split("|")
            m = JOB_NAME_RE.search(f[1])
            if m and m.group(1) not in seen and state_name(f[2]) in TERMINAL:
                seen.add(m.group(1))
                todo.append(([*f[:2], state_name(f[2]), *f[3:]], True))
    rows = [row(f, args.setup, fin) for f, fin in todo if JOB_NAME_RE.search(f[1])]
    if not rows:
        print("no RLFinetuneV2 jobs")
        return 0
    columns = ("job", "state", "step", "eta", "elapsed", "limit", "left", "released", "resumable", "verdict", "arm")
    cells = [list(columns)] + [[r[c] for c in columns] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(columns))]
    widths[-1] = 0  # the arm name is last and unpadded: names are long
    for c in cells:
        print("  ".join(x.ljust(w) for x, w in zip(c, widths)).rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
