"""Guard: ``tools/rl_progress.py`` reports step, ETA, checkpoints and the limit verdict of RLFinetuneV2 jobs.

Runs the real CLI (``main``) on a fake setup root with job dirs and a faked ``squeue``:
[1] the arm comes from the experiment card, the step/ETA from the LAST progress line in the tail of the newest
``log.run.*`` (not an earlier line, not another log), [2] released = ``consolidated/config.json`` exists, resumable =
weights AND a trainer-state sidecar (a newer partial checkpoint counts for neither / only the first),
[3] RUNNING with ETA > time left says LIMIT HIT, ETA < time left says ok, a silent log is flagged, pending jobs get no
verdict, [4] ``--all`` adds ended jobs but not the past attempts of a live job, [5] the log line format and the
sidecar names are the ones the trainer and ``train_loop`` write today (read from their sources).
Mutants (``--mutant``): each must make this guard fail.

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/workflow_tools/check_rl_progress.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import rl_progress

MUTANTS = ("state_whitelist", "first_step_line", "released_without_sidecar", "ignore_limit", "oldest_log")
JOB_DIR = rl_progress.JOB_DIR


def apply_mutant(name: str) -> None:
    """Break one behaviour of ``rl_progress`` in place (the guard must then fail)."""
    if name == "state_whitelist":
        rl_progress.TERMINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL")
        rl_progress.state_name = lambda raw: raw
    elif name == "first_step_line":
        rl_progress.STEP_RE = re.compile(r"\[rl-grpo-v2\] step (\d+)/(\d+) .* eta ([\d.]+)h")
        orig = rl_progress.last_step

        def first(log):
            with open(log) as f:
                m = rl_progress.STEP_RE.search(f.read())
            return (int(m.group(1)), int(m.group(2)), float(m.group(3))) if m else orig(log)

        rl_progress.last_step = first
    elif name == "released_without_sidecar":
        orig_ckpt = rl_progress.checkpoints
        rl_progress.checkpoints = lambda job: (lambda r: (r[1], r[1]))(orig_ckpt(job))
    elif name == "ignore_limit":
        rl_progress.seconds = lambda text: 10**9
    elif name == "oldest_log":
        rl_progress.newest_log = lambda job: min(
            (os.path.join(job, n) for n in os.listdir(job) if n.startswith("log.run.")), key=os.path.getmtime
        )


def make_job(
    setup: str,
    h: str,
    arm: str,
    steps: list[tuple[int, float]],
    ckpts: dict[int, list[str]],
    log_age_s: float = 0,
    old_log: int | None = None,
) -> str:
    """A job dir: card, newest log with ``steps`` = [(step, eta_h)] after a big prefix, checkpoints = {step: files}."""
    job = os.path.join(setup, JOB_DIR, f"RLFinetuneV2.{h}")
    os.makedirs(os.path.join(job, "output", "run_dir", "checkpoints"))
    with open(os.path.join(job, "output", "experiment_card.json"), "w") as f:
        json.dump({"evals": f"output/rl_v2/{arm}; coherence group x"}, f)
    log = os.path.join(job, "log.run.2")
    with open(log, "w") as f:
        f.write("[rl-grpo-v2] step 1/100 loss 0.1 kl 0.1 reward 0.1 signal 0.5 eta 99.00h\n")
        f.write("x" * (rl_progress.LOG_TAIL_BYTES + 5000) + "\n")  # the first line is outside the tail
        for s, eta in steps:
            f.write(f"[rl-grpo-v2] step {s}/100 loss 0.1 kl 0.1 reward 0.1 signal 0.5 eta {eta:.2f}h\n")
            f.write("[rl-grpo-v2] step-scale selfplay (step 9): eta 0.00h adherence 1.0\n")
    t = time.time() - log_age_s
    os.utime(log, (t, t))
    if old_log:  # an older log.run.1 with a later step must not be read
        p = os.path.join(job, "log.run.1")
        with open(p, "w") as f:
            f.write(f"[rl-grpo-v2] step {old_log}/100 loss 0.1 kl 0.1 reward 0.1 signal 0.5 eta 1.00h\n")
        os.utime(p, (t - 3600, t - 3600))
    for step, files in ckpts.items():
        d = os.path.join(job, "output", "run_dir", "checkpoints", f"checkpoint_{step:06d}", "consolidated")
        os.makedirs(d)
        for n in files:
            open(os.path.join(d, n), "w").close()
    return job


def run(argv: list[str], squeue: list[str], sacct: tuple[str, ...] | list[str] = ()) -> str:
    """Run the CLI with faked ``squeue`` / ``sacct`` lines; return its stdout."""
    rl_progress.squeue_lines = lambda user: list(squeue)
    rl_progress.sacct_lines = lambda user, days: list(sacct)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert rl_progress.main(argv) == 0
    return buf.getvalue()


def table(out: str) -> list[dict[str, str]]:
    """The printed table as one dict per row."""
    lines = out.splitlines()
    head = lines[0].split()
    return [dict(zip(head, re.split(r"\s{2,}", ln.strip()))) for ln in lines[1:]]


def main(mutant: str | None = None) -> None:
    """Run every case (with ``mutant`` applied first, when given)."""
    if mutant:
        apply_mutant(mutant)
    full = ["config.json", "rl_lora.safetensors", "trainer_state.pt"]
    with tempfile.TemporaryDirectory() as setup:
        # run: ETA 5 h of 10 h left; step 40 on a 100 step run
        make_job(setup, "runok", "arm_ok_long_name", [(39, 5.5), (40, 5.0)], {50: full, 100: ["rl_lora.safetensors"]})
        make_job(setup, "runlate", "arm_late", [(60, 12.0)], {50: ["config.json", "rl_lora.safetensors"]}, old_log=99)
        make_job(setup, "runsilent", "arm_silent", [(7, 1.0)], {}, log_age_s=3 * 3600)
        make_job(setup, "pend", "arm_pending", [(25, 3.0)], {20: full})
        make_job(setup, "done", "arm_done", [(100, 0.0)], {100: full})
        make_job(setup, "live2", "arm_live2", [(5, 1.0)], {})
        sq = [
            "11_[1]|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.runok.run|RUNNING|1:00:00|23:00:00|10:00:00",
            "12|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.runlate.run|RUNNING|1-00:00:00|2-00:00:00|3:00:00",
            "13|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.runsilent.run|RUNNING|20:00|1:00:00|40:00",
            "14|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.pend.run|PENDING|0:00|23:00:00|23:00:00",
            "15|some_other_job|RUNNING|1:00|1:00:00|59:00",
            "16|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.live2.run|PENDING|0:00|23:00:00|23:00:00",
        ]
        rows = {r["job"].split()[0]: r for r in table(run(["--setup", setup], sq))}
        assert set(rows) == {"runok", "runlate", "runsilent", "pend", "live2"}, f"jobs: {sorted(rows)}"
        ok = rows["runok"]
        assert ok["arm"] == "arm_ok_long_name" and ok["step"] == "40/100" and ok["eta"] == "5.0h", ok
        assert ok["left"] == "10.0h" and ok["verdict"] == "ok, 5.0h spare", ok  # [1], [3]
        assert ok["released"] == "50" and ok["resumable"] == "50", f"weights-only step 100 counted: {ok}"  # [2]
        late = rows["runlate"]
        assert late["step"] == "60/100" and late["verdict"] == "LIMIT HIT, 9.0h short", late  # 12 h vs 3 h left
        assert late["released"] == "50" and late["resumable"] == "-", f"no sidecar must not be resumable: {late}"
        assert "log silent" in rows["runsilent"]["verdict"], rows["runsilent"]
        pend = rows["pend"]
        assert pend["verdict"] == "-" and pend["eta"] == "-" and pend["step"] == "25/100", pend
        assert rows["live2"]["released"] == "-" and rows["live2"]["resumable"] == "-"
        # [4] --all: ended jobs, once per job dir, never a live job's past attempt
        sa = [
            "20|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.done.run|NODE_FAIL|9:00:00|23:00:00",
            "21|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.done.run|COMPLETED|1:00:00|23:00:00",
            "22|speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.live2.run|NODE_FAIL|9:00:00|23:00:00",
        ]
        out = run(["--setup", setup, "--all", "3"], sq, sa)
        allrows = table(out)
        assert [r["state"] for r in allrows].count("COMPLETED") == 1 and "NODE_FAIL" not in out, out
        assert len(allrows) == 6, out
        # sacct decorates states: "CANCELLED by 1234", "CANCELLED+", OUT_OF_MEMORY and the rest are ended jobs too
        for n, raw in enumerate(
            ("OUT_OF_MEMORY", "CANCELLED by 1234", "CANCELLED+", "PREEMPTED", "DEADLINE", "BOOT_FAIL")
        ):
            make_job(setup, f"end{n}", f"arm_end{n}", [(3, 1.0)], {})
            name = f"speech_llm.full_duplex.rl_spec.job.RLFinetuneV2.end{n}.run"
            out = run(["--setup", setup, "--all", "3"], sq, [f"3{n}|{name}|{raw}|1:00:00|23:00:00"])
            assert f"end{n} " in out and raw.split()[0].rstrip("+") in out, (
                f"ended job in state {raw!r} dropped:\n{out}"
            )
        assert len(table(run(["--setup", setup], sq))) == 5, "--all rows without --all"
        assert run(["--setup", setup], []) == "no RLFinetuneV2 jobs\n"
    # [5] the formats we parse are the ones written today (checked against the sources, run from the setup root)
    trainer = pathlib.Path("recipe/speech_llm/full_duplex/moshi_family/rl/trainer.py").read_text()
    assert 'f"step {step}/{self.cfg.max_steps} loss' in trainer and "eta {eta / 3600:.2f}h" in trainer, (
        "trainer.py no longer logs 'step N/M ... eta Xh' (hours): update rl_progress.STEP_RE"
    )
    loop = pathlib.Path("recipe/speech_llm/full_duplex/moshi_family/training/train_loop.py").read_text()
    names = tuple(re.findall(r'^(?:TRAINER|LEGACY)_STATE_NAME = "([^"]+)"', loop, re.M))
    assert names == rl_progress.STATE_FILES, f"sidecar names changed: {names} vs {rl_progress.STATE_FILES}"
    print("check_rl_progress: ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    main(ap.parse_args().mutant)
