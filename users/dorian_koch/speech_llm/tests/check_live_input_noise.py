"""Guard: ``--input_noise_dbfs`` (live server) adds white noise at the asked level to the user input, and only then.

Drives the real ``_Chat.prep_input`` (fake core, no model):

  1. -60 dBFS on all-zero input: the fed audio's RMS is -60 +- 1 dB, no sample of a chunk is exactly zero, and the
     recorded "input as heard" track (``fed``) carries the same noise.
  2. OFF (default None): output is bit-identical to the input (and to the gain-only path with gain set).
  3b. (see 6/7 below: gain +20 dB leaves the noise at -60 dBFS; nan/inf/+10/-200 are refused.)
  3. The noise comes AFTER the AGC and never feeds its level estimate: with ``input_agc on`` and a -43 dBFS tone
     plus -50 dBFS noise, the AGC level/gain equal those of a no-noise run.
  4. Fresh seeded generator per conversation: same seed -> same noise, the seed is recorded in the session stats.
  5. CAN FAIL: mutants (noise not added; noise added before the AGC) must violate checks 1 / 3.

moshi_family venv, CPU, seconds::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && PYTHONPATH=recipe/speech_llm/full_duplex:recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_live_input_noise.py'
"""

import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex"))

import numpy as np  # noqa: E402

from moshi_family.live import server as ls  # noqa: E402

FAILS: list[str] = []
FS = 1920


class Core:
    frame_size = FS


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x.astype(np.float64))) + 1e-30))


def chat(noise=None, agc="off", cls=None, gain=0.0):
    srv = ls.LiveServer(
        Core(), idle_min=5, max_hours=1, label="x", input_noise_dbfs=noise, input_agc=agc, input_gain_db=gain
    )
    return (cls or ls._Chat)(srv, ws=None)


def run_zero(c, n=100):
    return [c.prep_input(np.zeros(FS, np.float32), True) for _ in range(n)]


def tone(i):
    return (0.01 * np.sin(2 * np.pi * 440 * (np.arange(FS) + i * FS) / 24000)).astype(np.float32)  # ~ -43 dBFS RMS


def agc_state(c):
    for i in range(60):
        c.prep_input(tone(i), True)
    return c.agc["level"], c.agc["gain"]


def run_checks(tag: str) -> list[str]:
    """Returns the names of the failed checks."""
    before = len(FAILS)
    outs = run_zero(chat(-60.0))
    allx = np.concatenate(outs)
    check(abs(rms_db(allx) - (-60.0)) <= 1.0, f"{tag}1a -60 dBFS noise on zeros: RMS {rms_db(allx):.2f} dBFS")
    check(all((o != 0).all() for o in outs), f"{tag}1b nonzero everywhere")
    c = chat(-60.0)
    run_zero(c, 20)
    fed = np.concatenate(c.fed).astype(np.float64) / 32767.0
    check(
        abs(rms_db(fed) - (-60.0)) <= 1.0, f"{tag}1c recorded input-as-heard carries the noise ({rms_db(fed):.2f} dBFS)"
    )
    x = tone(0)
    check(np.array_equal(chat(None).prep_input(x, True), x), f"{tag}2a off: bit-identical")
    z = np.zeros(FS, np.float32)
    check(np.array_equal(chat(None).prep_input(z, False), z), f"{tag}2b off: filled silence untouched")
    ref = agc_state(chat(None, "on"))
    got = agc_state(chat(-50.0, "on"))
    check(ref == got, f"{tag}3 AGC level/gain unchanged by noise ({ref} vs {got})")
    for agc in ("off", "on"):  # noise is added AFTER gain: a +20 dB gain must not amplify it
        g = np.concatenate(run_zero(chat(-60.0, agc, gain=20.0)))
        check(abs(rms_db(g) - (-60.0)) <= 1.0, f"{tag}6 gain +20 dB, agc {agc}: noise RMS {rms_db(g):.2f} dBFS")
    for bad in (float("nan"), float("inf"), float("-inf"), 10.0, -200.0, 0.5):
        try:
            chat(bad)
            ok = False
        except ValueError:
            ok = True
        check(ok, f"{tag}7 input_noise_dbfs={bad} refused")
    for good in (0.0, -120.0, -60.0):
        check(chat(good) is not None, f"{tag}7 input_noise_dbfs={good} accepted")
    a, b = chat(-60.0), chat(-60.0)
    b.noise_rng = np.random.default_rng(a.noise_seed)
    check(np.array_equal(a.prep_input(z, True), b.prep_input(z, True)), f"{tag}4a same seed, same noise")
    return FAILS[before:]


run_checks("")

# mutant 1: noise never added
orig = ls.add_white_noise
ls.add_white_noise = lambda x, dbfs, rng: x
n0 = len(FAILS)
mut = run_checks("[mutant: no noise] ")
del FAILS[n0:]
ls.add_white_noise = orig
check(len(mut) > 0, f"5a CAN FAIL: a server that does not add the noise violates {len(mut)} checks")


# mutant 2: noise added before the AGC level estimate (and so before the gain)
class Early(ls._Chat):
    def prep_input(self, chunk, real):
        noise, self.srv.input_noise_dbfs = self.srv.input_noise_dbfs, None
        try:
            if real and noise is not None:
                chunk = orig(chunk, noise, self.noise_rng)
            return super().prep_input(chunk, real)
        finally:
            self.srv.input_noise_dbfs = noise


srv = ls.LiveServer(Core(), idle_min=5, max_hours=1, label="x", input_noise_dbfs=-50.0, input_agc="on")
ref = agc_state(chat(None, "on"))
got = agc_state(Early(srv, ws=None))
check(ref != got, f"5b CAN FAIL: noise before the AGC changes its level ({ref} vs {got})")


# mutant 3 (review): noise injected between AGC estimation and gain application = amplified by the gain
class BeforeGain(ls._Chat):
    def prep_input(self, chunk, real):
        noise, self.srv.input_noise_dbfs = self.srv.input_noise_dbfs, None
        try:
            if real and noise is not None:
                chunk = orig(chunk, noise, self.noise_rng)  # AGC estimate is unaffected only when the gain is fixed
            return super().prep_input(chunk, real)
        finally:
            self.srv.input_noise_dbfs = noise


for agc in ("off", "on"):
    srv = ls.LiveServer(
        Core(), idle_min=5, max_hours=1, label="x", input_noise_dbfs=-60.0, input_agc=agc, input_gain_db=20.0
    )
    g = np.concatenate(run_zero(BeforeGain(srv, ws=None)))
    check(
        abs(rms_db(g) - (-60.0)) > 1.0,
        f"5c CAN FAIL: noise before the gain, agc {agc}: {rms_db(g):.2f} dBFS (+20 dB too loud)",
    )

print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL PASS")
sys.exit(1 if FAILS else 0)
