"""Fault tests of bsp_ctl (dry run, no bus).

Each test makes one fault that the model checkers found (docs/tla,
docs/uppaal) and checks the safety rule on the logged commands:
1. writer stuck for 100 ms (seq odd): commands go on, each step within
   max_step, input_misses counts the misses, no watchdog hold;
2. writer stuck for 0.5 s: watchdog hold within watchdog_s + 2 ticks;
3. no heartbeat for 0.5 s: watchdog hold, then the run goes on with the
   step clamp (no jump when the heartbeat comes back);
4. the parent process dies: bsp_ctl quits.

  python -m parcel_vla.inference_improvement.ctl.test_safety
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from parcel_vla.bsp.bspline import make_spline, segment_range
from parcel_vla.inference_improvement.cpp_control import (
    IN_OFF, CppControl)

HERE = Path(__file__).parent
TARGETS = HERE.parents[1] / "bsp/targets_parcel-sort-b_e0.5.npz"
FPS, SPEED, DEG, MAX_STEP, WATCHDOG = 30.0, 0.3, 3, 0.2, 0.3
HZ = 50


def two_far_segments():
    """Two segments whose start poses are far apart (> 10 deg)."""
    z = np.load(TARGETS)
    tg = z[[k for k in z.files if z[k].ndim == 3][0]].astype(np.float64)
    a = tg[100]
    sa = make_spline(a, DEG)(segment_range(a, DEG)[0])
    for j in range(len(tg) - 1, 0, -97):
        b = tg[j]
        sb = make_spline(b, DEG)(segment_range(b, DEG)[0])
        if np.abs(sb - sa)[:5].max() > 10:
            return a, b
    raise SystemExit("no far segment pair")


def beat_for(ctl, seconds, beat=True):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if beat:
            ctl.beat()
        time.sleep(0.02)


def start(ctl, a, b):
    """Run segment a, then b: the clamp makes b lag for many ticks."""
    t_start = time.perf_counter()
    ctl.start_run(t_start, FPS, SPEED, MAX_STEP, DEG, watchdog_s=WATCHDOG)

    def seg(p, sid):
        t0, t1 = segment_range(p, DEG)
        now = (time.perf_counter() - t_start) * FPS * SPEED
        return (p, t0, now, t0, t1, sid)

    ctl.set_segment(seg(a, 0))
    beat_for(ctl, 0.2)
    ctl.set_segment(seg(b, 1))
    beat_for(ctl, 0.1)


def commands(ctl, n0):
    t = ctl.ticks()[n0:]
    return t[:, 0], t[:, 4:10]


def max_step(cmd):
    """Largest joint step between two commands in a row (NaN = hold)."""
    ok = np.isfinite(cmd).all(1)
    c = cmd[ok]
    return float(np.abs(np.diff(c, axis=0)).max()) if len(c) > 1 else 0.0


def stuck_writer(ctl, seconds):
    s = IN_OFF["seq"][0]
    ctl.a[s] += 1  # odd: a write in progress
    t = time.perf_counter()
    beat_for(ctl, seconds)
    ctl.a[s] += 1
    return t


def check(name, ok, msg):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {msg}")
    return ok


def test_short_stall(a, b):
    ctl = CppControl(hz=HZ)
    n0 = int(ctl._out("n_ticks"))
    start(ctl, a, b)
    stuck_writer(ctl, 0.1)
    beat_for(ctl, 0.2)
    c = ctl.counters()
    _, cmd = commands(ctl, n0)
    ctl.stop()
    step = max_step(cmd)
    return check("short stall", c["input_misses"] > 0
                 and c["watchdog_trips"] == 0 and step <= MAX_STEP + 1e-9,
                 f"misses {c['input_misses']}, trips "
                 f"{c['watchdog_trips']}, max step {step:.3f} "
                 f"(limit {MAX_STEP})")


def hold_delay(times, cmd, t_fault):
    """Seconds from the fault to the first tick with no command."""
    held = np.flatnonzero((times > t_fault) & ~np.isfinite(cmd).all(1))
    return times[held[0]] - t_fault if len(held) else np.inf


def test_long_stall(a, b):
    ctl = CppControl(hz=HZ)
    n0 = int(ctl._out("n_ticks"))
    start(ctl, a, b)
    t_fault = stuck_writer(ctl, 0.5)
    beat_for(ctl, 0.2)
    c = ctl.counters()
    times, cmd = commands(ctl, n0)
    ctl.stop()
    # the last good heartbeat is from just before the stall
    delay = hold_delay(times, cmd, t_fault)
    limit = WATCHDOG + 2 / HZ
    return check("long stall", c["watchdog_trips"] >= 1 and delay <= limit,
                 f"trips {c['watchdog_trips']}, hold after {delay:.3f} s "
                 f"(limit {limit:.3f} s)")


def test_no_heartbeat(a, b):
    ctl = CppControl(hz=HZ)
    n0 = int(ctl._out("n_ticks"))
    start(ctl, a, b)
    t_fault = time.perf_counter()
    beat_for(ctl, 0.5, beat=False)
    beat_for(ctl, 0.5)
    c = ctl.counters()
    times, cmd = commands(ctl, n0)
    ctl.stop()
    delay = hold_delay(times, cmd, t_fault)
    limit = WATCHDOG + 2 / HZ
    after = cmd[times > t_fault + 0.5]
    resumed = np.isfinite(after).all(1).any()
    step = max_step(cmd)
    return check("no heartbeat", c["watchdog_trips"] == 1
                 and delay <= limit and resumed
                 and step <= MAX_STEP + 1e-9,
                 f"hold after {delay:.3f} s (limit {limit:.3f} s), "
                 f"resumed {resumed}, max step {step:.3f} "
                 f"(limit {MAX_STEP})")


def test_parent_dies():
    code = ("import os, time\n"
            "from parcel_vla.inference_improvement.cpp_control import "
            "CppControl\n"
            "c = CppControl(hz=50, shm='/dev/shm/bsp_ctl_test')\n"
            "print(c.proc.pid, flush=True)\n"
            "time.sleep(0.2)\n"
            "os._exit(0)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, timeout=20).stdout.split()
    pid = int(out[-1])
    t = time.perf_counter()
    alive = True
    while time.perf_counter() - t < 1.0:
        alive = Path(f"/proc/{pid}").exists() and "Z" not in \
            Path(f"/proc/{pid}/stat").read_text().split()[2]
        if not alive:
            break
        time.sleep(0.01)
    Path("/dev/shm/bsp_ctl_test").unlink(missing_ok=True)
    return check("parent dies", not alive,
                 f"bsp_ctl {'still runs' if alive else 'quit'} "
                 f"{time.perf_counter() - t:.2f} s after the parent")


def main():
    a, b = two_far_segments()
    results = [test_short_stall(a, b), test_long_stall(a, b),
               test_no_heartbeat(a, b), test_parent_dies()]
    print(f"{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
