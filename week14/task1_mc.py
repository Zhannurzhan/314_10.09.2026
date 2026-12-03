#!/usr/bin/env python3
"""
task1_mc.py - Task 1: calibration + embarrassingly parallel Monte Carlo
weak-scaling baseline (Gustafson's law), p in {1, 2, 4, 8}.

Kernel (Feynman-Kac path integral):
    Each sample is a discretised Brownian path B on [0, 1] with STEPS steps.
    We estimate  E[ exp(-1/2 * integral_0^1 B(t)^2 dt) ].
    The exact value is 1/sqrt(cosh(1)) ~= 0.805 (Cameron-Martin formula),
    so every run also checks that its own numbers are correct.

Weak scaling: every worker always computes N1 paths, so W(p) = p * N1.

Works on Windows, Linux and macOS.
  * Linux/macOS: telemetry from resource.getrusage (incl. context switches).
  * Windows: CPU times from os.times(), peak memory from
    K32GetProcessMemoryInfo (ctypes); context switches are not available
    from the standard library on Windows and are logged as null.

Usage:
    python -u task1_mc.py --quick     # ~1-2 min smoke test -> logs/task1_quick.jsonl
    python -u task1_mc.py             # full run (~45-55 min) -> logs/task1.jsonl
                                      #   + logs/task1_console.txt
    python -u task1_mc.py --n1 N      # skip calibration and reuse a known N1

Python standard library only.
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

try:
    import resource              # Linux / macOS
except ImportError:              # Windows
    resource = None

IS_WINDOWS = os.name == "nt"

if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    class _PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.GetCurrentProcess.argtypes = []
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    _k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

    def _win_memory():
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        ok = _k32.K32GetProcessMemoryInfo(
            _k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        if not ok:
            return None, None
        return pmc.PeakWorkingSetSize, pmc.PageFaultCount


P_LIST = (1, 2, 4, 8)
STEPS = 16                      # time steps per Brownian path
BLOCK = 4096                    # samples per exactly-rounded partial sum
EXACT = 1.0 / math.sqrt(math.cosh(1.0))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")


def get_login():
    try:
        return os.getlogin(), "os.getlogin"
    except OSError:  # e.g. no controlling terminal (some IDEs / tmux setups)
        return (os.environ.get("USER") or os.environ.get("USERNAME")
                or os.environ.get("LOGNAME") or "unknown"), "env"


NODENAME = os.uname().nodename if hasattr(os, "uname") else platform.node()
LOGIN, LOGIN_SOURCE = get_login()


def worker_seed_hex(worker_id):
    """Deterministic per-worker seed bound to this machine and this user."""
    return hashlib.sha256(f"{NODENAME}:{LOGIN}:{worker_id}".encode()).hexdigest()


def rusage(who="self"):
    """Kernel resource counters for this process ('self') or its reaped children."""
    if resource is not None:
        r = resource.getrusage(
            resource.RUSAGE_SELF if who == "self" else resource.RUSAGE_CHILDREN)
        return {
            "utime_s": r.ru_utime,
            "stime_s": r.ru_stime,
            "maxrss": r.ru_maxrss,
            "maxrss_unit": "bytes" if sys.platform == "darwin" else "KiB",
            "nvcsw": r.ru_nvcsw,
            "nivcsw": r.ru_nivcsw,
            "minflt": r.ru_minflt,
            "majflt": r.ru_majflt,
            "backend": "resource.getrusage",
        }
    if who != "self":
        return None  # Windows has no RUSAGE_CHILDREN equivalent in the stdlib
    t = os.times()
    peak, faults = _win_memory()
    return {
        "utime_s": t.user,
        "stime_s": t.system,
        "maxrss": peak,
        "maxrss_unit": "bytes",
        "nvcsw": None,
        "nivcsw": None,
        "minflt": faults,
        "majflt": None,
        "backend": "os.times+K32GetProcessMemoryInfo",
    }


def loadavg():
    return list(os.getloadavg()) if hasattr(os, "getloadavg") else None


def ns_to_s(ns):
    return ns / 1e9


# --------------------------------------------------------------------------
# Worker: runs inside a child process
# --------------------------------------------------------------------------
def mc_worker(worker_id, n_samples, seed_hex, steps):
    t_start = time.perf_counter_ns()
    ru_start = rusage("self")

    rng = random.Random(int(seed_hex, 16))
    gauss = rng.gauss
    exp = math.exp
    fsum = math.fsum
    sd = math.sqrt(1.0 / steps)
    half_dt = 0.5 / steps
    step_range = range(steps)

    block = []
    block_sums = []
    block_sqs = []
    for _ in range(n_samples):
        x = 0.0
        action = 0.0
        for _s in step_range:
            x += gauss(0.0, sd)
            action += x * x
        block.append(exp(-half_dt * action))
        if len(block) == BLOCK:
            block_sums.append(fsum(block))
            block_sqs.append(fsum([v * v for v in block]))
            block = []
    if block:
        block_sums.append(fsum(block))
        block_sqs.append(fsum([v * v for v in block]))

    total = fsum(block_sums)
    total_sq = fsum(block_sqs)
    digest = hashlib.sha256(
        f"{worker_id}:{n_samples}:{total!r}:{total_sq!r}".encode()
    ).hexdigest()

    t_end = time.perf_counter_ns()
    ru_end = rusage("self")
    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "n": n_samples,
        "sum": total,
        "sum_sq": total_sq,
        "digest": digest,
        "t_start_ns": t_start,
        "t_end_ns": t_end,
        "compute_s": ns_to_s(t_end - t_start),
        "cpu_user_s": ru_end["utime_s"] - ru_start["utime_s"],
        "cpu_sys_s": ru_end["stime_s"] - ru_start["stime_s"],
        "rusage_end": ru_end,
    }


# --------------------------------------------------------------------------
# One timed trial with p workers, W(p) = p * N1
# --------------------------------------------------------------------------
def run_trial(p, n1, steps):
    seeds = [worker_seed_hex(w) for w in range(p)]
    wall_start_unix = time.time()
    t0 = time.perf_counter_ns()

    # setup + parallel phase
    pool = ProcessPoolExecutor(max_workers=p)
    futures = [pool.submit(mc_worker, w, n1, seeds[w], steps) for w in range(p)]
    results = [f.result() for f in futures]

    # reduce phase (serial, in the parent)
    results.sort(key=lambda r: r["worker_id"])
    n_total = sum(r["n"] for r in results)
    total = math.fsum(r["sum"] for r in results)
    total_sq = math.fsum(r["sum_sq"] for r in results)
    mean = total / n_total
    var = max(total_sq / n_total - mean * mean, 0.0)
    stderr = math.sqrt(var / n_total)
    state_digest = hashlib.sha256(
        "|".join(r["digest"] for r in results).encode()
    ).hexdigest()
    t_end = time.perf_counter_ns()

    pool.shutdown(wait=True)
    t_shut = time.perf_counter_ns()

    first_start = min(r["t_start_ns"] for r in results)
    last_end = max(r["t_end_ns"] for r in results)
    T_setup = ns_to_s(first_start - t0)
    T_parallel = ns_to_s(last_end - first_start)
    T_reduce = ns_to_s(t_end - last_end)
    T_p = ns_to_s(t_end - t0)
    alpha = (T_setup + T_reduce) / T_p
    S_scaled = p - alpha * (p - 1)

    worker_pids = [r["pid"] for r in results]
    for r in results:  # raw sums are not needed twice in the log
        r.pop("sum_sq", None)

    return {
        "task": "task1_mc",
        "p": p,
        "W_ratio": p,
        "n1": n1,
        "n_total": n_total,
        "steps": steps,
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "unique_worker_pids": len(set(worker_pids)),
        "wall_start_unix": wall_start_unix,
        "t0_ns": t0,
        "t_end_ns": t_end,
        "T_setup_s": T_setup,
        "T_parallel_s": T_parallel,
        "T_reduce_s": T_reduce,
        "T_p_s": T_p,
        "T_shutdown_s": ns_to_s(t_shut - t_end),
        "alpha_p": alpha,
        "S_scaled": S_scaled,
        "estimate": mean,
        "stderr": stderr,
        "exact": EXACT,
        "abs_error": abs(mean - EXACT),
        "state_sha256": state_digest,
        "workers": results,
        "parent_rusage_self": rusage("self"),
        "parent_rusage_children_cumulative": rusage("children"),
        "loadavg": loadavg(),
    }


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
class JsonlLog:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "w", encoding="utf-8")

    def write(self, rec):
        self.f.write(json.dumps(rec, sort_keys=True) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


class Tee:
    """Mirror everything printed to the terminal into a console log file."""
    def __init__(self, path, stream):
        self.f = open(path, "w", encoding="utf-8")
        self.stream = stream

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)

    def flush(self):
        self.stream.flush()
        self.f.flush()

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------
# Calibration: find N1 so that T1(N1) is inside [lo, hi] seconds
# --------------------------------------------------------------------------
def calibrate(log, lo, hi, target, probe_min_s):
    print(f"[calibration] target T1 in [{lo}, {hi}] s")
    seed = worker_seed_hex(0)
    n = 2000
    while True:
        r = mc_worker(0, n, seed, STEPS)
        el = r["compute_s"]
        log.write({"kind": "calibration_probe", "task": "task1_mc", "n": n,
                   "elapsed_s": el, "rate_paths_per_s": n / el,
                   "pid": os.getpid(), "wall_unix": time.time()})
        print(f"  probe n={n:>10,d}  {el:8.3f} s  ({n / el:,.0f} paths/s)", flush=True)
        if el >= probe_min_s:
            break
        n *= 2

    n1 = max(1000, int(n / el * target))
    for attempt in range(1, 6):
        print(f"  check #{attempt}: p=1, N1={n1:,d} ...", flush=True)
        rec = run_trial(1, n1, STEPS)
        ok = lo <= rec["T_p_s"] <= hi
        rec.update(kind="calibration_check", attempt=attempt, accepted=ok)
        log.write(rec)
        print(f"    T1 = {rec['T_p_s']:.2f} s -> {'ACCEPTED' if ok else 'adjusting N1'}",
              flush=True)
        if ok:
            return n1
        n1 = max(1000, int(n1 * target / rec["T_p_s"]))
    print("  WARNING: calibration did not converge; using last N1 anyway")
    return n1


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Task 1: Monte Carlo weak scaling")
    ap.add_argument("--quick", action="store_true",
                    help="short smoke test, writes logs/task1_quick.jsonl")
    ap.add_argument("--n1", type=int, default=None,
                    help="skip calibration and use this N1")
    args = ap.parse_args()

    if args.quick:
        lo, hi, target, probe_min, trials = 3.0, 8.0, 5.0, 0.5, 1
        log_name = "task1_quick.jsonl"
    else:
        lo, hi, target, probe_min, trials = 180.0, 210.0, 195.0, 3.0, 3
        log_name = "task1.jsonl"

    os.makedirs(LOG_DIR, exist_ok=True)
    tee = None
    if not args.quick:
        tee = Tee(os.path.join(LOG_DIR, "task1_console.txt"), sys.stdout)
        sys.stdout = tee
    log = JsonlLog(os.path.join(LOG_DIR, log_name))
    script_t0 = time.perf_counter_ns()

    ncpu = os.cpu_count() or 1
    u = platform.uname()
    meta = {
        "kind": "meta",
        "task": "task1_mc",
        "created_unix": time.time(),
        "python": sys.version,
        "platform": sys.platform,
        "uname": {"system": u.system, "node": u.node, "release": u.release,
                  "version": u.version, "machine": u.machine},
        "cpu_count": ncpu,
        "sched_affinity": (len(os.sched_getaffinity(0))
                           if hasattr(os, "sched_getaffinity") else None),
        "start_method": mp.get_start_method(),
        "telemetry_backend": rusage("self")["backend"],
        "parent_pid": os.getpid(),
        "nodename": NODENAME,
        "login": LOGIN,
        "login_source": LOGIN_SOURCE,
        "p_list": list(P_LIST),
        "trials_per_p": trials,
        "steps": STEPS,
        "target_T1_s": [lo, hi],
        "quick": args.quick,
        "exact_value": EXACT,
    }
    log.write(meta)

    print(f"Task 1 | host={NODENAME} user={LOGIN} cpus={ncpu} os={u.system} "
          f"start_method={meta['start_method']} log=logs/{log_name}")
    print(f"Telemetry backend: {meta['telemetry_backend']}")
    if ncpu < max(P_LIST):
        print(f"NOTE: only {ncpu} logical CPUs; p={max(P_LIST)} will be oversubscribed "
              f"(that is a valid finding, just mention it).")

    exec_total = 0.0

    # ---- calibration
    if args.n1:
        n1 = args.n1
        print(f"[calibration] skipped, N1={n1:,d} given on the command line")
        log.write({"kind": "calibration_skipped", "task": "task1_mc", "n1": n1})
    else:
        n1 = calibrate(log, lo, hi, target, probe_min)
    log.write({"kind": "calibration_result", "task": "task1_mc", "n1": n1,
               "wall_unix": time.time()})
    print(f"[calibration] N1 = {n1:,d} paths per worker\n", flush=True)

    # ---- weak-scaling trials
    trial_recs = []
    for p in P_LIST:
        for t in range(1, trials + 1):
            print(f"p={p} trial {t}/{trials}: W(p)={p}*N1={p * n1:,d} paths ...", flush=True)
            rec = run_trial(p, n1, STEPS)
            rec.update(kind="trial", trial=t)
            log.write(rec)
            trial_recs.append(rec)
            exec_total += rec["T_p_s"]
            if rec["unique_worker_pids"] < p:
                print("  WARNING: fewer distinct worker PIDs than p")
            print(f"  Tp={rec['T_p_s']:8.2f}s  Tsetup={rec['T_setup_s']:.4f}  "
                  f"Tpar={rec['T_parallel_s']:.2f}  Tred={rec['T_reduce_s']:.4f}  "
                  f"alpha={rec['alpha_p']:.6f}  S={rec['S_scaled']:.4f}  "
                  f"est={rec['estimate']:.6f}+-{rec['stderr']:.6f}  "
                  f"sha={rec['state_sha256'][:12]}", flush=True)

    # ---- summary per p
    p1 = [r["T_p_s"] for r in trial_recs if r["p"] == 1]
    T1 = sum(p1) / len(p1)
    summaries = []
    for p in P_LIST:
        rs = [r for r in trial_recs if r["p"] == p]
        Tps = [r["T_p_s"] for r in rs]
        Tp_mean = sum(Tps) / len(Tps)
        a_mean = sum(r["alpha_p"] for r in rs) / len(rs)
        E = T1 / Tp_mean
        digests = {r["state_sha256"] for r in rs}
        s = {
            "kind": "summary", "task": "task1_mc", "p": p, "W_ratio": p,
            "trials": len(rs), "T1_mean_s": T1,
            "T_p_mean_s": Tp_mean, "T_p_min_s": min(Tps), "T_p_max_s": max(Tps),
            "alpha_p_mean": a_mean,
            "E_weak": E,
            "S_scaled": p - a_mean * (p - 1),
            "S_empirical": p * E,
            "digest_consistent": len(digests) == 1,
            "state_sha256": rs[0]["state_sha256"],
        }
        log.write(s)
        summaries.append(s)

    calib_time = 0.0
    with open(log.path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("kind") == "calibration_check":
                calib_time += rec["T_p_s"]

    wall = ns_to_s(time.perf_counter_ns() - script_t0)
    log.write({"kind": "run_end", "task": "task1_mc",
               "trial_exec_s": exec_total, "calibration_exec_s": calib_time,
               "script_wall_s": wall, "end_unix": time.time()})
    log.close()

    # ---- ASCII table
    print("\n p | W(p)/W1 |  Tp mean (s) |  alpha_p  | E_weak | S_scaled | p*E_weak | hash same")
    print("---+---------+--------------+-----------+--------+----------+----------+----------")
    for s in summaries:
        print(f"{s['p']:2d} | {s['W_ratio']:7d} | {s['T_p_mean_s']:12.2f} | "
              f"{s['alpha_p_mean']:9.6f} | {s['E_weak']:6.4f} | {s['S_scaled']:8.4f} | "
              f"{s['S_empirical']:8.4f} | {str(s['digest_consistent']):>9}")
    print(f"\nTrial execution: {exec_total:.1f} s, calibration: {calib_time:.1f} s, "
          f"script wall time: {wall / 60:.1f} min")
    print(f"Log written to {log.path}")

    if tee is not None:
        sys.stdout = tee.stream
        tee.close()


if __name__ == "__main__":
    main()