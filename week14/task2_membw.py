#!/usr/bin/env python3
"""
task2_membw.py - Task 2: memory bandwidth & cache contention under weak scaling.

Each worker allocates a private array('Q') of M1 64-bit integers (a working set
far larger than per-core L2, and at full size larger than the shared L3) and
performs SWEEPS = 40 read-modify-write passes over it. Every pass visits all
M1 elements in a pseudo-random stride order
        idx <- (idx + s_k) mod M1,   gcd(s_k, M1) = 1   (a full permutation)
with a large stride s_k, which defeats the hardware prefetcher and forces
cache misses out to L3 / DRAM.

Weak scaling: every worker always owns M1 elements, so the total memory
footprint is W(p) = p * M1. There is no algorithmic serial work (alpha_p ~ 0);
any growth of Tp comes from shared L3 / DRAM bandwidth contention.

Works on Windows, Linux and macOS (same telemetry rules as task1_mc.py).

Usage:
    python -u task2_membw.py --quick    # ~1 min smoke test -> logs/task2_quick.jsonl
    python -u task2_membw.py            # full run -> logs/task2.jsonl + logs/task2_console.txt
    python -u task2_membw.py --m1 N     # skip calibration and reuse a known M1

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
from array import array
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

    class _MEMSTAT(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.GetCurrentProcess.argtypes = []
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    _k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    _k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMSTAT)]
    _k32.GlobalMemoryStatusEx.restype = wintypes.BOOL

    def _win_memory():
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        ok = _k32.K32GetProcessMemoryInfo(
            _k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        if not ok:
            return None, None
        return pmc.PeakWorkingSetSize, pmc.PageFaultCount


P_LIST = (1, 2, 4, 8)
SWEEPS = 40                      # read-modify-write passes per worker
MASK64 = 0xFFFFFFFFFFFFFFFF
MIB = 1024 * 1024
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")


def get_login():
    try:
        return os.getlogin(), "os.getlogin"
    except OSError:
        return (os.environ.get("USER") or os.environ.get("USERNAME")
                or os.environ.get("LOGNAME") or "unknown"), "env"


NODENAME = os.uname().nodename if hasattr(os, "uname") else platform.node()
LOGIN, LOGIN_SOURCE = get_login()


def worker_seed_hex(worker_id):
    """Deterministic per-worker seed bound to this machine and this user."""
    return hashlib.sha256(
        f"{NODENAME}:{LOGIN}:{worker_id}:task2".encode()).hexdigest()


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
        return None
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


def maxrss_bytes(ru):
    if ru is None or ru["maxrss"] is None:
        return None
    return ru["maxrss"] * (1024 if ru["maxrss_unit"] == "KiB" else 1)


def physical_memory():
    """(total_bytes, available_bytes) or (None, None) if unknown."""
    try:
        if IS_WINDOWS:
            m = _MEMSTAT()
            m.dwLength = ctypes.sizeof(_MEMSTAT)
            if _k32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.ullTotalPhys), int(m.ullAvailPhys)
            return None, None
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES") * page
        except (ValueError, OSError):
            avail = None
        return total, avail
    except (ValueError, OSError, AttributeError):
        return None, None


def loadavg():
    return list(os.getloadavg()) if hasattr(os, "getloadavg") else None


def ns_to_s(ns):
    return ns / 1e9


def make_schedule(m, sweeps, seed_hex):
    """Per-sweep (stride, start) pairs; each stride is coprime with m."""
    rng = random.Random(int(seed_hex, 16))
    sched = []
    for _ in range(sweeps):
        if m < 8:
            s = 1
        else:
            s = rng.randrange(m // 3, m - 1) | 1
            while math.gcd(s, m) != 1:
                s += 2
            s %= m
            if s == 0:
                s = 1
        sched.append((s, rng.randrange(m)))
    return sched


# --------------------------------------------------------------------------
# Worker: runs inside a child process
# --------------------------------------------------------------------------
def membw_worker(worker_id, m, sweeps, seed_hex):
    t_start = time.perf_counter_ns()
    ru_start = rusage("self")

    sched = make_schedule(m, sweeps, seed_hex)
    buf = array("Q", range(m))            # private 8*m-byte buffer
    t_alloc = time.perf_counter_ns()

    mask = MASK64
    for k in range(sweeps):
        s, idx = sched[k]
        for _ in range(m):
            v = buf[idx]
            buf[idx] = ((v << 1) ^ (v >> 3) ^ idx ^ k) & mask
            idx += s
            if idx >= m:
                idx -= m
    t_sweep = time.perf_counter_ns()

    digest = hashlib.sha256(buf).hexdigest()   # hashes the raw buffer, no copy
    t_end = time.perf_counter_ns()
    ru_end = rusage("self")

    sweep_s = ns_to_s(t_sweep - t_alloc)
    accesses = sweeps * m
    bytes_touched = accesses * 16                # 8 B read + 8 B write
    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "m": m,
        "buffer_bytes": m * buf.itemsize,
        "sweeps": sweeps,
        "digest": digest,
        "t_start_ns": t_start,
        "t_end_ns": t_end,
        "alloc_s": ns_to_s(t_alloc - t_start),
        "sweep_s": sweep_s,
        "hash_s": ns_to_s(t_end - t_sweep),
        "compute_s": ns_to_s(t_end - t_start),
        "accesses": accesses,
        "bytes_touched": bytes_touched,
        "ns_per_access": sweep_s * 1e9 / accesses if accesses else None,
        "bandwidth_GBps": bytes_touched / sweep_s / 1e9 if sweep_s > 0 else None,
        "cpu_user_s": ru_end["utime_s"] - ru_start["utime_s"],
        "cpu_sys_s": ru_end["stime_s"] - ru_start["stime_s"],
        "rusage_end": ru_end,
        "peak_rss_bytes": maxrss_bytes(ru_end),
    }


# --------------------------------------------------------------------------
# One timed trial with p workers, W(p) = p * M1
# --------------------------------------------------------------------------
def run_trial(p, m1, sweeps):
    seeds = [worker_seed_hex(w) for w in range(p)]
    wall_start_unix = time.time()
    t0 = time.perf_counter_ns()

    pool = ProcessPoolExecutor(max_workers=p)
    futures = [pool.submit(membw_worker, w, m1, sweeps, seeds[w]) for w in range(p)]
    results = [f.result() for f in futures]

    # reduce phase (serial, in the parent): tiny on purpose
    results.sort(key=lambda r: r["worker_id"])
    state_digest = hashlib.sha256(
        "|".join(r["digest"] for r in results).encode()).hexdigest()
    total_bytes = sum(r["bytes_touched"] for r in results)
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
    peaks = [r["peak_rss_bytes"] for r in results if r["peak_rss_bytes"] is not None]
    max_sweep = max(r["sweep_s"] for r in results)

    return {
        "task": "task2_membw",
        "p": p,
        "W_ratio": p,
        "m1": m1,
        "sweeps": sweeps,
        "footprint_bytes": p * m1 * 8,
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
        "ns_per_access_mean": sum(r["ns_per_access"] for r in results) / p,
        "aggregate_bandwidth_GBps": total_bytes / max_sweep / 1e9 if max_sweep > 0 else None,
        "peak_rss_bytes_max_worker": max(peaks) if peaks else None,
        "peak_rss_bytes_sum_workers": sum(peaks) if peaks else None,
        "state_sha256": state_digest,
        "workers": results,
        "parent_rusage_self": rusage("self"),
        "parent_rusage_children_cumulative": rusage("children"),
        "loadavg": loadavg(),
        "phys_mem_avail_bytes": physical_memory()[1],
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
# Calibration: find M1 so that T1(M1) ~= target seconds with SWEEPS passes
# --------------------------------------------------------------------------
def calibrate(log, lo, hi, target, probe_m, cap_m):
    print(f"[calibration] target T1 in [{lo:.0f}, {hi:.0f}] s, "
          f"{SWEEPS} sweeps, cap {cap_m * 8 / MIB:,.0f} MiB per worker")
    # Probe with a buffer already larger than the caches, so the measured
    # cost per access is the DRAM-regime cost, not the in-cache cost.
    probe_m = min(probe_m, cap_m)
    r = membw_worker(0, probe_m, 2, worker_seed_hex(0))
    per_access = r["sweep_s"] / (2 * probe_m)
    alloc_per_elem = r["alloc_s"] / probe_m
    log.write({"kind": "calibration_probe", "task": "task2_membw",
               "m": probe_m, "sweeps": 2, "sweep_s": r["sweep_s"],
               "alloc_s": r["alloc_s"], "ns_per_access": per_access * 1e9,
               "pid": os.getpid(), "wall_unix": time.time()})
    print(f"  probe m={probe_m:,d} ({probe_m * 8 / MIB:,.0f} MiB): "
          f"{per_access * 1e9:.1f} ns/access, alloc {r['alloc_s']:.2f} s", flush=True)
    del r

    m1 = int(target / (SWEEPS * per_access + alloc_per_elem))
    capped = False
    for attempt in range(1, 6):
        if m1 > cap_m:
            m1, capped = cap_m, True
            print(f"  NOTE: M1 capped at {cap_m:,d} elements by the memory limit; "
                  f"T1 will be below the target, which is acceptable.")
        print(f"  check #{attempt}: p=1, M1={m1:,d} ({m1 * 8 / MIB:,.0f} MiB) ...", flush=True)
        rec = run_trial(1, m1, SWEEPS)
        ok = (lo <= rec["T_p_s"] <= hi) or capped
        rec.update(kind="calibration_check", attempt=attempt, accepted=ok)
        log.write(rec)
        print(f"    T1 = {rec['T_p_s']:.2f} s, {rec['ns_per_access_mean']:.1f} ns/access "
              f"-> {'ACCEPTED' if ok else 'adjusting M1'}", flush=True)
        if ok:
            return m1
        m1 = max(1024, int(m1 * target / rec["T_p_s"]))
    print("  WARNING: calibration did not converge; using last M1 anyway")
    return min(m1, cap_m)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Task 2: memory-bandwidth weak scaling")
    ap.add_argument("--quick", action="store_true",
                    help="short smoke test, writes logs/task2_quick.jsonl")
    ap.add_argument("--m1", type=int, default=None,
                    help="skip calibration and use this M1 (elements per worker)")
    ap.add_argument("--max-mb", type=int, default=1024,
                    help="upper limit for one worker's buffer in MiB (default 1024)")
    args = ap.parse_args()

    if args.quick:
        lo, hi, target, trials, probe_m = 3.0, 8.0, 5.0, 1, 1 << 20
        log_name = "task2_quick.jsonl"
    else:
        lo, hi, target, trials, probe_m = 135.0, 165.0, 150.0, 2, 1 << 23
        log_name = "task2.jsonl"

    os.makedirs(LOG_DIR, exist_ok=True)
    tee = None
    if not args.quick:
        tee = Tee(os.path.join(LOG_DIR, "task2_console.txt"), sys.stdout)
        sys.stdout = tee
    log = JsonlLog(os.path.join(LOG_DIR, log_name))
    script_t0 = time.perf_counter_ns()

    ncpu = os.cpu_count() or 1
    total_ram, avail_ram = physical_memory()
    # Never let p_max workers together use more than ~60% of available RAM.
    cap_bytes = args.max_mb * MIB
    if avail_ram:
        cap_bytes = min(cap_bytes, int(0.6 * avail_ram / max(P_LIST)))
    cap_m = max(1024, cap_bytes // 8)

    u = platform.uname()
    meta = {
        "kind": "meta",
        "task": "task2_membw",
        "created_unix": time.time(),
        "python": sys.version,
        "platform": sys.platform,
        "uname": {"system": u.system, "node": u.node, "release": u.release,
                  "version": u.version, "machine": u.machine},
        "processor": platform.processor(),
        "cpu_count": ncpu,
        "sched_affinity": (len(os.sched_getaffinity(0))
                           if hasattr(os, "sched_getaffinity") else None),
        "phys_mem_total_bytes": total_ram,
        "phys_mem_avail_bytes": avail_ram,
        "cap_bytes_per_worker": cap_m * 8,
        "start_method": mp.get_start_method(),
        "telemetry_backend": rusage("self")["backend"],
        "parent_pid": os.getpid(),
        "nodename": NODENAME,
        "login": LOGIN,
        "login_source": LOGIN_SOURCE,
        "p_list": list(P_LIST),
        "trials_per_p": trials,
        "sweeps": SWEEPS,
        "target_T1_s": [lo, hi],
        "quick": args.quick,
    }
    log.write(meta)

    ram_txt = f"{total_ram / 2**30:.1f} GiB" if total_ram else "unknown"
    print(f"Task 2 | host={NODENAME} user={LOGIN} cpus={ncpu} RAM={ram_txt} "
          f"os={u.system} start_method={meta['start_method']} log=logs/{log_name}")
    print(f"Telemetry backend: {meta['telemetry_backend']}")

    # ---- calibration
    if args.m1:
        m1 = min(args.m1, cap_m)
        print(f"[calibration] skipped, M1={m1:,d} given on the command line")
        log.write({"kind": "calibration_skipped", "task": "task2_membw", "m1": m1})
    else:
        m1 = calibrate(log, lo, hi, target, probe_m, cap_m)
    log.write({"kind": "calibration_result", "task": "task2_membw", "m1": m1,
               "buffer_bytes_per_worker": m1 * 8, "wall_unix": time.time()})
    print(f"[calibration] M1 = {m1:,d} elements = {m1 * 8 / MIB:,.1f} MiB per worker; "
          f"p=8 footprint = {8 * m1 * 8 / MIB:,.0f} MiB\n", flush=True)

    # ---- weak-scaling trials
    exec_total = 0.0
    trial_recs = []
    for p in P_LIST:
        for t in range(1, trials + 1):
            print(f"p={p} trial {t}/{trials}: footprint {p * m1 * 8 / MIB:,.0f} MiB ...",
                  flush=True)
            rec = run_trial(p, m1, SWEEPS)
            rec.update(kind="trial", trial=t)
            log.write(rec)
            trial_recs.append(rec)
            exec_total += rec["T_p_s"]
            if rec["unique_worker_pids"] < p:
                print("  WARNING: fewer distinct worker PIDs than p")
            peak = rec["peak_rss_bytes_max_worker"]
            peak_txt = f"{peak / MIB:,.0f} MiB" if peak else "n/a"
            print(f"  Tp={rec['T_p_s']:8.2f}s  Tsetup={rec['T_setup_s']:.4f}  "
                  f"Tpar={rec['T_parallel_s']:.2f}  Tred={rec['T_reduce_s']:.4f}  "
                  f"alpha={rec['alpha_p']:.6f}  {rec['ns_per_access_mean']:.1f} ns/acc  "
                  f"agg={rec['aggregate_bandwidth_GBps']:.3f} GB/s  peakRSS={peak_txt}  "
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
        s = {
            "kind": "summary", "task": "task2_membw", "p": p, "W_ratio": p,
            "trials": len(rs), "T1_mean_s": T1,
            "footprint_bytes": p * m1 * 8,
            "T_p_mean_s": Tp_mean, "T_p_min_s": min(Tps), "T_p_max_s": max(Tps),
            "alpha_p_mean": a_mean,
            "E_weak": E,
            "S_scaled": p - a_mean * (p - 1),
            "S_empirical": p * E,
            "ns_per_access_mean": sum(r["ns_per_access_mean"] for r in rs) / len(rs),
            "aggregate_bandwidth_GBps_mean":
                sum(r["aggregate_bandwidth_GBps"] for r in rs) / len(rs),
            "digest_consistent": len({r["state_sha256"] for r in rs}) == 1,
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
    log.write({"kind": "run_end", "task": "task2_membw",
               "trial_exec_s": exec_total, "calibration_exec_s": calib_time,
               "script_wall_s": wall, "end_unix": time.time()})
    log.close()

    # ---- ASCII table
    print("\n p | W/W1 | footprint MiB | Tp mean (s) |  alpha_p  | E_weak | S_scaled "
          "| p*E_weak | ns/access | agg GB/s | hash same")
    print("---+------+---------------+-------------+-----------+--------+----------"
          "+----------+-----------+----------+----------")
    for s in summaries:
        print(f"{s['p']:2d} | {s['W_ratio']:4d} | {s['footprint_bytes'] / MIB:13,.0f} | "
              f"{s['T_p_mean_s']:11.2f} | {s['alpha_p_mean']:9.6f} | {s['E_weak']:6.4f} | "
              f"{s['S_scaled']:8.4f} | {s['S_empirical']:8.4f} | "
              f"{s['ns_per_access_mean']:9.1f} | {s['aggregate_bandwidth_GBps_mean']:8.3f} | "
              f"{str(s['digest_consistent']):>9}")
    print(f"\nTrial execution: {exec_total:.1f} s, calibration: {calib_time:.1f} s, "
          f"script wall time: {wall / 60:.1f} min")
    print(f"Log written to {log.path}")

    if tee is not None:
        sys.stdout = tee.stream
        tee.close()


if __name__ == "__main__":
    main()