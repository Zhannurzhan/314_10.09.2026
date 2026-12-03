# Gustafson weak-scaling lab

## Status
- Task 1 (task1_mc.py): executed on Windows 11, 12 logical CPUs.
  Completed trials: p=1 x3, p=2 x3, ... (edit to match). Raw telemetry in logs/task1.jsonl,
  console output in logs/task1_console.txt.
  Note: calibration needed 5 checks (T1 varied between runs).
- Task 2 (task2_membw.py): script written and committed, NOT executed (out of time).
- Tasks 3-4 and verify_gustafson.py: not done.

## Platform note
Windows has no `resource` module, so CPU times come from os.times() and peak memory
from K32GetProcessMemoryInfo (ctypes). Context switches (ru_nvcsw / ru_nivcsw) are
not available from the Windows standard library and are logged as null.