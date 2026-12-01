"""Bonus · W1 (pure-Python, section 2) with threads: GIL build vs free-threaded 3.14t.

Run with each interpreter from the repo root, same n as the matrix:
    .venv/Scripts/python                 submission/bonus/freethreaded/w1_gil_vs_nogil.py
    <uv python find 3.14t>               submission/bonus/freethreaded/w1_gil_vs_nogil.py
Uses the frozen workload and runners from lab/s2, median of 3 runs per mode.
"""
import json
import os
import statistics
import sys
import sysconfig

sys.path.insert(0, os.getcwd())
from lab.s2.measure import time_one  # noqa: E402

N = 8

if __name__ == "__main__":
    gil = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    res = {"python": sys.version.split()[0], "free_threaded_build": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
           "gil_enabled_at_runtime": gil, "n": N, "seconds": {}}
    for mode in ("sequential", "threads", "processes"):
        res["seconds"][mode] = statistics.median(time_one("w1", mode, N) for _ in range(3))
    seq = res["seconds"]["sequential"]
    res["speedup"] = {m: seq / s for m, s in res["seconds"].items()}
    tag = "nogil" if not gil else "gil"
    print(json.dumps(res, indent=2))
    with open(os.path.join(os.path.dirname(__file__), f"w1_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
