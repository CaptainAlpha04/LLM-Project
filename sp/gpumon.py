"""Background GPU monitor for the report's compute accounting.

Every ``--interval`` seconds appends one row to results/compute/gpu_usage.csv:
wall time, current queue stage (read from checkpoints/current_stage.txt), power (W),
GPU utilisation (%), memory used (GiB), temperature (C), SM clock (MHz).
Exits by itself when the process given by ``--parent`` is gone.

``python -m sp.gpumon --summary`` prints per-stage wall hours, GPU-busy hours and energy (kWh),
and writes results/compute/summary.json. Gaps (laptop asleep/off) are not counted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from datetime import datetime

import sp.paths as P

OUT = P.RESULTS / "compute"
CSV = OUT / "gpu_usage.csv"
STAGE = P.CKPT / "current_stage.txt"
FIELDS = ["time", "stage", "power_w", "util_pct", "mem_gib", "temp_c", "sm_mhz"]


def alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def monitor(interval: float, parent: int) -> None:
    import pynvml

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    OUT.mkdir(parents=True, exist_ok=True)
    new = not CSV.exists()
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        while alive(parent):
            stage = STAGE.read_text(encoding="utf-8").strip() if STAGE.exists() else "idle"
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            w.writerow([datetime.now().isoformat(timespec="seconds"), stage,
                        round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000, 1),
                        pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
                        round(mem.used / 2**30, 2),
                        pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                        pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)])
            f.flush()
            time.sleep(interval)


def summary(max_gap: float = 120.0) -> dict:
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    agg = defaultdict(lambda: {"wall_h": 0.0, "busy_h": 0.0, "kwh": 0.0, "power_sum": 0.0, "n": 0,
                               "peak_mem_gib": 0.0, "first": None, "last": None})
    for a, b in zip(rows, rows[1:]):
        dt = (datetime.fromisoformat(b["time"]) - datetime.fromisoformat(a["time"])).total_seconds()
        if dt <= 0 or dt > max_gap:  # laptop asleep/off, or the monitor restarted
            continue
        s = agg[a["stage"]]
        s["wall_h"] += dt / 3600
        s["busy_h"] += dt / 3600 * float(a["util_pct"]) / 100
        s["kwh"] += float(a["power_w"]) * dt / 3.6e6
        s["power_sum"] += float(a["power_w"]); s["n"] += 1
        s["peak_mem_gib"] = max(s["peak_mem_gib"], float(a["mem_gib"]))
        s["first"] = s["first"] or a["time"]; s["last"] = b["time"]
    out = {}
    for k, s in agg.items():
        out[k] = {"wall_h": round(s["wall_h"], 2), "gpu_busy_h": round(s["busy_h"], 2),
                  "energy_kwh": round(s["kwh"], 3), "avg_power_w": round(s["power_sum"] / max(1, s["n"]), 1),
                  "peak_mem_gib": s["peak_mem_gib"], "first": s["first"], "last": s["last"]}
    tot = {"wall_h": round(sum(v["wall_h"] for v in out.values() if v), 2),
           "energy_kwh": round(sum(v["energy_kwh"] for v in out.values()), 3)}
    res = {"stages": out, "total": tot}
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--parent", type=int, default=0, help="exit when this PID is gone")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        print(json.dumps(summary(), indent=2))
    else:
        monitor(a.interval, a.parent)


if __name__ == "__main__":
    main()
