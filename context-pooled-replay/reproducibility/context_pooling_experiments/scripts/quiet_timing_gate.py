"""Read-only quiet-machine gate before the serial timing experiment."""

import json
import os
import subprocess
import time
from pathlib import Path

from run_rebuttal_adaptive import memory_sample, utc
from context_replay.experiment import write_json_atomic


def process_sample():
    text = subprocess.check_output(["/bin/ps", "-axo", "pid=,ppid=,pcpu=,comm="], text=True)
    busy = []
    for line in text.splitlines():
        pid, parent, cpu, command = line.split(None, 3)
        if int(pid) == os.getpid() or int(parent) == os.getpid():
            continue
        if float(cpu) >= 80:
            busy.append({"pid": int(pid), "cpu_percent": float(cpu),
                         "process_name": Path(command).name})
    return busy


def wait_for_quiet(output):
    path = Path(output) / "runtime/quiet_machine_preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"started_utc": utc(), "status": "waiting_for_quiet", "samples": [],
              "criteria": "Two consecutive ten-second intervals with no other process at >=80% of one CPU core, <=16 MiB swap-out and <=32 MiB swap-in per interval.",
              "scope": "Read-only system check after the serial driver has waited for all learning, plotting, and audit subprocesses to exit. No unrelated process is stopped or killed."}
    previous = memory_sample()
    clean_intervals = 0
    while clean_intervals < 2:
        time.sleep(10)
        current = memory_sample()
        busy = process_sample()
        swapout = max(0, current["swapout_bytes"] - previous["swapout_bytes"]) / 2**20
        swapin = max(0, current["swapin_bytes"] - previous["swapin_bytes"]) / 2**20
        clean = not busy and swapout <= 16 and swapin <= 32
        clean_intervals = clean_intervals + 1 if clean else 0
        record["samples"].append({"utc": utc(), "busy_processes": busy,
                                  "swapout_mib": swapout, "swapin_mib": swapin,
                                  "memory_free_percent": current["memory_free_percent"],
                                  "pressure_level": current["pressure_level"],
                                  "clean_interval": clean})
        write_json_atomic(record, path)
        if not clean:
            print(f"WAITING FOR QUIET: heavy processes={len(busy)}, "
                  f"swap-out={swapout:.1f} MiB, swap-in={swapin:.1f} MiB in ten seconds", flush=True)
        previous = current
    record["status"] = "quiet_checks_passed"
    record["completed_utc"] = utc()
    write_json_atomic(record, path)
    print("QUIET MACHINE CHECK PASSED; serial timing may begin.", flush=True)


if __name__ == "__main__":
    wait_for_quiet(Path(__file__).resolve().parents[1] / "results/rebuttal")
