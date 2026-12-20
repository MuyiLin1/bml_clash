"""Step 1d: speed test. How many training runs at once give the most total training per hour?

usage: python v2_speedtest.py [MAX_AT_ONCE]       (default 3; the driver passes what the current share allows)

For today's size (XS) and S, runs 1, 2, ... MAX_AT_ONCE short self-play runs at the same time (from scratch,
STEPS each, written to runs/v2/speed/ and deleted; a count that would not fit in GPU memory is skipped) and
measures decisions per second and GPU memory. Measured Dec 1: XS is limited by the CPU, so it gains from running
together; S and bigger are limited by the GPU (2 S runs at once: same total, each half as fast), which costs
nothing in total. So the count is picked from XS: the smallest within 5% of its best total rate.
Writes runs/v2/speed.json; the driver never runs more training jobs at once than its "max_at_once".
Takes about 40 minutes.
"""
import json
import re
import shutil
import subprocess
import sys
import time

from v2_config import GPU_MB, MAX_GPU_JOBS, SPEED_STEPS, SPEED_WARMUP, TRAIN_THREADS, V2

STEPS = SPEED_STEPS
WARMUP = SPEED_WARMUP            # decisions before timing starts (start-up, first updates)
LINE = re.compile(r"^update\s+\d+\s+steps\s+([\d,]+)")


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def gpu_free_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def trial(size, count):
    """count runs of size at once -> (decisions/s of each run, peak GPU MB used by them)."""
    root = V2 / "speed"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    base = gpu_used_mb()
    procs, logs = [], []
    for i in range(count):
        log = open(root / f"{size}_{i}.log", "w")
        logs.append(root / f"{size}_{i}.log")
        procs.append(subprocess.Popen([sys.executable, "-u", "v2_selfplay.py", "--speed", size,
                                       str(root / f"{size}_{i}"), str(STEPS)], stdout=log, stderr=log))
    marks = [None] * count               # (time, steps) when each run passed WARMUP
    last = [None] * count
    peak = 0
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        peak = max(peak, gpu_used_mb() - base)
        for i, path in enumerate(logs):
            lines = [m.group(1) for m in map(LINE.match, path.read_text().splitlines()) if m]
            if not lines:
                continue
            steps = int(lines[-1].replace(",", ""))
            if marks[i] is None and steps >= WARMUP:
                marks[i] = (time.time(), steps)
            if marks[i] is not None:
                last[i] = (time.time(), steps)
    if any(p.returncode != 0 for p in procs):
        raise SystemExit(f"a speed-test run failed; see {root}")
    rates = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(marks, last) if a and b and b[0] > a[0]]
    shutil.rmtree(root, ignore_errors=True)
    return rates, peak


def main():
    limit = min(MAX_GPU_JOBS, int(sys.argv[1]) if len(sys.argv) > 1 else MAX_GPU_JOBS)
    result = {"threads_per_run": TRAIN_THREADS, "steps": STEPS}
    for size in ("XS", "S"):
        result[size] = {}
        for count in range(1, limit + 1):
            if count * GPU_MB[size] > gpu_free_mb():
                print(f"{size}: {count} at once would not fit in GPU memory; skipped", flush=True)
                break
            rates, peak = trial(size, count)
            total = sum(rates)
            result[size][count] = {"each": rates, "total": total, "gpu_mb": peak}
            print(f"{size}: {count} at once -> {total:,.0f} decisions/s in all "
                  f"({', '.join(f'{r:,.0f}' for r in rates)} each), GPU +{peak:,} MB", flush=True)
    totals = {count: r["total"] for count, r in result["XS"].items()}
    best = max(totals.values())
    result["max_at_once"] = min(count for count, total in totals.items() if total >= 0.95 * best)
    result["tested_up_to"] = limit
    (V2 / "speed.json").write_text(json.dumps(result, indent=1))
    print("training runs at once:", result["max_at_once"], "-> written", V2 / "speed.json")


if __name__ == "__main__":
    main()
