"""System memory a whole engine takes on a unified-memory board (Jetson: CPU and GPU share the DRAM): runs a command
and samples MemAvailable from /proc/meminfo every 20 ms; reports the largest drop below the level before the start
(weights + CUDA context + caches + activations + the Python or server process itself). Works the same for every
engine, unlike torch.cuda.max_memory_allocated (PyTorch's allocator only).

    python profiling/peak_sysmem.py --label "ours BF16" --out results/raw/<file>.jsonl -- <command ...>
"""

import argparse
import json
import subprocess
import sys
import threading
import time


def available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("no MemAvailable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    subprocess.run(["sync"])
    time.sleep(2)
    before = []
    for _ in range(10):  # median of 10 readings over 0.5 s
        before.append(available_mb())
        time.sleep(0.05)
    base = sorted(before)[5]
    low = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            low[0] = min(low[0], available_mb())
            time.sleep(0.02)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    stop.set()
    t.join()
    row = dict(label=a.label, cmd=" ".join(cmd), rc=rc, available_before_mb=base,
               peak_used_gb=(base - low[0]) / 1024, seconds=time.time() - t0)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[sysmem] {a.label:32s} peak {row['peak_used_gb']:.2f} GB of system memory (rc={rc})", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
