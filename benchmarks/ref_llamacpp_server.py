"""Reference baseline: llama.cpp through llama-server, timed per request exactly like benchmarks/ref_vllm.py.

TTFT = wall time of a request with max_tokens=1 (image upload + preprocessing + vision encoder + prefill + 1 token),
TPOT = (wall(N) - wall(1)) / (N - 1); greedy, EOS ignored, prompt cache off, so every request does all the work.
One server per GGUF; the HTTP round trip on localhost is < 1 ms. Energy from lfm2opt.energy (INA3221 on Jetson).

    python benchmarks/ref_llamacpp_server.py --llama ../ext/llama.cpp --gguf-dir ../ext/gguf --quants BF16,Q8_0,Q4_0
"""

import argparse
import base64
import io
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm2opt.energy import EnergyMeter  # noqa: E402
from lfm2opt.workloads import WORKLOADS  # noqa: E402

PORT = 8089


def post(payload, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc, timeout=300):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server not ready")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llama", default=str(ROOT.parent / "ext" / "llama.cpp"))
    p.add_argument("--gguf-dir", default=str(ROOT.parent / "ext" / "gguf"))
    p.add_argument("--quants", default="BF16,Q8_0,Q4_0,Q4_K_M")
    p.add_argument("--mmproj", default="mmproj-LFM2.5-VL-1.6b-BF16.gguf")
    p.add_argument("--workloads", default="text,img_small,img_fhd")
    p.add_argument("--gen-lens", default="1,128")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tag", default="ref_llamacpp")
    args = p.parse_args()

    # no torch here: a CUDA context of our own would sit in the Jetson's shared memory next to the server
    name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.strip().splitlines()[0]
    gpu = "Orin" if name.startswith("Orin") else "".join(c for c in name.replace("NVIDIA ", "") if c.isalnum())[:24]
    mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip().splitlines()[:1]
    env = dict(gpu_name=name, power_mode=mode, hostname=__import__("platform").node())
    out_dir = ROOT / "results" / "raw" / f"{datetime.now():%Y%m%d-%H%M%S}_{gpu}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    llama = Path(args.llama)
    commit = (llama / "LLAMA_COMMIT.txt").read_text().strip() if (llama / "LLAMA_COMMIT.txt").exists() else "?"
    print(f"[llama.cpp] {out_dir.name}: llama.cpp {commit}", flush=True)

    images = {}
    for w in args.workloads.split(","):
        img = WORKLOADS[w].image()
        if img is not None:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            images[w] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    meter = EnergyMeter()
    rows = []
    for q in args.quants.split(","):
        model = Path(args.gguf_dir) / f"LFM2.5-VL-1.6B-{q}.gguf"
        if not model.exists():
            print(f"[llama.cpp] missing {model}, skipped", flush=True)
            continue
        log = open(out_dir / f"server_{q}.log", "w")
        proc = subprocess.Popen([str(llama / "build" / "bin" / "llama-server"), "-m", str(model),
                                 "--mmproj", str(Path(args.gguf_dir) / args.mmproj), "-ngl", "99", "-fa", "on",
                                 "-c", "8192", "-np", "1", "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
                                 "--cache-ram", "0", "--seed", "0"], stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            wait_ready(proc)
            print(f"[llama.cpp] {q}: server ready in {time.time() - t0:.1f}s", flush=True)
            for w in args.workloads.split(","):
                wl = WORKLOADS[w]
                content = ([{"type": "image_url", "image_url": {"url": images[w]}}] if w in images else []) + \
                          [{"type": "text", "text": wl.prompt}]
                walls = {}
                for n in [int(x) for x in args.gen_lens.split(",")]:
                    payload = dict(messages=[{"role": "user", "content": content}], max_tokens=n, temperature=0.0,
                                   top_k=1, ignore_eos=True, cache_prompt=False, seed=0, stream=False)
                    for _ in range(args.warmup):
                        post(payload)
                    times, resp = [], None
                    meter.start()
                    for _ in range(args.repeats):
                        t = time.perf_counter()
                        resp = post(payload)
                        times.append(time.perf_counter() - t)
                    energy = meter.stop()
                    walls[n] = statistics.median(times)
                    tm = resp.get("timings", {})
                    row = dict(engine="llama.cpp", quant=q, workload=w, gen=n, prompt_tokens=tm.get("prompt_n"),
                               out_tokens=tm.get("predicted_n"), wall_ms_median=walls[n] * 1e3,
                               wall_ms_all=[x * 1e3 for x in times], server_timings=tm, energy=energy,
                               energy_j_per_run=(energy.get("energy_j") or 0) / args.repeats,
                               text=resp["choices"][0]["message"]["content"][:300])
                    rows.append(row)
                    print(f"[llama.cpp]   {q:6s} {w:9s} gen={n:<4d} prompt={row['prompt_tokens']} "
                          f"wall={row['wall_ms_median']:9.1f} ms", flush=True)
                if 1 in walls:
                    for n, wall in walls.items():
                        if n > 1:
                            print(f"[llama.cpp]   {q:6s} {w:9s} TTFT={walls[1] * 1e3:.1f} ms  "
                                  f"TPOT={(wall - walls[1]) / (n - 1) * 1e3:.2f} ms", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
    (out_dir / "runs.json").write_text(json.dumps(dict(llama_cpp=commit, env=env, args=vars(args), rows=rows),
                                                  indent=2, default=str))
    print(f"[llama.cpp] done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
