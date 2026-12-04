"""Quality of llama.cpp GGUFs on the same benchmark questions as benchmarks/eval_quality.py: same items (same evenly
spaced subset), same prompts, greedy, stop at EOS, same scoring. One llama-server per GGUF, prompt cache off.

The HF reference rows of an earlier eval_quality.py run on the same subset are copied in (--ref-run), so that
benchmarks/eval_compare.py can do the paired comparison (McNemar) in this run directory.

    python benchmarks/eval_llamacpp.py --quants Q4_0,Q4_K_M --limit 200 --ref-run results/eval/<..._jetson_subset>
"""

import argparse
import base64
import json
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "src"))

from eval_quality import bench_metrics, load_bench, parse_limits, score, subsample  # noqa: E402
from lfm2opt.energy import EnergyMeter  # noqa: E402
from ref_llamacpp_server import PORT, post, wait_ready  # noqa: E402

MIME = {b"\x89PNG": "image/png", b"\xff\xd8\xff": "image/jpeg", b"GIF8": "image/gif", b"RIFF": "image/webp"}


def data_url(b):
    mime = next((m for sig, m in MIME.items() if b.startswith(sig)), None)
    if mime is None:  # anything else: re-encode as PNG
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.open(io.BytesIO(b)).convert("RGB").save(buf, format="PNG")
        b, mime = buf.getvalue(), "image/png"
    return f"data:{mime};base64," + base64.b64encode(b).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", default=str(ROOT.parent / "ext" / "llama.cpp"))
    ap.add_argument("--gguf-dir", default=str(ROOT.parent / "ext" / "gguf"))
    ap.add_argument("--quants", default="Q4_0,Q4_K_M")
    ap.add_argument("--mmproj", default="mmproj-LFM2.5-VL-1.6b-BF16.gguf")
    ap.add_argument("--benches", default="mmstar,pope,ocrbench,chartqa,textvqa")
    ap.add_argument("--limit", default="200")
    ap.add_argument("--ref-run", help="eval_quality.py run on the same subset; its baseline.jsonl is copied in")
    ap.add_argument("--tag", default="jetson_subset_llamacpp")
    a = ap.parse_args()

    out = ROOT / "results" / "eval" / f"{datetime.now():%Y%m%d-%H%M%S}_Orin_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    llama = Path(a.llama)
    commit = (llama / "LLAMA_COMMIT.txt").read_text().strip() if (llama / "LLAMA_COMMIT.txt").exists() else "?"
    (out / "config.json").write_text(json.dumps(dict(vars(a), llama_cpp=commit), indent=2))
    if a.ref_run:
        shutil.copy(Path(a.ref_run) / "baseline.jsonl", out / "baseline.jsonl")
    names = a.benches.split(",")
    limits = parse_limits(a.limit, names)
    benches = {b: subsample(load_bench(b), limits.get(b, 0)) for b in names}
    print(f"[eval-llama] -> {out}  " + "  ".join(f"{b}={len(v)}" for b, v in benches.items()), flush=True)
    meter = EnergyMeter()
    summary_f = open(out / "summary.jsonl", "a")
    for q in a.quants.split(","):
        variant = f"llamacpp_{q}"
        log = open(out / f"server_{q}.log", "w")
        proc = subprocess.Popen([str(llama / "build" / "bin" / "llama-server"),
                                 "-m", str(Path(a.gguf_dir) / f"LFM2.5-VL-1.6B-{q}.gguf"),
                                 "--mmproj", str(Path(a.gguf_dir) / a.mmproj), "-ngl", "99", "-fa", "on", "-c", "8192",
                                 "-np", "1", "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
                                 "--cache-ram", "0", "--seed", "0"], stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc)
            rows_f = open(out / f"{variant}.jsonl", "a")
            for bench, items in benches.items():
                rows, e0, tb = [], meter.energy_mj() if meter.has_energy_counter else None, time.perf_counter()
                for item in items:
                    payload = dict(messages=[{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": data_url(item["image"])}},
                        {"type": "text", "text": item["prompt"]}]}],
                        max_tokens=item["max_new"], temperature=0.0, top_k=1, cache_prompt=False, seed=0)
                    t = time.perf_counter()
                    resp = post(payload)
                    ms = (time.perf_counter() - t) * 1e3
                    pred = resp["choices"][0]["message"]["content"]
                    tm = resp.get("timings", {})
                    r = dict(id=item["id"], bench=bench, cat=item["cat"], gt=item["gt"], pred=pred,
                             score=score(bench, item, pred), e2e_ms=ms, prompt_tokens=tm.get("prompt_n"),
                             new_tokens=tm.get("predicted_n"))
                    rows_f.write(json.dumps(r) + "\n")
                    rows.append(r)
                rows_f.flush()
                energy_j = (meter.energy_mj() - e0) / 1000 if e0 is not None else None
                s = dict(variant=variant, bench=bench, **bench_metrics(bench, rows),
                         e2e_ms_mean=statistics.mean(r["e2e_ms"] for r in rows), wall_s=time.perf_counter() - tb,
                         energy_j=energy_j, energy_j_per_q=energy_j / len(rows) if energy_j else None)
                summary_f.write(json.dumps(s) + "\n")
                summary_f.flush()
                print(f"[eval-llama] {variant:>16} {bench:>8} n={s['n']:<4} score={s['score'] * 100:6.2f}  "
                      f"e2e={s['e2e_ms_mean']:7.1f} ms" + (f"  E/q={s['energy_j_per_q']:.3f} J" if energy_j else ""),
                      flush=True)
            rows_f.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
    summary_f.close()


if __name__ == "__main__":
    main()
