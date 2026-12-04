"""One table for every engine on one GPU (scripts/jetson/refs.sh runs): HF, torch.compile, CUDA graph only, vLLM
(with / without CUDA graphs), llama.cpp (BF16, Q8_0, Q4_0, Q4_K_M) and our stack (BF16, INT8, INT8 everywhere, INT4).

Same definitions for all: first word = wall time of a request for 1 token, incl. image preprocessing; time per word
= (wall(128) - wall(1)) / 127; energy per word = (E(128) - E(1)) / 127 per request (Jetson: whole module, INA3221).

    python benchmarks/refs_table.py [--tag jetson_refs] [--gpu Orin] [--csv out.csv]
"""

import argparse
import csv
import glob
import json
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
WLS = ["text", "img_small", "img_fhd"]

# (label, group, precision): group says what the engine adds on top of HF
BENCH = {"baseline": ("HF transformers (eager)", "baseline", "BF16"),
         "compile_static": ("HF + torch.compile (reduce-overhead)", "CUDA graphs, no custom kernels", "BF16"),
         "cudagraph": ("Our CUDA graph, HF kernels", "CUDA graphs, no custom kernels", "BF16"),
         "fused_gemv_pf_vfused": ("Ours: CUDA graph + custom kernels", "ours", "BF16"),
         "fused_w8_pf_vfused": ("Ours, INT8 decode", "ours (quantized)", "INT8"),
         "fused_w8all_pf_vfused": ("Ours, INT8 everywhere", "ours (quantized)", "INT8"),
         "fused_w4gptq_pf_vfused": ("Ours, INT4 GPTQ", "ours (quantized)", "INT4")}
QUANT = {"BF16": "BF16", "Q8_0": "INT8", "Q4_0": "INT4", "Q4_K_M": "INT4 (4-6 bit)"}


def latest(gpu, tag):
    runs = sorted(glob.glob(str(RAW / f"*_{gpu}_{tag}")))
    return Path(runs[-1]) if runs else None


def bench_rows(gpu, tag):
    d = latest(gpu, tag)
    if not d or not (d / "summary.csv").exists():
        return []
    rows = [r for r in csv.DictReader(open(d / "summary.csv")) if r["batch_size"] == "1"]
    out = []
    for v in dict.fromkeys(r["variant"] for r in rows):
        base = v.split("+")[0]
        if base not in BENCH:
            continue
        get = lambda wl, n, k: next((float(r[k]) for r in rows if r["variant"] == v and r["workload"] == wl
                                     and r["gen_len"] == str(n) and r[k] not in ("", "None")), None)
        ttft = {wl: (get(wl, 1, "wall_ms") or 0) + (get(wl, 1, "preprocess_ms") or 0) if get(wl, 1, "wall_ms") else None
                for wl in WLS}
        label, group, prec = BENCH[base]
        out.append(dict(engine=label, group=group, precision=prec, ttft=ttft, tpot=get("text", 128, "tpot_ms"),
                        j_tok=get("text", 128, "decode_j_per_tok"), mem=get("img_fhd", 1, "peak_mem_gb"), run=d.name))
    return out


def ref_rows(gpu, tag, engine, label, group):
    d = latest(gpu, tag)
    if not d or not (d / "runs.json").exists():
        return []
    rows = json.load(open(d / "runs.json"))["rows"]
    keys = sorted({r.get("quant", "BF16") for r in rows}, key=list(QUANT).index) if engine == "llama.cpp" else ["BF16"]
    out = []
    for q in keys:
        rs = [r for r in rows if r.get("quant", "BF16") == q]
        get = lambda wl, n: next((r for r in rs if r["workload"] == wl and r["gen"] == n), None)
        ttft = {wl: get(wl, 1)["wall_ms_median"] if get(wl, 1) else None for wl in WLS}
        a, b = get("text", 1), get("text", 128)
        tpot = (b["wall_ms_median"] - a["wall_ms_median"]) / 127 if a and b else None
        j = (b["energy_j_per_run"] - a["energy_j_per_run"]) / 127 if a and b and b.get("energy_j_per_run") else None
        out.append(dict(engine=f"{label} {q}" if engine == "llama.cpp" else label, group=group,
                        precision=QUANT.get(q, q), ttft=ttft, tpot=tpot, j_tok=j, mem=None, run=d.name))
    return out


def fmt(v, nd=1):
    return "–" if v is None else (f"{v:.{nd}f}" if v < 100 else f"{v:,.0f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="jetson_refs")
    p.add_argument("--gpu", default="Orin")
    p.add_argument("--csv")
    a = p.parse_args()
    t = a.tag
    rows = (bench_rows(a.gpu, f"{t}_hf") + bench_rows(a.gpu, f"{t}_compile") + bench_rows(a.gpu, f"{t}_graph")
            + ref_rows(a.gpu, f"{t}_vllm_eager", "vllm", "vLLM, CUDA graphs off", "baseline")
            + ref_rows(a.gpu, f"{t}_vllm", "vllm", "vLLM (CUDA graphs + its kernels)", "CUDA graphs + library kernels")
            + ref_rows(a.gpu, f"{t}_llamacpp", "llama.cpp", "llama.cpp", "CUDA graphs + library kernels")
            + bench_rows(a.gpu, f"{t}_ours"))
    hf = next((r["tpot"] for r in rows if r["engine"].startswith("HF transformers")), None)
    print("| Engine | Precision | Time per word (ms) | vs HF | First word text (ms) | First word 640×480 (ms) "
          "| First word 1080p (ms) | Energy per word (J) | Peak memory 1080p (GB) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        sp = f"{hf / r['tpot']:.2f}×" if hf and r["tpot"] else "–"
        print(f"| {r['engine']} | {r['precision']} | {fmt(r['tpot'], 2)} | {sp} | {fmt(r['ttft']['text'])} | "
              f"{fmt(r['ttft']['img_small'])} | {fmt(r['ttft']['img_fhd'])} | {fmt(r['j_tok'], 3)} | {fmt(r['mem'], 2)} |")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["engine", "group", "precision", "tpot_ms", "ttft_text_ms", "ttft_vga_ms", "ttft_1080p_ms",
                        "j_per_tok", "peak_mem_gb", "run"])
            for r in rows:
                w.writerow([r["engine"], r["group"], r["precision"], r["tpot"], r["ttft"]["text"],
                            r["ttft"]["img_small"], r["ttft"]["img_fhd"], r["j_tok"], r["mem"], r["run"]])


if __name__ == "__main__":
    main()
