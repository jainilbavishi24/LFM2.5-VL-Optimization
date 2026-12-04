"""Jetson Orin NX study: every figure and table of docs/jetson_results.md, from the committed result files.

    python benchmarks/jetson_report.py              # -> report/figures/jetson_*.png + markdown tables on stdout
    python benchmarks/jetson_report.py --write-doc  # ... and the tables into docs/jetson_results.md

Sources (latest run of each tag): scripts/jetson/refs.sh (engines), scripts/jetson/study.sh (ablation, sweeps,
batch, GEMV, quality), and the Nov 17 runs (power modes, Nsight). Missing runs are skipped, not invented.
"""

import csv
import glob
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, EVAL, OUT = ROOT / "results" / "raw", ROOT / "results" / "eval", ROOT / "report" / "figures"
sys.path.insert(0, str(ROOT / "benchmarks"))
os.environ.setdefault("JETSON_ABLATION_TAG", "jetson_study")
import ablation_table as AB  # noqa: E402
import refs_table as RT  # noqa: E402

INK, MUTED, GRID = "#1b2428", "#6b7a80", "#e6e5e0"
GREY, ACCENT, ACCENT2 = "#b8bfc2", "#eb6834", "#0f4c5c"
FLOOR = {"BF16": 22.9, "INT8": 11.5, "INT4": 5.9}  # LM weight bytes per word / 102 GB/s (BF16 2.34 GB)
WL_LABEL = {"text": "text only", "img_small": "640×480", "img_hd": "1280×720", "img_fhd": "1920×1080"}


def style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9d1d4")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x" if ax.get_xlabel() == "" and xlabel else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)


def latest(tag, base=RAW):
    runs = sorted(glob.glob(str(base / f"*_Orin_{tag}")))
    return Path(runs[-1]) if runs else None


def summary(tag):
    d = latest(tag)
    if not d or not (d / "summary.csv").exists():
        return []
    return list(csv.DictReader(open(d / "summary.csv")))


def val(rows, variant, wl, gen, field, bs=1):
    for r in rows:
        if r["variant"] == variant and r["workload"] == wl and int(r["gen_len"]) == gen and int(r["batch_size"]) == bs:
            try:
                v = float(r[field])
            except (TypeError, ValueError):
                return None
            return v + float(r["preprocess_ms"] or 0) if field == "ttft_ms" else v
    return None


def fmt(v, nd=1):
    return "–" if v is None else (f"{v:.{nd}f}" if abs(v) < 100 else f"{v:,.0f}")


# ----------------------------------------------------------------------------------------------- engines
def engines():
    t = "jetson_refs"
    rows = (RT.bench_rows("Orin", f"{t}_hf") + RT.bench_rows("Orin", f"{t}_compile") + RT.bench_rows("Orin", f"{t}_graph")
            + RT.ref_rows("Orin", f"{t}_vllm_eager", "vllm", "vLLM, CUDA graphs off", "baseline")
            + RT.ref_rows("Orin", f"{t}_vllm", "vllm", "vLLM", "CUDA graphs + library kernels")
            + RT.ref_rows("Orin", f"{t}_llamacpp", "llama.cpp", "llama.cpp", "CUDA graphs + library kernels")
            + RT.bench_rows("Orin", f"{t}_ours"))
    order = {"BF16": 0, "INT8": 1, "INT4": 2, "INT4 (4-6 bit)": 2}
    return sorted(rows, key=lambda r: (order.get(r["precision"], 3), -(r["tpot"] or 0)))


def short(name):
    return (name.replace("Ours: CUDA graph + custom kernels", "Ours (BF16)").replace("HF transformers (eager)", "HF transformers")
            .replace("HF + torch.compile (reduce-overhead)", "torch.compile").replace("Our CUDA graph, HF kernels",
                                                                                      "CUDA graph only (HF kernels)")
            .replace("Ours, ", "Ours ").replace("vLLM (CUDA graphs + its kernels)", "vLLM"))


def fig_engines(rows):
    rs = [r for r in rows if r["tpot"]]
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.34 * len(rs) + 1.4), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.15, 1]))
    y = list(range(len(rs)))[::-1]
    ours = [r["engine"].startswith("Ours") for r in rs]
    hf = next(r["tpot"] for r in rs if r["engine"].startswith("HF transformers"))
    ax = axes[0]
    ax.barh(y, [r["tpot"] for r in rs], color=[ACCENT if o else GREY for o in ours], height=0.68)
    for yi, r in zip(y, rs):
        ax.text(r["tpot"] + 0.4, yi, f"{r['tpot']:.1f} ms  ({hf / r['tpot']:.2f}×)", va="center", fontsize=7.5, color=INK)
    for p, f in FLOOR.items():
        ys = [yi for yi, r in zip(y, rs) if r["precision"].startswith(p)]
        if ys:
            ax.plot([f, f], [min(ys) - 0.42, max(ys) + 0.42], color=ACCENT2, linewidth=1.2, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{short(r['engine'])}  [{r['precision']}]" for r in rs], fontsize=8, color=INK)
    ax.set_xlim(0, max(r["tpot"] for r in rs) * 1.35)
    style(ax, "Time per output word (ms, lower is better)",
          "ms per word (text prompt, 128 words)\n- - -  memory floor of that weight format: 22.9 / 11.5 / 5.9 ms")
    ax = axes[1]
    for k, (wl, c) in enumerate((("img_small", "#7d8b91"), ("img_fhd", INK))):
        v = [r["ttft"][wl] or 0 for r in rs]
        ax.barh([yi + (0.18 if k == 0 else -0.18) for yi in y], v, height=0.34, color=c, label=WL_LABEL[wl])
        for yi, x in zip(y, v):
            if x:
                ax.text(x + 30, yi + (0.18 if k == 0 else -0.18), f"{x:,.0f}", va="center", fontsize=6.5, color=MUTED)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.set_xlim(0, max(r["ttft"]["img_fhd"] or 0 for r in rs) * 1.18)
    style(ax, "Time to first word incl. image preprocessing (ms)", "ms")
    fig.suptitle("Jetson Orin NX 16GB (40 W): every engine, same inputs, batch 1", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "jetson_engines.png", dpi=170)
    plt.close(fig)


def fig_energy(rows):
    rs = [r for r in rows if r["j_tok"]]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(rs) + 1.2))
    y = list(range(len(rs)))[::-1]
    ax.barh(y, [r["j_tok"] for r in rs], color=[ACCENT if r["engine"].startswith("Ours") else GREY for r in rs], height=0.66)
    for yi, r in zip(y, rs):
        ax.text(r["j_tok"] + 0.01, yi, f"{r['j_tok']:.3f} J", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{short(r['engine'])}  [{r['precision']}]" for r in rs], fontsize=8, color=INK)
    ax.set_xlim(0, max(r["j_tok"] for r in rs) * 1.2)
    style(ax, "Energy per output word, whole module (INA3221 VDD_IN), J", "J per word")
    fig.tight_layout()
    fig.savefig(OUT / "jetson_energy.png", dpi=170)
    plt.close(fig)


def table_engines(rows):
    hf = next((r["tpot"] for r in rows if r["engine"].startswith("HF transformers")), None)
    out = ["| Engine | Weights | Time per word (ms) | vs HF | First word, text (ms) | First word, 640×480 (ms) "
           "| First word, 1080p (ms) | Energy per word (J) | Peak memory, 1080p (GB) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sp = f"{hf / r['tpot']:.2f}×" if hf and r["tpot"] else "–"
        out.append(f"| {short(r['engine'])} | {r['precision']} | {fmt(r['tpot'], 2)} | {sp} | {fmt(r['ttft']['text'])} | "
                   f"{fmt(r['ttft']['img_small'])} | {fmt(r['ttft']['img_fhd'])} | {fmt(r['j_tok'], 3)} | {fmt(r['mem'], 2)} |")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------- ablation
def ablation():
    g = "Jetson Orin NX (40 W)"
    gpu, runs = AB.GPUS[g]
    rows = []
    for step, run in zip(AB.STEPS, runs):
        if not run:
            continue
        v = {k: AB.value(gpu, run[0], run[1], wl, gen, f) for k, wl, gen, f in (
            ("tpot", "text", 128, "tpot_ms"), ("text", "text", 1, "ttft_ms"), ("vga", "img_small", 1, "ttft_ms"),
            ("fhd", "img_fhd", 1, "ttft_ms"), ("j", "text", 128, "decode_j_per_tok"), ("mem", "img_fhd", 1, "peak_mem_gb"))}
        if v["tpot"] is not None:
            rows.append((step, v))
    return rows


def table_ablation(rows):
    if not rows:
        return "(no ablation run)"
    b = rows[0][1]
    out = ["| Step (each adds one optimization) | Time per word (ms) | vs HF | First word text (ms) | First word 640×480 (ms) "
           "| First word 1080p (ms) | Energy per word (J) | Peak memory (GB) |", "|---|---|---|---|---|---|---|---|"]
    for step, v in rows:
        out.append(f"| {step} | {fmt(v['tpot'], 2)} | {b['tpot'] / v['tpot']:.2f}× | {fmt(v['text'])} | {fmt(v['vga'])} | "
                   f"{fmt(v['fhd'])} | {fmt(v['j'], 3)} | {fmt(v['mem'], 2)} |")
    return "\n".join(out)


def fig_ablation(rows):
    if not rows:
        return
    labels = [s.replace("HF transformers (baseline)", "HF transformers").replace(" (full BF16 stack)", "")
              .replace("+ O2–O4 fused kernels (cuBLAS GEMV)", "+ fused kernels").replace("+ our GEMV (O2d epilogues)",
                                                                                         "+ our GEMV")
              .replace("+ O1 static decode + CUDA graph", "+ CUDA graph").replace("+ O3b fused LM prefill",
                                                                                 "+ fused prefill")
              .replace("+ O7d fused vision encoder", "+ fused vision").replace("+ P1 GPU preprocessing",
                                                                              "+ GPU preprocessing")
              .replace("+ vision-encoder CUDA graph", "+ vision graph") for s, _ in rows]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.7))
    x = list(range(len(rows)))
    for ax, key, title, unit, nd in ((axes[0], "tpot", "Time per word", "ms", 1),
                                     (axes[1], "j", "Energy per word", "J, whole module", 3),
                                     (axes[2], "vga", "First word, 640×480", "ms", 1),
                                     (axes[3], "fhd", "First word, 1920×1080", "ms", 1)):
        v = [r[key] or 0 for _, r in rows]
        ax.bar(x, v, color=[GREY] + [ACCENT2] * (len(v) - 1), width=0.7)
        for xi, y in zip(x, v):
            ax.text(xi, y, fmt(y, nd), ha="center", va="bottom", fontsize=6.3, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7, color=INK)
        style(ax, title + f" ({unit})")
    fig.suptitle("Ablation on the Jetson (40 W): one optimization added per bar, all BF16, same weights", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "jetson_ablation.png", dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- sweeps
SW = {"baseline": ("HF transformers", GREY), "cudagraph": ("CUDA graph only", "#7d8b91"),
      "fused_gemv_pf_vfused": ("Ours BF16", ACCENT), "fused_w4gptq_pf_vfused": ("Ours INT4 GPTQ", ACCENT2),
      "fused_w8all_pf_vfused": ("Ours INT8 everywhere", "#7a5ac8"), "fused_w8_pf_vfused": ("Ours INT8", "#1b9e70")}


def sweeps():
    ln = summary("jetson_study_len")
    img = summary("jetson_study_img_hf") + summary("jetson_study_img_ours")
    bat = summary("jetson_study_batch")
    return ln, img, bat


def fig_sweeps(ln, img, bat):
    if not (ln or img or bat):
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    ax = axes[0]
    for v in ("baseline", "fused_gemv_pf_vfused", "fused_w4gptq_pf_vfused"):
        pts = [(n, val(ln, v, "text", n, "tpot_ms")) for n in (32, 128, 512)]
        pts = [(n, t) for n, t in pts if t]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=SW[v][1], label=SW[v][0])
            for n, t in pts:
                ax.text(n, t + 0.8, f"{t:.1f}", fontsize=6.5, color=INK, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 128, 512])
    ax.set_xticklabels(["32", "128", "512"])
    ax.legend(fontsize=7, frameon=False)
    style(ax, "Time per word vs answer length (ms)", "words generated")
    ax = axes[1]
    wls = ["text", "img_small", "img_hd", "img_fhd"]
    for v in ("baseline", "cudagraph", "fused_gemv_pf_vfused", "fused_w8all_pf_vfused"):
        pts = [(i, val(img, v, wl, 1, "ttft_ms")) for i, wl in enumerate(wls)]
        pts = [p for p in pts if p[1]]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=SW[v][1], label=SW[v][0])
    ax.set_xticks(range(len(wls)))
    ax.set_xticklabels([WL_LABEL[w] for w in wls], fontsize=7.5)
    ax.legend(fontsize=7, frameon=False)
    style(ax, "First word vs image size (ms)")
    ax = axes[2]
    for v in ("baseline", "fused_gemv_pf_vfused", "fused_w8_pf_vfused"):
        pts = [(b, val(bat, v, "text", 128, "decode_tok_s", b)) for b in (1, 2, 4, 8)]
        pts = [p for p in pts if p[1]]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=SW[v][1], label=SW[v][0])
            ax.text(pts[-1][0], pts[-1][1], f" {pts[-1][1]:.0f}", fontsize=6.5, color=INK, va="center")
    ax.set_xticks([1, 2, 4, 8])
    ax.legend(fontsize=7, frameon=False)
    style(ax, "Throughput vs batch size (words / s)", "requests at once")
    fig.suptitle("Jetson (40 W): answer length, image size, batch size", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "jetson_sweeps.png", dpi=170)
    plt.close(fig)


def table_sweeps(ln, img, bat):
    out = ["**Time per word vs answer length** (text prompt, ms)", "",
           "| Engine | 32 words | 128 words | 512 words |", "|---|---|---|---|"]
    for v in ("baseline", "fused_gemv_pf_vfused", "fused_w4gptq_pf_vfused"):
        out.append(f"| {SW[v][0]} | " + " | ".join(fmt(val(ln, v, "text", n, "tpot_ms"), 2) for n in (32, 128, 512)) + " |")
    out += ["", "**First word vs image size** (incl. preprocessing, ms)", "",
            "| Engine | " + " | ".join(WL_LABEL[w] for w in ("text", "img_small", "img_hd", "img_fhd")) + " |", "|---|---|---|---|---|"]
    for v in ("baseline", "cudagraph", "fused_gemv_pf_vfused", "fused_w8all_pf_vfused"):
        out.append(f"| {SW[v][0]} | " + " | ".join(fmt(val(img, v, w, 1, "ttft_ms")) for w in ("text", "img_small", "img_hd", "img_fhd")) + " |")
    out += ["", "**Batch size** (text prompt, 128 words each; time per step in ms / words per second)", "",
            "| Engine | batch 1 | batch 2 | batch 4 | batch 8 |", "|---|---|---|---|---|"]
    for v in ("baseline", "fused_gemv_pf_vfused", "fused_w8_pf_vfused"):
        cells = []
        for b in (1, 2, 4, 8):
            t, s = val(bat, v, "text", 128, "tpot_ms", b), val(bat, v, "text", 128, "decode_tok_s", b)
            cells.append("–" if t is None else f"{t:.1f} / {s:.0f}")
        out.append(f"| {SW[v][0]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------- GEMV
def gemv():
    files = sorted(RAW.glob("*_Orin_jetson_study_gemv.txt"))
    if not files:
        return []
    rows = []
    pat = re.compile(r"^(\S[\w /|]+?)\s+(\d+)x(\d+)\s+\|\s*([\d.]+)us\s+([\d.]+)TB/s\s*\|\s*([\d.]+)us\s+([\d.]+)TB/s\s*\|"
                     r"\s*([\d.]+)us.*?int4\s+([\d.]+)us", re.M)
    for m in pat.finditer(files[-1].read_text()):
        name, n, k = m.group(1).strip(), int(m.group(2)), int(m.group(3))
        cub, ours, i8, i4 = (float(m.group(i)) for i in (4, 6, 8, 9))
        rows.append(dict(name=name, n=n, k=k, cub=cub, ours=ours, i8=i8, i4=i4))
    return rows


def table_gemv(rows):
    if not rows:
        return "(no GEMV run)"
    out = ["| Matrix (N × K) | cuBLAS BF16 (µs) | ours BF16 (µs) | ours INT8 (µs) | ours INT4 (µs) | BF16 GB/s (ours) "
           "| INT8 GB/s | INT4 GB/s |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        nb = r["n"] * r["k"]
        out.append(f"| {r['name'].replace('|', chr(92) + '|')} ({r['n']} × {r['k']}) | {r['cub']:.0f} | {r['ours']:.0f} | {r['i8']:.0f} | {r['i4']:.0f} | "
                   f"{2 * nb / r['ours'] / 1e3:.0f} | {nb / r['i8'] / 1e3:.0f} | {0.5 * nb / r['i4'] / 1e3:.0f} |")
    tot = {k: sum(r[k] for r in rows) for k in ("cub", "ours", "i8", "i4")}
    out.append(f"| sum of one of each | {tot['cub']:.0f} | {tot['ours']:.0f} | {tot['i8']:.0f} | {tot['i4']:.0f} | | | |")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------- quality
QV = [("baseline", "HF transformers", "BF16"), ("fused_gemv_pf_vfused+gpuprep", "Ours BF16", "BF16"),
      ("fused_w8_pf_vfused+gpuprep", "Ours INT8 decode", "INT8"), ("fused_w8all_pf_vfused+gpuprep", "Ours INT8 everywhere", "INT8"),
      ("fused_w4gptq_pf_vfused+gpuprep", "Ours INT4 GPTQ", "INT4"), ("llamacpp_Q8_0", "llama.cpp Q8_0", "INT8"),
      ("llamacpp_Q4_0", "llama.cpp Q4_0", "INT4"), ("llamacpp_Q4_K_M", "llama.cpp Q4_K_M", "INT4 (4-6 bit)")]
BENCH = ["mmstar", "pope", "ocrbench", "chartqa", "textvqa"]


def quality():
    runs = [Path(p) for p in sorted(glob.glob(str(EVAL / "*_Orin_*subset*")))]
    if not runs:
        return None, ""
    scores = {}
    for d in runs:
        f = d / "summary.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                s = json.loads(line)
                scores[(s["variant"], s["bench"])] = s
    cmp_md = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "eval_compare.py"), *map(str, runs), "--md"],
                            capture_output=True, text=True).stdout
    return scores, cmp_md


def pvals(cmp_md):
    p = {}
    for line in cmp_md.splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) >= 9 and c[0] not in ("variant", "---"):
            try:
                p[(c[0], c[1])] = (float(c[4]), float(c[8]), c[5])
            except ValueError:
                pass
    return p


def table_quality(scores, cmp_md):
    if not scores:
        return "(no quality runs)"
    p = pvals(cmp_md)
    out = ["| Engine | Weights | MMStar | POPE | OCRBench | ChartQA | TextVQA | Mean | Δ vs HF (pts) | Smallest McNemar p |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    base = [scores.get(("baseline", b), {}).get("score") for b in BENCH]
    for v, label, prec in QV:
        sc = [scores.get((v, b), {}).get("score") for b in BENCH]
        if not any(sc):
            continue
        mean = statistics.mean(s for s in sc if s is not None) * 100
        bmean = statistics.mean(s for s in base if s is not None) * 100
        ps = [p[(v, b)][1] for b in BENCH if (v, b) in p]
        out.append(f"| {label} | {prec} | " + " | ".join(fmt(s * 100 if s is not None else None, 1) for s in sc)
                   + f" | {mean:.1f} | {mean - bmean:+.1f} | " + (f"{min(ps):.3f}" if ps and v != "baseline" else "–") + " |")
    return "\n".join(out)


def write_doc(blocks, path=ROOT / "docs" / "jetson_results.md"):
    """Replace every <!-- auto:NAME --> ... <!-- /auto:NAME --> block of the results document with fresh tables."""
    s = path.read_text()
    for name, md in blocks.items():
        s, n = re.subn(rf"(<!-- auto:{name} -->\n).*?(<!-- /auto:{name} -->)",
                       lambda m: m.group(1) + md.strip() + "\n" + m.group(2), s, flags=re.S)
        if not n:
            print(f"[report] no block auto:{name} in {path.name}")
    path.write_text(s)
    print(f"[report] tables written into {path}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = engines()
    fig_engines(rows)
    fig_energy(rows)
    ab = ablation()
    fig_ablation(ab)
    ln, img, bat = sweeps()
    fig_sweeps(ln, img, bat)
    scores, cmp_md = quality()
    blocks = dict(engines=table_engines(rows), ablation=table_ablation(ab), sweeps=table_sweeps(ln, img, bat),
                  gemv=table_gemv(gemv()), quality=table_quality(scores, cmp_md), quality_pairs=cmp_md.strip())
    if "--write-doc" in sys.argv:
        write_doc(blocks)
    else:
        print("\n\n".join(f"## {k}\n\n{v}" for k, v in blocks.items()))


if __name__ == "__main__":
    main()
