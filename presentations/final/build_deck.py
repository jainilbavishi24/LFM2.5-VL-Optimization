"""Final evaluation deck (10 slides, course template): recap, literature & novelty, method & results (5), demo,
takeaways. Same look as the Eval 1 / Eval 2 decks. Numbers are read from the committed result files.

    python3 presentations/final/build_deck.py      # -> presentations/final/PAA_Final_LFM2.5-VL_Edge.pptx
"""

import csv
import glob
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
OUT = Path(__file__).resolve().parent / "PAA_Final_LFM2.5-VL_Edge.pptx"
sys.path.insert(0, str(ROOT / "benchmarks"))

INK, TEAL, ORANGE, BLUE, GOLD, GRAY, GREEN = "1B2428", "0F4C5C", "EB6834", "2A78D6", "C98A1B", "5C6B73", "1B9E70"
TINT, WHITE, PURPLE, MUTED = "EDF3F4", "FFFFFF", "7A5AC8", "6B7A80"
HEAD, BODY = "Cambria", "Calibri"
FOOT = "Optimizing a VLM for Edge Devices · CS3.406 Final Evaluation"


def rgb(h):
    return RGBColor.from_string(h)


# ----------------------------------------------------------------------------------------------- drawing helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
N = [0]


def bullet(p, color=ORANGE):
    """Real bullet on a paragraph (hanging indent, colored dot)."""
    from pptx.oxml.ns import qn
    from lxml import etree
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.22)))
    pPr.set("indent", str(-Inches(0.22)))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def text(sl, x, y, w, h, s, size=13, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, bullets=False):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = line if isinstance(line, list) else [(line, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", italic)
            r.font.name = o.get("font", font)
            r.font.color.rgb = rgb(o.get("color", color))
        p.space_after = Pt(6 if bullets else 4)
        if bullets:
            bullet(p)
    return tb


def box(sl, x, y, w, h, fill=TINT, line=None, rounded=True):
    shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                              Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def slide(eyebrow, title, dark=False):
    sl = prs.slides.add_slide(BLANK)
    N[0] += 1
    if dark:
        bg = sl.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(INK)
    text(sl, 0.6, 0.32, 12.1, 0.32, eyebrow.upper(), size=12, bold=True, color=ORANGE)
    text(sl, 0.6, 0.62, 12.1, 0.75, title, size=32, bold=True, font=HEAD, color=WHITE if dark else TEAL)
    if not dark:
        text(sl, 0.6, 7.05, 8, 0.3, FOOT, size=10, color=MUTED)
        text(sl, 12.2, 7.05, 0.55, 0.3, str(N[0]), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    return sl


def stat(sl, x, y, w, big, label, color=ORANGE, sub=None, dark=False):
    text(sl, x, y, w, 0.65, big, size=30, bold=True, font=HEAD, color=color)
    text(sl, x, y + 0.68, w, 0.6, [label] + ([sub] if sub else []), size=12, color=WHITE if dark else INK)


def table(sl, x, y, w, rows, widths, size=12, height=0.36, bold_first_col=False, highlight_col=None):
    t = sl.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(height * len(rows))).table
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(height)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(TEAL if i == 0 else (TINT if (highlight_col == j) else WHITE))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.name = BODY
            r.font.bold = i == 0 or (bold_first_col and j == 0)
            r.font.color.rgb = rgb(WHITE if i == 0 else INK)
    return t


def bars(sl, x, y, w, h, cats, series, colors, title=None, fmt='0.0', point_colors=None, legend=False, size=11):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
        ch.legend.font.name = BODY
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        tp = ch.chart_title.text_frame.paragraphs[0]
        tp.runs[0].font.size = Pt(12)
        tp.runs[0].font.bold = True
        tp.runs[0].font.name = BODY
        tp.runs[0].font.color.rgb = rgb(INK)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E3E8EA")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    va.tick_labels.font.color.rgb = rgb(MUTED)
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.name = BODY
    ca.tick_labels.font.color.rgb = rgb(INK)
    ca.format.line.color.rgb = rgb("C9D1D4")
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.overlap = -10
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(c)
        s.data_labels.show_value = True
        s.data_labels.number_format = fmt
        s.data_labels.number_format_is_linked = False
        s.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        s.data_labels.font.size = Pt(size)
        s.data_labels.font.name = BODY
        s.data_labels.font.color.rgb = rgb(INK)
    if point_colors:
        for i, c in enumerate(point_colors):
            pt = plot.series[0].points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
    return ch


def notes(sl, s):
    sl.notes_slide.notes_text_frame.text = s


def fmt_ms(v):
    return "–" if v is None else (f"{v:.1f}" if v < 100 else f"{v:.0f}")



def demo_summary(run=None):
    """Geometric-mean speed-up and energy share vs HF over the Jetson demo cases (demo/video_jetson.json)."""
    import math
    cfg = json.loads((ROOT / "demo" / "video_jetson.json").read_text())
    tr = json.loads((ROOT / (run or cfg["run"]) / "traces.json").read_text())
    by = {(x["variant"], x["key"]): x for x in tr}
    out = {}
    for v in ("fused_gemv_pf_vfused+gpuprep", "fused_w8all_pf_vfused+gpuprep"):
        sp = [by[("baseline", k)]["wall_ms_median"] / by[(v, k)]["wall_ms_median"] for k in cfg["cases"]]
        en = [by[(v, k)]["energy_j_per_answer"] / by[("baseline", k)]["energy_j_per_answer"] for k in cfg["cases"]]
        out[v] = (math.exp(sum(map(math.log, sp)) / len(sp)), 100 * math.exp(sum(map(math.log, en)) / len(en)))  # as the video
    return out



def ms(v):
    return "–" if v is None else (f"{v:.2f} ms" if v < 10 else f"{v:.1f} ms" if v < 100 else f"{v:,.0f} ms")


def arrow(sl, x, y, w=0.35, h=0.4, color="C9D1D4"):
    a = sl.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = rgb(color)
    a.line.fill.background()
    return a


def card(sl, x, y, w, h, big, label, color=TEAL, sub=None, big_size=28, fill=TINT):
    box(sl, x, y, w, h, fill=fill)
    text(sl, x + 0.2, y + 0.15, w - 0.4, 0.6, big, size=big_size, bold=True, font=HEAD, color=color)
    text(sl, x + 0.2, y + 0.15 + big_size / 72 + 0.12, w - 0.4, h - 0.9,
         [[(label, {"bold": True})]] + ([[(sub, {"size": 11, "color": GRAY})]] if sub else []), size=13)


def footnote(sl, s, y=6.55):
    text(sl, 0.6, y, 12.1, 0.45, s, size=10.5, color=GRAY, italic=True)




# ----------------------------------------------------------------------------------------------- numbers
import os  # noqa: E402

os.environ.setdefault("JETSON_ABLATION_TAG", "jetson_study")
import ablation_table as AB  # noqa: E402
import jetson_report as JR  # noqa: E402

ENG = JR.engines()


def eng(prefix, prec=None):
    for r in ENG:
        if JR.short(r["engine"]).startswith(prefix) and (prec is None or r["precision"] == prec):
            return r
    return None


HFJ, GRJ, OURJ = eng("HF transformers"), eng("CUDA graph only"), eng("Ours (BF16)")
W8J, W8AJ, W4J = eng("Ours INT8 decode"), eng("Ours INT8 everywhere"), eng("Ours INT4")
COMPJ, VLLMJ, VLLME = eng("torch.compile"), eng("vLLM", "BF16"), eng("vLLM, CUDA graphs off")
LBF, LQ8, LQ4, LQ4K = eng("llama.cpp BF16"), eng("llama.cpp Q8_0"), eng("llama.cpp Q4_0"), eng("llama.cpp Q4_K_M")
ABJ = JR.ablation()
SCORES, CMP = JR.quality()


def qdelta(variant):
    b = [SCORES.get(("baseline", k), {}).get("score") for k in JR.BENCH]
    v = [SCORES.get((variant, k), {}).get("score") for k in JR.BENCH]
    if not all(x is not None for x in b + v):
        return None
    return 100 * (sum(v) - sum(b)) / len(b)


def ab(gname, i, wl="text", gen=128, field="tpot_ms"):
    gpu, runs = AB.GPUS[gname]
    r = runs[i]
    return AB.value(gpu, r[0], r[1], wl, gen, field) if r else None


DEMO = demo_summary("results/demo/20261117-114427_Orin_jetson_maxn_demo")
hf, ours = HFJ["tpot"], OURJ["tpot"]

# ----------------------------------------------------------------------------------------------- 1 title
sl = prs.slides.add_slide(BLANK)
N[0] += 1
sl.background.fill.solid()
sl.background.fill.fore_color.rgb = rgb(INK)
text(sl, 0.6, 0.55, 12, 0.3, "CS3.406 PROGRAMMING AI ACCELERATORS · FINAL EVALUATION", size=12, bold=True, color=ORANGE)
text(sl, 0.6, 1.1, 8.9, 1.4, ["Optimizing a Vision-Language Model", "for Edge Devices"], size=32, bold=True, font=HEAD,
     color=WHITE)
text(sl, 0.6, 2.75, 8.9, 0.5, "LiquidAI LFM2.5-VL-1.6B, from datacenter GPUs to a Jetson Orin NX", size=18, color="C9D6DA")
text(sl, 0.6, 3.75, 8.4, 1.0, [[("What we achieved: ", {"bold": True, "color": ORANGE}),
                                 ("faster, leaner inference with the same answers, measured against every major engine "
                                  "on the edge board.", {"color": "E6EEF0"})]], size=16)
for i, (n, r) in enumerate([("Jainil Bavishi", "2023102045"), ("Gautam Gandhi", "2023102059"),
                            ("Bibek Singh Dhody", "2023101054")]):
    text(sl, 0.6 + 3.0 * i, 5.55, 2.8, 0.6, [[(n, {"bold": True, "color": WHITE})], [(r, {"size": 11, "color": "9FB1B7"})]],
         size=14)
text(sl, 0.6, 6.6, 9, 0.35, [[("Repository ", {"bold": True, "color": ORANGE}),
                              ("github.com/jainilbavishi24/LFM2.5-VL-Optimization", {"color": "C9D6DA"})]], size=12)
for i, (big, lab) in enumerate([("1.5–2.7×", "faster per word, same weights, 5 GPUs"),
                                (f"{hf / W4J['tpot']:.1f}×", "on the Jetson with 4-bit GPTQ weights"),
                                ("≤ 0.3 pts", "accuracy change, 19,000 questions")]):
    box(sl, 9.75, 1.15 + 1.45 * i, 3.0, 1.25, fill="24323A")
    text(sl, 9.95, 1.25 + 1.45 * i, 2.7, 0.6, big, size=30, bold=True, font=HEAD, color=ORANGE)
    text(sl, 9.95, 1.85 + 1.45 * i, 2.7, 0.45, lab, size=12, color="E6EEF0")
notes(sl, "We optimized LiquidAI's LFM2.5-VL-1.6B vision-language model for edge devices. This final talk is about what "
          "we achieved and what we learned. The three numbers: 1.5 to 2.7 times faster per word on five GPUs with the "
          "original weights, about four times on the Jetson with 4-bit weights, and accuracy within 0.3 points.")

# ----------------------------------------------------------------------------------------------- 2 recap
sl = slide("Recap", "Problem, Evaluation 1, Evaluation 2")
cols = [("Problem & goal", TEAL, ["batch-1 VLM inference, as on an edge device",
                                  "goal: lower time to first word, time per word, energy, memory",
                                  "constraint: same answers (proven on benchmarks)"]),
        ("Eval 1: baseline", BLUE, ["HF transformers on an RTX PRO 5000 Blackwell",
                                    "3.83 ms per word against a 1.9 ms memory floor",
                                    "703 kernel launches per word, GPU idle 55 %",
                                    "first word: CPU preprocessing + padded vision"]),
        ("Eval 2: prototype", GREEN, ["CUDA graph + fused kernels + our GEMV",
                                      "1.5–2.7× per word on 5 GPUs, lossless",
                                      "no significant change on 19,000 questions",
                                      "Jetson: 1.6× BF16, INT4 GPTQ 3.9×"]),
        ("Since Eval 2", ORANGE, ["vLLM, torch.compile, llama.cpp on the Jetson",
                                  "CUDA-graphs-only baseline vs our kernels",
                                  "full ablation, sweeps, quality vs llama.cpp",
                                  "memory bug found and fixed: 4.7 → 3.4 GB"])]
for i, (h, c, lines) in enumerate(cols):
    x = 0.6 + i * 3.05
    box(sl, x, 1.6, 2.85, 0.55, fill=c)
    text(sl, x + 0.15, 1.6, 2.6, 0.55, h, size=15, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    box(sl, x, 2.25, 2.85, 3.9)
    text(sl, x + 0.18, 2.45, 2.5, 3.6, lines, size=13, bullets=True)
footnote(sl, "Model: SigLIP2 vision encoder (400 M, 27 layers) + LFM2 language model (1.2 B: 10 gated short-conv + 6 "
             "attention layers). BF16 weights: 3.2 GB.", y=6.35)
notes(sl, "The problem: at batch 1, as on an edge device, the standard Hugging Face code is slow. At Eval 1 we showed "
          "why: each word costs twice the memory floor, because the GPU waits for 703 kernel launches. At Eval 2 we "
          "showed a working prototype, 1.5 to 2.7 times faster on five GPUs with unchanged answers. Since then we added "
          "every major engine as a baseline on the Jetson, including a CUDA-graphs-only baseline, ran a full ablation "
          "and quality study on the board, and found and fixed a memory bug in our own runtime.")

# ----------------------------------------------------------------------------------------------- 3 literature
sl = slide("Related work & novelty", "What Exists, and What We Add")
rows = [["Area", "Prior work", "What we add"],
        ["Launch overhead at batch 1", "CUDA Graphs; vLLM [Kwon '23], TensorRT-LLM, torch.compile",
         "static decode loop as one graph + kernels specific to LFM2's hybrid layers"],
        ["Fused kernels", "FlashAttention [Dao '22, '23], Flash-Decoding; RMSNorm / RoPE fusion",
         "fused gated short conv (B·x → conv → C·y), qk-norm + RoPE + KV write, GEMV epilogues"],
        ["Low-bit weights", "LLM.int8 [Dettmers '22], SmoothQuant [Xiao '23], GPTQ [Frantar '23], AWQ [Lin '24], "
                            "llama.cpp", "own INT8 / INT4 GEMV + W8A8 GEMM; GPTQ without retraining"],
        ["Edge VLMs", "llama.cpp, MLC-LLM, Jetson AI Lab; SigLIP2 [Tschannen '25], LFM2 [Liquid AI '25]",
         "whole pipeline incl. bit-exact GPU preprocessing and padding-free vision, on a Jetson"]]
table(sl, 0.6, 1.5, 12.1, rows, [2.6, 4.7, 4.8], size=12, height=0.68, bold_first_col=True, highlight_col=2)
box(sl, 0.6, 5.05, 12.1, 1.2, fill="FDF0EA")
text(sl, 0.85, 5.15, 11.6, 1.05, [
    [("Novelty: ", {"bold": True, "color": ORANGE}),
     ("no framework fuses LFM2's gated short convolution; we measured that the same INT4 kernel is memory-bound on "
      "big GPUs but compute-bound on the Orin's 8 SMs, and fixed it exactly; every claim is checked by paired tests on "
      "19,000 benchmark questions, on 5 GPUs, with module energy on the edge.", {})]], size=14)
notes(sl, "Related work. Launch overhead is usually removed with CUDA graphs, as in vLLM, TensorRT-LLM and torch.compile. "
          "Attention is fused by FlashAttention and Flash-Decoding. Low-bit weights come from LLM.int8, SmoothQuant, "
          "GPTQ and AWQ, and llama.cpp brings them to edge devices. What we add: kernels specific to LFM2's hybrid "
          "architecture, including a fused gated short convolution that no framework has; the whole vision-language "
          "pipeline, including bit-exact GPU preprocessing and a padding-free vision encoder; an edge-specific finding, "
          "that the INT4 kernel becomes compute-bound on the Orin, with an exact fix; and a rigorous evaluation on five "
          "GPUs with paired statistical tests.")

# ----------------------------------------------------------------------------------------------- 4 method
sl = slide("Method", "One Fix per Measured Bottleneck")
stages = [("1  Image prep", "CPU resize + normalize, 25–63 ms", "2 CUDA kernels, bit-exact with HF", "→ 3.9 ms"),
          ("2  Vision encoder", "padded attention, 24 % occupancy", "padding-free flash attention, fused LN / GELU",
           "77 → 54 ms"),
          ("3  Read the prompt", "eager PyTorch, many small kernels", "fused prefill into the decode buffers",
           "37 → 31 ms"),
          ("4  Write each word", "703 launches, GPU idle 55 %", "CUDA graph + 13 fused kernels + our GEMV",
           "3.83 → 2.07 ms")]
w, gap = 2.75, 0.37
for i, (name, prob, fix, res) in enumerate(stages):
    x = 0.6 + i * (w + gap)
    box(sl, x, 1.55, w, 0.55, fill=TEAL)
    text(sl, x + 0.15, 1.55, w - 0.3, 0.55, name, size=15, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    box(sl, x, 2.2, w, 2.95)
    text(sl, x + 0.18, 2.32, w - 0.36, 0.3, "PROBLEM", size=10, bold=True, color=MUTED)
    text(sl, x + 0.18, 2.6, w - 0.36, 0.7, prob, size=13)
    text(sl, x + 0.18, 3.3, w - 0.36, 0.3, "OUR FIX", size=10, bold=True, color=MUTED)
    text(sl, x + 0.18, 3.58, w - 0.36, 0.8, fix, size=13, bold=True, color=TEAL)
    text(sl, x + 0.18, 4.45, w - 0.36, 0.55, res, size=21, bold=True, font=HEAD, color=ORANGE)
    if i < 3:
        arrow(sl, x + w + 0.03, 1.63, 0.31, 0.38)
box(sl, 0.6, 5.35, 12.1, 0.95, fill="F4F6F7")
text(sl, 0.85, 5.43, 11.6, 0.8, [
    [("Lossless BF16: ", {"bold": True, "color": TEAL}),
     ("109 kernel unit tests, token-by-token checks vs HF.   ", {}),
     ("Extension (changes weights): ", {"bold": True, "color": GOLD}),
     ("INT8 GEMV, INT8 everywhere (W8A8 tensor-core GEMM, 2.1 GB), INT4 GPTQ (no retraining).", {})]], size=13)
footnote(sl, "Results above: RTX PRO 5000 Blackwell, 1080p image (stages 1–3), text prompt (stage 4).", y=6.5)
notes(sl, "Our method: measure, then one targeted fix per bottleneck along the pipeline. Image preprocessing moves from "
          "the CPU to two CUDA kernels that give bit-identical results. The vision encoder skips the padding in its "
          "attention. The prompt runs through our fused kernels. And each word is one CUDA graph replay of 13 fused "
          "kernels and our own matrix-vector kernel. All of this is lossless BF16. Quantization is a separate "
          "extension because it changes the weights: INT8, INT8 everywhere, and INT4 with GPTQ.")

# ----------------------------------------------------------------------------------------------- 5 five GPUs
sl = slide("Results 1 · lossless BF16", "Faster on Five GPUs, Near Each Memory Floor")
gpus = ["RTX PRO 5000\nBlackwell", "L40S\n(Ada)", "T4\n(Turing)", "DGX Spark\n(GB10)", "Jetson\nOrin NX"]
hfv = [3.70, 8.98, 21.6, 15.2, hf]
ov = [2.07, 3.29, 9.03, 9.88, ours]
bars(sl, 0.5, 1.4, 7.9, 4.85, gpus, [("HF transformers", hfv), ("ours (BF16)", ov)], [BLUE, ORANGE],
     title="Time per output word (ms, lower is better)", legend=True, size=12)
rows = [["GPU", "Speed-up", "vs floor"]]
for g, a, b, fl in zip(["Blackwell", "L40S", "T4", "DGX Spark", "Jetson"], hfv, ov, [1.9, 2.7, 7.3, 8.6, 22.9]):
    rows.append([g, f"{a / b:.1f}×", f"{b / fl:.2f}×"])
table(sl, 8.75, 1.5, 3.95, rows, [1.5, 1.2, 1.25], size=13, height=0.44, highlight_col=1)
rows = [["First word, 1080p", "HF", "ours"], ["Blackwell", "164 ms", "90 ms"], ["L40S", "146 ms", "93 ms"],
        ["Jetson", f"{HFJ['ttft']['img_fhd']:,.0f} ms", f"{OURJ['ttft']['img_fhd']:,.0f} ms"]]
table(sl, 8.75, 4.35, 3.95, rows, [1.75, 1.1, 1.1], size=12, height=0.4)
footnote(sl, "Batch 1, text prompt, 128 words. Floor = weight bytes per word ÷ memory bandwidth. First word includes "
             "image preprocessing. Jetson: 40 W mode.", y=6.45)
notes(sl, "Lossless results. The same code on five GPUs, from the datacenter Blackwell to the Jetson. Per word we are "
          "1.5 to 2.7 times faster, and on every GPU within 1.09 to 1.24 times of the memory floor, the time needed "
          "just to read the weights once. Hugging Face's time follows each machine's CPU; ours follows the GPU's "
          "memory bandwidth. The first word with a full-HD photo is 1.3 to 1.8 times faster.")

# ----------------------------------------------------------------------------------------------- 6 jetson engines
sl = slide("Results 2 · Jetson Orin NX, every engine", "On the Edge Board, Against Every Engine")
bf = [r for r in (HFJ, COMPJ, VLLME, VLLMJ, LBF, GRJ, OURJ) if r]
labels = [JR.short(r["engine"]).replace("CUDA graph only (HF kernels)", "graphs only\n(HF kernels)")
          .replace("HF transformers", "HF").replace("vLLM, CUDA graphs off", "vLLM\n(no graphs)")
          .replace("llama.cpp BF16", "llama.cpp").replace("Ours (BF16)", "ours").replace("torch.compile", "torch.\ncompile")
          for r in bf]
bars(sl, 0.5, 1.4, 7.4, 4.75, labels, [("ms per word", [r["tpot"] for r in bf])], [GRAY],
     title="BF16 time per word (ms)", size=11,
     point_colors=[BLUE if r is HFJ else ORANGE if r is OURJ else TEAL if r is GRJ else "9AA7AC" for r in bf])
rows = [["First word", "640×480", "1080p"]]
for r, lab in ((HFJ, "HF"), (COMPJ, "torch.compile"), (VLLMJ, "vLLM"), (LBF, "llama.cpp"), (GRJ, "graphs only"),
               (OURJ, "ours")):
    if r:
        rows.append([lab, f"{r['ttft']['img_small']:,.0f} ms", f"{r['ttft']['img_fhd']:,.0f} ms"])
table(sl, 8.2, 1.5, 4.5, rows, [1.9, 1.3, 1.3], size=12, height=0.4)
y0 = 1.5 + 0.4 * len(rows) + 0.25
text(sl, 8.2, y0, 4.5, 1.9, [
    [("Graphs only → ours: ", {"bold": True, "color": TEAL}),
     (f"{GRJ['tpot']:.1f} → {ours:.1f} ms per word, {GRJ['j_tok']:.2f} → {OURJ['j_tok']:.2f} J, first word "
      f"{GRJ['ttft']['img_small']:.0f} → {OURJ['ttft']['img_small']:.0f} ms", {})],
    [("On 8 SMs the graph is most of the per-word gain; ", {}),
     ("our kernels give the energy and the first word.", {"bold": True})]], size=12.5)
if not VLLMJ:
    text(sl, 8.2, 5.55, 4.5, 0.8, [[("vLLM: ", {"bold": True, "color": GRAY}),
                                    ("its CUDA 13 build for this JetPack has no Orin (sm_87) kernels. On the Blackwell: "
                                     "2.36 ms per word vs ours 2.07.", {"color": GRAY})]], size=11)
footnote(sl, "40 W mode, batch 1, same inputs and token counts for every engine; first word incl. preprocessing; "
             "median of 5. llama.cpp a4e5552, PyTorch 2.11.", y=6.45)
notes(sl, "On the Jetson we measured every major engine with the same inputs. Hugging Face takes about 42 ms per word. "
          "torch.compile and llama.cpp reach about 30. Our CUDA graph alone, still with Hugging Face's kernels, "
          "reaches 27, and our full stack 26 ms, 1.6 times faster than Hugging Face. So on this small GPU the CUDA "
          "graph is most of the per-word gain, and the honest result is that our kernels add little speed per word "
          "here. What they add is 10 percent less energy per word and the whole first-word gain: 169 ms for a VGA "
          "photo, where the graph-only runtime and torch.compile stay at about 235, and llama.cpp needs 457.")

# ----------------------------------------------------------------------------------------------- 7 ablation + profiling
sl = slide("Results 3 · ablation & profiling", "What Each Step Buys, and Why")
steps = ["+ CUDA graph", "+ fused kernels", "+ our GEMV", "full stack"]
idx = [1, 2, 3, 6]
series = []
for gname, short in (("RTX PRO 5000 Blackwell", "Blackwell"), ("L40S", "L40S"), ("Jetson Orin NX (40 W)", "Jetson")):
    base = ab(gname, 0)
    series.append((short, [base / ab(gname, i) if ab(gname, i) else 0 for i in idx]))
bars(sl, 0.5, 1.4, 6.6, 4.8, steps, series, [BLUE, TEAL, ORANGE], title="Speed-up per word vs HF (×, cumulative)",
     fmt='0.00"×"', legend=True, size=11)
facts = [("22,644 → 31", "kernel launches for a 32-word answer (Nsight Systems, Jetson)"),
         ("99–100 GB/s", "our BF16 GEMVs inside the model: the Orin's 102 GB/s limit (ncu)"),
         ("56–58 GB/s", "INT4 GEMV: compute-bound on 8 SMs; exact byte-permute fix: 13.5 → 10.4 ms"),
         ("1.30×", "first-word gain at 1080p: the vision encoder is compute-bound on 8 SMs"),
         ("−18 % / −7 %", "energy per word from the CUDA graph / from our GEMV (Jetson ablation)")]
for i, (big, lab) in enumerate(facts):
    y = 1.5 + i * 0.95
    text(sl, 7.4, y, 2.2, 0.5, big, size=19, bold=True, font=HEAD, color=ORANGE)
    text(sl, 9.6, y + 0.04, 3.1, 0.85, lab, size=12)
footnote(sl, "Each bar adds one optimization; all BF16, same weights (scripts/ablation.sh, median of 5). "
             "Full per-step table incl. first word and energy: docs/jetson_results.md.", y=6.45)
notes(sl, "The ablation adds one optimization at a time on three GPUs. The CUDA graph is the biggest single step "
          "everywhere. Fused kernels and our GEMV add a lot on the datacenter GPUs, little on the Jetson. Profiling "
          "explains why. Nsight Systems shows Hugging Face issuing 22,644 launches for 32 words; we issue 31. Nsight "
          "Compute shows our BF16 kernels at the board's memory limit, so there is nothing left per word. The INT4 "
          "kernel, though, was compute-bound on the Orin's 8 SMs; an exact byte-permute conversion took it from 13.5 "
          "to 10.4 ms per word. And the vision encoder is compute-bound too, which limits the first-word gain at 1080p.")

# ----------------------------------------------------------------------------------------------- 8 quantization & quality
sl = slide("Results 4 · trade-offs", "Quantization: Speed, Energy, Memory, Quality")
q = [OURJ, W8J, W8AJ, W4J, LQ4]
rows = [["Jetson, batch 1", "ours BF16", "ours INT8", "ours INT8 everywhere", "ours INT4 GPTQ", "llama.cpp Q4_0"],
        ["time per word"] + [f"{r['tpot']:.1f} ms ({hf / r['tpot']:.1f}×)" for r in q],
        ["first word, 640×480"] + [f"{r['ttft']['img_small']:.0f} ms" for r in q],
        ["energy per word"] + [f"{r['j_tok']:.2f} J" for r in q],
        ["peak memory, 1080p (HF 3.3 GB)"] + [f"{r['mem']:.1f} GB" if r["mem"] else "–" for r in q],
        ["Δ accuracy, Jetson subset (1,000 q)"] + [f"{qdelta(v):+.1f} pts" if qdelta(v) is not None else "–" for v in (
            "fused_gemv_pf_vfused+gpuprep", "fused_w8_pf_vfused+gpuprep", "fused_w8all_pf_vfused+gpuprep",
            "fused_w4gptq_pf_vfused+gpuprep", "llamacpp_Q4_0")],
        ["full sets, L40S (19,000 q)", "n.s.", "n.s.", "n.s.", "n.s.", "–"]]
table(sl, 0.6, 1.45, 12.1, rows, [3.1, 1.75, 1.75, 1.9, 1.85, 1.75], size=12.5, height=0.5, highlight_col=4)
text(sl, 0.6, 5.15, 12.1, 1.2, [
    [("Trade-offs found: ", {"bold": True, "color": TEAL}),
     ("INT4 is the fastest per word and on par with llama.cpp, with 2.6× faster image answers; INT8 everywhere is the "
      "smallest (2.2 GB) but slower for images on 8 SMs; at batch 8 BF16 gives 307 words/s, INT8 only 216.", {})],
    [("Quality: ", {"bold": True, "color": TEAL}),
     ("no change is significant (McNemar); plain 4-bit rounding did lose (TextVQA −0.6, p = 0.002), GPTQ fixed it "
      "without retraining.", {})]], size=12.5)
footnote(sl, "n.s. = not significant, paired McNemar test vs HF. INT8 decode and INT4 keep BF16 weights for the "
             "prompt and the vision encoder, hence their higher memory.", y=6.5)
notes(sl, "The quantized versions change the weights, so we report them as trade-offs. INT8 halves the time per word, "
          "INT4 with GPTQ gets to 10.3 ms, four times faster than Hugging Face and on par with llama.cpp's 4-bit, while "
          "answering image questions 2.6 times faster. INT8 everywhere needs only 2.2 GB of memory but is slower for "
          "images on this small GPU, and for several requests at once BF16 scales better than INT8. Quality: no change "
          "is significant, on the board or on the full 19,000 questions. Plain 4-bit rounding did lose accuracy; GPTQ "
          "fixed that without any retraining.")

# ----------------------------------------------------------------------------------------------- 9 demo
sl = slide("Demonstration", "Demo: Real Images, Measured on the Jetson")
still = ROOT / "presentations" / "eval2" / "demo_frame.png"
if still.exists():
    sl.shapes.add_picture(str(still), Inches(0.6), Inches(1.5), width=Inches(7.8))
text(sl, 8.8, 1.5, 3.9, 2.3, ["8 real images, from a 148×60 icon to a 35 MP photo",
                              "HF, ours BF16 and ours INT8 side by side",
                              "every word appears at its measured time"], size=14, bullets=True)
s_bf, e_bf = DEMO["fused_gemv_pf_vfused+gpuprep"]
s_w8, e_w8 = DEMO["fused_w8all_pf_vfused+gpuprep"]
card(sl, 8.8, 3.85, 1.85, 1.6, f"{s_bf:.2f}×", "BF16", ORANGE, f"{e_bf:.0f} % energy", big_size=24)
card(sl, 10.85, 3.85, 1.85, 1.6, f"{s_w8:.2f}×", "INT8", GREEN, f"{e_w8:.0f} % energy", big_size=24)
text(sl, 8.8, 5.6, 3.9, 0.6, "L40S recording: 2.2× (BF16) and 3.1× (INT8), up to 4.8× on a long answer", size=12,
     color=GRAY)
footnote(sl, "Whole answers incl. image preprocessing; geometric mean over the 8 cases vs HF; Jetson in MAXN mode.",
         y=6.45)
notes(sl, "The demo replays real answers at the times they were measured on the Jetson: eight real images, Hugging "
          "Face, our BF16 and our INT8 side by side. In this frame the INT8 version has already finished, with the same "
          "answer as Hugging Face. Over the eight cases whole answers are 1.46 times faster in BF16 at 80 percent of "
          "the energy, and 1.79 times faster in INT8 at 59 percent.")

# ----------------------------------------------------------------------------------------------- 10 takeaways
sl = slide("Key takeaways & future scope", "What We Learned", dark=True)
take = ["Measure first: at batch 1 the GPU waits for launches. A CUDA graph is the biggest single win (1.3–2.1×)",
        "Fused kernels + our GEMV bring every GPU to 1.1–1.2× its memory floor; on the edge they cut energy and the "
        "first word",
        "The edge has its own bottlenecks: INT4 and the vision encoder are compute-bound on 8 SMs",
        "GPTQ makes 4-bit usable without retraining: on par with llama.cpp per word, 2.6× faster with images",
        "Prove quality with paired tests (19,000 questions); measure memory too: it exposed our own autograd bug"]
text(sl, 0.6, 1.6, 7.4, 4.8, take, size=17, color="E6EEF0", bullets=True)
box(sl, 8.4, 1.6, 4.35, 4.6, fill="24323A")
text(sl, 8.65, 1.75, 3.9, 0.4, "Future scope", size=17, bold=True, color=ORANGE)
text(sl, 8.65, 2.3, 3.9, 3.8, ["INT4 for the prompt pass (llama.cpp's text-only edge)",
                               "less vision arithmetic on small GPUs: fewer tiles, INT8 with per-token scales",
                               "multi-stream serving on the board (BF16 batching)",
                               "newer edge GPUs (Jetson Thor) and the 3B model"], size=16, color="E6EEF0", bullets=True)
notes(sl, "Five takeaways. Measure first: at batch 1 the GPU mostly waits, and a CUDA graph is the biggest single win. "
          "Our kernels bring every GPU near its memory floor, and on the edge they mainly cut energy and the first "
          "word. The edge has its own bottlenecks, which only profiling on the board revealed. GPTQ makes 4-bit usable "
          "without retraining. And quality and memory must be measured, not assumed: memory measurement found a bug "
          "in our own runtime. Future work: 4-bit for the prompt pass, less vision arithmetic on small GPUs, "
          "multi-stream serving on the board, and newer edge GPUs. Thank you.")

prs.save(OUT)
print("deck ->", OUT, f"({N[0]} slides)")
