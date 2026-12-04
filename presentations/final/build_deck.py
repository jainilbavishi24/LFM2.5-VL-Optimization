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
def circle(sl, x, y, d, fill, label=None, size=14):
    c = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = rgb(fill)
    c.line.fill.background()
    if label:
        text(sl, x, y + d / 2 - 0.17, d, 0.34, label, size=size, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    return c


def hline(sl, x1, x2, y, color="C9D1D4", w=3):
    ln = sl.shapes.add_connector(1, Inches(x1), Inches(y), Inches(x2), Inches(y))
    ln.line.color.rgb = rgb(color)
    ln.line.width = Pt(w)
    return ln


sl = slide("Recap", "From Problem to Final Result")
box(sl, 0.6, 1.5, 12.1, 0.85, fill="F4F6F7")
text(sl, 0.85, 1.5, 11.6, 0.85, [[("Problem: ", {"bold": True, "color": TEAL}),
                                  ("one user at a time (batch 1), as on an edge device. Goal: faster first word and words, "
                                   "less energy and memory, same answers.", {})]], size=15, anchor=MSO_ANCHOR.MIDDLE)
hline(sl, 1.4, 11.9, 3.35)
stages = [("Eval 1", "Baseline", BLUE, "3.83 ms", "per word vs 1.9 ms floor", "703 launches · GPU idle 55 %"),
          ("Eval 2", "Prototype", GREEN, "1.5–2.7×", "faster on 5 GPUs, lossless", "19,000 questions: no change"),
          ("Final", "Edge study", ORANGE, "4 engines", "compared on the Jetson", "ablation · sweeps · memory fix")]
for i, (tag, name, c, big, l1, l2) in enumerate(stages):
    cx = 1.4 + i * 5.25
    circle(sl, cx - 0.42, 2.93, 0.84, c, str(i + 1), size=20)
    text(sl, cx - 1.9, 3.95, 3.8, 0.4, f"{tag} · {name}", size=15, bold=True, color=c, align=PP_ALIGN.CENTER)
    text(sl, cx - 1.9, 4.4, 3.8, 0.7, big, size=34, bold=True, font=HEAD, color=INK, align=PP_ALIGN.CENTER)
    text(sl, cx - 1.9, 5.15, 3.8, 0.4, l1, size=13, align=PP_ALIGN.CENTER)
    text(sl, cx - 1.9, 5.5, 3.8, 0.4, l2, size=12, color=GRAY, align=PP_ALIGN.CENTER)
footnote(sl, "LFM2.5-VL-1.6B: SigLIP2 vision encoder + LFM2 language model (10 gated short-conv + 6 attention layers), "
             "3.2 GB in BF16.", y=6.45)
notes(sl, "A quick recap. The problem is batch-1 inference, one user at a time as on a robot or a camera. Our goal was "
          "a faster first word and faster words, less energy and memory, with the same answers. At Evaluation 1, the "
          "baseline wrote each word in 3.83 milliseconds against a memory floor of 1.9, because the GPU waited for 703 "
          "kernel launches per word. At Evaluation 2 our prototype was 1.5 to 2.7 times faster on five GPUs with no "
          "change on 19,000 benchmark questions. For the final, we compared against every major engine on the Jetson, "
          "including a CUDA-graphs-only baseline, ran a full ablation and sweeps, and found and fixed a memory bug.")

# ----------------------------------------------------------------------------------------------- 3 related work
sl = slide("Related work & novelty", "What Others Do, What We Add")
Y, N_, P = "✓", "—", "partly"
rows = [["", "vLLM", "TensorRT-LLM", "torch.compile", "llama.cpp", "Ours"],
        ["CUDA graph for decode", Y, Y, Y, Y, Y],
        ["Fused gated short conv (LFM2)", N_, N_, N_, N_, Y],
        ["Bit-exact GPU image preprocessing", N_, N_, N_, N_, Y],
        ["Padding-free vision attention", Y, Y, N_, N_, Y],
        ["4-bit weights without retraining", Y, Y, N_, Y, Y],
        ["Edge INT4 fix for 8 SMs", N_, N_, N_, N_, Y],
        ["Paired quality tests, 19,000 q", N_, N_, N_, N_, Y]]
t = table(sl, 0.6, 1.45, 12.1, rows, [4.1, 1.55, 1.75, 1.75, 1.45, 1.5], size=14, height=0.56, highlight_col=5)
for i in range(1, len(rows)):
    for j in range(1, 6):
        r = t.cell(i, j).text_frame.paragraphs[0].runs[0]
        r.font.color.rgb = rgb(GREEN if r.text == Y else "B8BFC2")
        r.font.bold = r.text == Y
        r.font.size = Pt(16 if r.text == Y else 14)
footnote(sl, "Builds on: CUDA Graphs · FlashAttention [Dao '22, '23] · Flash-Decoding · LLM.int8 [Dettmers '22] · "
             "SmoothQuant [Xiao '23] · GPTQ [Frantar '23] · AWQ [Lin '24] · vLLM [Kwon '23] · SigLIP2 · LFM2 [Liquid AI '25]",
         y=6.25)
notes(sl, "Where we stand against existing work. Everyone uses CUDA graphs for decoding, and several engines have "
          "padding-free attention and 4-bit weights. What nobody else has: a fused kernel for LFM2's gated short "
          "convolution, bit-exact image preprocessing on the GPU, an INT4 kernel fixed for the 8 SMs of an edge GPU, and "
          "a quality evaluation with paired statistical tests on 19,000 questions. We build on FlashAttention, "
          "Flash-Decoding, GPTQ and the quantization literature listed at the bottom.")

# ----------------------------------------------------------------------------------------------- 4 method
def stacked(sl, x, y, w, h, cats, series, colors, title, size=11):
    """Horizontal stacked bars (one bar per category, one segment per series), values printed in the segments."""
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(size - 1)
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size = Pt(12)
    tp.runs[0].font.bold = True
    tp.runs[0].font.color.rgb = rgb(INK)
    ch.value_axis.has_major_gridlines = True
    ch.value_axis.major_gridlines.format.line.color.rgb = rgb("E3E8EA")
    ch.value_axis.tick_labels.font.size = Pt(size - 2)
    ch.value_axis.tick_labels.font.color.rgb = rgb(MUTED)
    ch.category_axis.tick_labels.font.size = Pt(size + 1)
    ch.category_axis.reverse_order = True
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.overlap = 100
    for s_, c in zip(plot.series, colors):
        s_.format.fill.solid()
        s_.format.fill.fore_color.rgb = rgb(c)
        s_.data_labels.show_value = True
        s_.data_labels.number_format = "#,##0"
        s_.data_labels.number_format_is_linked = False
        s_.data_labels.font.size = Pt(size - 1)
        s_.data_labels.font.color.rgb = rgb(WHITE)
    plot.series[0].data_labels.show_value = False  # thin first segment: its value is in the stage box above
    return ch


PH = {}  # Jetson per-stage times (phases on), 1080p: results/raw/*_Orin_jetson_study_phases_{hf,ours}
for tag in ("hf", "ours"):
    d = sorted(RAW.glob(f"*_Orin_jetson_study_phases_{tag}"))[-1]
    r = next(r for r in csv.DictReader(open(d / "summary.csv")) if r["workload"] == "img_fhd")
    v = {k: float(r[k]) for k in ("preprocess_ms", "ttft_ms", "vision_ms", "projector_ms")}
    v["rest"] = v["ttft_ms"] - v["vision_ms"]          # projector + prompt pass + first word step
    v["prefill"] = float(r["lm_prefill_ms"]) if r["lm_prefill_ms"] not in ("", "None") else (
        v["ttft_ms"] - v["vision_ms"] - v["projector_ms"] - (ours if tag == "ours" else hf))
    PH[tag] = v

sl = slide("Method", "One Fix per Measured Bottleneck")
stages = [("Image prep", "GPU kernels, bit-exact", "25–63 → 3.9 ms",
           f"{PH['hf']['preprocess_ms']:.0f} → {PH['ours']['preprocess_ms']:.0f} ms"),
          ("Vision encoder", "padding-free attention", "77 → 54 ms",
           f"{PH['hf']['vision_ms']:,.0f} → {PH['ours']['vision_ms']:,.0f} ms"),
          ("Read the prompt", "fused prefill", "37 → 31 ms",
           f"{PH['hf']['prefill']:.0f} → {PH['ours']['prefill']:.0f} ms"),
          ("Write each word", "CUDA graph + 13 fused kernels + our GEMV", "3.83 → 2.07 ms", f"{hf:.1f} → {ours:.1f} ms")]
w, gap = 2.75, 0.37
for i, (name, fix, rb, rj) in enumerate(stages):
    x = 0.6 + i * (w + gap)
    box(sl, x, 1.45, w, 0.58, fill=TEAL)
    text(sl, x + 0.1, 1.45, w - 0.2, 0.58, f"{i + 1}  {name}", size=16, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
         align=PP_ALIGN.CENTER)
    box(sl, x, 2.1, w, 2.05)
    text(sl, x + 0.15, 2.2, w - 0.3, 0.62, fix, size=13, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    text(sl, x + 0.15, 2.83, w - 0.3, 0.25, "BLACKWELL", size=9.5, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    text(sl, x + 0.15, 3.03, w - 0.3, 0.45, rb, size=19, bold=True, font=HEAD, color=BLUE, align=PP_ALIGN.CENTER)
    text(sl, x + 0.15, 3.45, w - 0.3, 0.25, "JETSON ORIN NX", size=9.5, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    text(sl, x + 0.15, 3.65, w - 0.3, 0.45, rj, size=19, bold=True, font=HEAD, color=ORANGE, align=PP_ALIGN.CENTER)
    if i < 3:
        arrow(sl, x + w + 0.03, 1.55, 0.31, 0.38)
bars(sl, 0.5, 4.3, 4.6, 2.15, ["HF", "ours"], [("kernels per word", [703, 123])], [GRAY],
     title="Kernels per word (ours: 1 CUDA graph)", fmt="0", size=10, point_colors=[BLUE, ORANGE])
stacked(sl, 5.3, 4.25, 7.5, 2.3, ["HF", "ours"],
        [("image prep", [PH["hf"]["preprocess_ms"], PH["ours"]["preprocess_ms"]]),
         ("vision encoder", [PH["hf"]["vision_ms"], PH["ours"]["vision_ms"]]),
         ("prompt + first word", [PH["hf"]["rest"], PH["ours"]["rest"]])],
        ["7D8B91", TEAL, ORANGE], "Jetson: first word for a 1080p photo (ms)")
footnote(sl, "All lossless BF16 (109 kernel tests). Blackwell: 1080p, text prompt for stage 4. Jetson: 1080p, 40 W, "
             "stage timers on; our fused prompt pass = first word − vision − projector − one word step.", y=6.55)
notes(sl, "Our method: measure, then one targeted fix per bottleneck along the pipeline, shown for the Blackwell and the "
          "Jetson. Image preprocessing moves to two GPU kernels with bit-identical output: on the Jetson's Arm CPU it took "
          "58 milliseconds for a full-HD photo, on the GPU 17. The vision encoder skips padding in attention: 1.13 "
          "seconds down to 0.90 on the Jetson. The prompt runs through fused kernels. And each word is one CUDA graph "
          "replay of our fused kernels and matrix-vector kernel, 703 kernels down to 123: 41.9 down to 26.1 milliseconds "
          "per word on the Jetson. The chart on the right shows where the Jetson's first word goes: the vision encoder "
          "dominates, which is why the first-word gain on the board is smaller than per word.")

# ----------------------------------------------------------------------------------------------- 5 five GPUs
sl = slide("Results 1 · lossless BF16", "Faster on Five GPUs, Near Each Memory Floor")
gpus = ["Blackwell", "L40S", "T4", "DGX Spark", "Jetson"]
hfv = [3.70, 8.98, 21.6, 15.2, hf]
ov = [2.07, 3.29, 9.03, 9.88, ours]
bars(sl, 0.5, 1.4, 8.6, 5.0, gpus, [("HF transformers", hfv), ("ours (BF16)", ov)], [BLUE, ORANGE],
     title="Time per output word (ms, lower is better)", legend=True, size=12)
text(sl, 9.45, 1.5, 3.3, 0.4, "Speed-up", size=15, bold=True, color=TEAL)
for i, (g, a, b) in enumerate(zip(gpus, hfv, ov)):
    y = 1.95 + i * 0.62
    text(sl, 9.45, y, 1.6, 0.5, g, size=14, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, 11.0, y, 1.7, 0.5, f"{a / b:.1f}×", size=24, bold=True, font=HEAD, color=ORANGE, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE)
card(sl, 9.45, 5.15, 3.3, 1.25, "1.09–1.24×", "of each GPU's memory floor", TEAL, big_size=24)
footnote(sl, "Batch 1, text prompt, 128 words; Jetson in 40 W mode. Memory floor = weight bytes per word ÷ bandwidth.",
         y=6.55)
notes(sl, "Lossless results: the same code on five GPUs. Per word we are 1.5 to 2.7 times faster than Hugging Face, and "
          "on every GPU within 1.09 to 1.24 times of the memory floor, the time needed just to read the weights once. "
          "Hugging Face's time follows each machine's CPU; ours follows the GPU's memory bandwidth.")

# ----------------------------------------------------------------------------------------------- 6 jetson engines
sl = slide("Results 2 · Jetson Orin NX", "On the Edge Board, Against Every Engine")
bf = [r for r in (HFJ, COMPJ, LBF, GRJ, OURJ) if r]
labels = ["HF", "torch.\ncompile", "llama.cpp", "graphs\nonly", "ours"]
cols = [BLUE, "9AA7AC", "9AA7AC", TEAL, ORANGE]
bars(sl, 0.5, 1.4, 6.1, 4.45, labels, [("ms", [r["tpot"] for r in bf])], [GRAY], title="Time per word (ms)", size=11,
     point_colors=cols)
bars(sl, 6.7, 1.4, 6.1, 4.45, labels, [("ms", [r["ttft"]["img_small"] for r in bf])], [GRAY],
     title="First word, 640×480 photo (ms)", fmt="0", size=11, point_colors=cols)
box(sl, 0.6, 5.95, 12.1, 0.55, fill="FDF0EA")
text(sl, 0.8, 5.95, 11.7, 0.55, [[("Graphs only → ours: ", {"bold": True, "color": ORANGE}),
                                  (f"{GRJ['tpot']:.1f} → {ours:.1f} ms per word · −10 % energy · first word "
                                   f"{GRJ['ttft']['img_small']:.0f} → {OURJ['ttft']['img_small']:.0f} ms", {})]],
     size=14, anchor=MSO_ANCHOR.MIDDLE)
footnote(sl, "40 W, batch 1, identical inputs and token counts. vLLM: its CUDA 13 build for this JetPack has no Orin "
             "(sm_87) kernels; on the Blackwell 2.36 ms vs ours 2.07.", y=6.6)
notes(sl, "On the Jetson, every engine with the same inputs. Per word, Hugging Face takes about 42 milliseconds, "
          "torch.compile and llama.cpp about 30, our CUDA graph alone with Hugging Face's kernels 27, and our full stack "
          "26.1. So on this small GPU the graph is most of the per-word gain. Our kernels add 10 percent less energy "
          "and the first-word gain: 169 milliseconds for a VGA photo, against about 235 for the graph-only approaches "
          "and 457 for llama.cpp. vLLM's build for this JetPack has no kernels for the Orin; on the Blackwell it needs "
          "2.36 milliseconds per word against our 2.07.")

# ----------------------------------------------------------------------------------------------- 7 ablation
sl = slide("Results 3 · ablation & profiling", "What Each Step Buys")
steps = ["+ CUDA graph", "+ fused kernels", "+ our GEMV", "full stack"]
idx = [1, 2, 3, 6]
series = []
for gname, short in (("RTX PRO 5000 Blackwell", "Blackwell"), ("L40S", "L40S"), ("Jetson Orin NX (40 W)", "Jetson")):
    base = ab(gname, 0)
    series.append((short, [base / ab(gname, i) if ab(gname, i) else 0 for i in idx]))
bars(sl, 0.5, 1.4, 6.5, 5.0, steps, series, [BLUE, TEAL, ORANGE], title="Speed-up per word vs HF (×, cumulative)",
     fmt='0.00"×"', legend=True, size=11)
names = {"HF transformers (baseline)": "HF", "+ O1 static decode + CUDA graph": "graph", "+ our GEMV (O2d epilogues)": "GEMV",
         "+ O2–O4 fused kernels (cuBLAS GEMV)": "fused", "+ O7d fused vision encoder": "vision",
         "+ O3b fused LM prefill": "prefill", "+ P1 GPU preprocessing (full BF16 stack)": "prep"}
pick = [(names[s], v) for s, v in ABJ if s in names]
bars(sl, 7.2, 1.4, 5.6, 2.55, [p[0] for p in pick], [("first word", [p[1]["vga"] for p in pick])], [TEAL],
     title="Jetson first word, 640×480 (ms)", fmt="0", size=10,
     point_colors=[GRAY] + [TEAL] * (len(pick) - 1))
card(sl, 7.3, 4.2, 2.6, 1.6, "22,644→31", "launches / answer", BLUE, "Nsight Systems", big_size=20)
card(sl, 10.1, 4.2, 2.6, 1.6, "13.5→10.4", "ms, INT4 per word", ORANGE, "exact 8-SM fix (ncu)", big_size=20)
footnote(sl, "Each bar adds one optimization; all BF16, same weights. Full table: docs/jetson_results.md.", y=6.5)
notes(sl, "The ablation adds one optimization at a time. On every GPU the CUDA graph is the biggest single step; fused "
          "kernels and our GEMV add a lot on the datacenter GPUs and little on the Jetson, where Nsight Compute shows our "
          "kernels already at the board's memory limit. On the Jetson the first-word gain comes step by step from the "
          "fused prefill, the fused vision encoder and GPU preprocessing. Profiling also found the edge's own "
          "bottleneck: the 4-bit kernel was compute-bound on 8 SMs, and an exact fix took it from 13.5 to 10.4 ms.")

# ----------------------------------------------------------------------------------------------- 8 quantization
sl = slide("Results 4 · trade-offs", "Quantization: Speed, Memory, Quality")
q = [OURJ, W8J, W8AJ, W4J, LQ4]
ql = ["ours\nBF16", "ours\nINT8", "ours INT8\neverywhere", "ours\nINT4 GPTQ", "llama.cpp\nQ4_0"]
qc = [ORANGE, GREEN, PURPLE, GOLD, "9AA7AC"]
bars(sl, 0.5, 1.4, 6.1, 3.9, ql, [("ms", [r["tpot"] for r in q])], [GRAY], title="Jetson time per word (ms)", size=10,
     point_colors=qc)
bars(sl, 6.7, 1.4, 6.1, 3.9, ql[:4], [("GB", [r["mem"] for r in q[:4]])], [GRAY],
     title="Peak memory, 1080p (GB; HF 3.3)", size=10, point_colors=qc[:4])
text(sl, 0.6, 5.45, 3.0, 0.4, "Δ accuracy vs HF", size=13, bold=True, color=TEAL)
for i, (v, lab, c) in enumerate(zip(("fused_gemv_pf_vfused+gpuprep", "fused_w8_pf_vfused+gpuprep",
                                     "fused_w8all_pf_vfused+gpuprep", "fused_w4gptq_pf_vfused+gpuprep", "llamacpp_Q4_0"),
                                    ("BF16", "INT8", "INT8 all", "INT4", "llama Q4"), qc)):
    d = qdelta(v)
    x = 2.75 + i * 2.0
    box(sl, x, 5.4, 1.85, 0.55, fill=c)
    text(sl, x, 5.4, 1.85, 0.55, f"{lab}  {d:+.1f}" if d is not None else lab, size=13, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(sl, 0.6, 6.02, 12.1, 0.4, "all not significant (McNemar) · plain 4-bit rounding did lose (TextVQA −0.6, p = 0.002): "
                              "GPTQ fixed it without retraining", size=12, color=GRAY)
footnote(sl, "Jetson subset: 1,000 questions; L40S full sets (19,000): all of ours n.s. INT8 / INT4 keep BF16 weights "
             "for prompt + vision.", y=6.55)
notes(sl, "Quantization trade-offs. INT8 halves the time per word; INT4 with GPTQ reaches 10.3 milliseconds, on par "
          "with llama.cpp's 4-bit, while our image answers are 2.6 times faster. INT8 everywhere needs only 2.2 "
          "gigabytes, below Hugging Face's 3.3, but is slower for images on this small GPU. Accuracy changes are all "
          "within half a point and none is significant. Plain 4-bit rounding did lose accuracy; GPTQ fixed it without "
          "retraining.")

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
cards = [("1.3–2.1×", "from a CUDA graph alone", "batch 1 is launch-bound: measure first"),
         ("1.1–1.2×", "of every memory floor", "our kernels + GEMV, lossless"),
         ("8 SMs", "change the bottleneck", "INT4 + vision compute-bound on the edge"),
         ("4.1×", "with GPTQ 4-bit", "no retraining · = llama.cpp per word")]
for i, (big, lab, sub) in enumerate(cards):
    x = 0.6 + i * 3.08
    box(sl, x, 1.55, 2.85, 2.6, fill="24323A")
    text(sl, x + 0.2, 1.75, 2.5, 0.8, big, size=32, bold=True, font=HEAD, color=ORANGE)
    text(sl, x + 0.2, 2.6, 2.5, 0.5, lab, size=15, bold=True, color=WHITE)
    text(sl, x + 0.2, 3.15, 2.5, 0.9, sub, size=12.5, color="9FB1B7")
text(sl, 0.6, 4.45, 12.1, 0.45, [[("Also: ", {"bold": True, "color": ORANGE}),
                                  ("prove quality with paired tests; measure memory too: it exposed an autograd bug "
                                   "(4.7 → 3.4 GB).", {"color": "E6EEF0"})]], size=15)
text(sl, 0.6, 5.2, 3.0, 0.4, "Future scope", size=16, bold=True, color=ORANGE)
for i, f in enumerate(["INT4 prompt pass", "less vision math on small GPUs", "multi-stream serving", "Jetson Thor · 3B"]):
    x = 0.6 + i * 3.08
    box(sl, x, 5.7, 2.85, 0.6, fill="0F4C5C")
    text(sl, x, 5.7, 2.85, 0.6, f, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
notes(sl, "Our takeaways. Measure first: at batch 1 the GPU waits for launches, and a CUDA graph alone gives 1.3 to 2.1 "
          "times. Our kernels then bring every GPU to 1.1 to 1.2 times its memory floor, losslessly. Eight SMs change the "
          "bottleneck: on the edge the 4-bit kernel and the vision encoder are compute-bound, which only profiling on "
          "the board showed. GPTQ gives 4-bit weights without retraining, on par with llama.cpp per word. And measure "
          "quality and memory, not just speed: memory measurement exposed a bug in our own runtime. Future work: a 4-bit "
          "prompt pass, less vision arithmetic on small GPUs, multi-stream serving, and newer edge GPUs. Thank you.")

# ----------------------------------------------------------------------------------------------- spoken script
# The speaker notes are the exact words to say (one speaker, ~140 words per minute, target < 10 minutes).
# presentations/final/script.md is written from the same text, with running times.
SCRIPT = [
    ("Title",
     "Hello, we are Team 21: Jainil, Gautam and Bibek. Our project makes LiquidAI's LFM2.5-VL, a 1.6-billion-parameter "
     "vision-language model, faster and more efficient on edge devices. In the next ten minutes I will cover what we "
     "achieved and what we learned. In short: the model is 1.5 to 2.7 times faster per word on five NVIDIA GPUs with its "
     "original weights, about four times faster on a Jetson with 4-bit weights, and its accuracy changes by at most 0.3 "
     "points on 19,000 benchmark questions."),
    ("Recap",
     "A quick recap. Our problem is batch-one inference: one user at a time, as on a robot or a camera. The goal was a "
     "faster first word, faster following words, less energy and less memory, with the same answers. At Evaluation 1 we "
     "measured the baseline, Hugging Face Transformers. Each word took 3.83 milliseconds, twice the memory floor of 1.9, "
     "because the GPU waited for 703 kernel launches per word and sat idle 55 percent of the time. At Evaluation 2 our "
     "prototype was 1.5 to 2.7 times faster on five GPUs, with no change on 19,000 questions. For this final evaluation "
     "we compared against four engines on the Jetson, ran a full ablation and sweeps, and found and fixed a memory bug."),
    ("Related work and novelty",
     "This matrix shows what existing engines do and what we add. Every engine, including ours, uses a CUDA graph for "
     "decoding, and several also have padding-free vision attention and 4-bit weights. What nobody else has is in the "
     "other rows: a fused kernel for LFM2's gated short convolution, bit-exact image preprocessing on the GPU, a 4-bit "
     "kernel fixed for the eight SMs of an edge GPU, and a quality evaluation with paired statistical tests on 19,000 "
     "questions. We build on FlashAttention, Flash-Decoding, GPTQ and the quantization work listed at the bottom."),
    ("Method",
     "Our method is simple: measure, then apply one fix per bottleneck along the pipeline. Each box shows the result on "
     "the Blackwell in blue and on the Jetson in orange. First, image preprocessing moves from the CPU to two GPU kernels "
     "with bit-identical output: on the Jetson, 58 down to 17 milliseconds for a full-HD photo. Second, the vision "
     "encoder skips the padding in attention: 1,129 down to 902 milliseconds. Third, the prompt runs through our fused "
     "kernels. Fourth, every word is one CUDA graph replay of 123 kernels, instead of 703 separate launches: 41.8 down to "
     "26.1 milliseconds per word on the Jetson. The chart on the right shows where the Jetson's first word goes: the "
     "vision encoder is about two thirds of it. Everything on this slide is lossless BF16."),
    ("Results: five GPUs",
     "These are the lossless results on five GPUs. Blue is Hugging Face, orange is ours. We are 1.8 times faster on the "
     "Blackwell, 2.7 on the L40S, 2.4 on the T4, 1.5 on the DGX Spark and 1.6 on the Jetson. More importantly, on every "
     "GPU we are within 1.09 to 1.24 times of the memory floor, which is the time needed just to read the weights once. "
     "Hugging Face's speed depends on each machine's CPU; ours depends on the GPU's memory bandwidth."),
    ("Results: the Jetson against every engine",
     "Here is the comparison on the Jetson against every engine, with identical inputs. On the left, time per word: "
     "Hugging Face takes 41.8 milliseconds, torch.compile 30.2, llama.cpp 29.6, our CUDA graph alone with Hugging Face's "
     "own kernels 27.1, and our full stack 26.1. So on this small GPU the CUDA graph gives most of the per-word gain. On "
     "the right, the first word for a VGA photo: ours takes 169 milliseconds, while the graph-only approaches stay around "
     "235, and llama.cpp needs 457. So on the edge, our custom kernels mainly add the first-word gain and 10 percent lower "
     "energy. vLLM could not run on this board: its build for this JetPack has no kernels for the Orin's GPU."),
    ("Results: ablation and profiling",
     "The ablation adds one optimization at a time. On the left is the speed-up per word on three GPUs. The CUDA graph is "
     "the biggest single step everywhere. Fused kernels and our matrix-vector kernel add a lot on the datacenter GPUs and "
     "little on the Jetson, because there our kernels already read memory at the board's limit. On the right is the "
     "Jetson's first word, step by step: the fused prefill, the fused vision encoder and GPU preprocessing take it from "
     "244 down to 171 milliseconds. Profiling showed two more things. Hugging Face issues 22,644 kernel launches for one "
     "answer; we issue 31. And the 4-bit kernel was compute-bound on eight SMs; an exact fix took it from 13.5 to 10.4 "
     "milliseconds per word."),
    ("Results: quantization trade-offs",
     "Quantization changes the weights, so we present it as trade-offs. On the left is the time per word on the Jetson: "
     "INT8 halves it, and INT4 with GPTQ reaches 10.3 milliseconds, on par with llama.cpp's 4-bit model. On the right is "
     "memory: INT8 everywhere needs only 2.2 gigabytes, below Hugging Face's 3.3. The badges show the accuracy change "
     "against Hugging Face: all within half a point, and none is statistically significant. Plain 4-bit rounding did lose "
     "accuracy, and GPTQ fixed that without any retraining."),
    ("Demo",
     "Our demo replays real answers at the exact times they were measured on the Jetson: eight real images, from a tiny "
     "icon to a 35-megapixel photo, with Hugging Face, our BF16 and our INT8 side by side. In this frame our INT8 has "
     "already finished, with the same answer as Hugging Face. Over the eight cases, whole answers are 1.46 times faster "
     "in BF16 at 80 percent of the energy, and 1.79 times faster in INT8 at 59 percent."),
    ("Takeaways and future scope",
     "To conclude, four takeaways. First, measure before optimizing: at batch one the GPU waits for launches, and a CUDA "
     "graph alone gives 1.3 to 2.1 times. Second, our kernels bring every GPU to 1.1 to 1.2 times its memory floor, "
     "without changing the answers. Third, eight SMs change the bottleneck: on the edge, the 4-bit kernel and the vision "
     "encoder are compute-bound, which only profiling on the board revealed. Fourth, GPTQ gives 4-bit weights without "
     "retraining, four times faster than Hugging Face. We also learned to measure quality and memory, not just speed: "
     "measuring memory exposed a bug in our own runtime. In the future we want a 4-bit prompt pass, less vision "
     "arithmetic on small GPUs, multi-stream serving, and newer edge GPUs. Thank you."),
]
assert len(SCRIPT) == len(prs.slides), (len(SCRIPT), len(prs.slides))
WPM = 140
lines, t = [], 0.0
for i, (sl, (name, words)) in enumerate(zip(prs.slides, SCRIPT), 1):
    notes(sl, words)
    n = len(words.split())
    t0, t = t, t + n / WPM * 60
    lines.append(f"## Slide {i}: {name} ({int(t0 // 60)}:{int(t0 % 60):02d}–{int(t // 60)}:{int(t % 60):02d}, {n} words)\n\n"
                 f"{words}\n")
total_words = sum(len(w.split()) for _, w in SCRIPT)
(OUT.parent / "script.md").write_text(
    "# Final presentation: spoken script\n\n"
    f"The exact words of the speaker notes in `{OUT.name}`, one speaker. {total_words} words: about "
    f"{total_words / WPM:.1f} minutes at {WPM} words per minute, under the 10-minute limit. Generated by "
    "`presentations/final/build_deck.py`; edit the text there and rebuild, so notes and script stay identical.\n\n"
    "Recording tips: advance the slide at each heading; pause for a moment on each big number; keep the slide on screen "
    "while speaking (the video may be paused on any slide). Optional: a 15-second clip of "
    "`presentations/demo/LFM2.5-VL_demo_Jetson_OrinNX_MAXN.mp4` on slide 9 still fits.\n\n" + "\n".join(lines))
print(f"script: {total_words} words, {total_words / WPM:.1f} min at {WPM} wpm")

prs.save(OUT)
print("deck ->", OUT, f"({N[0]} slides)")
