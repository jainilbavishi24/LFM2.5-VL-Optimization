# Work Done After Evaluation 2

**Optimizing LFM2.5-VL-1.6B for edge devices: CS3.406, Team 21**

Evaluation 2 (17 Nov) showed a working prototype: 1.5–2.7× faster per word on five GPUs with unchanged answers, and
first results on the Jetson Orin NX. This document explains everything we did after that, and what each new result
means. All numbers were measured on our Jetson Orin NX 16GB in the 40 W power mode, unless stated otherwise. Raw
results are in `results/raw/2026120*_Orin_*` and `results/eval/2026120*_Orin_*`; the complete write-up is
`docs/jetson_results.md`.

---

## 1. The feedback we acted on

After Evaluation 2 we were asked for:

1. **Reference baselines on the Jetson itself:** vLLM, torch.compile and llama.cpp, for both the first word and the
   time per word, with llama.cpp's 4-bit model as the reference for our INT4.
2. **A "CUDA graphs only" baseline**, to show clearly how much our custom kernels add on top of CUDA graphs.
3. **Complete, documented ablation studies on the Jetson.**

All three are done. Two open questions from the Evaluation 2 discussion are also answered below:
- why our BF16 version used more memory than Hugging Face (Section 5);
- why "INT8 decode" and "INT8 everywhere" have the same time per word (Section 4.4).

---

## 2. New tools we built for this

| Script | What it does |
|---|---|
| `scripts/jetson/setup_refs.sh` | builds llama.cpp for the Orin (incl. its server), downloads LiquidAI's GGUF models (BF16, Q8_0, Q4_0, Q4_K_M), installs vLLM |
| `scripts/jetson/refs.sh` | runs every engine on the same inputs, each in its own process, under the thermal guard |
| `scripts/jetson/study.sh` | correctness tests, ablation, answer-length / image-size / batch sweeps, GEMV microbenchmark, quality runs |
| `benchmarks/ref_llamacpp_server.py` | times llama.cpp exactly like our own benchmark: one request for 1 word, one for 128 words, through `llama-server`, prompt cache off, energy from the board's power sensor |
| `benchmarks/eval_llamacpp.py` | runs llama.cpp on the same benchmark questions as our quality evaluation |
| `benchmarks/refs_table.py`, `benchmarks/jetson_report.py` | build every table and figure of the study from the result files |
| `profiling/mem_probe.py` | finds what is holding GPU memory |

**Fair comparison rules.**
- Every engine gets the same images and questions.
- The prompt sizes are identical: 18, 252 and 2,327 tokens in every engine.
- The same definitions apply: the first word includes image preprocessing, and time per word = (time for 128 words −
  time for 1 word) / 127.
- Each measurement is 2 warm-ups, then the median of 5.
- The board has no fan, so every run starts only when the board is cool and is stopped if it passes 85 °C. No run was
  stopped; peaks were 59–79 °C.

---

## 3. Every engine on the Jetson

![engines](../report/figures/jetson_engines.png)

| Engine | Weights | Time per word | vs Hugging Face | First word, 640×480 | First word, 1080p | Energy per word |
|---|---|---|---|---|---|---|
| Hugging Face Transformers | BF16 | 41.9 ms | 1.00× | 246 ms | 1,806 ms | 0.80 J |
| torch.compile | BF16 | 30.2 ms | 1.39× | 249 ms | 1,829 ms | 0.67 J |
| llama.cpp | BF16 | 29.6 ms | 1.41× | 457 ms | 3,222 ms | 0.71 J |
| **CUDA graph only** (our loop, HF's kernels) | BF16 | 27.1 ms | 1.55× | 232 ms | 1,784 ms | 0.66 J |
| **Ours** | BF16 | **26.1 ms** | **1.60×** | **169 ms** | **1,390 ms** | **0.60 J** |
| llama.cpp Q8_0 | INT8 | 15.9 ms | 2.63× | 438 ms | 3,163 ms | 0.39 J |
| Ours, INT8 | INT8 | 13.4 ms | 3.11× | 169 ms | 1,431 ms | 0.35 J |
| llama.cpp Q4_K_M | 4–6 bit | 13.2 ms | 3.17× | 435 ms | 3,239 ms | 0.31 J |
| llama.cpp Q4_0 | INT4 | 10.6 ms | 3.96× | 436 ms | 3,163 ms | 0.25 J |
| **Ours, INT4 GPTQ** | INT4 | **10.3 ms** | **4.06×** | **168 ms** | 1,458 ms | 0.26 J |

### What this means

**1. CUDA graphs give most of the per-word speed on this board.** Hugging Face loses ~15 ms per word launching kernels
from Python on the Jetson's Arm CPU. Running our decode loop as one CUDA graph, still with Hugging Face's own kernels,
removes that: 41.9 → 27.1 ms. torch.compile also uses a CUDA graph, but keeps some Python work in every step (30.2 ms).

**2. What our custom kernels add on top of the graph** (the "CUDA graph only" row against "Ours"):

| | Graph only | Ours | Gain |
|---|---|---|---|
| time per word | 27.1 ms | 26.1 ms | 1.04× (small) |
| energy per word | 0.66 J | 0.60 J | −10 % |
| first word, 640×480 | 232 ms | 169 ms | 1.37× |
| first word, 1080p | 1,784 ms | 1,390 ms | 1.28× |

The per-word gain is small here because the graph-only version is already at 1.18× the Orin's memory floor (22.9 ms),
so there is little left to win. On the Blackwell the same kernels add 1.41× on top of the graph (2.92 → 2.07 ms),
because there the remaining overhead is a larger share of each word. On the Jetson, our kernels pay off in energy and
in the first word: the fused prompt pass, the padding-free vision encoder and GPU preprocessing.

**3. llama.cpp is competitive per word but slow with images.** Its image path processes the prompt at ~1.2 ms per
token on this GPU, so its first word with a photo takes 2.3–2.7× longer than ours. The prompt sizes are identical, so
this is a like-for-like comparison.

**4. 4-bit: ours against llama.cpp.**
- **Per word:** our GPTQ INT4 runs at 10.3 ms against llama.cpp Q4_0's 10.6 (Q4_K_M: 13.2).
- **With a photo:** our first word is 2.6× faster (168 against 436 ms).
- **Text-only first word:** llama.cpp is faster (36.7 against 44.8 ms). Our INT4 version still reads the prompt with
  BF16 weights, and for a short prompt that pass is also limited by reading weights. A 4-bit prompt pass is the clear
  next step.

**5. vLLM could not run on the Orin with our software.**
- The newest vLLM for Jetson (0.20, CUDA 13) installed only after we pinned PyTorch 2.10 (the version it was built
  against) and fixed missing or mismatched packages (`xgrammar`, `torchvision`, FlashInfer).
- It then failed with "no kernel image is available". Inspecting its compiled library shows GPU code for sm_110 (Jetson
  Thor) and sm_120 (Blackwell), but almost none for the Orin's sm_87.
- Builds for the Orin exist only for the older JetPack 6 (CUDA 12.6). We tried that build too: its installation did not resolve on our JetPack 7.2 board, and its PyTorch expects JetPack 6's CUDA 12 system libraries. Compiling vLLM from source for sm_87 (hours of nvcc on the fanless board) was out of scope.
- On the Blackwell, where vLLM runs, it needs 2.36 ms per word against our 2.07.

---

## 4. Ablation: what each optimization buys on the Jetson

![ablation](../report/figures/jetson_ablation.png)

| Step (each adds one optimization) | Time per word | First word 640×480 | First word 1080p | Energy per word | Peak memory |
|---|---|---|---|---|---|
| Hugging Face | 42.3 ms | 244 ms | 1,816 ms | 0.811 J | 3.26 GB |
| + static decode loop + CUDA graph | 27.2 ms | 235 ms | 1,815 ms | 0.669 J | 3.30 GB |
| + fused kernels (cuBLAS GEMV) | 25.8 ms | 235 ms | 1,828 ms | 0.654 J | 3.32 GB |
| + our GEMV | 26.3 ms | 237 ms | 1,820 ms | 0.606 J | 3.33 GB |
| + fused prompt pass | 26.1 ms | 210 ms | 1,696 ms | 0.604 J | 3.39 GB |
| + fused vision encoder | 26.0 ms | 181 ms | 1,464 ms | 0.604 J | 3.39 GB |
| + GPU preprocessing (full stack) | 25.7 ms | 171 ms | 1,422 ms | 0.602 J | 3.33 GB |
| + vision-encoder CUDA graph | 26.1 ms | 170 ms | 1,422 ms | 0.606 J | 3.39 GB |

**How to read it.**
- The CUDA graph does most of the per-word work (1.55×) and saves 18 % energy.
- Our GEMV is ~2 % slower than cuBLAS's on this board, but saves another 7 % energy, so we keep it.
- The next three steps build the first-word gain: 244 → 171 ms at 640×480 and 1,816 → 1,422 ms at 1080p.
- The vision-encoder CUDA graph is exact but brings nothing here: on 8 SMs the encoder is limited by arithmetic, not by
  launches.

**Across three GPUs** (speed-up per word against Hugging Face, cumulative):

| Step | Blackwell | L40S | Jetson |
|---|---|---|---|
| + CUDA graph | 1.27× | 2.10× | 1.55× |
| + fused kernels | 1.66× | 2.56× | 1.64× |
| + our GEMV | 1.78× | 2.69× | 1.61× |
| full stack | 1.78× | 2.68× | 1.65× |

### 4.1 Answer length

| | 32 words | 128 words | 512 words |
|---|---|---|---|
| Hugging Face | 42.2 ms | 42.3 ms | 42.4 ms |
| Ours BF16 | 25.7 ms | 26.0 ms | 25.3 ms |
| Ours INT4 | 10.0 ms | 10.3 ms | 10.4 ms |

Flat: only 6 of the 16 layers have a KV cache, so reading the weights dominates at every length.

### 4.2 Image size

| | Text | 640×480 | 1280×720 | 1920×1080 |
|---|---|---|---|---|
| Hugging Face | 63 ms | 250 ms | 653 ms | 1,814 ms |
| CUDA graph only | 51 ms | 233 ms | 631 ms | 1,795 ms |
| Ours BF16 | 44 ms | 169 ms | 479 ms | 1,393 ms |
| Ours INT8 everywhere | 28 ms | 189 ms | 571 ms | 1,647 ms |

Our gain falls from 1.48× to 1.30× as images grow, because the vision encoder's large matrix multiplications are
compute-bound on 8 SMs. The CUDA graph alone barely helps the first word.

### 4.3 Several requests at once (batch)

| | Batch 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Hugging Face (ms per step / words per s) | 42.9 / 23 | 43.3 / 46 | 43.4 / 92 | 43.6 / 183 |
| Ours BF16 | 25.8 / 39 | 26.9 / 74 | 27.5 / 146 | 26.0 / 307 |
| Ours INT8 | 13.3 / 75 | 14.3 / 140 | 19.3 / 207 | 37.1 / 216 |

- **BF16:** batching is almost free, because 8 requests share one read of the weights: 307 words per second.
- **INT8:** its step time grows with the batch, because the int8 → float conversion is repeated for every request on
  only 8 SMs.
- **So:** INT8 for one user, BF16 for several (for example several cameras).

### 4.4 Why INT8 decode and INT8 everywhere have the same time per word

Writing a word uses exactly the same INT8 language-model weights and kernels in both. "Everywhere" only adds INT8 to the
vision encoder and the prompt pass, which run once per request. The difference shows elsewhere:

| | INT8 decode | INT8 everywhere |
|---|---|---|
| time per word | 13.4 ms | 13.4 ms |
| first word, text | 31.2 ms | **27.9 ms** |
| first word, 1080p | **1,431 ms** | 1,647 ms |
| peak memory | 4.5 GB | **2.2 GB** |

On the Jetson, INT8 everywhere buys memory, not image speed. Our quality-preserving INT8 GEMMs (activation scales per
group of 64) take 1,268 ms per 1080p request against cuBLAS BF16's 1,159 ms (`tests/test_int8_gemm.py`). On the L40S
the same kernels are faster than BF16.

---

## 5. A memory bug found and fixed

**The question from Evaluation 2:** why did our BF16 version use 4.6 GB while Hugging Face uses 3.3 GB?

**What we found.**
- We merge q|k|v and w1|w3 into single matrices with `torch.cat`. Hugging Face's weights are Parameters marked as
  needing gradients.
- So PyTorch's autograd recorded the concatenation, as if we might train through it.
- That record kept a reference to every original weight. The originals were never freed, so the model sat in memory
  twice: 1.07 GB in the language model plus 0.2 GB in the vision encoder.

**How we found it.**
- A probe script showed no extra memory when the variant was built under `no_grad`.
- A memory trace inside the real benchmark then showed +1.07 GB appearing exactly when our decode runtime was built.

**The fix.** Build the merged weights under `torch.no_grad()`, and let Hugging Face's layers point at slices of the
merged matrices.

| Peak memory at 1080p | Before | After |
|---|---|---|
| Ours BF16 | 4.67 GB | **3.39 GB** (Hugging Face: 3.26 GB) |
| Ours INT8 decode | 5.78 GB | 4.51 GB |
| Ours INT4 GPTQ | 5.29 GB | 4.02 GB |
| Ours INT8 everywhere | 2.19 GB | 2.19 GB (already dropped its copies) |

Speed and answers are unchanged; all tests were re-run on the board after the fix.

---

## 6. Quality on the board, including llama.cpp

1,000 questions (200 each from MMStar, POPE, OCRBench, ChartQA, TextVQA). Every engine answers the same questions, with
the same prompts and the same scoring, and is compared question by question with Hugging Face (McNemar test):

| Engine | Weights | MMStar | POPE | OCRBench | ChartQA | TextVQA | Mean | Δ vs HF |
|---|---|---|---|---|---|---|---|---|
| Hugging Face | BF16 | 52.5 | 86.0 | 79.0 | 79.5 | 78.1 | 75.0 | — |
| Ours | BF16 | 52.5 | 86.5 | 79.0 | 79.5 | 78.1 | 75.1 | +0.1 |
| Ours | INT8 | 52.5 | 86.5 | 79.0 | 79.0 | 78.5 | 75.1 | +0.1 |
| Ours | INT8 everywhere | 52.0 | 86.0 | 78.5 | 78.5 | 78.9 | 74.8 | −0.2 |
| Ours | INT4 GPTQ | 51.5 | 86.5 | 79.0 | 79.5 | 79.0 | 75.1 | +0.1 |
| llama.cpp | Q8_0 | 51.0 | 86.0 | 79.5 | 80.5 | 77.8 | 75.0 | −0.1 |
| llama.cpp | Q4_0 | 50.0 | 87.5 | 77.0 | 79.5 | 79.0 | 74.6 | −0.4 |
| llama.cpp | Q4_K_M | 49.5 | 86.5 | 79.0 | 80.0 | 78.1 | 74.6 | −0.4 |

**No difference is significant** (smallest McNemar p = 0.22). Our variants stay within 0.2 points of Hugging Face;
llama.cpp's 4-bit models are 0.4 points lower on average, also not significant on this subset. The full 19,000-question
sets were run earlier on the L40S, with the same conclusion for all our variants.

---

## 7. Correctness re-checked on the board

| Check | Result |
|---|---|
| Kernel unit tests | 109 / 109 |
| INT8 GEMM tests | 36 / 36 |
| GPTQ tests | 0 failures |
| Next word vs Hugging Face, BF16 (text / 640×480 / 1080p) | 125 / 126 / 127 of 127; every disagreement an exact tie |
| INT8 | 126 / 125 / 125; disagreements only at near-ties |
| INT4 GPTQ (weights changed) | 117 / 116 / 114 |
| Vision-encoder CUDA graph vs normal execution | bit-identical |
| GPU preprocessing vs Hugging Face's CPU preprocessing on Arm | at most one pixel level (HF's CPU resize takes another code path on Arm; on x86 we are bit-exact) |

---

## 8. Kernel-level measurements

**GEMV microbenchmark** (one kernel at a time, the model's real sizes):
- our BF16 GEMV reads at 90–93 GB/s on the large matrices; cuBLAS reaches 80–90;
- INT8 reaches 84–93 GB/s;
- INT4 reaches 44–66 GB/s, so it is limited by arithmetic, not memory, on 8 SMs. This confirms the Nsight Compute
  result from Evaluation 2 (INT4 at 56–58 GB/s inside the model).

**INT8 GEMM table** (`tests/test_int8_gemm.py`):
- for a 1080p request, all INT8 matrix multiplications with per-group scales take 1,268 ms against cuBLAS BF16's
  1,159 ms;
- with simpler per-row scales they would take 757 ms, but would be less accurate.

---

## 9. Documentation

| Document | Contents |
|---|---|
| `docs/jetson_results.md` | the complete Jetson study, with tables generated from the result files |
| `report/project_report.md` (+ PDF) | the full project report |
| `docs/study_guide.md` (+ PDF) | the whole project explained in simple terms |
| this document | the work done after Evaluation 2 |
| `presentations/final/` | the final 10-slide deck and the video script |
| `docs/experiment_log.md` | the dated record of every experiment |

---

## 10. Summary

- **On the Jetson our BF16 runtime is the fastest engine we tested:** 26.1 ms per word, 1.60× Hugging Face. Versus
  CUDA graphs alone, our kernels add 10 % less energy per word and the entire first-word gain (1.37× at 640×480).
- **With 4-bit GPTQ weights we match llama.cpp's 4-bit per word** (10.3 against 10.6 ms) and answer image questions
  2.6× faster, at equal quality.
- **The ablation, sweeps and profiling show the edge's own bottlenecks:** the vision encoder and INT4 are compute-bound
  on 8 SMs, and INT8 does not scale with batch size there.
- **Measuring memory exposed an autograd bug in our runtime.** Fixing it brought our BF16 peak memory from 4.67 to
  3.39 GB.
