# Optimizing a Vision-Language Model for Edge Devices

**Project report: CS3.406 Programming AI Accelerators, Monsoon 2026**

Team 21: Jainil Bavishi (2023102045), Gautam Gandhi (2023102059), Bibek Singh Dhody (2023101054)

Repository: `github.com/jainilbavishi24/LFM2.5-VL-Optimization` · Model: LiquidAI LFM2.5-VL-1.6B

---

## Abstract

Vision-language models (VLMs) answer questions about images, but when they serve a single user at a time, as on an
edge device, the standard implementation leaves most of the GPU idle. We studied LiquidAI's LFM2.5-VL-1.6B, a recent
edge-oriented VLM: a SigLIP2 vision encoder and a 1.2-billion-parameter language model built from gated short
convolutions and attention. We followed a measure-first method.

At batch size 1, Hugging Face Transformers (the reference implementation) spends each generated word launching ~700
small GPU kernels from Python. On an RTX PRO 5000 Blackwell that costs 3.83 ms per word, twice the time needed to
read the model weights once (the memory floor, 1.9 ms). We built a runtime that removes these bottlenecks one by one:

- a static decode loop replayed as a single CUDA graph;
- 13 fused CUDA kernels written for this architecture, including a fused gated short convolution, which no existing
  framework provides;
- our own matrix-vector (GEMV) kernels;
- a fused prompt pass;
- a padding-free vision encoder;
- bit-exact image preprocessing on the GPU.

All of these are lossless BF16. As a separately evaluated extension, we added INT8 and INT4 weight quantization,
using GPTQ without retraining.

**Results.** The runtime is 1.5–2.7× faster per output word on five NVIDIA GPUs, from a datacenter Blackwell to a
Jetson Orin NX edge board, and reaches 1.09–1.24× of each GPU's memory floor. Time to the first word with a full-HD
image is 1.3–1.8× shorter. Energy per word drops 25–48 %.

**Answers are unchanged.** On 19,000 questions from five standard benchmarks no difference from the reference is
statistically significant (paired McNemar test). Caption quality (CIDEr) and object hallucination (CHAIR) are also
unchanged.

**On the Jetson** we compared against every major engine: torch.compile, vLLM, llama.cpp, and a CUDA-graphs-only
version of our own runtime.

- Our BF16 runtime is the fastest per word (26.1 ms, 1.60× the reference).
- On this 8-SM GPU the CUDA graph provides most of the per-word gain.
- Our kernels add 10 % less energy per word and the entire first-word gain.
- With 4-bit GPTQ weights we reach 10.3 ms per word (4.06×), on par with llama.cpp's 4-bit, and answer image
  questions 2.6× faster than it.

Profiling on the board also showed bottlenecks that do not exist on large GPUs: the INT4 kernel and the vision
encoder are compute-bound there. We fixed the INT4 kernel exactly. Memory measurement exposed, and we fixed, an
autograd reference that kept a duplicate copy of the weights alive.

---

## Contents

1. Introduction
2. Background: the model and how it runs
3. Related work
4. Experimental setup and methodology
5. Baseline characterization and profiling (Evaluation 1)
6. Design and implementation
7. Correctness methodology
8. Results
9. What did not work
10. Discussion, limitations and threats to validity
11. Conclusion and future work
12. Appendix: reproduction, repository map, timeline

---

## 1. Introduction

### 1.1 Problem

A VLM takes an image and a question and writes an answer one word (token) at a time. On a datacenter, many users
share a GPU and requests are batched, so every weight read from memory serves many users. On an edge device (a robot,
a camera, a car, a handheld assistant) one user is served at a time: **batch size 1**. Then:

- every generated word must read all language-model weights from memory once (2.34 GB in BF16 for our model), with
  very little arithmetic per byte, so decoding is **memory-bound**: the best possible time per word is the weight
  bytes divided by the memory bandwidth (the *memory floor*);
- the work per kernel is tiny, so the CPU-side cost of launching kernels and running Python can exceed the GPU work.

The reference implementation is Hugging Face Transformers in eager PyTorch, as the model's authors publish it. At
batch 1 it is far from the memory floor, and the first word for a large image is dominated by CPU preprocessing and an
inefficient vision encoder.

### 1.2 Goal and metrics

We set out to make LFM2.5-VL-1.6B faster and more energy-efficient at batch 1, on NVIDIA GPUs down to an edge board,
**without changing its answers**. Metrics:

| Metric | Why it matters |
|---|---|
| Time to first word (TTFT), including image preprocessing | the wait before anything appears |
| Time per output word (TPOT) | streaming speed |
| Energy per word (J) | battery life and heat on the edge |
| Peak memory (GB) | whether it fits a small board |
| Achieved memory bandwidth per kernel (% of peak) | distance from the hardware limit |
| Accuracy on standard benchmarks, paired with the reference | proof that answers did not change |

### 1.3 Contributions

1. **A profile of batch-1 VLM inference** on five GPUs, showing launch overhead, CPU preprocessing and padded vision
   attention as the bottlenecks (Section 5).
2. **A lossless BF16 runtime** (Section 6):
    - CUDA-graph decode over a static loop;
    - 13 fused decode/prefill kernels specific to LFM2's hybrid layers;
    - GEMV kernels at 90–100 % of DRAM bandwidth;
    - a padding-free fused vision encoder;
    - bit-exact GPU preprocessing.
3. **A quantization extension, evaluated separately:**
    - INT8 weight-only GEMV;
    - a W8A8 INT8 tensor-core GEMM with fused quantization, for "INT8 everywhere" at 2.1 GB peak memory;
    - INT4 with GPTQ, needing no retraining;
    - an exact INT4 conversion fix for small GPUs.
4. **A rigorous evaluation:**
    - 109 kernel unit tests and token-by-token checks against the reference;
    - 19,000 benchmark questions with paired McNemar tests;
    - caption quality (CIDEr) and hallucination (CHAIR);
    - five GPUs including a fanless edge board with module-level energy;
    - comparison with torch.compile, vLLM and llama.cpp.

---

## 2. Background: the model and how it runs

### 2.1 LFM2.5-VL-1.6B

| Component | Details |
|---|---|
| Vision encoder | SigLIP2 NaFlex so400m: 27 transformer layers, hidden size 1152, 16 attention heads (head size 72), patch 16×16, ~400 M parameters |
| Projector | 2×2 pixel-unshuffle → Linear(4608→2048) → GELU → Linear(2048→2048) |
| Language model | LFM2.5-1.2B: 16 layers = **10 gated short-convolution layers + 6 grouped-query attention layers** (32 query / 8 key-value heads, head size 64), SwiGLU MLP of width 8192, RMSNorm, RoPE |
| Vocabulary / context | 65,536 tokens / 32,768 tokens |
| Image tokens | images are cut into 512×512 tiles plus a thumbnail; up to 256 tokens per tile (a 1080p photo: 9 tiles, 2,300 image tokens) |
| Weights | 1.6 B parameters, 3.2 GB in BF16 (2.34 GB read per generated word) |

The **gated short convolution** is LFM2's distinctive operator. A projection produces three vectors B, C and x. The
layer computes `y = C ⊙ conv1d_k=3(B ⊙ x)`, a depthwise causal convolution over the last 3 positions, followed by an
output projection. During decoding only a 3-column state per channel must be kept, instead of a growing KV cache.

### 2.2 The four stages of a request

1. **Image preprocessing** (CPU in the reference): resize, tile, normalize, cut into 16×16 patches.
2. **Vision encoder + projector**: patches → image tokens (large matrix multiplications; compute-bound).
3. **Prefill**: the language model reads the whole prompt (image tokens + question) at once (compute-bound for long
   prompts), filling the KV cache and the convolution states.
4. **Decode**: one word at a time; each step reads every weight once (memory-bound at batch 1).

Time to first word = stages 1–3 + one decode step. Time per word = one decode step.

### 2.3 Memory floors

| GPU | Memory bandwidth (practical) | BF16 floor per word (2.34 GB) |
|---|---|---|
| RTX PRO 5000 Blackwell (sm_120) | ~1.23 TB/s | 1.9 ms |
| L40S (Ada, sm_89) | ~864 GB/s | 2.7 ms |
| Tesla T4 (Turing, sm_75) | 320 GB/s | 7.3 ms |
| DGX Spark GB10 (Blackwell, unified memory) | 273 GB/s | 8.6 ms |
| Jetson Orin NX 16GB (Ampere sm_87, 8 SMs, unified memory) | 102 GB/s | 22.9 ms |

The attention KV cache adds only ~12 KB per token (6 attention layers), so it is not a bottleneck at the lengths we
use. Compressing the KV cache is therefore not a priority for this model.

---

## 3. Related work

**Launch overhead and serving engines.**
- CUDA Graphs record a fixed sequence of kernels and replay it with one launch.
- vLLM (Kwon et al., SOSP 2023), TensorRT-LLM and `torch.compile(mode="reduce-overhead")` all use them, combined with
  generic or compiler-generated kernels.
- llama.cpp (GGUF format, CUDA backend) targets edge devices, with hand-written kernels and many quantization formats.
- Our runtime applies the same idea to a static decode loop, but with kernels written for LFM2's hybrid layers, which
  generic engines treat as a sequence of standard operators.

**Fused attention.**
- FlashAttention (Dao et al., 2022; Dao, 2023) computes attention without materializing the score matrix.
- Flash-Decoding splits the key/value sequence across thread blocks for single-token decoding.
- We use a split-K decode attention kernel and, for the vision encoder, variable-length (padding-free) flash attention.

**Low-bit weights.**
- LLM.int8 (Dettmers et al., 2022) and SmoothQuant (Xiao et al., 2023) introduced INT8 inference for large models.
- GPTQ (Frantar et al., 2023) quantizes one column at a time and compensates the rounding error with second-order
  information from calibration data, without retraining.
- AWQ (Lin et al., 2024) scales salient channels.
- NVIDIA's NVFP4 is a 4-bit floating-point format with micro-block scales on Blackwell.
- We implemented INT8 and INT4 GEMV kernels and a W8A8 tensor-core GEMM, and used GPTQ for INT4. We simulated NVFP4 to
  decide whether it was worth a kernel.

**Models.** SigLIP2 (Tschannen et al., 2025) is the vision encoder. LFM2 (Liquid AI, 2025) is the language model.

**What is new in our work:**
- the fused gated short-convolution kernels and the fused qk-norm + RoPE + KV-write kernel for this architecture;
- a complete VLM pipeline including bit-exact GPU preprocessing;
- the measured observation that the same INT4 GEMV is memory-bound on large GPUs but compute-bound on an 8-SM edge GPU,
  with an exact fix;
- a quality evaluation with paired statistical tests on full benchmark sets, across five GPUs.

---

## 4. Experimental setup and methodology

### 4.1 Hardware

| GPU | Role | Access |
|---|---|---|
| RTX PRO 5000 Blackwell 48 GB | main measurement GPU (Evaluations 1–2) | course server, 3 × 2 h slots per week, SSH |
| NVIDIA L40S 48 GB | second architecture, full-size quality runs | course SLURM cluster |
| Tesla T4 16 GB | development and debugging; low-end data point | Google Colab |
| NVIDIA DGX Spark (GB10) | edge-class Blackwell with unified memory | remote, SSH |
| **Jetson Orin NX 16GB** (Seeed reComputer J4012) | edge target | team board, SSH; 40 W power mode; **passive heatsink, no fan** |

### 4.2 Software

- **Main stack:** PyTorch 2.11, Hugging Face Transformers 5.19.0 (pinned; reference code never modified), CUDA 13
  (Jetson: JetPack 7.2, CUDA 13.2).
- **Our kernels** are compiled just-in-time as PyTorch C++/CUDA extensions for each GPU's architecture.
- **Reference engines:**
    - `causal-conv1d`;
    - torch.compile with a static cache;
    - vLLM (Blackwell: 0.31; Jetson: 0.20, PyTorch 2.10, its own environment);
    - llama.cpp (Jetson build a4e5552), with LiquidAI's GGUF files in BF16, Q8_0, Q4_0 and Q4_K_M.

### 4.3 Workloads

| Workload | Image | Tiles | Prompt tokens |
|---|---|---|---|
| text | none | 0 | 18 |
| img_small | 640×480 photo | 1 | 252 |
| img_hd | 1280×720 | 3 | 785 |
| img_fhd | 1920×1080 | 9 | 2,327 |

Greedy decoding with a fixed number of new tokens (EOS ignored), batch 1 unless stated. The token counts are identical
in every engine we compare.

### 4.4 Measurement

- **Timing:** CUDA events and wall clock. 2 warm-up runs, then the median of 10 runs (5 on the Jetson). Three full
  repeats for the headline Blackwell numbers.
- **TTFT** = wall time of a request for 1 token, including preprocessing.
- **TPOT** = (wall(128 tokens) − wall(1 token)) / 127.
- **Energy:**
    - datacenter GPUs: the GPU's NVML energy counter;
    - Jetson: the whole module's input power (INA3221 rail VDD_IN), sampled every 5 ms and integrated.
- **Energy per word** = (E(128) − E(1)) / 127 per request.
- **Memory:** peak of PyTorch's CUDA allocator (`max_memory_allocated`) over a request.
- **Self-describing results:** every run directory stores the GPU, driver, library versions, git commit and the full
  configuration next to the numbers (`results/raw/<date>_<gpu>_<tag>/`).
- **Profilers:** Nsight Systems (timelines, launch counts), Nsight Compute (per-kernel bandwidth and occupancy), the
  PyTorch profiler (kernel breakdown by phase), and our own microbenchmarks at the model's real shapes.
- **Thermals on the fanless Jetson:** every job runs under `scripts/jetson/thermal_guard.sh`. It waits until the board
  is cool, then stops the job if any sensor passes 85 °C.

### 4.5 Quality evaluation

| Benchmark | Questions | Metric |
|---|---|---|
| MMStar | 1,500 multiple choice | accuracy |
| POPE (3 splits) | 9,000 yes/no object hallucination | accuracy, F1 |
| OCRBench | 1,000 | OCRBench score |
| ChartQA (test) | 2,500 | relaxed accuracy (5 % numeric tolerance) |
| TextVQA (val) | 5,000 | VQA accuracy |
| COCO Captions (val2017 shard) | 1,000 captions | CIDEr vs 5 human captions |
| COCO detailed descriptions | 500 | CHAIR (hallucinated objects) |
| Long answers | 500 descriptions | ROUGE-L vs an FP32 reference |

Every comparison is **paired**: the same questions, prompts and greedy decoding, compared with the reference question
by question. Benchmarks use the exact McNemar test on discordant pairs. CIDEr and CHAIR use bootstrap confidence
intervals. A cross-check with the official VLMEvalKit toolkit reproduces the model card's MMStar score (50.20 against
50.67 published).

### 4.6 Reference baselines

| ID | Baseline | What it represents |
|---|---|---|
| — | HF Transformers 5.19, eager, SDPA, BF16 | the reference implementation (primary baseline) |
| O0a | + `causal-conv1d` package | existing CUDA conv kernels |
| O0b | HF static cache + `torch.compile(mode="reduce-overhead")` | PyTorch's compiler + CUDA graphs ("easy wins") |
| O0c | vLLM | serving engine with CUDA graphs and its own kernels |
| O0d | llama.cpp (GGUF) | edge-oriented C++ engine, incl. 8- and 4-bit formats |
| O1 | our static decode loop + CUDA graph, HF's kernels | **CUDA graphs only**: isolates what our kernels add |

---

## 5. Baseline characterization and profiling (Evaluation 1)

### 5.1 Baseline numbers

**RTX PRO 5000 Blackwell, BF16, HF eager, batch 1:**

| Workload | TTFT (ms) | vision / LM prefill (ms) | TPOT (ms) | J per word | Peak memory (GB) |
|---|---|---|---|---|---|
| text | 6.9 | – / 4.0 | 3.83 | 0.74 | 3.0 |
| 640×480 | 20.2 | 11.9 / 5.2 | 3.83 | 0.77 | 3.0 |
| 1280×720 | 39.8 | 24.4 / 12.1 | 3.84 | 0.83 | 3.1 |
| 1920×1080 | 116 | 73.5 / 33.9 | 3.81 | 0.89 | 3.3 |

TTFT here excludes CPU preprocessing, which adds 22–69 ms at 1080p.

**Tesla T4 (FP16):** TTFT 32 / 121 / 402 / 1,319 ms and TPOT ~20 ms. Batch 16 reaches 627 words/s.

### 5.2 Where the time goes

- **Decode is launch-bound.** Nsight Systems shows 703 kernel launches per generated word and the GPU busy only ~45 %
  of the time (~33 % on the T4). About 580 of the kernels are tiny single-block elementwise kernels. One RMSNorm in
  HF's Python code alone becomes 8 kernels.
- **TPOT is 2× the memory floor** (3.83 against 1.9 ms) and flat in context length (3.86 ms at 1,024 tokens). Batch 16
  costs only +5 % per step. Both confirm overhead, not bandwidth, as the limit.
- **GEMVs (matrix-vector products) are fine but not ideal:** ~70–80 % of peak DRAM bandwidth in Nsight Compute.
- **The first word is dominated by the vision encoder and CPU preprocessing.**
    - SigLIP2's attention is 43 % of vision time at 24 % occupancy.
    - HF passes a padding mask, which makes PyTorch choose the slower memory-efficient attention kernel (1,038 µs per
      layer at 1080p; cuDNN does it in 419 µs, flash attention without padding in 287 µs).
    - CPU preprocessing costs 25–63 ms at 1080p and is very noisy.

### 5.3 Reference engines (Blackwell, time per word)

| Engine | TPOT text / 1080p (ms) | Speed-up |
|---|---|---|
| HF eager | 3.83 / 3.81 | 1.0× |
| + causal-conv1d | 3.73 / 3.70 | 1.03× |
| torch.compile + static cache | 2.72 / 3.26 | 1.2–1.4× |
| vLLM 0.31 | 2.36 / 2.36 | 1.6× |
| llama.cpp BF16 / Q8_0 | 2.26 / 1.45 | 1.7× / 2.6× |

The existing switches remove part of the overhead. None reaches the memory floor.

---

## 6. Design and implementation

All optimizations are registered as *variants* (`src/lfm2opt/variants.py`) applied to the loaded model, so any
combination can be benchmarked and evaluated with the same scripts.

### 6.1 O1: static decode runtime with CUDA graphs (`src/lfm2opt/runtime.py`)

HF's `generate()` grows the KV cache with `torch.cat`, runs logits processors and stopping checks with host
synchronization, and launches every kernel from Python. Our `StaticDecoder` instead:

- **preallocates all decode state:**
    - the KV cache per attention layer, `[B, 8, max_len, 64]`, written in place at the current position;
    - the 3-column convolution state per conv layer;
    - the token, position and output buffers;
- **rounds `max_len` up to buckets of 256**, so shapes stay fixed and one captured graph per (batch, bucket) serves
  every step;
- **replays one CUDA graph per generated word.** Attention masks positions beyond the current one, greedy argmax runs
  on the GPU, and the next token is written straight into the input buffer, so there is no host synchronization per
  step;
- **checks for end-of-sequence every 4 steps** (an earlier version checked every 16, which wasted up to 15 steps per
  answer).

Result (Blackwell): 3.83 → 2.91 ms per word with HF's own kernels. On the Jetson: 41.9 → 27.1 ms.

### 6.2 O2–O4: fused decode kernels (`kernels/lfm2_decode.cu`)

| Kernel | Replaces | Notes |
|---|---|---|
| `add_rmsnorm` | residual add + RMSNorm (8+ kernels in HF) | one block per row, FP32 accumulation |
| `shortconv_step` | B·x, 3-tap causal conv, state shift, C·y | the gated short convolution as one kernel; no framework fuses this |
| `qk_norm_rope_kv` | q/k RMSNorm, RoPE, KV-cache write | one kernel per attention layer and step |
| `decode_attention_split` + `attn_combine` | SDPA for one query token | Flash-Decoding style split over positions, GQA-aware (4 query heads per KV head) |
| `silu_mul` | SwiGLU activation | |
| `gemv_*` | `nn.Linear` at batch 1 | see 6.3 |
| `shortconv_prefill`, `qk_norm_rope_kv_prefill_warp` | the same operations for all prompt tokens | used by the fused prefill (6.5) |

We also merged q|k|v into one projection, and w1|w3 (SwiGLU gate and up) into another, so each is a single GEMV.
Kernels per word: 703 → 149 → 123 (with the GEMV epilogues of 6.3). Blackwell: 2.91 → 2.23 ms with cuBLAS GEMVs.

### 6.3 O2d: our GEMV kernels

At batch 1 every projection is a matrix-vector product: each weight is read once and used for 2 floating-point
operations. The kernels are designed for bytes, not FLOPs:

- one warp per output row (two rows per warp on GPUs with ≤ 16 SMs, Section 6.8);
- 16-byte non-caching vector loads (`ld.global.nc.L1::no_allocate`), with 4 loads in flight per lane;
- the input vector read directly from L1/L2 instead of being staged in shared memory (the first version staged it,
  and the prologue cost more than it saved);
- **fused epilogues:**
    - the SwiGLU activation in the w1|w3 GEMV;
    - the convolution gating in the conv-input GEMV;
    - the residual add in the output projections;
- **programmatic dependent launch (PDL)** on sm_90+ GPUs, so the next kernel's prologue overlaps the previous kernel's
  tail.

Our GEMVs reach 81–97 % of peak DRAM bandwidth on the L40S, ~90 % on the Blackwell, and 99–100 of 102 GB/s inside the
model on the Jetson. With all of O1–O4 and O2d, the decode step is 94 % GEMV time at 1.09× the memory floor
(Blackwell 2.07 ms).

### 6.4 P1: GPU image preprocessing (`kernels/image_prep.cu`, `src/lfm2opt/preprocess.py`)

HF's processor resizes, tiles, normalizes and patchifies on the CPU. Two CUDA kernels reproduce it:

1. a horizontal resize;
2. a vertical resize fused with normalization and patch extraction.

They are **bit-identical** to HF's output on x86, verified on 28 image sizes and contents (`tests/test_preprocess.py`).
They use the same filter weights as ATen/Pillow, and the antialiased bicubic filter for the 3B model.

1080p preprocessing: 25–63 ms → 3.9 ms, of which the kernels take 25 µs; the rest is image decode, the host-to-device
copy and tokenization. On the Jetson's Arm CPU, HF's own resize takes a different PyTorch code path. There the
difference is at most one 8-bit pixel level.

### 6.5 O3b: fused prefill

The prompt runs through our norm, short-conv, qk-norm + RoPE + KV and SwiGLU kernels for all prompt tokens at once.
It writes straight into the decode runtime's static buffers, so there is no copy between prefill and decode. Blackwell
1080p LM prefill: 37.0 → 31.8 ms.

### 6.6 O7: the vision encoder (`src/lfm2opt/vision.py`, `kernels/vision_ops.cu`)

1. **O7a:** cuDNN attention instead of the padded memory-efficient kernel: 1080p TTFT 116 → 102 ms.
2. **O7d, fused encoder:**
    - merged q|k|v projection;
    - **padding-free flash attention**: only the valid patches of each tile are packed, using variable-length
      sequences;
    - GELU in the fc1 GEMM epilogue;
    - a fused add + LayerNorm kernel;
    - the 4304-wide MLP padded to 4352 for the INT8 path.

   Vision encoder at 1080p: 77.3 → 53.9 ms (Blackwell), as accurate as HF's BF16 path measured against FP32.
3. **Vision CUDA graph:** one graph per input shape, captured on its second use, LRU of 4. It is bit-identical. It helps
   at small images on fast GPUs; on the Jetson the encoder is compute-bound and the graph gives at most 1.07× on the
   encoder alone.

### 6.7 Quantization extension (changes the weights; evaluated separately)

| Variant | Weights | Kernel | Notes |
|---|---|---|---|
| O6 INT8 decode | INT8, one scale per output row | our INT8 GEMV | prompt and vision stay BF16 |
| INT8 everywhere | INT8 for decode, prefill and vision | **our W8A8 tensor-core GEMM** (`kernels/int8_gemm.cu`) | details below |
| O6b INT4 (round-to-nearest) | INT4, group 128 | `gemv_w4` | dropped as too lossy (86–93 % next-word agreement) |
| **INT4 GPTQ** | INT4, group 128, GPTQ | `gemv_w4` | calibration on 256 COCO test2017 images, no retraining (`src/lfm2opt/gptq.py`) |
| NVFP4 (simulated) | E2M1 with FP8 scale per 16 values | none | no more accurate than INT4 with group 32, so no kernel was written |

How "INT8 everywhere" works:
- the GEMM uses `mma.sync` s8 instructions with activation scales per token and per group of 64 channels;
- scales, bias and GELU are applied in the epilogue;
- the norm, SwiGLU and fc1 kernels write the next GEMM's INT8 input directly;
- the BF16 weight copies are dropped, which brings peak memory to 2.1 GB.

Why our own GEMM: cuBLAS INT8 writes INT32 outputs. Reading them back to apply the scales cost more than the INT8 GEMM
saved, so the gain exists only with dequantization inside the GEMM epilogue.

### 6.8 Edge-specific kernel changes (Jetson Orin NX, 8 SMs)

- **The problem.** On the Orin, INT4 was barely faster than INT8, because every 4-bit weight went through the I2F
  (int-to-float) instruction, which is quarter-rate on Ampere. With only 8 SMs, that conversion, not memory, became the
  limit.
- **Fix 1 (exact):** `__byte_perm` places each 4- or 8-bit value into the low mantissa bits of the float 2^23, and one
  FADD subtracts the bias. This replaces I2F.
- **Fix 2:** on GPUs with ≤ 16 SMs each warp computes two output rows, so every input load and conversion is reused
  twice.
- **Result:** INT4 went from 13.5 to 10.4 ms per word, with bit-identical output.

### 6.9 A memory bug found during the final study

- **Symptom:** our BF16 runtime peaked at 4.67 GB at 1080p on the Jetson, against HF's 3.26 GB. The INT8 decode and
  INT4 variants were 5.78 and 5.29 GB.
- **Diagnosis** (`profiling/mem_probe.py` and a memory trace inside the benchmark):
    - the merged q|k|v and w1|w3 matrices were built with `torch.cat` while autograd was on;
    - HF's weights are Parameters that require gradients, so the concatenation recorded an autograd graph;
    - that graph's AccumulateGrad nodes kept every original weight alive next to the merged copy: ~1.07 GB in the
      language model and 0.2 GB in the vision encoder.
- **Fix:** build the merged weights under `torch.no_grad()`, and point HF's modules at views of the merged matrices.
  HF's own forward still works on the views.
- **Result:** peak 4.67 → 3.39 GB (BF16), 5.78 → 4.51 (INT8 decode), 5.29 → 4.02 (INT4). Outputs and timings are
  unchanged.

### 6.10 Code size

| Part | Lines |
|---|---|
| CUDA kernels (`kernels/*.cu`) + C++ bindings | ~2,450 (23 `__global__` kernels) |
| Python package (`src/lfm2opt/`) | ~2,360 |
| Benchmarks, profiling, tests, scripts | the rest of the repository |

---

## 7. Correctness methodology

1. **Kernel unit tests** (`tests/test_kernels.py`): 109 tests comparing every kernel with a PyTorch reference over the
   model's shapes; most are bit-exact. The suite passes on all five GPUs (sm_75, sm_87, sm_89, sm_120, GB10).
   `tests/test_int8_gemm.py` (36 tests) and `tests/test_gptq.py` cover the quantization paths.
2. **Teacher-forced numerics** (`tests/check_runtime_numerics.py`): HF generates N tokens. Our runtime then decodes the
   same sequence, so both see identical contexts. We report the maximum logit difference and the next-word agreement,
   with the HF top-1/top-2 margin at every flip.
    - BF16 on the Jetson: 125/127, 126/127 and 127/127 at text, 640×480 and 1080p. Every flip is an exact tie (margin
      0.0).
    - INT8: 125–126/127, with flips at margins ≤ 0.125.
    - INT4 GPTQ changes the weights: 114–117/127.
3. **Bit-identity checks:** GPU preprocessing against HF (x86), and the vision graph against eager execution.
4. **Benchmarks** (Section 8.8): the end-to-end proof.

---

## 8. Results

"Ours" is the full lossless BF16 stack (`fused_gemv_pf_vfused` with GPU preprocessing) unless a quantized variant is
named.

### 8.1 End to end on the Blackwell

Mean ± standard deviation over 3 full repeats of 10 runs each. Preprocessing plus generation.

| Workload | First word, HF (CPU preprocessing) | First word, ours | Speed-up | TPOT HF → ours | J per word HF → ours |
|---|---|---|---|---|---|
| Text | 6.7 ms | **2.8 ms** | 2.4× | 3.70 → **2.07 ms** | 0.84 → **0.58** |
| 640×480 | 21.4 ms | **13.0 ms** | 1.6× | 3.70 → **2.08** | 0.87 → **0.59** |
| 1280×720 | 57 ± 14 ms | **31.6 ms** | 1.8× | 3.71 → **2.09** | 0.87 → **0.63** |
| 1920×1080 | 164 ± 15 ms | **89.9 ± 0.8 ms** | 1.8× | 3.69 → **2.12** | 0.90 → **0.63** |

At 1080p, 64.5 of the 87 ms first word are cuBLAS GEMMs running at 192 TFLOPS. That is 88 % of the best BF16 rate we
measured on this GPU (219 TFLOPS). The decode step is at 1.09× its memory floor.

### 8.2 Five GPUs

![five GPUs](figures/gpus.png)

| GPU | HF (ms/word) | Ours (ms/word) | Speed-up | Ours vs memory floor | Energy per word |
|---|---|---|---|---|---|
| RTX PRO 5000 Blackwell | 3.70 | 2.07 | 1.79× | 1.09× | −31 % |
| L40S | 8.98 | 3.29 | 2.73× | 1.22× | −48 % |
| T4 (FP16) | 21.6 | 9.03 | 2.39× | 1.24× | — |
| DGX Spark (GB10) | 15.2 | 9.88 | 1.54× | 1.15× | −36 % |
| Jetson Orin NX (40 W) | 41.85 | 26.07 | 1.60× | 1.14× | −26 % |

HF's time per word varies 11× across these machines and follows each host's CPU. Ours follows each GPU's memory
bandwidth. First word at 1080p: Blackwell 164 → 90 ms, L40S 146 → 93 ms, Jetson 1,806 → 1,390 ms.

### 8.3 The Jetson: every engine

![Jetson engines](figures/jetson_engines.png)

| Engine | Weights | Time per word (ms) | vs HF | First word, text (ms) | First word, 640×480 (ms) | First word, 1080p (ms) | Energy per word (J) | Peak memory (GB) |
|---|---|---|---|---|---|---|---|---|
| HF transformers | BF16 | 41.85 | 1.00× | 61.9 | 246 | 1,806 | 0.804 | 3.26 |
| torch.compile (reduce-overhead) | BF16 | 30.16 | 1.39× | 65.8 | 249 | 1,829 | 0.670 | 3.26 |
| llama.cpp | BF16 | 29.64 | 1.41× | 83.8 | 457 | 3,222 | 0.710 | – |
| **CUDA graph only (our loop, HF kernels)** | BF16 | 27.06 | 1.55× | 50.7 | 232 | 1,784 | 0.662 | 3.30 |
| **Ours** | BF16 | **26.07** | **1.60×** | **43.7** | **169** | **1,390** | **0.597** | 3.39 |
| llama.cpp Q8_0 | INT8 | 15.90 | 2.63× | 41.7 | 438 | 3,163 | 0.390 | – |
| Ours, INT8 decode | INT8 | 13.44 | 3.11× | 31.2 | 169 | 1,431 | 0.354 | 4.51 |
| Ours, INT8 everywhere | INT8 | 13.43 | 3.12× | 27.9 | 190 | 1,647 | 0.354 | 2.19 |
| llama.cpp Q4_K_M | 4–6 bit | 13.22 | 3.17× | 36.6 | 435 | 3,239 | 0.309 | – |
| llama.cpp Q4_0 | INT4 | 10.56 | 3.96× | 36.7 | 436 | 3,163 | 0.250 | – |
| **Ours, INT4 GPTQ** | INT4 | **10.30** | **4.06×** | 44.8 | **168** | 1,458 | 0.263 | 4.02 |

**vLLM could not run on the Orin with this software stack.** The newest vLLM for Jetson (0.20, CUDA 13; PyTorch pinned to 2.10, the version it is built against) contains GPU code for sm_110 (Jetson Thor) and sm_120 (Blackwell) but almost none for sm_87, and fails with "no kernel image is available". Orin builds exist only for JetPack 6 (CUDA 12.6), which did not install on our JetPack 7.2 board. On the Blackwell, vLLM needs 2.36 ms per word against our 2.07 (Section 5.3).

What the comparison shows:

- **CUDA graphs are most of the per-word gain on this board.** HF spends ~15 ms of each word in Python and kernel
  launches on the Arm CPU. Our CUDA graph alone, with HF's own kernels, removes that (41.9 → 27.1 ms). torch.compile
  reaches 30.2 ms, because `generate()` still does per-token Python work.
- **On top of the graph, our kernels add 1.04× per word and 10 % less energy per word.** They also add the whole
  first-word gain (232 → 169 ms at 640×480), which graph-only approaches leave to HF. On the Blackwell the same kernels
  add 1.41× on top of the graph (2.92 → 2.07 ms). The Orin's graph-only runtime is already at 1.18× its memory floor,
  so little is left per word.
- **llama.cpp** is competitive per word, but its image path is slow on this GPU (prompt processing ~1.2 ms per token):
  its first word with an image is 2.3–2.7× ours.
- **4-bit:** our GPTQ INT4 is on par with llama.cpp's Q4_0 per word (10.30 against 10.56 ms) and 2.6× faster to the
  first word with an image. For text-only prompts llama.cpp is faster (36.7 against 44.8 ms), because our INT4 variant
  still reads the prompt with BF16 weights.
- Prompt token counts are identical across engines (18 / 252 / 2,327), so the comparison is like for like.

### 8.4 Ablations: one optimization at a time

![Jetson ablation](figures/jetson_ablation.png)

**Jetson Orin NX, 40 W** (time per word; first word including preprocessing; energy per word; peak memory):

| Step | Time per word (ms) | vs HF | First word 640×480 (ms) | First word 1080p (ms) | J per word | Peak memory (GB) |
|---|---|---|---|---|---|---|
| HF transformers | 42.29 | 1.00× | 244 | 1,816 | 0.811 | 3.26 |
| + static decode + CUDA graph | 27.24 | 1.55× | 235 | 1,815 | 0.669 | 3.30 |
| + fused kernels (cuBLAS GEMV) | 25.76 | 1.64× | 235 | 1,828 | 0.654 | 3.32 |
| + our GEMV (epilogues) | 26.33 | 1.61× | 237 | 1,820 | 0.606 | 3.33 |
| + fused prefill | 26.08 | 1.62× | 210 | 1,696 | 0.604 | 3.39 |
| + fused vision encoder | 25.96 | 1.63× | 181 | 1,464 | 0.604 | 3.39 |
| + GPU preprocessing (full BF16 stack) | 25.67 | 1.65× | 171 | 1,422 | 0.602 | 3.33 |
| + vision-encoder CUDA graph | 26.07 | 1.62× | 170 | 1,422 | 0.606 | 3.39 |

**Cumulative speed-up per word on three GPUs:**

| Step | Blackwell | L40S | Jetson |
|---|---|---|---|
| + CUDA graph | 1.27× | 2.10× | 1.55× |
| + fused kernels | 1.66× | 2.56× | 1.64× |
| + our GEMV | 1.78× | 2.69× | 1.61× |
| full stack | 1.78× | 2.68× | 1.65× |

**First word at 1080p**, HF → full stack: L40S 145 → 90 ms (the fused vision encoder takes 139 → 113, GPU
preprocessing 113 → 90); Jetson 1,816 → 1,422 ms.

Observations:
- The CUDA graph is the largest single step everywhere.
- Fused kernels and our GEMV matter most on the fast GPUs, where launches and GEMV efficiency are a larger share of
  each word.
- On the Jetson our GEMV is ~2 % slower than cuBLAS per word in the model, but uses 7 % less energy, so we keep it.
  In the isolated microbenchmark it is the faster one (Section 8.10).
- The first-word gains come from the fused prefill, the fused vision encoder and GPU preprocessing.

### 8.5 Sweeps on the Jetson

![Jetson sweeps](figures/jetson_sweeps.png)

**Time per word vs answer length** (text prompt):

| Engine | 32 words | 128 words | 512 words |
|---|---|---|---|
| HF | 42.15 | 42.28 | 42.43 |
| Ours BF16 | 25.65 | 25.96 | 25.25 |
| Ours INT4 GPTQ | 9.97 | 10.30 | 10.43 |

The curves are flat: only 6 of 16 layers have a KV cache, so weight reads dominate at every length.

**First word vs image size** (including preprocessing):

| Engine | Text | 640×480 | 1280×720 | 1920×1080 |
|---|---|---|---|---|
| HF | 63.4 | 250 | 653 | 1,814 |
| CUDA graph only | 51.3 | 233 | 631 | 1,795 |
| Ours BF16 | 44.2 | 169 | 479 | 1,393 |
| Ours INT8 everywhere | 27.9 | 189 | 571 | 1,647 |

The gain falls from 1.48× (640×480) to 1.30× (1080p). With more tiles the vision encoder's large matrix
multiplications dominate, and on 8 SMs they are compute-bound.

**Batch size** (text, 128 words per request; time per step / words per second):

| Engine | Batch 1 | Batch 2 | Batch 4 | Batch 8 |
|---|---|---|---|---|
| HF | 42.9 / 23 | 43.3 / 46 | 43.4 / 92 | 43.6 / 183 |
| Ours BF16 | 25.8 / 39 | 26.9 / 74 | 27.5 / 146 | 26.0 / 307 |
| Ours INT8 | 13.3 / 75 | 14.3 / 140 | 19.3 / 207 | 37.1 / 216 |

- **BF16:** batching is almost free, because all requests share one weight read: 307 words/s at batch 8.
- **INT8:** its step time grows with the batch. Each weight is still read and converted once per step, but the
  multiply-adds grow with the batch, and our INT8 kernel does them on the CUDA cores; on 8 SMs that arithmetic becomes
  the limit. BF16 at batch ≥ 8 switches to cuBLAS's tensor-core GEMM, which absorbs the extra math.
- **Implication:** INT8 is the choice for a single stream; BF16 is better for several streams (for example several
  cameras).
- **On the Blackwell**, batched decode (640×480) reaches 2,929 words/s at batch 4 (HF 1,039) and ~5,900 at batch 16
  (HF 3,987).

### 8.6 Energy

![decode energy](figures/decode_energy.png)

| GPU | HF → ours BF16 → INT8 → INT4 (J per word) |
|---|---|
| Blackwell (GPU) | 0.84 → 0.58 → 0.32 → 0.22 (RTN) |
| L40S (GPU) | 1.43 → 0.76 → 0.45 → 0.32 (GPTQ) |
| DGX Spark | 0.33 → 0.21 → 0.12 |
| Jetson (whole module) | 0.804 → 0.597 → 0.354 → 0.263 |

Shorter, fully busy kernels cost less energy than a long, mostly idle run. On the Jetson, the CUDA graph saves 18 % and
our GEMV a further 7 %. In the demo (8 real images, whole answers), ours BF16 uses 66 % of HF's energy per answer on the
L40S and 80 % on the Jetson in MAXN mode. INT8 uses 49 % and 59 %.

### 8.7 Memory

| Variant (Jetson, 1080p request) | Peak memory | Resident |
|---|---|---|
| HF | 3.26 GB | BF16 weights (2.97 GB) + activations |
| Ours BF16 | 3.39 GB | same weights (merged projections share storage) + CUDA-graph buffers |
| Ours INT8 decode | 4.51 GB | BF16 weights (prompt, vision) + INT8 copy of the language model |
| Ours INT4 GPTQ | 4.02 GB | BF16 weights + INT4 copy |
| **Ours INT8 everywhere** | **2.19 GB** | INT8 weights only |

The numbers come from PyTorch's allocator. llama.cpp's model files are 2.34 (BF16), 1.25 (Q8_0), 0.70 (Q4_0) and 0.73
(Q4_K_M) GB, plus a 0.86 GB vision projector. We tried a whole-process system-memory measurement on the Jetson but did
not use it: the board's available-memory counter treats memory-mapped weights as reclaimable cache and catches one-off
spikes while a model loads.

### 8.8 Quality

![quality](figures/quality.png)

**Full test sets, L40S** (19,000 questions; scores in %):

| Benchmark | n | HF | Ours BF16 | INT8 decode | INT8 everywhere | INT4 GPTQ |
|---|---|---|---|---|---|---|
| MMStar | 1,500 | 49.20 | 49.27 | 49.20 | 49.13 | 49.27 |
| POPE | 9,000 | 89.12 | 89.10 | 89.10 | 89.20 | 89.10 |
| OCRBench | 1,000 | 79.80 | 80.00 | 79.90 | 79.60 | 79.30 |
| ChartQA | 2,500 | 80.08 | 80.00 | 79.96 | 79.72 | 80.04 |
| TextVQA | 5,000 | 81.16 | 81.03 | 81.02 | 80.98 | 80.83 |
| COCO CIDEr | 1,000 | 122.8 | 123.3 | 123.3 | 123.3 | 122.2 |
| CHAIR_i (lower is better) | 500 | 5.78 % | 5.69 % | 5.79 % | 5.86 % | 5.89 % |

- **No difference is significant.** McNemar p ≥ 0.09 for BF16, and the bootstrap confidence intervals for CIDEr and
  CHAIR contain 0.
- **94.7–99.7 % of BF16 answers are word-for-word identical.** The rest are BF16 near-ties that flip in both directions
  about equally often (35 in our favour, 30 against, in one count).
- **Plain round-to-nearest INT4 did lose accuracy** (TextVQA −0.6 points, p = 0.002; CIDEr −4.5). GPTQ removes the
  loss.
- **The Blackwell full-set run** gives the same picture: BF16 within −0.27 to +0.30 points, all p ≥ 0.48.
- **VLMEvalKit cross-check (MMStar):** baseline 50.20, ours 49.87 (p = 0.33).
- **Long answers** (500 descriptions, ROUGE-L against FP32):
    - ours BF16 stays as close to FP32 as HF's own BF16 (0.814 against 0.823, not significant);
    - INT8 everywhere words long answers differently (ROUGE-L −0.056), mostly through W8A8 in the vision encoder;
    - yet it scores the same against human references (CIDEr, CHAIR).
- **LFM2.5-VL-3B** (500 questions per benchmark): the same kernels, unchanged, stay within ±0.4 points.

**On the Jetson** (1,000 questions, 200 per benchmark, paired against HF on the board):

| Engine | Weights | MMStar | POPE | OCRBench | ChartQA | TextVQA | Mean | Δ vs HF | Smallest McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| HF | BF16 | 52.5 | 86.0 | 79.0 | 79.5 | 78.1 | 75.0 | — | — |
| Ours | BF16 | 52.5 | 86.5 | 79.0 | 79.5 | 78.1 | 75.1 | +0.1 | 1.000 |
| Ours | INT8 decode | 52.5 | 86.5 | 79.0 | 79.0 | 78.5 | 75.1 | +0.1 | 1.000 |
| Ours | INT8 everywhere | 52.0 | 86.0 | 78.5 | 78.5 | 78.9 | 74.8 | −0.2 | 0.500 |
| Ours | INT4 GPTQ | 51.5 | 86.5 | 79.0 | 79.5 | 79.0 | 75.1 | +0.1 | 0.500 |
| llama.cpp | Q8_0 | 51.0 | 86.0 | 79.5 | 80.5 | 77.8 | 75.0 | −0.1 | 0.375 |
| llama.cpp | Q4_0 | 50.0 | 87.5 | 77.0 | 79.5 | 79.0 | 74.6 | −0.4 | 0.219 |
| llama.cpp | Q4_K_M | 49.5 | 86.5 | 79.0 | 80.0 | 78.1 | 74.6 | −0.4 | 0.263 |

### 8.9 Quantization trade-offs

| | Ours BF16 | INT8 decode | INT8 everywhere | INT4 GPTQ |
|---|---|---|---|---|
| Jetson time per word | 26.1 ms (1.6×) | 13.4 ms (3.1×) | 13.4 ms (3.1×) | 10.3 ms (4.1×) |
| L40S time per word | 3.30 ms (2.7×) | 1.79 ms (5.0×) | 1.79 ms (5.0×) | 1.06 ms (8.5×) |
| Jetson first word, 640×480 | 169 ms | 169 ms | 190 ms | 168 ms |
| Jetson energy per word | 0.60 J | 0.35 J | 0.35 J | 0.26 J |
| Peak memory | 3.4 GB | 4.5 GB | **2.2 GB** | 4.0 GB |
| Quality (full sets) | n.s. | n.s. | n.s. (long answers reworded) | n.s. (RTN INT4: significant loss) |

- INT8 everywhere saves memory but is slower for images on the Jetson.
- Our grouped-scale INT8 GEMMs take 1,268 ms per 1080p request against cuBLAS BF16's 1,159 ms
  (`tests/test_int8_gemm.py`), because quantizing the activations and the INT8 tensor cores' gain do not pay off on
  8 SMs.
- On the L40S the same kernels cut the 1080p first word from 84.5 to 72.4 ms.

### 8.10 Kernel level

**GEMV microbenchmark on the Jetson** (batch 1, model shapes, > 400 MB of distinct weights so nothing comes from cache):

| Matrix (N × K) | cuBLAS BF16 (µs) | ours BF16 | ours INT8 | ours INT4 | GB/s BF16 / INT8 / INT4 |
|---|---|---|---|---|---|
| qkv (3072 × 2048) | 207 | 207 | 102 | 72 | 61 / 61 / 44 |
| o / conv out (2048 × 2048) | 101 | 91 | 52 | 45 | 92 / 80 / 46 |
| conv in (6144 × 2048) | 274 | 276 | 135 | 120 | 91 / 93 / 53 |
| w1\|w3 (16384 × 2048) | 829 | 725 | 362 | 297 | 93 / 93 / 56 |
| w2 (2048 × 8192) | 385 | 373 | 199 | 127 | 90 / 84 / 66 |
| lm_head (65536 × 2048) | 3,449 | 2,993 | 1,493 | 1,152 | 90 / 90 / 58 |

The first shape measured (qkv) is slower than on other days (137 µs on Nov 17): in the 40 W mode the clocks are not
locked and are still ramping up at the start of the run.

**Nsight Compute inside the model on the Jetson.** The throughput counters read 0 on this board, so bandwidth = bytes
divided by kernel time.

| Weights | lm_head | w1\|w3 |
|---|---|---|
| BF16 | 100 GB/s | 99 GB/s |
| INT8 | 99 GB/s | 94 GB/s |
| INT4 GPTQ | 58 GB/s | 56 GB/s |

BF16 and INT8 are at the 102 GB/s limit. INT4 is compute-bound on 8 SMs.

**Nsight Systems on the Jetson:** HF issues 22,644 kernel launches for a 32-word answer at ~27 µs of CPU each, about
19 ms of CPU per word. Ours issues 31.

**Elsewhere:** our GEMVs reach 81–97 % of the L40S's DRAM bandwidth (Nsight Compute). On the Blackwell the fused decode
step is 94 % GEMV at ~90 % of the measured read roof.

### 8.11 Generalization to LFM2.5-VL-3B

The same kernels, unchanged (30 layers, a 10,752-wide MLP):

| GPU | Variant | Time per word |
|---|---|---|
| Blackwell | HF | 6.50 ms |
| Blackwell | fused (cuBLAS GEMV) | 4.95 ms |
| Blackwell | full BF16 stack | 4.6 ms (floor ~4.2) |
| Blackwell | INT8 | 2.50 ms |
| L40S | HF → ours | 15.1 → 7.5 ms (2.0×) |

Quality stays within ±0.4 points.

### 8.12 Demonstration

The demo replays real answers at their measured per-token GPU timestamps (`demo/record.py`, `demo/render.py`). It
shows HF, ours BF16 and ours INT8 side by side on 8 real images, from a 148×60 icon to a 35-megapixel photo:

| Recording | Ours BF16 (time to the complete answer, energy) | Ours INT8 |
|---|---|---|
| L40S | 2.2× faster, 66 % of HF's energy (up to 4.8× on a long description) | 3.1×, 49 % |
| Jetson Orin NX (MAXN) | 1.46×, 80 % | 1.79×, 59 % |

`demo/live_jetson.sh` and `demo/live_l40.sh` re-run the same cases live with the same measuring code.

### 8.13 Power modes on the Jetson

Ours: 26.0 ms in MAXN with locked clocks against 26.1 ms at 40 W. HF: 40.5 against 41.9 ms. Our runtime is
memory-bound and does not depend on the power mode. HF is CPU-bound and gains 3 % from MAXN's faster CPU. We use 40 W
because the board has no fan.

---

## 9. What did not work

| Attempt | Result | Reason |
|---|---|---|
| INT4, round-to-nearest | TextVQA −0.6 pts (p = 0.002), CIDEr −4.5 | too coarse without error compensation → GPTQ |
| NVFP4 (Blackwell 4-bit float) | no more accurate than INT4 with group 32 | no kernel written |
| FP8 vision GEMMs (`torch._scaled_mm`) | 1080p TTFT 97 → 136 ms | separate activation-quantization kernels cost more than they save |
| `torch.compile` on the vision encoder | 97.8 → 118 ms | Inductor's GEMM and attention choices lose to cuBLAS + cuDNN |
| cuBLAS INT8 for prefill / vision | slower than BF16 | INT32 output must be read back to apply scales → our own epilogue GEMM |
| First fused-epilogue GEMV | 3 % slower | fewer loads in flight per row; redesigned (two warps per row pair) |
| INT8 for the first word on the Jetson | 1080p 1.65 s against 1.48 s BF16 | quantization kernels cost more than INT8 tensor cores save on 8 SMs |
| Vision-encoder CUDA graph on the Jetson | ≤ 1.07× on the encoder, no end-to-end gain | encoder compute-bound |
| Our GEMV vs cuBLAS on the Jetson, in the model | ~2 % slower per word (kept for −7 % energy) | — |
| EOS check every 16 steps | up to 15 wasted steps per answer (~0.4 s on the Jetson) | now every 4 steps |

---

## 10. Discussion, limitations and threats to validity

**What we learned:**

- **Measure first.** At batch 1 the GPU mostly waits. The single largest gain on every GPU came from removing launch
  overhead (CUDA graph: 1.27–2.10×), not from faster arithmetic.
- **Once overhead is gone, bytes are the limit.** Our GEMVs bring BF16 decode to 1.09–1.24× of each GPU's memory floor;
  further per-word gains need fewer bytes (quantization).
- **Small GPUs have different bottlenecks.**
    - The same INT4 kernel that is memory-bound on an L40S is compute-bound on the Orin's 8 SMs.
    - INT8 activation quantization does not pay off there.
    - INT8 stops scaling with batch size.
    - Only profiling on the target board revealed these.
- **Quality must be proven, not assumed.** Paired tests on full benchmark sets distinguish BF16 rounding noise from real
  loss. RTN INT4 looked fine on next-word agreement but lost accuracy on TextVQA. Long answers need reference-based
  scoring (CIDEr, CHAIR), because wording changes are not errors.
- **Memory must be measured too.** An innocuous `torch.cat` with autograd on kept 1.3 GB of duplicate weights alive.

**Limitations:**

- The first word for large images on the Jetson is compute-bound (1.30× at 1080p). Reducing the vision encoder's
  arithmetic (fewer tiles, better INT8 for small GPUs) would change accuracy or needs more kernel work.
- INT4 reads the prompt with BF16 weights. An INT4 prompt pass would help short prompts.
- Batch sizes beyond 8 and long contexts (> 4k tokens) were not studied in depth.
- On the Jetson, quality was measured on a 1,000-question subset; the full sets were run on the L40S.

**Threats to validity:**

- **Thermals.** The Jetson has no fan, and an overnight run on a hot board inflated HF's time (51.4 ms). All Jetson
  numbers reported here come from cool, guarded runs in one 40 W session.
- **Clocks** are not locked in the 40 W mode. Medians of 5 runs after warm-ups, and the flat sweeps, show the noise is
  small, but the first shape of the GEMV microbenchmark is affected.
- **vLLM on the Jetson** needed a pinned PyTorch 2.10 environment (the mirror's wheel is built against it), with
  matching `torchvision` and FlashInfer versions.
- **Different engines use different weight files** (llama.cpp's GGUF against the safetensors), so their quality is
  compared on the same questions rather than token by token.

---

## 11. Conclusion and future work

**Conclusion.**
- We made LFM2.5-VL-1.6B 1.5–2.7× faster per word on five GPUs, with the original weights and unchanged answers, at
  1.1–1.2× each GPU's memory floor.
- The first word with a full-HD image is 1.3–1.8× faster, and energy per word is 25–48 % lower.
- On the Jetson Orin NX our BF16 runtime is the fastest of all engines we tested.
- With GPTQ INT4 it matches llama.cpp's 4-bit speed per word and answers image questions 2.6× faster.
- Every optimization is measured in an ablation, every claim is backed by result files in the repository, and every
  quality claim by a paired statistical test.

**Future work:**
- an INT4 prompt pass;
- less vision-encoder arithmetic on small GPUs (adaptive tiling; INT8 with per-token scales tuned for few SMs);
- a multi-stream server on the board using BF16 batching;
- newer edge GPUs (Jetson Thor);
- speculative decoding to use the idle compute of the memory-bound decode step.

---

## 12. Appendix

### 12.1 Reproducing the results

```bash
# environment (any NVIDIA GPU; the Jetson has its own setup)
bash scripts/setup_env.sh                       # or scripts/jetson/setup.sh, scripts/spark/setup.sh
python tests/test_kernels.py                    # 109 kernel tests

# benchmarks (HF vs ours, any GPU)
python benchmarks/bench.py --workloads text,img_small,img_fhd --gen-lens 1,128 \
    --variants baseline,fused_gemv_pf_vfused --preprocess gpu
python benchmarks/summarize.py results/raw/<run>
TAG=<gpu> bash scripts/ablation.sh              # one optimization at a time

# quality
python benchmarks/eval_quality.py --variants baseline,fused_gemv_pf_vfused+gpuprep
python benchmarks/eval_compare.py results/eval/<run> --md

# Jetson: reference engines and the full study
bash scripts/jetson/setup_refs.sh
STEPS="hf compile graph ours vllm vllm_eager llama" bash scripts/jetson/refs.sh
STEPS="tests ablation sweep_len sweep_img batch gemv quality_int8 quality_llama" bash scripts/jetson/study.sh
python benchmarks/jetson_report.py --write-doc  # figures + tables of docs/jetson_results.md
```

### 12.2 Repository map

| Path | Contents |
|---|---|
| `kernels/` | CUDA kernels: decode/prefill (`lfm2_decode.cu`), INT8 GEMM (`int8_gemm.cu`), preprocessing (`image_prep.cu`), vision (`vision_ops.cu`) |
| `src/lfm2opt/` | runtime (`runtime.py`), variants, vision encoder, GPU preprocessing, INT8 / GPTQ, energy measurement |
| `benchmarks/` | `bench.py`, `summarize.py`, `eval_quality.py`, `eval_compare.py`, reference engines (`ref_vllm.py`, `ref_llamacpp_server.py`, `eval_llamacpp.py`), report generators |
| `profiling/` | Nsight Systems / Compute scripts, microbenchmarks, probes |
| `tests/` | kernel unit tests, numerics checks |
| `scripts/` | GPU-server suite, SLURM jobs (L40S), Colab, DGX Spark, Jetson |
| `demo/` | demo recording and rendering, live re-run scripts |
| `results/raw/`, `results/eval/`, `profiling/reports/` | every measurement, self-describing |
| `docs/experiment_log.md` | dated record of every experiment, including failures |
| `docs/jetson_results.md` | the full Jetson study |

### 12.3 Timeline

| Dates | Phase |
|---|---|
| Oct 7–13 | model selection; harness; baseline and profiling on T4 and Blackwell; reference engines |
| Oct 13–22 | Evaluation 1; O1 CUDA graph, O2–O4 fused kernels, GEMV, preprocessing, vision; quality evaluation |
| Oct 22 – Nov 11 | L40S reproduction, INT8 everywhere (own INT8 GEMM), long-answer quality, demo video |
| Nov 12–17 | DGX Spark; GPTQ INT4 and NVFP4; Jetson bring-up and deployment; edge INT4 fix; Evaluation 2 |
| Nov 17 – Dec 4 | full Jetson study: every reference engine, CUDA-graphs-only baseline, ablation, sweeps, quality vs llama.cpp, memory fix |

### 12.4 References

- Liquid AI. *LFM2 Technical Report.* arXiv:2511.23404, 2025.
- M. Tschannen et al. *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding,
  Localization, and Dense Features.* 2025.
- W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM).* SOSP 2023.
- T. Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
  T. Dao. *FlashAttention-2.* 2023. T. Dao et al. *Flash-Decoding for long-context inference.* 2023.
- T. Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS 2022.
- G. Xiao et al. *SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs.* ICML 2023.
- E. Frantar et al. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023.
- J. Lin et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* MLSys 2024.
- G. Gerganov et al. *llama.cpp.* github.com/ggml-org/llama.cpp.
- S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model.* CACM 2009.
- R. Vedantam et al. *CIDEr: Consensus-based Image Description Evaluation.* CVPR 2015.
- A. Rohrbach et al. *Object Hallucination in Image Captioning (CHAIR).* EMNLP 2018.
- Y. Li et al. *Evaluating Object Hallucination in Large Vision-Language Models (POPE).* EMNLP 2023.
