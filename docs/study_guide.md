# Study Guide: The Whole Project in Simple Terms

**Optimizing LFM2.5-VL-1.6B for edge devices: CS3.406, Team 21**

This guide explains everything we did, from the very basics, so that anyone on the team can explain any part of the
project in the viva. Every idea is explained in plain words first, then with the actual numbers we measured. The full
technical details are in the project report (`report/project_report.md`) and in the experiment log
(`docs/experiment_log.md`).

---

## Part 1: What we were working on

### 1.1 What is a vision-language model?

A vision-language model (VLM) is a neural network that can look at an image and answer a question about it in words.
You give it a photo and "What is in this picture?", and it writes "Two cats sleeping on a red couch."

It works in steps:

1. **Image preprocessing.** The photo is resized, cut into square tiles of 512×512 pixels (plus one small "thumbnail"
   of the whole image), and each tile is cut into small 16×16-pixel patches. The pixel values are normalized.
2. **Vision encoder.** A transformer network (here SigLIP2, 27 layers, ~400 million parameters) turns the patches into
   vectors that describe what is in the image.
3. **Projector.** A small network turns those vectors into "image tokens" that the language model can read, like
   words. A 640×480 photo becomes 234 image tokens; a 1920×1080 photo becomes 2,300.
4. **Language model, prefill.** The language model (here LFM2, 1.2 billion parameters) reads the image tokens and the
   question all at once and prepares its internal memory.
5. **Language model, decode.** It writes the answer one token (roughly one word) at a time. Each new word needs one
   full pass through the language model.

### 1.2 Our model: LFM2.5-VL-1.6B

We used LiquidAI's LFM2.5-VL-1.6B. It has 1.6 billion parameters (numbers learned in training), which take 3.2 GB in
BF16 (2 bytes per number). We chose it for three reasons:

- it is small enough for an edge board with 16 GB of memory;
- small models suffer the most from overhead, so there is the most to gain;
- its language model is unusual: 10 of its 16 layers are **gated short convolutions** instead of attention. No existing
  framework has optimized kernels for that operation, so we could contribute something new.

**The gated short convolution, in simple words.** For each word position the layer makes three vectors (B, C, x). It
multiplies B and x, mixes the result with the same quantity from the previous two positions (a tiny "convolution" over
3 positions), and multiplies by C. To generate the next word it only needs to remember the last 3 positions, which is
much less than attention needs.

**Attention layers** (the other 6) look back at all previous words. They store each past word's "keys" and "values" in
a **KV cache** so they do not recompute them.

### 1.3 What problem did we solve?

On an edge device (a robot, a camera, a phone-class computer) one user is served at a time. This is called **batch
size 1**. The standard code (Hugging Face Transformers) is written for flexibility, not for this case. At batch 1 it
wastes most of the GPU's time:

- the GPU sits idle waiting for the CPU to tell it what to do next;
- each word costs about twice the theoretical minimum time;
- the first word for a big photo is slowed down by image processing on the CPU and an inefficient vision encoder.

Our goal: make the model faster and more energy-efficient at batch 1, on NVIDIA GPUs down to an edge board, **without
changing its answers**.

---

## Part 2: GPU basics you need

### 2.1 What a GPU is made of

- **SMs (streaming multiprocessors):** the GPU's processing units. A big datacenter GPU has 100+ SMs; our Jetson Orin
  NX has only **8**.
- **Memory (DRAM):** where the model's weights live. How fast the GPU can read it is the **memory bandwidth**. The
  RTX PRO 5000 Blackwell reads ~1,230 GB per second; the Jetson reads 102 GB per second.
- **Tensor cores:** special units for fast matrix multiplication, especially in low precision.

### 2.2 Kernels and launches

A **kernel** is one small program that runs on the GPU (for example "add these two vectors" or "multiply this matrix
by this vector"). The CPU **launches** kernels one after another. Each launch costs the CPU a few microseconds,
**even if the kernel itself is tiny**. On the Jetson's slower Arm CPU it costs ~27 µs.

If the GPU work per kernel is smaller than the launch cost, the GPU finishes and then waits for the next launch. That
is exactly what happens at batch 1.

### 2.3 Memory-bound vs compute-bound

Every kernel does two things: it **moves bytes** from memory and it **computes** with them.

- **Memory-bound:** the kernel spends its time waiting for data. Making the arithmetic faster does not help; only
  moving fewer bytes, or moving them more efficiently, helps.
- **Compute-bound:** the kernel spends its time calculating. Only fewer or faster calculations help.

**Writing one word is memory-bound.** For each new word, every weight of the language model must be read once
(2.34 GB in BF16), but each weight is used for only 2 operations (one multiply, one add). That is very little math per
byte. So the minimum time per word is:

> **memory floor = bytes to read ÷ memory bandwidth**

| GPU | Bandwidth | BF16 floor per word |
|---|---|---|
| RTX PRO 5000 Blackwell | ~1,230 GB/s | 1.9 ms |
| L40S | ~864 GB/s | 2.7 ms |
| T4 | 320 GB/s | 7.3 ms |
| DGX Spark | 273 GB/s | 8.6 ms |
| Jetson Orin NX | 102 GB/s | 22.9 ms |

No software can write a word faster than this floor without changing the weights. So the floor is the natural
yardstick: "how close to the floor are we?"

**Reading the image and the prompt is compute-bound.** All prompt tokens are processed at once (big matrix × matrix
products), so there is a lot of math per byte.

### 2.4 Precision: BF16, INT8, INT4

- **BF16** (brain floating point, 16 bits = 2 bytes): the model's original format. Our main results all use BF16, so
  the answers do not change.
- **INT8** (8-bit integers, 1 byte): each weight is stored as a small integer plus a shared "scale" factor. Half the
  bytes of BF16, so about half the time per word, but the weights change slightly.
- **INT4** (4 bits, half a byte): a quarter of the bytes, but coarser, so it can lose accuracy unless done carefully.

---

## Part 3: How we worked

### 3.1 Method: measure first

```
Baseline → Benchmark → Profile → Find the bottleneck → Optimize → Benchmark again → Check quality
```

We never optimized something because we guessed it was slow. Every change was triggered by a measurement and checked
by a measurement.

### 3.2 Hardware

| Machine | What we used it for |
|---|---|
| RTX PRO 5000 Blackwell (course server, 2-hour slots) | main measurements for Evaluations 1–2 |
| L40S (course cluster) | second GPU type; the large quality evaluations |
| T4 (Google Colab) | development and debugging, so server time was used only for measuring |
| DGX Spark | a newer edge-class GPU |
| Jetson Orin NX 16GB (our team's board) | the real edge target: 8 SMs, 102 GB/s, shared CPU/GPU memory, **no fan** |

### 3.3 What we measured

- **Time to first word (TTFT):** how long until the first word appears, including image preprocessing.
- **Time per word (TPOT):** how fast the answer streams after that.
- **Energy per word:** from the GPU's energy counter, or on the Jetson from the board's power sensor (INA3221) sampled
  every 5 ms.
- **Peak memory:** the most GPU memory used during a request.
- **Bandwidth per kernel:** what fraction of the memory bandwidth a kernel achieves.
- **Accuracy:** on standard benchmarks.

Fixed test inputs:
- a text-only question;
- a 640×480 photo (1 tile);
- a 1280×720 photo (3 tiles);
- a 1920×1080 photo (9 tiles).

Each measurement took 2 warm-up runs and then the median of 5–10 runs. Every result folder records the GPU, the
software versions and the exact code version.

### 3.4 Profiling tools

| Tool | What it shows | What it told us |
|---|---|---|
| **Nsight Systems** | a timeline of CPU and GPU activity | 703 kernel launches per word; GPU idle 55 % |
| **Nsight Compute** | details of one kernel: bandwidth, occupancy | the matrix-vector kernels reach only 70–80 % of bandwidth; padded vision attention at 24 % occupancy |
| **PyTorch profiler** | time per operation type | which stages dominate the first word |
| **Our microbenchmarks** | one kernel in isolation at the model's real sizes | how close each kernel is to the hardware limit |

**Occupancy** means how many groups of threads an SM keeps busy at once. Low occupancy means the SM cannot hide memory
delays, so it waits.

---

## Part 4: The baseline and what was wrong with it (Evaluation 1)

On the RTX PRO 5000 Blackwell, Hugging Face Transformers took:

| Input | First word | Time per word |
|---|---|---|
| text only | 6.9 ms | 3.83 ms |
| 640×480 | 20.2 ms | 3.83 ms |
| 1920×1080 | 116 ms (+ 22–69 ms of CPU preprocessing) | 3.81 ms |

What was wrong:

1. **Writing each word took 3.83 ms against a 1.9 ms floor**, 2× slower than possible.
2. **703 kernel launches per word.** About 580 were tiny kernels doing simple element-wise work. One normalization step
   (RMSNorm) alone became 8 separate kernels in Hugging Face's Python code.
3. **The GPU was busy only 45 % of the time.** It waited for the CPU.
4. **Batch 16 cost only 5 % more per step than batch 1.** That proves the time was overhead, not real work.
5. **The first word:**
    - CPU image preprocessing took 25–63 ms for a full-HD photo;
    - the vision encoder's attention used a slow kernel, because Hugging Face passes a "padding mask" for the
      partially empty thumbnail tile, which forces PyTorch onto a slower algorithm.

We also measured the existing "easy" options. None reached the floor:

| Option | Time per word |
|---|---|
| torch.compile | 2.72 ms |
| vLLM | 2.36 ms |
| llama.cpp BF16 | 2.26 ms |

---

## Part 5: What we built, explained simply

### 5.1 CUDA graph decode (O1): stop waiting for the CPU

**Idea.** A CUDA graph is like recording a macro: you record the whole list of kernels for one word once, and then
replay it with a single command. The CPU no longer launches 700 kernels one by one; the GPU runs them back to back.

**The catch.** A graph needs fixed shapes and fixed memory addresses, but Hugging Face grows its KV cache with every
word. So we wrote our own decode loop, the `StaticDecoder`:

- the KV cache is allocated once, at a fixed size rounded up in steps of 256, and filled in place;
- the convolution layers keep a fixed 3-position memory;
- picking the next word (greedy argmax) happens on the GPU, and the chosen word is written straight into the next
  step's input, with no round trip to the CPU;
- we check for the end of the answer only every 4 steps, so the CPU rarely has to wait.

**Result.** Blackwell 3.83 → 2.91 ms per word, still using Hugging Face's own kernels. On the Jetson 41.9 → 27.1 ms.
This was the biggest single improvement on every GPU.

### 5.2 Fused kernels (O2–O4): fewer, bigger kernels

**Idea.** If five tiny kernels run one after another, each reads its input from memory and writes its output back.
Fusing them into one kernel keeps the data in fast registers and needs one launch instead of five.

| Our kernel | What it replaces |
|---|---|
| `add_rmsnorm` | the residual addition + RMSNorm (8+ kernels in Hugging Face) |
| `shortconv_step` | the whole gated short convolution: B·x, the 3-step convolution, the memory update, ×C. **Nobody else has this kernel.** |
| `qk_norm_rope_kv` | normalizing queries and keys, applying the rotary position encoding (RoPE), writing to the KV cache |
| `decode_attention_split` + `attn_combine` | attention for one new word, split across thread blocks (like Flash-Decoding) |
| `silu_mul` | the SwiGLU activation |

We also **merged projections**: the three projections q, k and v became one bigger matrix, and the two MLP projections
w1 and w3 became one. One big matrix-vector product is more efficient than three small ones.

**Result.** 703 → 123 kernels per word.

### 5.3 Our own matrix-vector kernels (GEMV)

**Idea.** At batch 1, every layer multiplies a weight matrix by a single vector (a GEMV). Each weight is read once and
used once, so the kernel must read memory as efficiently as possible:

- each **warp** (a group of 32 threads) computes one output row;
- each thread reads 16 bytes at a time and keeps 4 reads in flight, so the memory system is always busy;
- small follow-up operations (the SwiGLU activation, the convolution gate, the residual addition) are computed inside
  the GEMV before writing the result (**epilogue fusion**), saving a kernel and a memory round trip;
- on newer GPUs, the next kernel may start its setup while the previous one finishes (**PDL**).

**Result.** 1.09× the memory floor on the Blackwell (2.07 ms per word), and 99–100 of 102 GB/s on the Jetson, inside
the real model.

### 5.4 Image preprocessing on the GPU (P1)

**Idea.** Resize, normalize and cut into patches with two CUDA kernels instead of on the CPU. We copied Hugging Face's
exact filter weights, so the result is **bit-identical** (exactly the same numbers), verified on 28 image sizes.

**Result.** 25–63 ms → 3.9 ms for a full-HD photo.

### 5.5 A faster vision encoder (O7)

- **Padding-free attention.** Instead of computing attention over padded (empty) patches, we pack only the real patches
  and use flash attention for sequences of different lengths.
- **Merged q|k|v**, **GELU fused into the matrix multiplication**, and a **fused add + LayerNorm** kernel.
- **Result:** 77 → 54 ms for a full-HD photo (Blackwell), with the same accuracy as Hugging Face.
- A CUDA graph for the vision encoder is exact, but helps little on the Jetson, where the encoder is compute-bound.

### 5.6 Fused prompt pass (O3b)

**Idea.** The prompt runs through our fused kernels for all prompt tokens at once, writing straight into the decode
buffers, so nothing needs to be copied before the first word. **Result:** 37 → 31 ms for the language-model part of a
full-HD request.

### 5.7 Quantization (extension: changes the weights)

Because quantization changes the model, we report it separately from our main, lossless results.

- **INT8 decode.** Language-model weights stored as 8-bit integers with one scale per row; our INT8 GEMV reads half the
  bytes, so each word takes about half the time.
- **INT8 everywhere.**
    - The vision encoder and the prompt also use INT8, on our own INT8 tensor-core matrix multiplication.
    - Activations are quantized too (W8A8), with one scale per token and per group of 64 values.
    - Our normalization kernels write the INT8 input directly.
    - The BF16 copies are thrown away, so memory drops to **2.1 GB** (Hugging Face: 3.3 GB).
- **INT4.** Simple rounding to 4 bits ("round to nearest") **lost accuracy** (TextVQA −0.6 points, significant).
- **GPTQ, in simple words.** GPTQ quantizes the weights of a layer one column at a time. After rounding a column, it
  slightly adjusts the not-yet-rounded columns so that the layer's output on real data stays as close as possible to
  the original. It needs only a few hundred example images (we used 256 COCO images), and **no retraining**. With GPTQ,
  INT4 lost nothing measurable.
- **NVFP4** (NVIDIA's 4-bit floating-point format) was simulated first. It was no more accurate than INT4 with small
  groups, so we did not write a kernel for it.

### 5.8 Fixes made specifically for the Jetson

**The problem.** On the Orin, INT4 was barely faster than INT8, although it reads half the bytes. Profiling showed why:
every 4-bit weight was converted to a float with the I2F instruction, which is slow on this GPU. With only 8 SMs, the
conversion, not the memory, became the limit.

**Fix 1: the byte-permute trick.** Instead of I2F, one instruction (`__byte_perm`) places the 4-bit value into the
lowest bits of the float number 2²³. Then one subtraction removes 2²³. The result is exactly the right float value,
with no slow conversion.

**Fix 2: two rows per warp.** On GPUs with ≤ 16 SMs, each warp computes two output rows, so each loaded input value is
reused twice.

**Result.** INT4 13.5 → 10.4 ms per word, with exactly the same output.

### 5.9 The memory bug we found

**Symptom.** Our runtime used 4.67 GB at peak, against Hugging Face's 3.26 GB, even though both hold the same weights.

**Cause.** To merge q|k|v we used `torch.cat`. Hugging Face's weights are marked "requires gradient" (for training).
So PyTorch's **autograd** recorded the concatenation, in case someone later wanted to train through it. That record
kept a reference to every original weight, so the originals were never freed: ~1.3 GB of duplicate weights.

**Fix.** Build the merged weights inside `torch.no_grad()` (no recording), and make Hugging Face's layers point at
slices of the merged matrix. **Result:** 4.67 → 3.39 GB, with the same answers and the same speed.

---

## Part 6: How we made sure the answers did not change

1. **Kernel unit tests.** 109 tests compare each of our kernels with PyTorch's result. Most match bit for bit. They pass
   on all five GPUs.
2. **Word-by-word check.** Hugging Face writes an answer. Our runtime is then fed the same words, and we compare which
   word each would pick next. In BF16 they agree at 125–127 of 127 steps, and every disagreement is an **exact tie**:
   two words with the same score, where a tiny rounding difference decides.
3. **Standard benchmarks**, 19,000 questions on their full test sets:

| Benchmark | What it tests |
|---|---|
| MMStar | multiple-choice visual reasoning |
| POPE | "Is there a … in the image?" (hallucination) |
| OCRBench | reading text in images |
| ChartQA | reading charts |
| TextVQA | questions about text in photos |

4. **Captions** scored against human-written captions (**CIDEr**: higher is better), and **hallucination** in long
   descriptions (**CHAIR**: the fraction of mentioned objects that are not in the image; lower is better).

**The McNemar test, in simple words.** Both systems answer the same questions. Most questions are answered the same way
by both. Only the questions where one is right and the other wrong carry information. McNemar asks: are these
"disagreements" split fairly evenly between the two systems, or do they lean one way? If they lean strongly one way
(p < 0.05), the difference is real. All our p-values were ≥ 0.09 for BF16, so no difference is real.

---

## Part 7: The results, explained

### 7.1 Five GPUs (lossless BF16)

| GPU | Hugging Face | Ours | Faster by | Distance from the floor |
|---|---|---|---|---|
| Blackwell | 3.70 ms | 2.07 ms | 1.8× | 1.09× |
| L40S | 8.98 ms | 3.29 ms | 2.7× | 1.22× |
| T4 | 21.6 ms | 9.03 ms | 2.4× | 1.24× |
| DGX Spark | 15.2 ms | 9.88 ms | 1.5× | 1.15× |
| Jetson | 41.9 ms | 26.1 ms | 1.6× | 1.14× |

**How to read it.** Hugging Face's time depends on the machine's CPU (how fast it can launch kernels). Ours depends on
the GPU's memory bandwidth and sits close to the floor on every GPU. The speed-up is largest where the CPU was the
biggest problem relative to the GPU (the L40S).

First word with a full-HD photo: 164 → 90 ms (Blackwell), 146 → 93 ms (L40S), 1.81 → 1.39 s (Jetson). Energy per word
is 25–48 % lower.

### 7.2 The Jetson against every engine

| Engine | Time per word | First word, 640×480 |
|---|---|---|
| Hugging Face | 41.9 ms | 246 ms |
| torch.compile | 30.2 ms | 249 ms |
| llama.cpp | 29.6 ms | 457 ms |
| CUDA graph only, with HF's kernels | 27.1 ms | 232 ms |
| **Ours** | **26.1 ms** | **169 ms** |

**The honest reading.**
- On this small GPU the CUDA graph gives most of the per-word speed. Our custom kernels add only 4 % more speed per
  word, because the graph-only version is already close to the memory floor.
- What our kernels add on the Jetson: **10 % less energy per word**, and the **whole first-word gain**. That gain comes
  from the fused prompt pass, the padding-free vision encoder and GPU preprocessing, which the graph-only approaches
  (including torch.compile) do not have.
- On the big GPUs our kernels add much more per word (Blackwell: 2.92 → 2.07 ms on top of the graph).
- **vLLM:** the only vLLM build for our board's software version (JetPack 7.2, CUDA 13) contains GPU code for the newer
  Jetson Thor and Blackwell GPUs, but not for the Orin's architecture (sm_87), so it cannot run there. On the Blackwell
  it needed 2.36 ms per word against our 2.07.

**4-bit comparison against llama.cpp:**
- ours (INT4 GPTQ): 10.3 ms per word; llama.cpp Q4_0: 10.6 ms;
- with a 640×480 photo: our first word takes 168 ms, llama.cpp's 436 ms;
- for text-only prompts llama.cpp's first word is faster (36.7 against 44.8 ms), because our INT4 version still reads
  the prompt with BF16 weights. This is future work.

### 7.3 The ablation (one optimization at a time)

An ablation adds optimizations one by one, to show what each contributes.

| Step | Blackwell | L40S | Jetson |
|---|---|---|---|
| + CUDA graph | 1.27× | 2.10× | 1.55× |
| + fused kernels | 1.66× | 2.56× | 1.64× |
| + our GEMV | 1.78× | 2.69× | 1.61× |
| full stack | 1.78× | 2.68× | 1.65× |

What each step does on the Jetson:
- **CUDA graph:** −18 % energy per word.
- **Our GEMV:** −7 % energy per word, although it is ~2 % slower per word than cuBLAS's version there.
- **First word:** the fused prompt pass, the fused vision encoder and GPU preprocessing take a 640×480 photo from 244 to
  171 ms.

### 7.4 Other findings on the Jetson

- **Answer length does not matter.** Time per word is the same for 32, 128 or 512 words, because reading the weights
  dominates.
- **Bigger images gain less.** The first-word gain falls from 1.48× (640×480) to 1.30× (1080p): the vision encoder's
  big matrix products are limited by arithmetic on 8 SMs.
- **Several requests at once.** In BF16, 8 requests at once take almost the same time per step as 1, so throughput
  grows from 39 to 307 words per second. INT8 does not scale as well (216 words/s at 8), because its int-to-float
  conversion is repeated for every request. So INT8 is best for one user, BF16 for several.
- **INT8 everywhere is slower for images on the Jetson.** Quantizing the activations costs more than the INT8 tensor
  cores save on such a small GPU. On the L40S it is faster.

### 7.5 Quantization summary

| | Ours BF16 | INT8 | INT8 everywhere | INT4 GPTQ |
|---|---|---|---|---|
| Jetson time per word | 26.1 ms | 13.4 ms | 13.4 ms | 10.3 ms |
| Jetson energy per word | 0.60 J | 0.35 J | 0.35 J | 0.26 J |
| Peak memory | 3.4 GB | 4.5 GB | 2.2 GB | 4.0 GB |
| Accuracy (19,000 questions) | no significant change | no significant change | no significant change | no significant change |

INT8 decode and INT4 use more memory than BF16, because they keep the BF16 weights for the vision encoder and the prompt
and add a quantized copy for writing words.

### 7.6 The demo

Our demo video replays real answers at the exact times they were produced, side by side: Hugging Face, ours in BF16 and
ours in INT8, on 8 real images.
- **Jetson:** whole answers 1.46× faster in BF16, at 80 % of the energy; 1.79× faster in INT8, at 59 %.
- **L40S:** 2.2× and 3.1× faster.

---

## Part 8: What did not work (and why that is useful)

| What we tried | What happened | Why |
|---|---|---|
| 4-bit by plain rounding | lost accuracy | too coarse → GPTQ fixed it |
| NVFP4 | no better than INT4 | not worth a kernel |
| FP8 for the vision encoder | slower | separate conversion kernels |
| torch.compile on the vision encoder | slower | its kernel choices lose to cuBLAS / cuDNN |
| cuBLAS INT8 for the prompt | slower | it outputs 32-bit integers that must be re-read → we wrote our own |
| first version of the fused GEMV | 3 % slower | too few memory reads in flight → redesigned |
| INT8 for the first word on the Jetson | slower | too few SMs |

---

## Part 9: Lessons

1. **Measure before optimizing.** The biggest problem was launch overhead, not slow math.
2. **Know your floor.** Once each word is close to the memory floor, only fewer bytes (quantization) can help further.
3. **Small GPUs behave differently.** The same kernel can be memory-bound on a big GPU and compute-bound on an 8-SM
   board. Profile on the real target.
4. **Prove quality with statistics.** Paired tests on full benchmark sets separate rounding noise from real damage.
5. **Measure memory too.** That is how we found an autograd reference keeping 1.3 GB of duplicate weights alive.

---

## Glossary

| Term | Meaning |
|---|---|
| Batch size | how many requests are processed together; edge = 1 |
| BF16 / INT8 / INT4 | 16-bit float / 8-bit integer / 4-bit integer number formats |
| CUDA graph | a recorded sequence of GPU kernels replayed with one launch |
| Decode / prefill | writing one word at a time / reading the whole prompt at once |
| Epilogue fusion | doing a small extra operation inside a kernel before writing its result |
| GEMV / GEMM | matrix × vector / matrix × matrix |
| GPTQ | post-training quantization that compensates rounding errors, without retraining |
| KV cache | stored keys and values of past words, used by attention |
| Kernel | one program running on the GPU |
| McNemar test | a paired statistical test for "do two systems answer differently?" |
| Memory floor | the minimum time to read all needed bytes once |
| Occupancy | how many thread groups an SM keeps active at once |
| PDL | programmatic dependent launch: the next kernel starts its setup early |
| RoPE | rotary position embedding: how the model encodes word positions |
| SM | streaming multiprocessor, a GPU core cluster (Jetson: 8) |
| TTFT / TPOT | time to first token / time per output token |
| W8A8 | 8-bit weights and 8-bit activations |
