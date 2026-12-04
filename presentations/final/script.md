# Final presentation: video script

Deck: `presentations/final/PAA_Final_LFM2.5-VL_Edge.pptx` (10 slides). Target length 9:30, the limit is 10:00. At a
normal pace (~140 words per minute) each section below fits its time. Three speakers, so every member presents; the
team decides who is Speaker 1, 2 and 3. Advance the slide at each heading.

Tips for the recording: speak to the numbers on the slide, pause briefly on each big number, and keep the slide
visible while speaking (examiners may pause the video on any slide).

---

## Slide 1: Title (0:00–0:35) · Speaker 1

Hello, we are Team 21: Jainil, Gautam and Bibek. Our project optimizes LiquidAI's LFM2.5-VL, a 1.6-billion-parameter
vision-language model, for edge devices.

In this final presentation we focus on what we achieved and what we learned. In short: the model is 1.5 to 2.7 times
faster per output word on five NVIDIA GPUs, with its original weights. It is about four times faster on a Jetson edge
board with 4-bit weights. Accuracy is unchanged within 0.3 points on 19,000 benchmark questions.

## Slide 2: Recap (0:35–1:40) · Speaker 1

A quick recap. The problem is batch-1 inference: one user at a time, as on a robot or a camera. Our goal was to cut the
time to the first word, the time per word, energy and memory, without changing the answers.

At Evaluation 1 we showed the baseline, Hugging Face Transformers, on an RTX PRO 5000 Blackwell. Each word took 3.83
milliseconds against a memory floor of 1.9. The GPU was idle more than half the time, waiting for 703 kernel launches
per word. The first word was slowed by CPU image preprocessing and padded attention in the vision encoder.

At Evaluation 2 we had a working prototype: 1.5 to 2.7 times faster on five GPUs, with no significant change on 19,000
questions.

Since then, following your feedback, we measured vLLM, torch.compile and llama.cpp on the Jetson, together with a
CUDA-graphs-only baseline. We also ran a full ablation and quality study on the board, and found and fixed a memory bug
in our own runtime.

## Slide 3: Related work and novelty (1:40–2:35) · Speaker 2

What exists already:
- **Launch overhead** is usually removed with CUDA graphs: vLLM, TensorRT-LLM and torch.compile all do this.
- **Attention** is fused by FlashAttention and Flash-Decoding.
- **Low-bit weights** come from LLM.int8, SmoothQuant, GPTQ and AWQ, and llama.cpp brings them to edge devices.

What we add:
1. Kernels written for LFM2's hybrid architecture, including a fused gated short convolution, which no framework
   provides.
2. The complete vision-language pipeline: bit-exact image preprocessing on the GPU and a padding-free vision encoder.
3. An edge-specific finding. The same 4-bit kernel is limited by memory on big GPUs but by arithmetic on the Orin's 8
   SMs, and we fixed it exactly.
4. A rigorous evaluation: five GPUs, module energy on the edge, and paired statistical tests on 19,000 questions.

## Slide 4: Method (2:35–3:30) · Speaker 2

Our method is to measure first, then apply one targeted fix per bottleneck along the pipeline:
- **Image preprocessing** moves from the CPU to two CUDA kernels with bit-identical output: from up to 63 milliseconds
  down to 3.9.
- **The vision encoder** skips the padding in attention and fuses LayerNorm and GELU: 77 to 54 milliseconds.
- **The prompt** runs through our fused kernels straight into the decode buffers.
- **Each word** is one CUDA graph replay of 13 fused kernels and our own matrix-vector kernel: 3.83 to 2.07
  milliseconds.

Everything here is lossless BF16, verified by 109 kernel unit tests and token-by-token checks against Hugging Face.
Quantization is a separate extension, because it changes the weights.

## Slide 5: Results across five GPUs (3:30–4:20) · Speaker 2

Same code, five GPUs, from the datacenter Blackwell to the Jetson. Per word we are 1.5 to 2.7 times faster than Hugging
Face.

More importantly, on every GPU we are within 1.09 to 1.24 times of the memory floor, the time it takes just to read the
weights once. No software can go below that without changing the weights.

Hugging Face's time follows each machine's CPU. Ours follows the GPU's memory bandwidth. The first word with a full-HD
photo is also faster: 164 to 90 milliseconds on the Blackwell, and 1.8 to 1.4 seconds on the Jetson.

## Slide 6: The Jetson against every engine (4:20–5:35) · Speaker 3

This is the comparison you asked for, on the Jetson Orin NX with identical inputs:
- Hugging Face takes about 42 milliseconds per word.
- torch.compile and llama.cpp reach about 30.
- Our CUDA graph alone, still using Hugging Face's own kernels, reaches 27.
- Our full stack reaches 26.1.

So the honest result is that on this small GPU the CUDA graph gives most of the per-word gain, and our custom kernels
add only 4 percent more speed per word. They add two other things. Energy per word drops by 10 percent. And the first
word gets faster: a VGA photo takes 169 milliseconds, where the graph-only approaches stay around 235 and llama.cpp needs
457.

vLLM's current build for this JetPack has no kernels for the Orin's GPU architecture. On the Blackwell, where it runs,
it needs 2.36 milliseconds per word against our 2.07.

## Slide 7: Ablation and profiling (5:35–6:45) · Speaker 3

The ablation adds one optimization at a time, on three GPUs. The CUDA graph is the biggest single step everywhere.
Fused kernels and our GEMV add a lot on the datacenter GPUs and little on the Jetson.

Profiling explains why:
- Nsight Systems shows Hugging Face issuing 22,644 kernel launches for a 32-word answer; we issue 31.
- Nsight Compute shows our BF16 kernels reading at 99 to 100 gigabytes per second inside the model, which is the
  board's limit. There is nothing left to win per word.
- The 4-bit kernel was different: on 8 SMs it was limited by arithmetic. An exact byte-permute conversion took it from
  13.5 to 10.4 milliseconds per word.
- The vision encoder is compute-bound too, which is why the first-word gain at 1080p is smaller.

## Slide 8: Quantization trade-offs (6:45–7:55) · Speaker 1

Quantization changes the weights, so we present it as trade-offs:
- **INT8** halves the time per word.
- **INT4 with GPTQ** reaches 10.3 milliseconds, four times faster than Hugging Face. That is on par with llama.cpp's
  4-bit model, and our image answers are 2.6 times faster.
- **INT8 everywhere** needs only 2.2 gigabytes of memory, but on this small GPU it is slower for images.
- **For several requests at once**, BF16 scales better than INT8: 307 words per second at batch 8.

Quality: no change is significant, neither on the board nor on the full 19,000 questions. Plain 4-bit rounding did lose
accuracy on TextVQA; GPTQ fixed that without any retraining.

## Slide 9: Demo (7:55–8:40) · Speaker 1

*(Optional: play 20–30 seconds of the demo video here, `presentations/demo/LFM2.5-VL_demo_Jetson_OrinNX_MAXN.mp4`.
Keep the total under 10 minutes.)*

The demo replays real answers at the times they were measured on the Jetson. Eight real images, from a tiny icon to a
35-megapixel photo, with Hugging Face, our BF16 and our INT8 side by side.

In this frame our INT8 has already finished, with the same answer as Hugging Face. Over the eight cases, whole answers
are 1.46 times faster in BF16 at 80 percent of the energy, and 1.79 times faster in INT8 at 59 percent.

## Slide 10: Takeaways and future scope (8:40–9:35) · Speaker 2 or 3

Five takeaways:
1. **Measure first.** At batch 1 the GPU mostly waits, and a CUDA graph is the biggest single win.
2. **Our kernels** bring every GPU close to its memory floor. On the edge they mainly cut energy and the first word.
3. **The edge has its own bottlenecks**, and only profiling on the board showed them.
4. **GPTQ makes 4-bit usable** without retraining.
5. **Quality and memory must be measured, not assumed.** Measuring memory found a bug in our own runtime.

Future work: 4-bit weights for the prompt pass, less vision arithmetic on small GPUs, multi-stream serving on the
board, and newer edge GPUs.

Thank you. The code, every measurement and the full report are in our repository.
