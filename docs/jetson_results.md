# LFM2.5-VL-1.6B on the Jetson Orin NX 16GB: all results

Every number on this page was measured on the team's Jetson (Seeed reComputer J4012, Orin NX 16GB) in the 40 W
power mode, unless a section says otherwise. Tables between `<!-- auto:… -->` markers are generated from the
committed result files by `python benchmarks/jetson_report.py --write-doc`. The figures are in `report/figures/jetson_*.png`.

**In one paragraph.** On the Jetson, our runtime writes each word in **26.1 ms instead of 41.9 ms (1.60×)**. That is
1.14× the memory floor of the board (22.9 ms), with the original BF16 weights and the same answers. A CUDA graph
alone already gives 1.55×. Our custom kernels add little speed per word on this board, but they cut **energy per
word by 10 %**, and they carry the whole **first-word gain: 1.48× at 640×480, 1.30× at 1080p**, where HF, torch.compile,
the CUDA graph alone and llama.cpp gain little or lose. With 4-bit GPTQ weights we reach **10.3 ms per word (4.06×)**.
That is on par with llama.cpp's Q4_0 (10.6 ms), while our first word with an image is 2.3–2.7× faster than
llama.cpp's.

## 1. Setup and method

| | |
|---|---|
| Board | Seeed reComputer Industrial J4012: Jetson Orin NX 16GB (Ampere GPU, sm_87, **8 SMs**), 102 GB/s LPDDR5 shared by CPU and GPU, 15.3 GB usable, **passive heatsink, no fan** |
| Power mode | 40 W (`nvpmodel`), clocks not locked; MAXN comparison in section 8 |
| Software | JetPack 7.2 (L4T 39.2), CUDA 13.2, PyTorch 2.11.0+cu130, transformers 5.19.0 |
| References | torch.compile (same PyTorch); vLLM 0.20.0 (own venv, PyTorch 2.10.0+cu130, `scripts/jetson/setup_refs.sh`); llama.cpp a4e5552 built for sm_87, LiquidAI's GGUFs (BF16, Q8_0, Q4_0, Q4_K_M) with the BF16 vision projector |
| Inputs | text only (18 prompt tokens), 640×480 photo (1 tile, 252 tokens), 1280×720 (3 tiles, 785), 1920×1080 (9 tiles, 2,327); identical token counts in every engine |
| Timing | batch 1, greedy, EOS ignored; 2 warm-ups, then the median of 5 |
| Definitions | **first word** = wall time of a request for 1 token, including image preprocessing; **time per word** = (wall(128) − wall(1)) / 127; **energy per word** = (E(128) − E(1)) / 127 per request |
| Energy | whole module: INA3221 rail `VDD_IN`, sampled every 5 ms and integrated (`lfm2opt.energy.JetsonPower`); the board has no NVML energy counter |
| Heat | every run under `scripts/jetson/thermal_guard.sh`: starts below 60 °C, stops the job at 85 °C. Peaks were 59–76 °C, and no job was stopped |
| Scripts | `scripts/jetson/refs.sh` (engines), `scripts/jetson/study.sh` (tests, ablation, sweeps, batch, GEMV, quality) |

**Memory floor.** Writing one word reads every language-model weight once. That is 2.34 GB in BF16, ~1.17 GB in INT8
and ~0.6 GB in INT4. At 102 GB/s that takes at least 22.9 / 11.5 / 5.9 ms. No software can beat it without
changing the weights.

**llama.cpp and vLLM are timed per request through their own serving paths.** llama.cpp runs through `llama-server`
(`benchmarks/ref_llamacpp_server.py`) with prompt caching off. vLLM runs through its offline API
(`benchmarks/ref_vllm.py`) with the prefix cache and the multimodal cache off. Each therefore does the full work on
every request, exactly like ours.

## 2. Every engine on the board

![engines](../report/figures/jetson_engines.png)

<!-- auto:engines -->
| Engine | Weights | Time per word (ms) | vs HF | First word, text (ms) | First word, 640×480 (ms) | First word, 1080p (ms) | Energy per word (J) | Peak memory, 1080p (GB) |
|---|---|---|---|---|---|---|---|---|
| HF transformers | BF16 | 41.85 | 1.00× | 61.9 | 246 | 1,806 | 0.804 | 3.26 |
| torch.compile | BF16 | 30.16 | 1.39× | 65.8 | 249 | 1,829 | 0.670 | 3.26 |
| llama.cpp BF16 | BF16 | 29.64 | 1.41× | 83.8 | 457 | 3,222 | 0.710 | – |
| CUDA graph only (HF kernels) | BF16 | 27.06 | 1.55× | 50.7 | 232 | 1,784 | 0.662 | 3.30 |
| Ours (BF16) | BF16 | 26.07 | 1.60× | 43.7 | 169 | 1,390 | 0.597 | 3.39 |
| llama.cpp Q8_0 | INT8 | 15.90 | 2.63× | 41.7 | 438 | 3,163 | 0.390 | – |
| Ours INT8 decode | INT8 | 13.44 | 3.11× | 31.2 | 169 | 1,431 | 0.354 | 4.51 |
| Ours INT8 everywhere | INT8 | 13.43 | 3.12× | 27.9 | 190 | 1,647 | 0.354 | 2.19 |
| llama.cpp Q4_K_M | INT4 (4-6 bit) | 13.22 | 3.17× | 36.6 | 435 | 3,239 | 0.309 | – |
| llama.cpp Q4_0 | INT4 | 10.56 | 3.96× | 36.7 | 436 | 3,163 | 0.250 | – |
| Ours INT4 GPTQ | INT4 | 10.30 | 4.06× | 44.8 | 168 | 1,458 | 0.263 | 4.02 |
<!-- /auto:engines -->

What the table shows:

- **CUDA graphs are most of the per-word gain on this board.** HF spends ~15 ms of every word launching ~700 small
  kernels from Python on the Arm CPU. Our CUDA graph with HF's own kernels removes that: 41.9 → 27.1 ms. torch.compile
  (also a CUDA graph, plus Inductor's fused kernels) reaches 30.2 ms. It keeps some per-token Python work in
  `generate()`, which our static decode loop does not have.
- **Our custom kernels on top of the graph:** 27.1 → 26.1 ms per word (1.04×) and 0.66 → 0.60 J per word (−10 %).
  On a datacenter GPU the same kernels add 1.4× on top of the graph (Blackwell: 2.92 → 2.07 ms). On the Orin
  the graph alone is already at 1.18× the memory floor, so there is little left to win per word.
- **The custom kernels matter for the first word.** The graph-only runtime and torch.compile leave the prompt and
  the image to HF: 232–249 ms at 640×480. Our fused prefill, padding-free vision encoder and GPU preprocessing
  bring it to 166–169 ms, and 1,806 → 1,390 ms at 1080p.
- **llama.cpp** in BF16 is at 29.6 ms per word, but needs 2.3–2.7× longer than us for the first word with an image:
  457 ms at 640×480, 3.2 s at 1080p. The prompt token counts are identical. Its vision encoder and its image-token
  prefill (~1.2 ms per token) are slower on this GPU.
- **4-bit, against llama.cpp.** Our GPTQ INT4 runs at 10.3 ms per word against llama.cpp Q4_0's 10.6 (Q4_K_M: 13.2).
  Text-only first word: llama.cpp 36.7 ms, ours 44.7 ms. Our INT4 variant still reads the prompt with BF16 weights.
  For an 18-token prompt that pass is also bound by weight reads, so 4-bit weights there would help (section 9).
  With an image, ours is 2.6× faster: 167 against 436 ms at 640×480.
- **vLLM** could not run on the Orin with this software stack (section 2.1).

### 2.1 vLLM

vLLM 0.20 is the newest release built for this board (Jetson AI Lab mirror, aarch64, CUDA 13). The wheel declares
no PyTorch version but is compiled against PyTorch 2.10. With the 2.15 build its resolver chose, the import fails
with an undefined symbol, so its environment pins PyTorch 2.10.0+cu130 (`scripts/jetson/setup_refs.sh`).

<!-- auto:vllm_note -->
**Result: vLLM does not run on the Orin with this stack.** After the PyTorch pin, plus the `xgrammar`, `torchvision` and FlashInfer version fixes, the engine fails at start-up with "no kernel image is available for execution on the device". `cuobjdump` on `vllm/_C.abi3.so` lists 40 kernels for sm_120 (Blackwell), 32 for sm_110 (Jetson Thor), and only 11 for sm_80, the family the Orin's sm_87 can run: the CUDA 13 build targets Thor. Orin builds exist only for JetPack 6 (CUDA 12.6, Python 3.10). Their installation did not resolve on our JetPack 7.2 board, and their PyTorch expects JetPack 6's CUDA 12 system libraries. Building vLLM from source for sm_87 on the fanless board was out of scope. For reference, on the RTX PRO 5000 Blackwell vLLM 0.31 needs 2.36 ms per word (3.8 ms without CUDA graphs) against our 2.07.
<!-- /auto:vllm_note -->

## 3. Ablation: one optimization at a time

![ablation](../report/figures/jetson_ablation.png)

<!-- auto:ablation -->
| Step (each adds one optimization) | Time per word (ms) | vs HF | First word text (ms) | First word 640×480 (ms) | First word 1080p (ms) | Energy per word (J) | Peak memory (GB) |
|---|---|---|---|---|---|---|---|
| HF transformers (baseline) | 42.29 | 1.00× | 62.5 | 244 | 1,816 | 0.811 | 3.26 |
| + O1 static decode + CUDA graph | 27.24 | 1.55× | 50.9 | 235 | 1,815 | 0.669 | 3.30 |
| + O2–O4 fused kernels (cuBLAS GEMV) | 25.76 | 1.64× | 50.3 | 235 | 1,828 | 0.654 | 3.32 |
| + our GEMV (O2d epilogues) | 26.33 | 1.61× | 50.7 | 237 | 1,820 | 0.606 | 3.33 |
| + O3b fused LM prefill | 26.08 | 1.62× | 44.0 | 210 | 1,696 | 0.604 | 3.39 |
| + O7d fused vision encoder | 25.96 | 1.63× | 43.9 | 181 | 1,464 | 0.604 | 3.39 |
| + P1 GPU preprocessing (full BF16 stack) | 25.67 | 1.65× | 43.7 | 171 | 1,422 | 0.602 | 3.33 |
| + vision-encoder CUDA graph | 26.07 | 1.62× | 44.2 | 170 | 1,422 | 0.606 | 3.39 |
<!-- /auto:ablation -->

- **+ CUDA graph:** 1.55× per word and −18 % energy. The first word barely changes, because the prompt and the image
  still run in HF.
- **+ fused kernels (with cuBLAS GEMV):** 27.2 → 25.8 ms.
- **+ our GEMV:** slightly slower than cuBLAS's on this board (26.3 against 25.8 ms) but 7 % less energy (0.606 against
  0.654 J), measured the same way in the same run. We keep it, because energy is the edge metric. On the datacenter
  GPUs it is also the faster one.
- **+ fused prefill:** first word 244 → 210 ms (640×480), 1,816 → 1,696 ms (1080p).
- **+ fused vision encoder** (padding-free flash attention, fused LayerNorm/GELU): 210 → 181 ms and 1,696 → 1,464 ms.
- **+ GPU preprocessing:** 181 → 171 ms and 1,464 → 1,422 ms.
- **+ vision-encoder CUDA graph:** no measurable effect here (1,422 → 1,422 ms). The encoder alone gets 1.00–1.07×
  faster (bit-identical; `tests/check_vision_graph.py`), but on 8 SMs it is limited by arithmetic, not by launches.
- **Per stage, 1080p photo** (stage timers on, `results/raw/20261205-001*_Orin_jetson_study_phases_*`): image preprocessing 58 → 17 ms, vision encoder 1,129 → 902 ms, prompt pass 560 → ~424 ms (ours derived: first word − vision − projector − one word step, our fused prompt pass is not hooked). The vision encoder is two thirds of the first word.
- **Peak memory stays at 3.3–3.4 GB for the whole stack** (HF: 3.26 GB), see section 7.

## 4. Quantization and answer quality on the board

<!-- auto:quality -->
| Engine | Weights | MMStar | POPE | OCRBench | ChartQA | TextVQA | Mean | Δ vs HF (pts) | Smallest McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| HF transformers | BF16 | 52.5 | 86.0 | 79.0 | 79.5 | 78.1 | 75.0 | +0.0 | – |
| Ours BF16 | BF16 | 52.5 | 86.5 | 79.0 | 79.5 | 78.1 | 75.1 | +0.1 | 1.000 |
| Ours INT8 decode | INT8 | 52.5 | 86.5 | 79.0 | 79.0 | 78.5 | 75.1 | +0.1 | 1.000 |
| Ours INT8 everywhere | INT8 | 52.0 | 86.0 | 78.5 | 78.5 | 78.9 | 74.8 | -0.2 | 0.500 |
| Ours INT4 GPTQ | INT4 | 51.5 | 86.5 | 79.0 | 79.5 | 79.0 | 75.1 | +0.1 | 0.500 |
| llama.cpp Q8_0 | INT8 | 51.0 | 86.0 | 79.5 | 80.5 | 77.8 | 75.0 | -0.1 | 0.375 |
| llama.cpp Q4_0 | INT4 | 50.0 | 87.5 | 77.0 | 79.5 | 79.0 | 74.6 | -0.4 | 0.219 |
| llama.cpp Q4_K_M | INT4 (4-6 bit) | 49.5 | 86.5 | 79.0 | 80.0 | 78.1 | 74.6 | -0.4 | 0.263 |
<!-- /auto:quality -->

Quality was measured on 1,000 questions: 200 each from MMStar, POPE, OCRBench, ChartQA and TextVQA, the same
evenly spaced subset for every engine, with the same prompts, greedy decoding and the same scoring
(`benchmarks/eval_quality.py`, `benchmarks/eval_llamacpp.py`). Every engine is compared with HF on the same questions
(`benchmarks/eval_compare.py`, exact McNemar test).

The full test sets (19,000 questions) were run on the L40S: every variant there is within 0.4 points of HF and not
significant (README, `results/eval/*_l40_*fullsize`). The fanless Jetson runs the subset only.

<details><summary>Paired comparison per benchmark (all engines vs HF)</summary>

<!-- auto:quality_pairs -->
| variant | bench | n | score % | Δ vs ref (pp) | same answer % | ref✓ var✗ | ref✗ var✓ | McNemar p | e2e ms/q | J/q |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | mmstar | 200 | 52.50 | +0.00 | 100.00 | 0 | 0 | 1.000 | 427.7 | 10.114 |
| baseline | pope | 200 | 86.00 | +0.00 | 100.00 | 0 | 0 | 1.000 | 326.5 | 7.708 |
| baseline | ocrbench | 200 | 79.00 | +0.00 | 100.00 | 0 | 0 | 1.000 | 1235.1 | 27.972 |
| baseline | chartqa | 200 | 79.50 | +0.00 | 100.00 | 0 | 0 | 1.000 | 665.1 | 16.518 |
| baseline | textvqa | 200 | 78.10 | +0.00 | 100.00 | 0 | 0 | 1.000 | 1560.9 | 42.584 |
| fused_gemv_pf_vfused+gpuprep | mmstar | 200 | 52.50 | +0.00 | 98.00 | 1 | 1 | 1.000 | 294.6 | 8.255 |
| fused_gemv_pf_vfused+gpuprep | pope | 200 | 86.50 | +0.50 | 99.50 | 0 | 1 | 1.000 | 215.1 | 6.336 |
| fused_gemv_pf_vfused+gpuprep | ocrbench | 200 | 79.00 | +0.00 | 94.00 | 0 | 0 | 1.000 | 861.1 | 24.224 |
| fused_gemv_pf_vfused+gpuprep | chartqa | 200 | 79.50 | +0.00 | 96.00 | 1 | 1 | 1.000 | 469.7 | 14.196 |
| fused_gemv_pf_vfused+gpuprep | textvqa | 200 | 78.10 | +0.00 | 98.50 | 0 | 0 | 1.000 | 1191.5 | 37.811 |
| fused_w4gptq_pf_vfused+gpuprep | mmstar | 200 | 51.50 | -1.00 | 92.50 | 4 | 2 | 0.688 | 258.7 | 7.515 |
| fused_w4gptq_pf_vfused+gpuprep | pope | 200 | 86.50 | +0.50 | 99.50 | 0 | 1 | 1.000 | 200.7 | 6.054 |
| fused_w4gptq_pf_vfused+gpuprep | ocrbench | 200 | 79.00 | +0.00 | 79.00 | 2 | 2 | 1.000 | 666.9 | 19.934 |
| fused_w4gptq_pf_vfused+gpuprep | chartqa | 200 | 79.50 | +0.00 | 85.00 | 3 | 3 | 1.000 | 425.7 | 13.386 |
| fused_w4gptq_pf_vfused+gpuprep | textvqa | 200 | 79.05 | +0.95 | 93.00 | 0 | 2 | 0.500 | 1142.2 | 36.961 |
| fused_w8_pf_vfused+gpuprep | mmstar | 200 | 52.50 | +0.00 | 97.00 | 1 | 1 | 1.000 | 353.5 | 9.876 |
| fused_w8_pf_vfused+gpuprep | pope | 200 | 86.50 | +0.50 | 99.50 | 0 | 1 | 1.000 | 257.0 | 7.424 |
| fused_w8_pf_vfused+gpuprep | ocrbench | 200 | 79.00 | +0.00 | 93.00 | 0 | 0 | 1.000 | 855.4 | 24.616 |
| fused_w8_pf_vfused+gpuprep | chartqa | 200 | 79.00 | -0.50 | 94.50 | 1 | 0 | 1.000 | 477.5 | 14.366 |
| fused_w8_pf_vfused+gpuprep | textvqa | 200 | 78.55 | +0.45 | 97.50 | 0 | 1 | 1.000 | 1362.4 | 41.335 |
| fused_w8all_pf_vfused+gpuprep | mmstar | 200 | 52.00 | -0.50 | 96.00 | 2 | 1 | 1.000 | 284.4 | 6.866 |
| fused_w8all_pf_vfused+gpuprep | pope | 200 | 86.00 | +0.00 | 100.00 | 0 | 0 | 1.000 | 227.0 | 5.573 |
| fused_w8all_pf_vfused+gpuprep | ocrbench | 200 | 78.50 | -0.50 | 88.50 | 1 | 0 | 1.000 | 763.2 | 19.137 |
| fused_w8all_pf_vfused+gpuprep | chartqa | 200 | 78.50 | -1.00 | 91.50 | 2 | 0 | 0.500 | 476.4 | 12.029 |
| fused_w8all_pf_vfused+gpuprep | textvqa | 200 | 78.90 | +0.80 | 98.00 | 0 | 2 | 0.500 | 1267.7 | 32.127 |
| llamacpp_Q4_0 | mmstar | 200 | 50.00 | -2.50 | 64.50 | 12 | 7 | 0.359 | 392.9 | 8.777 |
| llamacpp_Q4_0 | pope | 200 | 87.50 | +1.50 | 97.50 | 1 | 4 | 0.375 | 388.8 | 8.383 |
| llamacpp_Q4_0 | ocrbench | 200 | 77.00 | -2.00 | 80.50 | 5 | 1 | 0.219 | 1042.6 | 23.966 |
| llamacpp_Q4_0 | chartqa | 200 | 79.50 | +0.00 | 73.50 | 4 | 4 | 1.000 | 768.8 | 17.867 |
| llamacpp_Q4_0 | textvqa | 200 | 78.95 | +0.85 | 92.00 | 1 | 3 | 0.625 | 2169.0 | 51.172 |
| llamacpp_Q4_K_M | mmstar | 200 | 49.50 | -3.00 | 82.00 | 13 | 7 | 0.263 | 402.3 | 8.998 |
| llamacpp_Q4_K_M | pope | 200 | 86.50 | +0.50 | 99.50 | 0 | 1 | 1.000 | 393.1 | 8.499 |
| llamacpp_Q4_K_M | ocrbench | 200 | 79.00 | +0.00 | 81.50 | 2 | 2 | 1.000 | 1085.3 | 25.009 |
| llamacpp_Q4_K_M | chartqa | 200 | 80.00 | +0.50 | 78.50 | 2 | 3 | 1.000 | 789.4 | 18.292 |
| llamacpp_Q4_K_M | textvqa | 200 | 78.10 | +0.00 | 93.00 | 4 | 4 | 1.000 | 2219.5 | 52.272 |
| llamacpp_Q8_0 | mmstar | 200 | 51.00 | -1.50 | 96.00 | 4 | 1 | 0.375 | 407.2 | 9.603 |
| llamacpp_Q8_0 | pope | 200 | 86.00 | +0.00 | 100.00 | 0 | 0 | 1.000 | 396.8 | 8.965 |
| llamacpp_Q8_0 | ocrbench | 200 | 79.50 | +0.50 | 91.00 | 0 | 1 | 1.000 | 1121.9 | 27.020 |
| llamacpp_Q8_0 | chartqa | 200 | 80.50 | +1.00 | 95.50 | 0 | 2 | 0.500 | 785.5 | 19.032 |
| llamacpp_Q8_0 | textvqa | 200 | 77.80 | -0.30 | 97.50 | 1 | 0 | 1.000 | 2185.3 | 53.449 |
<!-- /auto:quality_pairs -->

</details>

## 5. Answer length, image size, batch size

![sweeps](../report/figures/jetson_sweeps.png)

<!-- auto:sweeps -->
**Time per word vs answer length** (text prompt, ms)

| Engine | 32 words | 128 words | 512 words |
|---|---|---|---|
| HF transformers | 42.15 | 42.28 | 42.43 |
| Ours BF16 | 25.65 | 25.96 | 25.25 |
| Ours INT4 GPTQ | 9.97 | 10.30 | 10.43 |

**First word vs image size** (incl. preprocessing, ms)

| Engine | text only | 640×480 | 1280×720 | 1920×1080 |
|---|---|---|---|---|
| HF transformers | 63.4 | 250 | 653 | 1,814 |
| CUDA graph only | 51.3 | 233 | 631 | 1,795 |
| Ours BF16 | 44.2 | 169 | 479 | 1,393 |
| Ours INT8 everywhere | 27.9 | 189 | 571 | 1,647 |

**Batch size** (text prompt, 128 words each; time per step in ms / words per second)

| Engine | batch 1 | batch 2 | batch 4 | batch 8 |
|---|---|---|---|---|
| HF transformers | 42.9 / 23 | 43.3 / 46 | 43.4 / 92 | 43.6 / 183 |
| Ours BF16 | 25.8 / 39 | 26.9 / 74 | 27.5 / 146 | 26.0 / 307 |
| Ours INT8 | 13.3 / 75 | 14.3 / 140 | 19.3 / 207 | 37.1 / 216 |
<!-- /auto:sweeps -->

- **Answer length:** time per word is flat from 32 to 512 words for all three engines. Only 6 of the 16 language-model
  layers are attention layers, and the KV cache stays small at these lengths, so reading the weights dominates.
- **Image size:** our first-word gain is 1.48× at 640×480, 1.36× at 1280×720 and 1.30× at 1080p. With more tiles the
  vision encoder's large matrix multiplies dominate, and on 8 SMs they are limited by arithmetic. INT8 everywhere is
  fastest for text (27.9 ms) but slower than BF16 with images. Its activation quantization kernels cost more than
  INT8 tensor cores save on this small GPU (section 6).
- **Batch size:** in BF16, serving several requests at once is almost free: the step time stays ~26 ms from batch 1 to
  batch 8, so throughput grows 39 → 307 words/s. HF scales the same way, from a 1.7× slower step. INT8 is fastest at
  batch 1–2, but its step time grows with the batch (37 ms at batch 8): the weights are still read once per step,
  but the multiply-adds grow with the batch, and our INT8 kernel does them on the CUDA cores; on 8 SMs that
  arithmetic becomes the limit. BF16 at batch ≥ 8 runs on cuBLAS's tensor-core GEMM, which absorbs it. **For several streams at once (e.g. cameras), BF16 is the better choice on this board.**

## 6. Kernel level

**GEMV microbenchmark** (`profiling/bench_gemv.py`, batch 1, the model's real shapes, > 400 MB of distinct weights
so nothing comes from cache):

<!-- auto:gemv -->
| Matrix (N × K) | cuBLAS BF16 (µs) | ours BF16 (µs) | ours INT8 (µs) | ours INT4 (µs) | BF16 GB/s (ours) | INT8 GB/s | INT4 GB/s |
|---|---|---|---|---|---|---|---|
| qkv (3072 × 2048) | 207 | 207 | 102 | 72 | 61 | 61 | 44 |
| o / conv out (2048 × 2048) | 101 | 91 | 52 | 45 | 92 | 80 | 46 |
| conv in (6144 × 2048) | 274 | 276 | 135 | 120 | 91 | 93 | 53 |
| w1\|w3 (16384 × 2048) | 829 | 725 | 362 | 297 | 93 | 93 | 56 |
| w2 (2048 × 8192) | 385 | 373 | 199 | 127 | 90 | 84 | 66 |
| lm_head (65536 × 2048) | 3449 | 2993 | 1493 | 1152 | 90 | 90 | 58 |
| sum of one of each | 5244 | 4666 | 2342 | 1813 | | | |
<!-- /auto:gemv -->

**Nsight Systems on the board** (Nov 17; `profiling/reports/20261117-0433*_Orin_nsys_*`): HF issues 22,644 kernel
launches for a 32-word answer at ~27 µs of CPU each. That is ≈ 19 ms of CPU per word, and the GPU is idle half the
time. Ours replays one CUDA graph per word: 31 launches for the whole answer.

**Nsight Compute on the board** (Nov 17; `profiling/reports/20261117-14*_Orin_ncu_ours_*`). The Orin's throughput
counters read 0 under ncu, so bandwidth = weight bytes / kernel time, measured inside the real model:

| Weights | lm_head (65536 × 2048) | w1\|w3 (16384 × 2048) |
|---|---|---|
| BF16 | 2.67 ms → **100 GB/s** | 0.680 ms → 99 GB/s |
| INT8 | 1.35 ms → 99 GB/s | 0.356 ms → 94 GB/s |
| INT4 GPTQ | 1.17 ms → **58 GB/s** | 0.299 ms → 56 GB/s |

BF16 and INT8 are at the memory limit (102 GB/s). INT4 reads half the bytes of INT8 but at ~55 % of the bandwidth.
On 8 SMs the unpacking arithmetic is the limit, even after the two exact INT4 changes made for this board: an
int→float conversion by byte permute instead of the I2F instruction, and two weight rows per warp. Those changes
took INT4 from 13.5 to 10.4 ms per word.

## 7. Memory

| Variant | Peak memory, 1080p photo | What is resident |
|---|---|---|
| HF transformers | 3.26 GB | BF16 weights (2.97 GB) + activations |
| Ours BF16 | **3.39 GB** | the same weights (merged q\|k\|v and w1\|w3 share storage with HF's modules) + CUDA graph buffers |
| Ours INT8 decode | 4.51 GB | BF16 weights (prompt, vision) + INT8 copy of the language model (word by word) |
| Ours INT4 GPTQ | 4.02 GB | BF16 weights + INT4 copy |
| Ours INT8 everywhere | **2.19 GB** | INT8 weights only (vision, prompt and words), BF16 copies dropped |

**A fix made during this study.** Until Dec 4, ours BF16 peaked at 4.67 GB (INT8 decode 5.78, INT4 5.29). The merged
q|k|v and w1|w3 matrices were built with `torch.cat` while autograd was on. HF's weights are Parameters that require
gradients, so the concatenation recorded a graph, and its AccumulateGrad nodes kept the original weights alive next
to the merged copy: ~1.3 GB, including 0.2 GB in the vision encoder. Building the merged weights under `no_grad`, with
HF's modules pointing at views of them, removed the duplicates. The outputs are unchanged (`profiling/mem_probe.py`;
commit 9027a50).

## 8. Power modes (Nov 17)

| Mode | HF (ms/word) | Ours BF16 | Ours INT8 | Ours INT8 everywhere | Ours INT4 GPTQ |
|---|---|---|---|---|---|
| 40 W (this study, Dec 4) | 41.9 | 26.1 | 13.4 | 13.4 | 10.3 |
| MAXN + `jetson_clocks` (Nov 17) | 40.5 | 26.0 | 13.4 | 13.6 | 10.4 |

Our runtime does not depend on the power mode: it is memory-bound, and MAXN does not raise the memory bandwidth.
HF gets 3 % faster in MAXN through the faster CPU. MAXN is not used for this study because the board has no fan.

## 9. Correctness on the board (Dec 4, after the memory fix)

| Check | Result |
|---|---|
| Kernel unit tests (`tests/test_kernels.py`) | 109 / 109 |
| INT8 GEMM tests (`tests/test_int8_gemm.py`) | 36 / 36 |
| GPTQ tests (`tests/test_gptq.py`) | 0 failures |
| Next word vs HF, BF16, 127 steps each: text / 640×480 / 1080p | 125 / 126 / 127. Every flip is an exact tie (logit margin 0.0) |
| Next word vs HF, INT8 | 126 / 125 / 125; flips at margins ≤ 0.125 |
| Next word vs HF, INT4 GPTQ | 117 / 116 / 114 (the weights change; quality in section 4) |
| Vision-encoder CUDA graph vs eager | bit-identical at all sizes |
| GPU preprocessing vs HF's CPU preprocessing | at most one pixel level (0.0078 after normalization). PyTorch's CPU resize on Arm takes a different code path than on x86, where ours is bit-exact |

## 10. Limits and next steps

- The first word for large photos is compute-bound on 8 SMs: 1.30× at 1080p. INT8 for the vision encoder does not
  help here (section 5). Fewer tiles for small screens would help, but would change accuracy.
- INT4 reads the prompt with BF16 weights, so its text-only first word (44.7 ms) is slower than llama.cpp Q4_0's
  (36.7 ms). An INT4 prompt pass would close that.
- Quality on the board is a 1,000-question subset; the precise full-set test is on the L40S.

## Reproduce

```
bash scripts/jetson/setup.sh                 # our environment
bash scripts/jetson/setup_refs.sh            # llama.cpp + GGUFs, vLLM
STEPS="hf compile graph ours vllm vllm_eager llama" bash scripts/jetson/refs.sh > jobs/refs.log 2>&1
STEPS="tests ablation sweep_len sweep_img batch gemv quality_int8 quality_llama" bash scripts/jetson/study.sh > jobs/study.log 2>&1
python benchmarks/jetson_report.py --write-doc   # on any machine, from the result files
```
