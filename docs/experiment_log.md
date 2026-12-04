# Experiment log

A dated record of everything we tried, measured and decided, including failures. Newest entries go at the top.

Entry template:

```
## YYYY-MM-DD: <short title>  (<who>)
**Goal:**
**Setup:** commit, GPU, driver/CUDA/PyTorch versions, model, input, generation settings
**What we did:**
**Result:** numbers + link to results/raw/<file>
**Takeaway / next step:**
```

---

## 2026-12-04: the full Jetson study: every reference engine, CUDA graphs only, ablation, sweeps, quality vs llama.cpp; a memory bug found  (Claude)
**Goal:** feedback after Eval 2: show vLLM, torch.compile and llama.cpp on the Jetson (first word and time per word; llama.cpp 4-bit as the reference for our INT4), and a "CUDA graphs only" baseline, so it is visible what the custom kernels add. Then a complete, documented ablation study on the board.

**Setup:** Jetson Orin NX 16GB, 40 W mode, every job under `scripts/jetson/thermal_guard.sh` (start < 60 °C, stop at 85 °C; peaks 59–79 °C, nothing stopped). New: `scripts/jetson/setup_refs.sh` (llama.cpp a4e5552 built for sm_87 incl. `llama-server`, LiquidAI's GGUFs BF16 / Q8_0 / Q4_0 / Q4_K_M + BF16 projector; vLLM 0.20.0 in `.venv-vllm`), `scripts/jetson/refs.sh` (engines), `scripts/jetson/study.sh` (tests, ablation, sweeps, batch, GEMV, quality, system memory), `benchmarks/ref_llamacpp_server.py` (llama.cpp timed per request like `ref_vllm.py`: wall(1 token) and (wall(128) − wall(1)) / 127, prompt cache off, energy from the INA3221), `benchmarks/eval_llamacpp.py` (llama.cpp on the same benchmark questions), `benchmarks/refs_table.py`, `benchmarks/jetson_report.py` (all figures + tables of **`docs/jetson_results.md`**, the write-up of this study). The board's IP changed (DHCP): 10.1.69.82, host key checked against the old one before connecting (10.1.69.63 was a different machine).

**Result: engines** (`results/raw/20261204-17*_Orin_jetson_refs_*`; time per word / first word 640×480 / 1080p / J per word):

| Engine | ms/word | vs HF | 640×480 | 1080p | J/word |
|---|---|---|---|---|---|
| HF transformers | 41.85 | 1.00× | 246 | 1,806 | 0.804 |
| torch.compile (reduce-overhead) | 30.16 | 1.39× | 249 | 1,829 | 0.670 |
| llama.cpp BF16 | 29.64 | 1.41× | 457 | 3,222 | 0.710 |
| our CUDA graph, HF kernels ("graphs only") | 27.06 | 1.55× | 232 | 1,784 | 0.662 |
| **ours BF16** | **26.07** | **1.60×** | **169** | **1,390** | **0.597** |
| llama.cpp Q8_0 | 15.90 | 2.63× | 438 | 3,163 | 0.390 |
| ours INT8 decode / everywhere | 13.44 / 13.43 | 3.11× | 169 / 190 | 1,431 / 1,647 | 0.354 |
| llama.cpp Q4_K_M | 13.22 | 3.17× | 435 | 3,239 | 0.309 |
| llama.cpp Q4_0 | 10.56 | 3.96× | 436 | 3,163 | 0.250 |
| **ours INT4 GPTQ** | **10.30** | **4.06×** | 168 | 1,458 | 0.263 |

- On the Orin the CUDA graph is most of the per-word gain (1.55×; the graph alone is at 1.18× the 22.9 ms memory floor). The custom kernels add 1.04× per word and −10 % energy per word on top, and the whole first-word gain (232 → 169 ms at 640×480): what "graphs only" (ours or torch.compile) leaves to HF.
- llama.cpp: same prompt token counts as HF / ours (18 / 252 / 2,327), but its image path is slow on this GPU (prompt eval ~1.2 ms per token): first word 2.3–2.7× ours. Q4_0 per word is on par with our INT4 (10.56 vs 10.30); its text-only first word is faster (36.7 vs 44.8 ms) because our INT4 variant reads the prompt with BF16 weights.

**Result: ablation** (`*_Orin_jetson_study_ablation*`): graph 42.3 → 27.2 ms (−18 % J); fused kernels 25.8; our GEMV 26.3 ms but −7 % J vs cuBLAS (0.606 vs 0.654); first word 640×480 / 1080p: fused prefill 210 / 1,696, fused vision 181 / 1,464, GPU preprocessing 171 / 1,422 ms; vision-encoder graph no effect end to end.

**Result: sweeps.** Time per word flat from 32 to 512 words (HF ~42, ours ~25.5, INT4 ~10.2 ms). First-word gain 1.48× / 1.36× / 1.30× at 640×480 / 1280×720 / 1080p. Batch 1 → 8 (text, 128 words): ours BF16 step stays ~26 ms, 39 → 307 words/s; INT8 step grows 13.3 → 37.1 ms (216 words/s at batch 8): the weights are read once per step, but the multiply-adds grow with the batch and our INT8 GEMV does them on the CUDA cores, compute-bound on 8 SMs, while BF16 at batch ≥ 8 runs on cuBLAS's tensor-core GEMM: INT8 is the single-stream choice, BF16 the multi-stream one.

**Result: GEMV microbenchmark** (`*_Orin_jetson_study_gemv.txt`): ours BF16 90–93 GB/s on the large shapes (cuBLAS 80–90), INT8 84–93 GB/s, INT4 44–66 GB/s (compute-bound, as ncu showed on Nov 17). The first shape (qkv) runs slower than on Nov 17 (207 vs 137 µs): the GPU clock is not locked in the 40 W mode and still ramps up at the start.

**Found and fixed: our runtime kept a second copy of the merged weights.** Ours BF16 peaked at 4.67 GB vs HF 3.26 (INT8 decode 5.78, INT4 5.29). The merged q|k|v and w1|w3 matrices were built with `torch.cat` while autograd was on; HF's weights are Parameters with `requires_grad`, so the AccumulateGrad nodes of the recorded graph kept every original weight alive (~1.07 GB in the language model, 0.2 GB in the vision encoder). Found with `profiling/mem_probe.py` (no leak when the variant was built under `no_grad`) and a memory trace inside `bench.py`. Fix: build under `no_grad`, HF's modules point at views of the merged matrices (`runtime.py`, `vision.py`). Peak at 1080p now: ours BF16 **3.39 GB**, INT8 decode 4.51, INT4 4.02, INT8 everywhere 2.19 (unchanged; it already dropped the copies). Timings and outputs unchanged.

**vLLM on the board.** The Jetson AI Lab mirror's vLLM 0.20.0 wheel (aarch64, cu130) declares no torch version; the resolver took torch 2.15 (cu132) from PyPI and `vllm._C` failed with an undefined symbol (`torch::Library::_def` with `at::Tag`, then `c10::MessageLogger(const char*, int, int, bool)`), which pins it to torch 2.10. Rebuilt `.venv-vllm` with torch 2.10.0+cu130 first and vLLM under a constraint (`setup_refs.sh`). Then `xgrammar` and `torchvision` (0.25+cu130) were missing and FlashInfer's two packages disagreed (0.6.13 vs 0.6.15.post1, aligned to 0.6.13). The engine then fails with "no kernel image is available": `cuobjdump` shows the `_C.abi3.so` built for sm_110 / sm_120 (32 / 40 kernels) and only 11 for sm_80, i.e. the CUDA 13 wheel targets Jetson Thor, not the Orin. The JetPack 6 (cu126, sm_87) wheel did not resolve on JetPack 7.2. **vLLM is reported as not runnable on the Orin with this stack**; the Blackwell comparison (vLLM 2.36 vs ours 2.07 ms) stands.

**Correctness on the board after the fix:** 109/109 kernel tests, 36/36 INT8 GEMM, GPTQ tests 0 failures, next word vs HF BF16 125 / 126 / 127 of 127 (text / 640×480 / 1080p; every flip an exact tie), INT8 126 / 125 / 125, INT4 GPTQ 117 / 116 / 114, vision graph bit-identical. GPU preprocessing vs HF on Arm: ≤ one pixel level (HF's CPU resize path on Arm; the test reports it as 26 "failures", all with max diff 0.0078). `tests/test_int8_gemm.py`: its speed table now skips shapes that PyTorch's cuBLASLt INT8 GEMM rejects on the Orin (N = 4304).

**Quality on the board** (1,000 questions, 200 per benchmark, paired vs HF): ours BF16 +0.1, INT8 decode +0.1, INT8 everywhere −0.2, INT4 GPTQ +0.1 points (mean of 5); every McNemar p ≥ 0.5. llama.cpp on the same questions: Q8_0 −0.1, Q4_0 −0.4, Q4_K_M −0.4 points (smallest p 0.22). The whole-process system-memory measurement (`profiling/peak_sysmem.py`, MemAvailable) was not used: on the Jetson it counts memory-mapped weights (llama.cpp) as reclaimable cache and catches load-time spikes (INT8 everywhere 5.2 GB vs 2.19 GB allocated).

**Takeaway:** on the Jetson the honest split is: CUDA graphs give the per-word speed, the custom kernels give the energy and the first word, quantization gives the rest. Against the strongest edge engine (llama.cpp) we match it per word in 4-bit and are 2.3–2.7× faster to the first word with images.

## 2026-11-17 (afternoon): ablation per GPU, vision-encoder CUDA graph, Nsight Compute on the Jetson, no-fan rules  (Claude)
**Goal:** the three open points of the Eval 2 "left for the final" list that fit before the evaluation: an ablation table per GPU, a CUDA graph for the vision encoder, Nsight Compute counters on the Jetson.

**Setup:** `scripts/ablation.sh` (one optimization added per run, 5 runs, text / VGA / 1080p, 128 words) on the L40S (`results/raw/20261117-1217*_L40S_l40_ablation*`) and on the Jetson in the 40 W mode (`results/raw/20261117-13*_Orin_jetson_ablation*`); `benchmarks/ablation_table.py` prints the table. Vision graph: `src/lfm2opt/vision.py` captures one CUDA graph per input shape on its second use (LRU of 4, `LFM2_VISION_GRAPH=0` turns it off); `tests/check_vision_graph.py` checks bit-identity and times eager vs replay interleaved. Nsight Compute: `scripts/jetson/ncu_ours.sh` (sudo rule for ncu only).

**Board has no fan.** During the MAXN session the board reached 85 °C with over-current throttling; we stopped everything, went back to the 40 W mode, dropped the full-size quality run on the Jetson (it stays on the L40S) and wrap every GPU job in `scripts/jetson/thermal_guard.sh` (starts below 65 °C, kills at 85 °C). The idle temperature plateaus near 60 °C.

**Result: ablation, time per word (text, 128 words) and first word incl. preprocessing**

| step | L40S per word | L40S 1st word 1080p | Jetson 40 W per word | Jetson 1st word VGA | Jetson 1st word 1080p |
|---|---|---|---|---|---|
| HF transformers | 8.84 ms | 145 ms | 42.4 ms | 246 ms | 1,805 ms |
| + static decode + CUDA graph | 4.22 (2.10×) | 140 | 26.8 (1.58×) | 233 | 1,809 |
| + fused kernels (cuBLAS GEMV) | 3.45 (2.56×) | 140 | 25.4 (1.67×) | 234 | 1,823 |
| + our GEMV | 3.28 (2.69×) | 144 | 26.4 (1.61×) | 236 | 1,805 |
| + fused LM prefill | 3.29 | 139 | 25.9 | 209 | 1,681 |
| + fused vision encoder | 3.29 | 113 | 26.0 | 177 | 1,454 |
| + GPU preprocessing (full BF16 stack) | 3.29 (2.68×) | 89.9 | 26.0 (1.63×) | 167 | 1,411 |
| + vision-encoder CUDA graph | 3.29 | 89.9 | 25.9 | 166 | 1,410 |

- The CUDA graph is the largest single step on every GPU.
- On the Jetson our GEMV is ~4 % slower than cuBLAS in BF16 (26.4 vs 25.4 ms) but uses 7 % less energy per word (0.60 vs 0.64 J). Kept.
- The first word gains come from the fused vision encoder and GPU preprocessing.
- **The vision-encoder CUDA graph gives ≈ 1 %** end to end on both GPUs: the vision encoder is compute-bound (L40S at 1080p, and the Jetson's 8 SMs at every size), so removing launches barely helps. Isolated, interleaved eager / replay (`tests/check_vision_graph.py --repeats 10`, BF16, Jetson 40 W): bit-identical at every size; encoder 96.1 / 96.3 ms at VGA (1.00×), 321 / 307 ms at 720p (1.05×), 987 / 924 ms at 1080p (1.07×). The isolated gain at 1080p does not show up in the end-to-end first word (1,411 → 1,410 ms); not investigated before Eval 2. The graph stays on (default), since it is exact and never slower.

**The HF baseline in the 40 W mode is 42.4 ms today, not the 51.4 ms of the night run.** The night run had a hot, throttled CPU (HF is CPU-bound; ours is not, 26.0–26.2 ms in both). Today's 40 W and MAXN numbers agree (1.6×), so the deck uses 1.6× for the Jetson, not 2.0×.

**Result: Nsight Compute on the Jetson** (`profiling/reports/20261117-1{40321,41950,43903}_Orin_ncu_ours_*_vga`, VGA prompt, 3 words, PDL off). On the Orin's integrated GPU the throughput counters read 0 under ncu and the `dram__` counters do not exist, so we use the kernel times: achieved bandwidth = weight bytes / kernel time, for the two largest GEMVs of the real model.

| weights | lm_head (65536×2048) | w1\|w3 (16384×2048) |
|---|---|---|
| BF16 | 2.67 ms → **100 GB/s** | 0.680 ms → 99 GB/s |
| INT8 | 1.35 ms → 99 GB/s | 0.356 ms → 94 GB/s |
| INT4 GPTQ | 1.17 ms → **58 GB/s** | 0.299 ms → 56 GB/s |

- BF16 and INT8 are at the memory limit (peak 102 GB/s), inside the model, not only in the microbenchmark.
- INT4 reads half the bytes of INT8 but at ~55 % of the bandwidth: on 8 SMs the unpacking arithmetic is the limit even after the byte-permute and two-rows changes. The INT4 w1|w3 time (299 µs) matches `profiling/bench_gemv.py`.
- `scripts/jetson/ncu_ours.sh`: the summary step now tolerates the missing counters.

## 2026-11-17: Jetson Orin NX 16GB, the edge target  (Claude)

**Board:**
- Jetson Orin NX 16GB (Super dev kit); JetPack 7.2 (L4T R39.2), CUDA 13.2.
- GPU: Ampere sm_87 with **8 SMs**; 15 GB memory shared by CPU and GPU, **~102 GB/s**.
- Power mode 40 W (`nvpmodel`; MAXN_SUPER needs sudo; clocks not locked).
- Teammate's account, `ssh jetson`, key login.

**Setup** ([scripts/jetson/setup.sh](../scripts/jetson/setup.sh)):
- The system Python 3.12 has headers but no pip, and pypi.org is unreachable from the board.
- `uv` binary copied in. torch 2.11.0+cu130 aarch64 from download.pytorch.org: its sm_80 code runs on sm_87, and BF16 and flash SDPA work. Everything else via the Jetson AI Lab mirror (`pypi.jetson-ai-lab.io/sbsa/cu130`).
- The JIT extensions need the venv (ninja) and `/usr/local/cuda/bin` on PATH.

**Energy** ([src/lfm2opt/energy.py](../src/lfm2opt/energy.py)): no NVML energy on the Jetson. The INA3221 rail `VDD_IN` (whole module input: CPU + GPU + memory, volts × amps in sysfs) is sampled every 5 ms by a thread and integrated into the same cumulative counter, so every script measures energy unchanged. Idle ≈ 5 W. Jetson numbers are module energy, not GPU-only like the other GPUs.

**Correctness on sm_87** (`results/raw/jetson_tests_log.txt`):
- Kernel tests 109/109; INT8 GEMM tests 36/36 (the speed table after them stops at cuBLAS's own `_int_mm`, unsupported for one shape here).
- GPTQ tests pass.
- Teacher-forced vs HF: BF16 stack 377/381, INT8 376/381, GPTQ INT4 347/381 (L40S: 346/381). Flips at near-ties except INT4, as on the other GPUs.
- GPU preprocessing: within one pixel level of HF's CPU path (26/28 cases differ by 1/255 at most): the Arm CPU resize issue already seen on the DGX Spark.

**Speed and energy** (batch 1, 5 repeats, 128 tokens; `results/raw/20261117-024638_Orin_jetson_base`, `…025041_Orin_jetson_ours`; ours with GPU preprocessing):

| | HF | ours BF16 | INT8 (decode) | INT8 everywhere | INT4 GPTQ (decode) |
|---|---|---|---|---|---|
| TPOT text / VGA / 1080p | 51.4 / 51.6 / 51.9 ms | **26.2 / 26.2 / 26.7** (1.96×) | 13.8 / 13.9 / 14.5 (3.7×) | 14.0 / 14.1 / 14.6 | 13.5 / 13.6 / 14.1 |
| first token text / VGA / 1080p (generate) | 69 / 251 / 1854 ms | 29 / 170 / 1474 | 30 / 170 / 1461 | 26 / 186 / 1641 | 29 / 171 / 1465 |
| J/token (module) | 0.87–0.89 | 0.59–0.61 (−32 %) | 0.35–0.36 (−60 %) | 0.35–0.36 | 0.32–0.33 |
| peak memory | 3.0–3.3 GB | 4.3–4.6 | 5.4–5.7 | **1.8–2.1** | 4.9–5.2 |

- **BF16 decode is at 1.15× its weight-read floor** (2.34 GB / 102 GB/s = 22.9 ms). HF loses ~25 ms per token to Python and launch overhead on the board's Arm CPU.
- INT8 is 1.2× its floor (11.4 ms).
- **INT4 was barely faster than INT8** (13.5 vs 13.8 ms; floor ~6 ms). On 8 SMs the GEMV is no longer bandwidth-bound but conversion-bound: every weight went through `I2F`, a quarter-rate instruction on Ampere. 1.17 G conversions per token at 8 SMs × 16/clk ≈ 10 ms.
- The first token at 1080p is compute-bound on 8 SMs (vision + 2.3 k-token prefill): 1854 → 1474 ms. INT8 everywhere is slower here (1641 ms): the INT8 GEMMs gain little over BF16 on this GPU (vision qkv 5.20 → 4.96 ms), and the extra quantization kernels cost more.

**Nsight Systems on the board** (`nsys` from JetPack works without root; the PyTorch profiler records no CUDA kernels on this Tegra setup; `profiling/reports/20261117-0433*_Orin_nsys_img_small_g32_*`, VGA, 32 tokens).
- HF baseline: **22,644 `cudaLaunchKernel` calls at 26.9 µs each** (Blackwell host: 2.4 µs) = 0.61 s of CPU only for launches, ≈ 19 ms per generated token. The GPU ran 1.09 s of kernels in 2.08 s of decode, i.e. idle about half the time.
- Ours BF16: 31 `cudaGraphLaunch` (one per token) replaying 4,201 kernels. On the Jetson's Arm CPU the CUDA graph matters even more than on a datacenter host.

**Profiling-driven GEMV changes for the edge** ([kernels/lfm2_decode.cu](../kernels/lfm2_decode.cu); [profiling/bench_gemv.py](../profiling/bench_gemv.py) before/after in `results/raw/jetson_after_log.txt`, rows sweep in `results/raw/jetson_gemv_w4_rows.txt`). The GEMV microbenchmark on the board showed INT4 at ~41 GB/s, slower than INT8 per matrix (qkv 81 vs 71 µs) although it reads half the bytes.

1. **int → float without I2F.** One `__byte_perm` puts the INT8 byte (xor 0x80) or the INT4 nibble into the mantissa of 2²³ (`0x4B0000xx`), and one exact FADD removes 2²³ + offset. Full-rate PRMT + FADD instead of the quarter-rate I2F.
   - The values are identical, so the outputs are bit-identical. Checked: 109/109 kernel tests, and the generated tokens of INT8, INT8 everywhere and INT4 are identical before/after in all 24 bench configurations (`compare_outputs.py` on `…025041_Orin_jetson_ours` vs `…033124_Orin_jetson_final`).
   - INT4 GEMV 5–12 % faster: `w1|w3` 397 → 363 µs, `lm_head` 1302 → 1154 µs, `w2` 177 → 157 µs.
   - INT8 unchanged: already at the bandwidth limit, ~88 GB/s.
2. **Two rows per warp for INT4 on small GPUs (≤ 16 SMs).** Each x load and its BF16 → FP32 conversion serve two weight rows. Sweep of rows 1 / 2 / 4: 16–20 % faster per matrix with 2 (`w1|w3` 373 → 299 µs, `conv in` 146 → 119, `w2` 158 → 129); 4 gives nothing more.
   - Bit-identical (each row's sum keeps its order).
   - The datacenter GPUs keep 1 row (their GEMV is bandwidth-bound; not re-measured there).

**Result** (`results/raw/20261117-033124_Orin_jetson_final`, same protocol):

| | before | after |
|---|---|---|
| INT4 GPTQ TPOT text / VGA / 720p / 1080p | 13.5 / 13.6 / 13.8 / 14.1 ms | **10.4 / 10.5 / 10.6 / 11.1 ms** (4.9× HF; 1.3× faster than INT8) |
| INT4 GPTQ J/token | 0.32–0.33 | **0.27–0.28** |
| INT8 TPOT | 13.8–14.5 ms | 13.5–14.1 ms |
| INT8 everywhere TPOT | 14.0–14.6 ms | 13.7–14.3 ms |

INT4 is still above its byte floor (~6 ms): x loads and FMAs per weight are the limit on 8 SMs. Next would be packed half2 math or keeping x in registers across more rows.

**End-of-answer check every 4 steps instead of 16** ([src/lfm2opt/runtime.py](../src/lfm2opt/runtime.py) `generate`, found in the first Jetson demo recording):
- With `stop_at_eos` the CUDA-graph loop checks for EOS (a host sync) after 1, 2, 4, 8, 16 steps, then every `check_every`, which was 16.
- A 17-token answer therefore ran 31 steps: the cats case took 947 ms for BF16 although its steps are a steady 24.4 ms (`token_ms` in the trace). The junk tokens after EOS were cut from the answer, so only time was lost.
- That was invisible on the L40S (3 ms/step) but costs up to 0.4 s per answer on the Jetson. Now 4: at most 3 wasted steps, one more sync per 4 steps.
- Fixed-length benchmarks (`bench.py`) never stop at EOS and are unaffected. The ms per question of the Jetson eval subset and of the first demo recording include the waste; the demo was re-recorded.

**Power mode: MAXN_SUPER + `jetson_clocks`** (set by the team; GPU locked at 1173 MHz, CPU 1.98 GHz; `results/raw/20261117-113448_Orin_jetson_maxn_base`, `…113804_Orin_jetson_maxn_ours`, same protocol):

| TPOT text (J/token) | HF | ours BF16 | INT8 | INT8 everywhere | INT4 GPTQ |
|---|---|---|---|---|---|
| 40 W mode | 51.4 ms (0.87) | 26.2 (0.59) | 13.5 (0.36) | 13.7 (0.36) | 10.4 (0.27) |
| MAXN | **40.5** (0.80) | 26.0 (0.60) | 13.4 (0.35) | 13.6 (0.36) | 10.4 (0.27) |
| speed-up vs HF, MAXN | | 1.56× | 3.0× | 3.0× | 3.9× |

- **Our runtime does not depend on the power mode** (≤ 1 %): it is memory-bandwidth-bound, and MAXN does not raise the bandwidth.
- **HF is 21 % faster in MAXN**: its per-token time is CPU launch overhead, and MAXN raises the CPU clock.
- So the Jetson speed-up is 1.6× (MAXN) to 2.0× (40 W) in BF16; the lower power modes, where battery devices run, favour our runtime.
- First token at 1080p barely changes: HF 1.92 → 1.87 s, ours 1.49 → 1.48 s. The GPU already reached its top clock under load in the 40 W mode.
- The demo was re-recorded in MAXN (the mode the board is left in) and is now the reference for `demo/live_jetson.sh`.

**Demo on the Jetson** (`results/demo/20261117-040831_Orin_jetson_demo`, `demo/video_jetson.json`; same 8 cases and protocol as the L40S video; recorded after the EOS-check fix).
- Time to the complete answer: geometric mean **1.67×** faster than HF for our BF16 stack and **2.06×** for INT8 everywhere. Energy per answer 75 % / 56 % of HF (whole module). Peak memory 3.2 / 4.5 / 2.0 GB.
- Detailed description: HF 8.12 s, ours BF16 4.63 s, INT8 2.45 s. 35 MP scan: 2.89 / 1.93 / 1.77 s.
- The first token of the large images is 1.2–1.5 s in every lane (vision encoder on 8 SMs), so the speed-up is largest for long answers.
- Video: `presentations/demo/LFM2.5-VL_demo_Jetson_OrinNX.mp4` (not committed; `python demo/render.py ... --name LFM2.5-VL_demo_Jetson_OrinNX`).
- Live check: `bash demo/live_jetson.sh --quick --only handwriting,cats` (`results/demo/*_Orin_live`): 6/6 answers identical to the video. Ours within 1 % of the video's times; HF within 4–13 % (CPU-bound).

**Quality on the board** (5 benchmarks × 200 questions, same prompts, greedy, `results/eval/20261117-025745_Orin_jetson_subset`): HF vs our BF16 stack MMStar 52.5 / 52.5, POPE 86.0 / 86.5, OCRBench 79.0 / 79.0, ChartQA 79.5 / 79.5, TextVQA 78.1 / 78.1. All McNemar p = 1.0; 94–99.5 % identical answers; 1.3–1.5× faster per question. The first try of INT8 everywhere and INT4 in the same process ran out of the 15 GB shared memory (NvMap error 12); they now run one process per variant (`eval_quant` step).

Quantized versions on the same 1000 questions (one process each, `results/eval/20261117-0347*/0358*_Orin_jetson_subset_q`). INT8 everywhere: MMStar 52.0, POPE 86.0, OCRBench 78.5, ChartQA 78.5, TextVQA 78.9. GPTQ INT4: 51.5 / 86.5 / 79.0 / 79.5 / 79.05. Every difference vs HF is within ±1 point, McNemar p ≥ 0.5 (only 200 questions per benchmark, so small differences cannot be resolved here; the L40S full sets are the precise test).

---

## 2026-11-15/16: INT4 revisited with GPTQ (no training) and NVFP4, on the L40S  (Claude)

**Question:** INT4 was dropped as too lossy (O6b: round-to-nearest, 86–93 % argmax agreement). Before considering quantization-aware training: does a calibration-only method, GPTQ, make 4-bit decode weights keep the answers? And does NVIDIA's NVFP4 format help?

**What we built:**
- [src/lfm2opt/gptq.py](../src/lfm2opt/gptq.py): GPTQ (Frantar et al., 2023) with group-wise scales and per-group clipping, plus an NVFP4 quantizer (E2M1 values, FP8 E4M3 scale per 16, fp32 per tensor).
  - Calibration: 96 COCO **test2017** images (no labels, in none of our benchmarks; 256 kept in `data/calib/`) × 8 generic instructions + 16 text prompts. The BF16 model answers each greedily.
  - The input Hessians use only the **decode positions** (the GEMVs never see prompt or image-token activations): 6,864 rows.
  - Output: the same INT4 layout as `gemv_w4`, so no new kernel is needed.
  - Cached per configuration (`LFM2_GPTQ_CACHE`; the job used node-local `/tmp` because the team home is at its 50 GB quota).
- Variants: `fused_w4_pf_vfused` (RTN, group 128), `fused_w4gptq_pf_vfused` (GPTQ g128), `fused_w4gptq64_pf_vfused` (GPTQ g64). All are decode-only INT4 on the full BF16 stack.
- [profiling/int4_quality_probe.py](../profiling/int4_quality_probe.py), [tests/test_gptq.py](../tests/test_gptq.py) (identity Hessian = RTN exactly, GPTQ < RTN output error, packing round trip, NVFP4 on grid, `gemv_w4` on GPTQ weights: all pass), [scripts/slurm/int4_suite.sh](../scripts/slurm/int4_suite.sh).
- Job 66649 (node13), log `results/raw/l40_int4_suite_log.txt`.

**Probe: 4-bit in every LM weight, prompt included** (106 cases, teacher-forced 64 tokens; BF16 noise floor 98.14 %; `profiling/reports/20261115-235010_L40S_int4_quality.json`):

| Scheme | Agreement | KL | First token | Layer output error (w2 / o) |
|---|---|---|---|---|
| INT8 per row (reference) | 98.66 % | 0.0007 | 98 % | 0.01 / 0.01 % |
| RTN INT4 g128 / g128c / g64c / g32c | 88.6 / 90.2 / 90.4 / 91.5 % | 0.061 → 0.033 | 85–92 % | 1.13 / 1.43 → 0.59 / 0.70 % |
| RTN NVFP4 (g16) | 91.9 % | 0.031 | 91 % | 0.63 / 0.80 % |
| GPTQ INT4 g128c / g64c / g32c | 91.0 / 91.3 / 92.3 % | 0.049 → 0.027 | 84–89 % | **0.17 / 0.18 → 0.11 / 0.12 %** |
| GPTQ NVFP4 (g16) | 92.1 % | 0.032 | 88 % | 0.12 / 0.14 % |
| GPTQ g128c / g64c + lm_head INT8 | 91.6 / 91.9 % | | 85 / 90 % | |

- GPTQ cuts each layer's output error 4–8× on the calibration inputs. But when the *prompt* also runs on these weights, agreement improves only by 1–2 points: GPTQ was calibrated on decode inputs only, and the image-token activations of the prompt are not in its Hessians.
- **NVFP4 brings no accuracy advantage** over INT4 with a group of 32 (RTN 91.9 vs 91.5 %, GPTQ 92.1 vs 92.3 %). A new NVFP4 GEMV is not worth writing.
- `lm_head` is not the weak spot (+0.6 points kept in INT8); the loss is spread over the layers.

**Runtime numerics, decode-only INT4** (prompt on BF16 weights, as deployed; teacher-forced 128 tokens × 3 inputs vs HF): RTN g128 **334/381 = 87.7 %** (flips at margins up to 2.2), GPTQ g128 **346/381 = 90.8 %**, GPTQ g64 **356/381 = 93.4 %** (flips ≤ 1.0), INT8 373/381 = 97.9 % (flips ≤ 0.19). Median |Δlogit|: INT4 1.4–2.8, INT8 0.25–0.31.

**Speed and energy** (same session, batch 1, 10 repeats, 128 tokens; `results/raw/20261115-235449_L40S_l40_int4day_base`, `…235601_L40S_l40_int4day_ours`):

| | HF | ours BF16 | INT8 | INT4 RTN | **INT4 GPTQ g128** | INT4 GPTQ g64 |
|---|---|---|---|---|---|---|
| TPOT text / 1080p | 8.83 / 8.95 ms | 3.29 / 3.34 | 1.77 / 1.83 | 1.06 / 1.13 | **1.06 / 1.14** (8.0×) | 1.07 / 1.29 |
| J/token | 1.52–1.55 | 0.80 | 0.46–0.47 | 0.33–0.34 | **0.32–0.35** | 0.35–0.36 |
| peak memory | 3.0–3.3 GB | 4.3–4.6 | 5.4–5.7 | 4.9–5.2 | 4.9–5.2 | 4.9–5.2 |

- INT4 decode is **1.65× faster than INT8** and 8× faster than HF. GPTQ costs nothing at run time (same format). Group 64 loads twice the scales: slower at 1080p (1.29 ms).
- Memory is *not* lower: prefill and vision keep their BF16 weights. INT4 everywhere would need INT4 prefill/vision GEMMs, and the probe says the prompt in 4-bit costs more accuracy.

**Quality, decode-only INT4** (baselines = the earlier L40S runs with the same code and GPU):

| | RTN g128 | **GPTQ g128** | GPTQ g64 |
|---|---|---|---|
| MMStar / POPE / OCRBench / ChartQA | +0.60 / −0.02 / −0.20 / +0.28 pp (n.s.) | +0.07 / −0.02 / −0.50 / −0.04 (all p ≥ 0.46) | +0.07 / −0.02 / −0.20 / −0.32 (p ≥ 0.17) |
| TextVQA (5000) | **−0.62 pp, p = 0.002** | −0.33, p = 0.09 | −0.30, p = 0.12 |
| same answers (5 benchmarks) | 80–99 % | 80–100 % | 82–99 % |
| COCO CIDEr (1000; HF 122.8) | **118.3, Δ −4.5 [−7.5, −1.7]** | 122.2, Δ −0.6 [−3.1, +1.8] | 125.4, Δ +2.6 [+0.3, +4.9] |
| CHAIR_i, 500 long descriptions (HF 5.78 %) | **7.13 %, Δ +1.35 [+0.15, +2.55]** | 5.89 %, Δ +0.11 [−0.91, +1.19] | 6.11 %, Δ +0.33 [−0.75, +1.44] |
| object recall / words per description | 71.8 % / 57.0 | 73.7 % / 65.0 | 72.8 % / 63.4 |
| long answers vs FP32: ROUGE-L / common prefix (HF BF16 0.813 / 41.7) | 0.539 / 9.0 tokens | 0.599 / 12.1 | 0.605 / 11.9 |

`results/eval/20261115-235816_L40S_l40_w4_longform` (with copies of the reference runs' files), `…20261116-000127_…_l40_w4_coco`, `…000644_…_l40_w4_fullsize`.

**Conclusions:**
- **Round-to-nearest INT4 measurably hurts:** TextVQA −0.6 pp (p = 0.002), CIDEr −4.5, +1.35 points of hallucinated objects, shorter descriptions.
- **GPTQ removes every measurable loss without training:** no benchmark differs significantly (19,000 questions), CIDEr and CHAIR are within their CIs, and object recall and length match HF.
- It still rewords long answers much more than INT8 (ROUGE-L vs FP32 0.60 vs 0.80; it leaves the FP32 wording after ~12 tokens instead of ~39). Reference-scored quality says this is a change of wording, not of correctness. The CIs are about twice as wide as INT8's: "not measurably worse", not "identical".
- **GPTQ g128 is the INT4 setting** (same quality as g64, faster at long context).
- Quantization-aware training is not needed for decode-only INT4. It would only be worth trying for INT4 *everywhere* (prompt and vision in 4-bit), where the probe shows a calibration-only method falls short.

**Next:** INT4 GPTQ on the DGX Spark (bandwidth-bound: the largest expected gain, ~3 ms/token vs 4.9 INT8); optionally GPTQ calibrated on prefill rows as well, for INT4 prefill.

---

## 2026-11-12: First run on an NVIDIA DGX Spark (GB10): an edge-class Blackwell with 273 GB/s  (Claude)

**Why:** the edge target. The Spark's GB10 (Blackwell, sm_121, 48 SMs, 128 GB LPDDR5x unified memory at 273 GB/s, 140 W SoC) has the same memory system as Jetson AGX Thor, so its batch-1 decode numbers carry over to Thor. It is a desktop box, not an embedded module, and is reported as such.

**Setup:**
- Access: borrowed account over SSH (`ssh spark`, a ControlMaster connection opened with the password once). All our files live in `~/PAA_Team21`; nothing else on the account is touched.
- [scripts/spark/env.sh](../scripts/spark/env.sh) keeps every cache there (HF, pip, torch extensions, CUDA cache, TMPDIR). [scripts/spark/setup.sh](../scripts/spark/setup.sh) builds the venv (system Python 3.12 has headers), installs torch 2.11.0+cu130 aarch64 + requirements, downloads the weights and checks GPU/BF16/NVML. [scripts/spark/bg.sh](../scripts/spark/bg.sh) runs a command detached with a log.
- Network: no IPv6 route; pypi.org is slow (~20 s per index page), download.pytorch.org and Hugging Face are fine. The laptop → Spark link is too slow for bulk copies (it stalled at 40 MB), so everything big is downloaded on the Spark.
- Code: commit 1695ed3 (`-dirty` = an editor reformat of `kernels/lfm2_decode.cu`, identical apart from whitespace, plus the new spark scripts). Driver 580.178.04, CUDA 13.0, transformers 5.19.0.
- NVML on GB10: the energy counter and power/clock samples work; power limit and max clocks are "not supported" (`nvml_error` in env.json).
- Machine shared with other users (7 logged in, idle GPU, load ~0.1).

**Correctness:**
- `tests/test_kernels.py`: **109/109** on sm_121.
- `tests/check_runtime_numerics.py --fused` (64 tokens): argmax agrees 63/63, 62/63, 63/63 (text / VGA / 1080p); the one flip is at an exact tie (top-2 margin 0.0).
- `tests/test_preprocess.py`: 26 of 28 cases differ from the HF CPU processor by **one pixel level** (max diff 0.00784 = 2/255 after normalization) on ~3 % of pixels. Cause: on aarch64 PyTorch's CPU capability is `DEFAULT`, so the uint8 antialiased resize does not use the AVX2 int16 fixed-point path that our kernels replicate (bit-exact on every x86 host so far, 28/28). The Arm generic path itself differs from a float resize by up to one level (85–94 % equal). So HF's own preprocessing is platform-dependent at the one-level scale; our GPU output equals HF on x86.

**Speed and energy** (batch 1, 5 repeats, `--no-phases`; `results/raw/20261112-190517_GB10_spark_base`, `…190631_GB10_spark_ours`; ours with GPU preprocessing):

| | HF baseline | ours BF16 (`fused_gemv_pf_vfused`) | INT8 everywhere (`fused_w8all_pf_vfused`) |
|---|---|---|---|
| TPOT text / VGA / 1080p | 15.16 / 15.22 / 15.60 ms | **9.88 / 9.89 / 10.19** (1.53×) | **4.89 / 4.92 / 5.26** (3.0–3.1×) |
| First token (generate) text / VGA / 1080p | 18.1 / 50.2 / 371.1 ms | 14.6 / 34.2 / 247.1 | 7.7 / 30.7 / 243.0 |
| Preprocessing text / VGA / 1080p | 0.2 / 7.3 / 28.9 ms (CPU) | 0.2 / 0.9 / 4.2 (GPU) | 0.2 / 0.9 / 5.4 |
| First token incl. preprocessing | 18.3 / 57.5 / 400.0 ms | 14.8 / 35.1 / 251.3 (1.2 / 1.6 / 1.6×) | 7.9 / 31.6 / 248.4 (2.3 / 1.8 / 1.6×) |
| J/token | 0.326–0.346 | 0.208–0.217 (−36 %) | 0.122–0.135 (−62 %) |
| J per 128-token answer text / VGA / 1080p | 41.7 / 44.2 / 62.3 | 26.7 / 28.3 / 42.0 | 15.9 / 17.1 / 30.0 |
| Peak GPU memory | 3.0–3.3 GB | 4.3–4.6 GB | 1.8–2.1 GB |

- **Decode is at its floor:** 2.34 GB / 273 GB/s = 8.6 ms, and our BF16 step takes 9.9 ms (1.15×). HF eager loses ~5 ms per token to launch/CPU overhead even on the Spark's fast Arm cores.
- **INT8 matters most here:** half the bytes → 4.9 ms, 3.1× HF. On a 273 GB/s device it is the setting that makes the biggest difference, as expected from the bandwidth table.
- **Short-prompt first token is weight-bound too:** the 18-token text prompt still reads every weight once, so BF16 cannot go below ~8.6 ms (14.6 measured) while INT8 gets 7.7 ms.
- **1080p first token is compute-bound** (vision + 2.3 k-token prefill on 48 SMs): INT8 barely helps (247 → 243 ms). Worth a ttft_probe / gemm_efficiency look on GB10.
- **Energy:** the Spark's HF baseline already uses 0.33 J/token (L40S HF: 1.43); ours brings it to 0.21 (BF16) and 0.12 J/token (INT8).

**Takeaway / next step:** everything ports to GB10 unchanged and decode reaches 1.15× its bandwidth floor. Next on the Spark: repeats for error bars, the quality eval (5 benchmarks, to confirm the Arm preprocessing difference does not matter), ttft_probe and an ncu pass on GB10.

---

## 2026-10-27: Demo video: HF baseline vs ours BF16 vs ours INT8 on real images, replayed from measured timestamps (L40S)  (Claude)

**Goal:** a demo we can show without a GPU: the same image + prompt answered by the three versions side by side, with real measured timing (slowed down so the difference is visible), plus memory and energy.

**Setup:** L40S (node13, job 52246), commit 644d649 + the recorder. [demo/record.py](../demo/record.py): 15 cases ([demo/cases.json](../demo/cases.json): OCRBench, ChartQA, TextVQA, MMStar and COCO images from 148×60 px to 4961×7016 px, short answers and detailed descriptions, prompts as a user would type them). Per variant and case: 3 warm-ups, 7 traced runs, then an untraced loop of ≥ 3 s for energy (NVML counter). Timestamps are CUDA events: request start (decoded image in memory), inputs on the GPU, image features ready (wrapper around `get_image_features`), every answer token (HF: `lm_head` forward hook; ours: opt-in `StaticDecoder.trace`, one event after the prefill and after each graph replay), `generate()` returned. Peak memory per request: the CUDA graph of the request's length bucket only (the graphs of other buckets are dropped before each case). Run: `results/demo/20261027-175305_L40S_l40_demo/traces.json` (input images not committed).

**Checks:** traced vs untraced mean time within 1 % for every case (the events add nothing); the same tokens in all 7 runs everywhere; one `shelf` question answered wrongly by all three (dropped from the video).

**Result** (median of 7, ms to the complete answer; same answer as HF unless marked):

| Case | Image | Tokens | HF | Ours BF16 | Ours INT8 |
|---|---|---|---|---|---|
| Handwritten word | 148×60 | 2 | 50.2 | 16.2 (3.1×) | 14.5 (3.5×) |
| Bar chart | 800×557 | 4 | 58.5 | 24.7 (2.4×) | 20.0 (2.9×) |
| Everyday photo | 640×480 | 17 | 177 | 117 (1.5×) | 69.8 (2.5×) |
| Formula to LaTeX | 657×89 | 36 | 346 | 168 (2.1×) | 96.2 (3.6×) |
| Scanned letter | 1778×2276 | 8 | 184 | 97.3 (1.9×) | 79.8 (2.3×) |
| Function plot | 2560×2039 | 48 | 558 | 232 (2.4×) | 154 (3.6×) |
| 35 MP receipt | 4961×7016 | 25 | 432 | 221 (2.0×) | 195 (2.2×) |
| Detailed description | 1024×768 | 142 / 125 / 117 | 1409 | 493 (2.9×, worded differently) | 293 (4.8×, worded differently) |

Over these 8: geometric-mean speed-up 2.2× (BF16) and 3.1× (INT8); energy per answer 66 % and 49 % of HF; peak memory per request HF 3.0–3.2 GB, ours BF16 4.3–4.5 GB, ours INT8 1.8–2.0 GB. Decode per token on the L40S: HF ~9 ms, BF16 3.4 ms (bandwidth-bound: 3.2 GB of weights at 864 GB/s), INT8 1.8 ms.

**Observations:**
- Long greedy answers are worded differently by our BF16 runtime too (same weights, different rounding in the fused kernels): 2 of the 3 detailed descriptions. Every difference we read was a rewording, with no change in correctness (the INT8 city description even names two signs, "#FindYourTown" and "HOGAN", that are really in the image). The video labels each lane "same answer as baseline" or "worded differently from baseline".
- Very large images: HF's CPU preprocessing takes 124 ms for the 35 MP scan. Ours takes 54–82 ms; that is probably host-side copying of the 104 MB of pixels (PIL → numpy → pinned staging) rather than the GPU resize (not profiled yet).
- Over the 8 video cases, ours draws more average board power than HF (BF16 242–327 W, INT8 223–324 W vs 164–245 W) but for a shorter time, so it uses less energy per answer.

**Video:** [demo/render.py](../demo/render.py) replays the median run of each case: each token appears at its measured time, the phase bar (image prep / vision encoder / reading prompt / writing answer) fills on a shared time axis, and each case plays once at real speed and then slowed down by a stated factor (5–200×) with a real-time clock. Title, a how-to-read card (method, slow motion, the BF16 wording caveat) and a summary chart are included. Output: `presentations/demo/` (not committed; 2.5 min at 1080p30 plus one clip per case; regenerate with `python demo/render.py results/demo/<run> --cases ...`).

**Live check (proof for the video), same day:** [demo/live.py](../demo/live.py) re-runs the video's cases on the L40S with the recorder's own measurement code (`Runner` in demo/record.py) and prints every number next to the one the video shows (read from the committed `traces.json`), plus whether each answer is token-for-token the same. [demo/live_l40.sh](../demo/live_l40.sh) runs it on node13 through `srun` from a laptop or the login node and streams the output. Full run (job 52274, `results/demo/20261027-184054_L40S_live`):
- **Answers:** 24 / 24 identical to the video, token for token.
- **Peak memory:** identical everywhere.
- **Our decode time per token** (CUDA graphs, GPU-bound): identical to 0.01 ms (BF16 3.29–3.44, INT8 1.78–1.88 ms).
- **Total time:** 21 / 24 within 4 %. Geometric-mean speed-up 2.18× (BF16) and 3.15× (INT8) live vs 2.22× and 3.09× in the video.
- **The 3 outliers are all CPU-bound:** HF bar chart +35 % (its eager Python decode loop: 12.9 vs 9.2 ms/token), BF16 handwritten word +23 % (kernel-launch bound), BF16 35 MP scan +12 % (host-side image copy).

Why some cases vary, investigated:
- node13's CPUs use the `schedutil` governor (Xeon Gold 6326, 0.8–3.5 GHz, idle cores at ~1 GHz; we have no root to pin the clock).
- BF16 on the 148×60 image measured either ~16 or ~20 ms per process: 9 and 5 times over 14 processes, once switching mid-process.
- The difference is entirely in CPU-side work: image prep ×1.45, vision launch +3.5 ms.
- It is the same GPU every time (bus 31:00.0), and pinning to one NUMA node did not change it (fast 3/5).
- The script prints this explanation under every case that differs by more than 5 %. The video's values are from one recording session; tiny and very large images can come out up to ~35 % slower in another.

---

## 2026-10-27: INT8 for prefill and the vision encoder: probes before writing kernels (L40S)  (Claude)

**Goal:** INT8 is decode-only today (prefill and vision use BF16 weights, and the INT8 runtime keeps both copies, so it uses *more* memory than BF16). For the edge we want INT8 weights everywhere. Before writing kernels: is the INT8 GEMM faster on our prefill/vision shapes, and which scheme keeps the answers?

**Setup:** L40S (node13, job 52045), torch 2.11 cu130. [profiling/int8_gemm_probe.py](../profiling/int8_gemm_probe.py) (every first-token GEMM shape, CUDA events, median of 30) and [profiling/int8_quality_probe.py](../profiling/int8_quality_probe.py) (fake quantization that computes exactly what an INT8 kernel would; 36 cases = 3 workload images, 3 text prompts, 30 benchmark images from all 5 benchmarks; BF16 greedy 64-token answers fed back teacher-forced in one forward pass = prefill numerics; first token of the benchmark question; vision features vs an FP32 copy of the tower). Report: `profiling/reports/20261027-113518_L40S_int8_quality.json`.

**Speed: GEMM time per request (ms; sum over all first-token GEMMs):**

| | BF16 (today) | W8A16 (dequantize W, BF16 GEMM) | INT8 tensor cores, `torch._int_mm` alone | W8A8 with a separate dequant pass over the int32 output (est.) |
|---|---|---|---|---|
| 1080p (vision + LM) | 59.9 (36.9 + 23.0) | 73.4 (+23 %) | **41.1** (26.6 + 14.6), −31 % | ~67 (+12 %) |
| VGA | 10.9 | 22.3 (+105 %) | **7.5**, −31 % | ~10.4 (−5 %) |

- Per shape, INT8 tensor cores are 1.2–1.8× faster than BF16 (largest gain on fc2, w2 and the N = 2048 projections).
- **But cuBLAS INT8 writes int32.** Reading that back to apply the scales (+ bias, GELU) costs more than the GEMM saves on the wide outputs (vision qkv / fc1, LM w1|w3). The gain only exists with the dequantization **inside the GEMM's epilogue** (registers → BF16), i.e. our own INT8 GEMM (or CUTLASS with an epilogue visitor).
- W8A16 by dequantizing weights before each GEMM is a full extra pass over the weights: +23 % at 1080p, 2× at VGA. Weight-only INT8 for compute-bound GEMMs needs a mixed-input GEMM that dequantizes in the main loop.
- (The probe's printed "copy bandwidth 1 GB/s" and the "fused~" column had a units bug, fixed; the separate-pass estimate above uses 0.8 TB/s.)

**Quality (36 cases; teacher-forced argmax agreement with the BF16 forward, first-token agreement on 30 benchmark questions, vision feature error vs FP32):**

| Scheme : scope | Teacher-forced agree | median max\|Δlogit\| | First token | Vision rel. err vs FP32 |
|---|---|---|---|---|
| (BF16 noise floor: one-pass vs decode) | 98.05 % | | | 4.61 % (BF16 itself) |
| W8A16 : vision / LM / all | 98.2 / 98.4 / 97.7 % | 0.25 / 0.28 / 0.37 | 96.7 / 100 / 96.7 % | 5.89 % |
| W8A8 : vision / LM / all | 97.7 / 97.3 / 96.4 % | 0.43 / 0.75 / 0.88 | 100 / 100 / 96.7 % | **13.3 %** |
| W8A8 one kind only: vqkv / vout / fc1 / **fc2** | 98.7 / 98.7 / 98.9 / 98.0 % | 0.25 / 0.19 / 0.23 / **0.38** | | 7.2 / 6.1 / 7.7 / **11.0 %** |
| W8A8 one kind only: qkv / o / in / out / w13 / **w2** | 98.6 / 98.9 / 99.0 / 98.7 / 98.6 / 97.8 % | 0.25 / 0.19 / 0.19 / 0.25 / 0.25 / **0.63** | | |
| W8A8 + SmoothQuant (α 0.5) : vision / LM | 90.8 / 97.2 % | 2.34 / 0.78 | 83 / 93 % | 61.9 % |

- **W8A16 is close to free** (as already known from decode): within the BF16 noise floor.
- **W8A8 costs something measurable**, mostly from two layer kinds: the inputs of the vision **fc2** (after GELU) and of the LM **w2** (after SwiGLU), the classic outlier activations. Without them, each remaining kind is at the W8A16 level.
- **SmoothQuant made vision much worse** (calibrated on one image; per-row weight scales absorb the large smoothing factors). Not pursued further for now.

**Takeaway / next step:** INT8 for prefill/vision is worth doing only with our own kernels: an INT8 tensor-core GEMM with the scales (+ bias / GELU) applied in the epilogue, BF16 out, and activation quantization fused into the norm kernels that produce the GEMM inputs. Candidate configuration: W8A8 everywhere except fc2 and w2 (their inputs keep BF16 activations), then a benchmark-level quality check. Decision (team): build it, W8A8 + W8A16.

---

## 2026-10-27: does the INT8 long-answer drift cost accuracy? Reference-scored captions and hallucination (L40S)  (Claude)

**Goal:** INT8 everywhere drifted measurably from the FP32 answers (ROUGE-L −0.056), but drift is not error. Before considering quantization-aware training (team decision: measure first), score the outputs against human references.

**Setup:**
- Data: COCO Captions val2017, first shard (lmms-lab-encoder/COCO-Caption2017; 5 human captions per image) + COCO val2017 object annotations ([scripts/download_eval_data.sh](../scripts/download_eval_data.sh)).
- `coco_cap`: 1000 images, the lmms-eval caption prompt, CIDEr-D / BLEU-4 / ROUGE-L (pycocoevalcap, PTB tokenizer).
- `coco_desc`: 500 of the same images, "Describe this image in detail." (256 tokens), object hallucination with **CHAIR** (Rohrbach et al., EMNLP 2018): COCO objects mentioned that are neither annotated nor in the human captions. Port of the authors' rules in [benchmarks/caption_compare.py](../benchmarks/caption_compare.py); nouns singularized with WordNet (+ "-men → -man") instead of pattern.en.
- Paired bootstrap over images (2000 resamples) vs the HF baseline. Job 52192, `results/eval/20261027-151452_L40S_l40_coco_captions`.

**Result:**

| Variant | CIDEr | ΔCIDEr [95 % CI] | BLEU-4 | CHAIR_s | CHAIR_i | ΔCHAIR_i [95 % CI] | object recall | words |
|---|---|---|---|---|---|---|---|---|
| HF baseline | 122.8 | | 34.5 | 17.8 % | 5.78 % | | 73.4 % | 64.7 |
| ours BF16 | 123.3 | +0.5 [−0.6, +1.5] | 34.8 | 17.6 % | 5.69 % | −0.09 [−0.72, +0.54] | 73.5 % | 65.6 |
| INT8 decode only | 123.3 | +0.5 [−0.7, +1.6] | 34.8 | 18.2 % | 5.79 % | +0.01 [−0.74, +0.74] | 73.3 % | 64.8 |
| **INT8 everywhere** | **123.3** | **+0.5 [−1.1, +2.1]** | 34.7 | 17.4 % | 5.86 % | +0.08 [−0.74, +0.90] | 73.6 % | 63.5 |

- Every interval contains 0: against human references, INT8 everywhere captions as well as the baseline and hallucinates no more objects in long descriptions. The ROUGE-L drift vs FP32 is a change of wording, not of correctness.
- Generation time per description: HF 744 ms, ours BF16 300 ms, INT8 everywhere 164 ms (4.5×); energy 143.8 → 51.0 J per description.

**Takeaway / next step:** no retraining needed for INT8 everywhere; quantization-aware training is not pursued. INT8 everywhere stays a separately reported extension, now with reference-scored long-answer evidence.

---

## 2026-10-27: INT8 prefill / vision kernels (L40S)  (Claude)

**Goal:** the kernels the probes asked for: INT8 GEMMs with the scales applied before the BF16 store, and INT8 activations produced by the kernels that already write them.

**What we built** ([kernels/int8_gemm.cu](../kernels/int8_gemm.cu), [src/lfm2opt/int8.py](../src/lfm2opt/int8.py), tests in [tests/test_int8_gemm.py](../tests/test_int8_gemm.py)):
- **`gemm_i8` (W8A8):**
  - `mma.sync.m16n8k32` s8 tensor cores; 128 (or 64) × 128 tiles, 64 bytes of K per stage, 3-stage `cp.async` pipeline, XOR-swizzled shared memory read with `ldmatrix`.
  - Epilogue in registers: `(acc · sx[m]) · sw[n] + bias`, optional GELU, one BF16 store.
  - **Bit-exact** vs the fp64 product of the same INT8 operands (GELU: ≤ 1 ulp). Speed = cuBLAS's own INT8 GEMM (which writes int32): 41.3 vs 41.1 ms of GEMMs per 1080p request; cuBLAS BF16 62.6 ms.
- **`gemm_w8` (W8A16):** INT8 weights converted to BF16 in registers (PRMT/FADD magic-number trick instead of the quarter-rate I2F), BF16 mma. Correct (more accurate than cuBLAS on dequantized weights) but 1.2–1.4× slower than cuBLAS BF16: BF16 math at ~78 % of cuBLAS efficiency. Tried 64-element K stages and the faster conversion: no real change. Kept only for the decode fallback at large batches.
- **Activation granularity (the decisive quality lever):** one scale per token **and group of 64 channels**.
  - Kernel: `quant_rows` writes the scales transposed `[K/64][M]`; the GEMM loads one row of scales per K stage (`cp.async` 4 B) and folds the stage's exact int32 sums into fp32 (`acc = fma(float(part), s, acc)`, magic-number int→float, exact for |part| < 2²²). The fold of tile i−1 is interleaved with the mma of tile i.
  - SigLIP2's 4304-wide MLP is zero-padded to 4352 (fc1 rows / fc2 columns), so groups divide it.
  - Cost: the fold is ~3 ALU ops per accumulator per 64 MACs, about ¾ of the ALU issue rate at full INT8 tensor speed (same ratio on Ampere / the Jetson). Grouped GEMMs: 52.3 ms per 1080p request (per-token 41.3, cuBLAS BF16 62.6). 64-row tiles: no better overall (53.3).
- **Fused producers:** `add_layernorm_q` (vision), `add_rmsnorm_q`, `silu_mul_q` (LM prefill) compute the BF16 value exactly as the unfused kernels and write the next GEMM's INT8 input (+ scales) directly. Bit-identical to unfused kernel + quantization (6/6 tests).
- **Integration:** `FusedSiglip2Encoder(int8=True)`, `StaticDecoder(prefill_int8=True, drop_bf16=True)`, variant `fused_w8all_pf_vfused`: INT8 weights only (decode GEMV, prefill and vision GEMMs), no BF16 copies of quantized weights kept (merged copies, large-batch copies and the HF modules' weights are freed; lm_head stays if tied to the embedding).
- Tests: 33/33 (quantization exact, W8A8 bit-exact, grouped within the BF16 rounding error of the exact result, W8A16 ≤ cuBLAS error, producers exact).

**Granularity decided on a larger probe** (106 cases = 6 fixed + 100 benchmark images; BF16 one-pass vs decode noise floor 98.14 %; `profiling/reports/int8_quality_n106_a.json`):

| Scheme (vision + LM) | Teacher-forced agree | KL | First token (100) | Vision rel. err vs FP32 |
|---|---|---|---|---|
| W8A16 | 97.89 % | 0.0015 | 96 % | 6.2 % (BF16: 5.0 %) |
| **W8A8, groups of 64 everywhere** | **98.04 %** | 0.0020 | 97 % | 8.0 % |
| W8A8, groups of 128 | 97.88 % | 0.0022 | 97 % | 8.8 % |
| W8A8 per token, groups of 64 for fc2 / w2 only | 97.44 % | 0.0036 | 96 % | 11.3 % |
| W8A8 per token, fc2 / w2 W8A16 | 97.48 % | 0.0035 | 94 % | 11.1 % |

**First-token components** ([profiling/ttft_probe.py](../profiling/ttft_probe.py) `--int8`, CUDA events, median of 10; BF16 = our fused stack):

| Input | Vision BF16 → INT8 | LM prefill BF16 → INT8 |
|---|---|---|
| 1080p | 57.7 → **46.2 ms** (−20 %) | 31.3 → **24.8 ms** (−21 %) |
| 720p | 19.1 → 16.4 | 12.3 → 9.4 |
| VGA | 7.1 → 8.9 (slower) | 5.1 → 4.4 |
| text | – | 4.0 → 3.8 |

- VGA vision is launch-bound (1024 patches per GEMM): the INT8 path has more kernels per layer (separate quantization of the attention and GELU outputs) and more Python per call. A CUDA graph for the vision encoder (fixed shapes per tile count) would remove this for BF16 and INT8 alike.
- Teacher-forced vs HF BF16, whole INT8 stack: 62/63, 60/63, 62/63 tokens; every flip at a near-tie (margin ≤ 0.125).

**fc1 epilogue with INT8 output** (`gemm_i8_q`): fc1 + GELU writes fc2's grouped INT8 input (row maxima of each 64-column group meet across the 2 warps in shared memory; bit-identical to GEMM + quantization). In-process A/B: 1080p vision 47.96 → 47.13 ms, VGA 9.13 → 8.60 ms.

**End to end** (job 52058, L40S, one session; `results/raw/20261027-122046_L40S_l40_base_int8day`, `…122158_L40S_l40_int8all`; GPU preprocessing for ours):

| batch 1 | HF baseline | ours BF16 | INT8 decode only | INT8 everywhere (`fused_w8all_pf_vfused`) |
|---|---|---|---|---|
| peak GPU memory | 3.0–3.3 GB | 4.3–4.6 GB | 5.4–5.7 GB | **1.8–2.1 GB** |
| TPOT | 9.02–9.06 ms | 3.29–3.34 | 1.77–1.83 | 1.77–1.83 |
| first token 1080p / 720p / VGA / text | 114.9 / 42.8 / 24.6 / 18.0 | 84.5 / 28.9 / 12.3 / 4.2 | 85.2 / 28.9 / 12.3 / 4.2 | **72.4 / 26.1 / 12.5 / 3.6** |
| J/token (128 tokens) | 1.40–1.45 | 0.75–0.77 | 0.45–0.46 | 0.43–0.48 |

- Memory: INT8 everywhere is 35–40 % below HF itself and less than half of our BF16 stack (which keeps merged q|k|v and w1|w3 copies); the previous INT8 variant kept BF16 and INT8 copies (5.7 GB).
- First token: −14 % at 1080p and text; VGA unchanged (the vision encoder is launch-bound at one tile).

**Quality, full 5 benchmarks** (19,000 questions, paired with the 22 Oct L40S baseline run on the same GPU; `results/eval/20261027-122306_L40S_l40_w8all_fullsize`, `python benchmarks/eval_compare.py results/eval/20261022-091626_L40S_l40_fullsize results/eval/20261027-122306_L40S_l40_w8all_fullsize`):

| Benchmark | baseline | INT8 everywhere | Δ (pp) | same answer | McNemar p | e2e ms/q (baseline → ours) |
|---|---|---|---|---|---|---|
| MMStar | 49.20 | 49.13 | −0.07 | 94.6 % | 1.00 | 52.3 → 23.3 |
| POPE | 89.12 | 89.20 | +0.08 | 99.4 % | 0.40 | 42.1 → 16.4 |
| OCRBench | 79.80 | 79.60 | −0.20 | 89.7 % | 0.80 | 155.2 → 55.7 |
| ChartQA | 80.08 | 79.72 | −0.36 | 91.2 % | 0.18 | 69.2 → 28.5 |
| TextVQA (5000) | 81.16 | 80.98 | −0.18 | 96.7 % | 0.39 | 129.7 → 62.7 |

- No significant difference, but fewer identical answers than the BF16 stack (95–99.7 %) or weight-only INT8: W8A8 activations change more near-ties.

**Long answers** (500 COCO descriptions, ~80 tokens, vs the FP32 reference of the 22 Oct run; paired bootstrap, 2000 resamples):
- ROUGE-L vs FP32: HF BF16 0.813, ours BF16 0.826, INT8 decode only 0.802 (−0.010 vs HF BF16, CI [−0.030, +0.007]), **INT8 everywhere 0.757 (−0.056, CI [−0.077, −0.034])**; identical answers 25.6 % (HF BF16 40.6 %), mean length 79.0 vs 81.8 tokens.
- So W8A8 prefill/vision is quality-neutral on short-answer benchmarks but drifts measurably on long generation: the quantized vision features and prompt KV cache steer the whole answer.
- **Which half drifts** (ablation variants `fused_w8_pf_v8` = INT8 vision only, `fused_w8_pf8_vfused` = INT8 LM prefill only, both with the INT8 decode GEMV; `results/eval/20261027-123845_L40S_l40_int8_drift_ablation`): ROUGE-L vs HF BF16 −0.050 [−0.072, −0.028] for INT8 vision, −0.030 [−0.051, −0.010] for INT8 prefill, −0.056 for both. The vision encoder is the main source (its feature error vs FP32 was already 8 % vs BF16's 5 %).

**Takeaway / next step:**
- INT8 everywhere is the memory configuration for small Jetsons (2.1 GB peak); it stays a separately reported extension.
- Before claiming it for long answers: a reference-scored long-answer test (COCO captions with CIDEr, or a judge). Drift fix candidates, vision first: keep the vision activations in BF16 (W8A16: same memory, needs a faster `gemm_w8`), or finer / calibrated activation scales for the vision encoder.
- Speed at small inputs: a CUDA graph for the vision encoder (launch-bound at one tile, BF16 and INT8 alike).

---

## 2026-10-22: everything repeated on an NVIDIA L40S (course SLURM cluster)  (Claude)

**Setup:**
- Cluster: `turing.iiit.ac.in`, reservation `cs3406`, node13; the GPU is an **L40S** (Ada, sm_89, 48 GB GDDR6, 864 GB/s, driver 610.57).
- Same code and versions as on the Blackwell (torch 2.11 cu130, transformers 5.19).
- One SLURM job ([scripts/slurm/l40_suite.sh](../scripts/slurm/l40_suite.sh), log `results/raw/l40_suite_log.txt`), 09:06–10:30. Every step rc=0.
- The job waited about 10 h for a GPU: the shared course account's GPU limit was in use by other jobs.

**Correctness: all reproduces.**
- 109/109 kernel tests; preprocessing bit-exact (28/28).
- Fused decode + prefill first token matches HF.
- Fused vision as accurate as HF BF16.

**Speed and energy** (2 full rounds, 10 runs each, mean ± std; `results/raw/20261022-09*_L40S_l40_*`):

| Workload | TPOT HF → ours | J/token | First token incl. preprocessing |
| --- | --- | --- | --- |
| Text | 8.98 → **3.29 ms** (2.7×) | 1.58 → 0.85 | 21.6 → **4.8 ms** (4.5×) |
| VGA | 9.04 → **3.30** | 1.62 → 0.85 | 28.4 → **13.9** (2.0×) |
| 720p | 9.08 → **3.31** | 1.62 → 0.82 | 54.8 → **32.1** (1.7×) |
| 1080p | 9.09 → **3.34** | 1.65 → 0.85 | 146.4 → **92.7** (1.6×) |

- HF eager is much more host-bound on this node (TPOT 9.0 ms vs 3.7 on the Blackwell server; the CPU is shared with the node's other jobs). Our CUDA-graph runtime is not, so the decode gain is larger: 2.7× vs 1.75×.
- Our 3.3 ms is about 1.2× the L40S's weight-read floor (2.34 GB / 864 GB/s = 2.7 ms).
- **Energy per token −48 %.**
- INT8 extension: TPOT 1.77–1.82 ms, 0.49 J/token.
- 1024-token generation: TPOT 9.0 → 3.3 ms (text) / 3.4 ms (1080p, 3.3 k context).
- Batch 16: 1,760 → **4,146 tok/s**.
- Components at 1080p (CUDA events): vision 77.2 → 57.3 ms; LM prefill 36.7 → 30.8 ms (text 13.2 → 4.1 ms). 123 kernels per decode step.
- First-token GEMMs: 71 ms per 1080p request at 174 TFLOPS, 73 % of the best square GEMM (238 TFLOPS). On the Blackwell this was 88 %. Ada's cuBLAS kernels are less efficient for the skinny vision/LM shapes; a possible follow-up.

**Quality on the L40S** (full sets, `results/eval/20261022-091626_L40S_l40_fullsize`):

| Benchmark | HF baseline | ours BF16 (Δ, McNemar p) | INT8 (Δ, p) |
| --- | --- | --- | --- |
| MMStar (1500) | 49.20 | 49.27 (+0.07, 1.00) | 49.20 (0.00, 1.00) |
| POPE (9000) | 89.12 | 89.10 (−0.02, 0.85) | 89.10 (−0.02, 0.85) |
| OCRBench (1000) | 79.80 | 80.00 (+0.20, 0.63) | 79.90 (+0.10, 1.00) |
| ChartQA (2500) | 80.08 | 80.00 (−0.08, 0.73) | 79.96 (−0.12, 0.51) |
| TextVQA (5000) | 81.16 | 81.03 (−0.13, 0.23) | 81.02 (−0.14, 0.23) |

- Per question, 1.7–2.4× faster and 26–35 % less energy.
- **MMStar via VLMEvalKit:** baseline 50.07, ours 50.07, INT8 50.07; 100 → 36 ms per question.
- **Long answers vs FP32** (ROUGE-L): HF BF16 0.813, **ours 0.826**, INT8 0.802. Our BF16 stack is again as close to FP32 as HF's BF16 (here even slightly closer); INT8 is again a little further.

**Follow-up job** (3B + Nsight Compute, 10:44–11:00, `results/raw/l40_extra_log.txt`):
- **LFM2.5-VL-3B on the L40S** (`results/raw/*L40S_l40_3b_*`, 5 repeats):
  - TPOT 15.1 → **7.5 ms (2.0×)**, about 1.25× its weight-read floor (~6.0 ms).
  - J/token 3.0 → 1.9 (−37 %).
  - First token including preprocessing: text 31.6 → 9.6 ms (3.3×), VGA 36.2 → 21.2, 1080p 192.6 → 132.7 (1.45×).
  - Quality subset (500 per benchmark, POPE 1500): all within ±0.2 pp, every McNemar p = 1.0, 97.2–99.9 % identical answers.
- **ncu of our kernels on the L40S** (`profiling/reports/20261022-105604_L40S_ncu_ours_l40_stack_fhd`):

  | Kernel | % of DRAM peak |
  | --- | --- |
  | `gemv_direct` lm_head | **96.5** |
  | `gemv_epi` w1\|w3 + SwiGLU | 93.7 |
  | `gemv_epi` in_proj + conv | 86.0 |
  | Other GEMVs | 80–81 |
  | Prefill `silu_mul` | 94.1 |
  | Prefill `add_rmsnorm` | 73.9 |
  | `add_layernorm` (vision) | 71.2 |
  | `qk_norm_rope_kv_prefill` (warp version) | 40.7 |

  The weight-streaming kernels sit at the bandwidth roof on Ada as well.

**Figure:** `report/figures/gpus.png` (from `plot_results.py`, colours validated for colour-blind separation) shows baseline vs ours on all three GPUs: time per token, energy per token, and 1080p first token. The T4's first token is marked n/a: it needs FP16 kernels.

**Conclusion:** every result from the Blackwell reproduces on a second datacenter GPU of a different architecture (Ada), with larger speed and energy gains and unchanged quality.

: Blackwell re-check, long-answer quality test  (Claude)

**Re-check after the T4 portability changes:** 109/109 kernel tests. `fused_gemv_pf_vfused` text 128 tokens 265.9 ms (TPOT ≈ 2.07 ms, unchanged); 1080p first token 79.5 ms. The PDL guard changes nothing on sm_120.

**MMStar through the official toolkit (VLMEvalKit)** ([benchmarks/vlmeval_mmstar.py](../benchmarks/vlmeval_mmstar.py), `results/vlmeval/20261016-224742`):
- Setup:
  - VLMEvalKit's own LFM2-VL integration (`vlmeval/vlm/liquid.py`, config `LFM2.5-VL-1.6B`: `use_custom_prompt=False`, greedy, `max_new_tokens` 8192), its MMStar prompt builder and its MCQ scorer.
  - Rule-based answer extraction (`exact_matching`, the official setting without an OpenAI key).
  - Our variants keep that class unchanged and only replace the model inside it with our runtime, plus GPU preprocessing.
- Two deviations, both forced and both affecting every variant equally:
  1. VLMEvalKit's MMStar.tsv host (opencompass.openxlab.space) is unreachable from the server and the laptop. We used the MMStar authors' TSV (HF Lin-Chen/MMStar) and converted the options embedded in the question text into A–D columns: 1500/1500 parsed, all answers among the options.
  2. Only the needed VLMEvalKit modules are loaded; `vlmeval.api` (judge-LLM clients) is stubbed.

| Variant | MMStar overall | Coarse perception | Fine-grained perception | Instance reasoning | Logical reasoning | Math | Science & tech | ms/question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LiquidAI model card (VLMEvalKit) | 50.67 | | | | | | | |
| HF baseline | **50.20** | 65.6 | 44.4 | 59.6 | 53.2 | 45.2 | 33.2 | 85 |
| **ours, BF16 stack** | **49.87** | 65.6 | 44.0 | 59.2 | 52.0 | 45.2 | 33.2 | 26 |
| INT8 extension | 49.87 | 65.6 | 44.0 | 59.2 | 52.0 | 45.2 | 33.2 | 23 |

- **The official toolkit reproduces the published baseline:** 50.20 vs 50.67. The remaining 0.5 points fit the data-file conversion and the rule-based extraction; the card likely used a GPT judge.
- Our harness had 49.07: different prompt, 1.1 points lower. So the gap to the card came from the harness, not from our measurement setup.
- **Ours vs baseline in VLMEvalKit:** −0.33 points; 11 questions flip right→wrong and 6 wrong→right; exact McNemar p = 0.33; 97.5 % identical predictions. INT8 gives the same score (97.1 % identical predictions).
- Per question, 3.3× faster inside VLMEvalKit's own loop (85 → 26 ms).

**Long-answer quality** ([benchmarks/longform_compare.py](../benchmarks/longform_compare.py), `results/eval/20261016-220100_*_longform`):
- Why: the five benchmarks have 1–11-token answers. Their first token comes from the BF16 prefill, so they barely exercise our decode kernels or the INT8 weights.
- Setup: "Describe this image in detail." on 500 distinct COCO images (POPE), greedy, up to 256 tokens (answers end on their own after about 81 tokens).
- Reference: HF in **FP32**. Greedy BF16 drifts from FP32 at near-ties anyway, so the question is whether our variants drift more than HF's own BF16 does.

| Variant | Identical to FP32 | Common prefix (tokens) | Token ROUGE-L F1 vs FP32 | Mean length | ms per answer | J per answer |
| --- | --- | --- | --- | --- | --- | --- |
| HF FP32 (reference) | 100 % | 81.3 | 1.000 | 81.3 | 528 | 120.4 |
| HF BF16 (baseline) | 42.2 % | 42.3 | 0.823 | 81.8 | 370 | 80.6 |
| **ours, BF16 stack** | 40.8 % | 41.0 | 0.814 | 83.4 | 201 | 59.9 |
| INT8 extension | 36.6 % | 38.5 | 0.801 | 80.7 | 114 | 34.5 |

- **Our BF16 stack drifts from FP32 as much as HF BF16 does.** ROUGE-L difference vs HF BF16 is −0.008, paired 95 % CI [−0.025, +0.009], not significant. Our kernels only reorder BF16 rounding. Against HF BF16 directly, ours has ROUGE-L 0.851, closer than FP32 is (0.823).
- **INT8 drifts measurably more:** −0.022, CI [−0.040, −0.003]. That is small: about 2 points of ROUGE-L, with an average common prefix of 38.5 vs 42.3 tokens.
  - Drift is not necessarily worse text; the five short-answer benchmarks showed no accuracy loss.
  - Before calling INT8 deployment-ready for long outputs, score the long answers against human references (e.g. COCO captions with CIDEr) or a judge.
- More than half of HF BF16's own long answers already differ from FP32 somewhere. This is why exact-match comparisons with a BF16 baseline are the wrong yardstick for long generations.

: does everything reproduce on a Tesla T4?  (Claude)

**Porting** (sm_75: no PDL, no flash/cuDNN attention, no native BF16):
- PDL is now compiled and enabled only on sm_90+.
- The padding-free vision attention falls back to the memory-efficient or math kernel.
- `LFM2_DTYPE=bf16` forces BF16. Our kernels are BF16-only, and `auto` picks FP16 on a T4; BF16 is emulated there.

**Correctness on the T4: everything reproduces.**
- `tests/test_kernels.py` 109/109, including the bit-exact GEMV epilogues.
- `tests/test_preprocess.py` 0 failures (bit-exact).
- Fused decode + prefill vs HF: first token matches, 127/127 on text and VGA, 125/127 at 1080p (flips only at exact ties).
- Fused vision vs FP32: 3.9 / 3.9 / 5.0 % relative error vs HF BF16's 4.0 / 3.7 / 4.9 %.

**Speed** (`results/raw/20261014-155605..160247_T4_t4_*`, 5 repeats, 128 tokens):

| Configuration | TPOT text / VGA / 1080p | J/token | TTFT text / VGA / 1080p |
| --- | --- | --- | --- |
| HF FP16 (native T4 baseline) | 21.6 / 21.1 / 21.2 ms | 1.41–1.48 | 33 / 111 / 1148 ms |
| HF BF16 (emulated) | 21.3 / 20.8 / 21.8 | 1.40–1.45 | 64 / 717 / 6443 |
| **ours, BF16 stack** | **9.0 / 9.3 / 9.2** (2.3×) | **0.59–0.62** | 51 / 659 / 6447 |
| INT8 extension | 5.1 / 5.3 / 4.9 (4.2×) | 0.30–0.34 | 51 / 662 / 6470 |

- **Decode reproduces, and the gain is larger than on Blackwell:** 2.3× (Blackwell 1.75×), and 9.0 ms is 1.24× the T4's weight-read floor (7.3 ms at 320 GB/s). HF on the T4 is even more launch-bound. Energy per token −58 % (INT8 −77 %).
- **The first token does not reproduce in BF16.** The T4 has no BF16 tensor cores, so every prefill/vision GEMM runs on the emulated BF16 path. Ours ≈ HF BF16, but about 6× slower than HF FP16 (1080p 6.4 s vs 1.15 s).
- To keep the first-token gains on a T4, our kernels need an FP16 version (templated element type). The math is unchanged; the vision/prefill GEMMs would then use FP16 tensor cores.
- End to end with 128 tokens, BF16 ours vs HF FP16:
  - text 2.78 → 1.20 s (2.3×)
  - VGA 2.79 → 1.84 s (1.5×)
  - 1080p 3.83 → 7.61 s (2× slower, dominated by the emulated-BF16 first token)
- GPU preprocessing on the T4: 1080p 98 → 10 ms (VGA 7.9 → 2.3).
- **T4 quality eval stopped** after 912/1000 baseline questions: with emulated BF16 each question takes about 10 s (multi-tile prefill), so the pair would need about 5 h of Colab. It would also only test a configuration nobody would deploy on a T4. The correctness checks above already show the same behaviour as on Blackwell. Redo it after the FP16 port, where it is meaningful and fast.

: how far is the first token from the hardware limit; full-size quality eval  (Claude)

**GEMM efficiency of the first token** ([profiling/gemm_efficiency.py](../profiling/gemm_efficiency.py); every GEMM shape of a 1080p request, cuBLAS via `F.linear` as our fused paths call it, with biases only where the model has them, CUDA events):

| GEMM (M×K×N) | ms | TFLOPS | % of best square GEMM | per request (ms) |
| --- | --- | --- | --- | --- |
| vision qkv 9216×1152×3456 | 0.362 | 203 | 93 % | 27 × → 9.8 |
| vision out 9216×1152×1152 | 0.119 | 206 | 94 % | 3.2 |
| vision fc1 + GELU epilogue 9216×1152×4304 | 0.477 | 192 | 88 % | 12.9 |
| vision fc2 9216×4304×1152 | 0.476 | 192 | 88 % | 12.9 |
| LM w1\|w3 2327×2048×16384 | 0.804 | 194 | 89 % | 16 × → 12.9 |
| LM w2 2327×8192×2048 | 0.429 | 182 | 83 % | 6.9 |
| LM attn/conv projections | 0.11–0.34 | 170–181 | 78–83 % | 6.1 |
| **all** | | **192** | **88 %** | **64.5 ms** |

- The best square GEMM reaches 219 TFLOPS (4096³). Longer ones throttle at the 300 W board limit: 8192³ gets 142–190 TFLOPS.
- **So 64.5 of the 87 ms 1080p first token is GEMMs at 88 % of the achievable BF16 tensor-core rate.** The rest is attention (~8 ms) and elementwise work.
- Further BF16 gains on the first token are therefore small. FP8 GEMMs would be the next step, but that is quantization (an extension, and the rejected O7b showed it needs fused activation quantization).
**Full-size quality eval** (all test/val questions: POPE 9000, TextVQA val 5000; `results/eval/20261014-180316_*_fullsize`; latest code incl. O2d v2 and the new prefill kernel):

| Variant | MMStar (1500) | POPE (9000; F1) | OCRBench (1000) | ChartQA (2500) | TextVQA (5000) |
| --- | --- | --- | --- | --- | --- |
| HF baseline | 49.07 | 89.14 (88.43) | 79.70 | 80.20 | 81.11 |
| **ours, BF16 stack** | 48.80 (p 0.48) | 89.11 (88.39; p 0.65) | 80.00 (p 0.51) | 80.20 (p 1.0) | 81.12 (p 1.0) |
| INT8 extension | 48.67 (p 0.26) | 89.11 (p 0.65) | 80.00 (p 0.55) | 80.16 (p 1.0) | 81.10 (p 1.0) |

- Same answers: 97.9 / 99.7 / 94.7 / 96.4 / 98.6 %.
- Per question: 65 → 22, 53 → 16, 119 → 61, 76 → 32 and 137 → 74 ms; GPU energy 31–42 % lower.
- MMStar for the stack moved from 49.27 (afternoon) to 48.80 after the O2d v2 / prefill-kernel changes. A handful of near-tie flips, within noise, and both are within ±0.3 pp of the baseline.

**3B generalization of quality** (LFM2.5-VL-3B, baseline vs `fused_gemv_pf_vfused` + GPU preprocessing, 500 questions per benchmark, POPE 1500; `results/eval/*_3b_subset`):

| Benchmark | Baseline | Ours | Δ (pp) | Same answer % | McNemar p | ms/question |
| --- | --- | --- | --- | --- | --- | --- |
| MMStar | 61.60 | 61.20 | −0.40 | 99.2 | 0.50 | 75.5 → 29.3 |
| POPE | 89.47 | 89.60 | +0.13 | 99.9 | 0.50 | 65.0 → 25.7 |
| OCRBench | 81.80 | 81.80 | 0.00 | 96.6 | 1.00 | 156 → 99 |
| ChartQA | 83.00 | 82.60 | −0.40 | 99.0 | 0.50 | 96.9 → 50.1 |
| TextVQA | 85.76 | 85.72 | −0.04 | 99.4 | 1.00 | 185 → 113 |

The same kernels, unchanged, keep the 3B's quality, at 1.6–2.6× less time per question.
- Bug found on the way: the 3B's `generation_config.eos_token_id` is a list (`[124900]`).
  - `eval_quality.py` only cut at an int EOS, so our runtime's answers kept the EOS plus one junk token (it checks EOS in chunks), e.g. "centre\n" vs "centre".
  - Scores were unaffected (all scorers strip), but "same answer" read 31–73 %.
  - Fixed: `eval_quality.py` cuts at the first of any EOS ids and stores them in config.json; `eval_compare.py` cuts token ids at EOS (`--eos` for older runs). The 1.6B results are unchanged.

**Vision attention backend:** cuDNN (no mask) instead of flash for the padding-free runs is slower (VGA 8.00 → 8.49, 1080p 53.6 → 56.0 ms), so flash stays.

**What the differing answers look like** (baseline vs full BF16 stack, 9667 questions of the first eval):
- 219 answers (2.3 %) differ in their tokens; 92 of them differ from the first token on.
- 154 have the same score: format only ("61" vs "61."; "A" vs "A: Stage"; "The word "GAMBOA" is written…" vs "GAMBOA").
- The rest flip **35× in our favour and 30× against**. That is BF16 rounding noise at near-ties (different summation order in our kernels, cuDNN/flash attention and the GELU epilogue), not a systematic loss.

**Kernel breakdown of the final 1080p first token** ([profiling/ttft_kernels.py](../profiling/ttft_kernels.py), PyTorch profiler, PDL off; GPU preprocessing + vision + prefill + first token):
- Totals: 616 kernels, 79.3 ms kernel time (86.7 ms wall).
- GEMMs: 62.1 ms (78 %), already at 88 % of peak.
- Flash attention: 10.3 ms (13 %), 27 vision layers + 6 LM layers.
- Our fused kernels (preprocessing, add+LayerNorm, add+RMSNorm, SwiGLU, short-conv, qk-norm/RoPE): 5.6 ms (7 %).
- PyTorch glue (copies, embedding scatter, position-embedding resize): 1.3 ms (1.6 %).

Nothing large is left that a BF16 kernel could remove. The remaining options change the arithmetic (FP8 GEMMs/attention = quantization) or the model (fewer tiles/tokens).

- Pitfalls:
  - A bias on a GEMM matters: with a bias, cuBLAS uses its bias-epilogue path. For the LM's 2327×8192×2048 that is 149 instead of 203 TFLOPS, and the LFM2 LM has no biases.
  - `preferred_blas_library("cublaslt")` and a pre-transposed weight layout did not help (±2 %, or worse).

: GPU image preprocessing (P1), quality evaluation on 5 VLM benchmarks (Q1), fused vision encoder (O7d), fused LM prefill (O3b)  (Claude)

**Direction (decided with the team this morning):** the main results are lossless BF16 GPU/CUDA optimizations. Quantization (INT8) is only an extension, evaluated separately; INT4 is dropped. Every variant is graded on standard VLM benchmarks (accuracy) next to latency and energy.

**Where the CPU preprocessing time goes** ([profiling/preprocess_probe.py](../profiling/preprocess_probe.py), Core Ultra 9, 24 torch threads): the HF image processor (torchvision resize with antialias in uint8 → normalize → tile → patchify → pad) takes 22 ms at 720p and 69 ms at 1080p inside the processor call. It is also very noisy run to run (1080p: 25–69 ms, 720p: 4–31 ms across runs), probably from contention in the CPU thread pool. Tokenizing the expanded prompt (2327 tokens at 1080p) costs about 2–3 ms. HF's own `device="cuda"` option runs the same torchvision ops on the GPU in 2.05 ms (1080p).

**P1: fused GPU preprocessing** ([kernels/image_prep.cu](../kernels/image_prep.cu), [src/lfm2opt/preprocess.py](../src/lfm2opt/preprocess.py), `GpuImageProcessor.wrap(processor)`, `bench.py --preprocess gpu`):
- How it works:
  - The uint8 image goes to the GPU once, through a reused pinned buffer.
  - Kernel 1 is the horizontal antialiased bilinear pass into a uint8 buffer.
  - Kernel 2 is the vertical pass fused with rescale/normalize, the 512×512 tile split, 16×16 patchify and the write into the padded `pixel_values` layout. The thumbnail is a second resize job into the last tile slot.
  - The int16 fixed-point weights are computed on the host with ATen's formula for the uint8 path (Pillow-style: per-pass precision, `1 << (prec-1)` rounding, saturate). The output is therefore **bit-identical to the HF CPU path**: [tests/test_preprocess.py](../tests/test_preprocess.py) passes 28/28 (14 sizes from 64×64 to 4032×3024, including upscaling, portrait and odd sizes; photos and noise; same `input_ids`, masks, spatial shapes, `pixel_values` max diff 0).
- Timing at 1080p:
  - The kernels take 25 µs, H2D 0.22 ms, and PIL → numpy (host repack) 0.75 ms. The image processor drops from 22–69 ms to **1.46 ms** (HF on CUDA: 2.05).
  - Full processor call with tokenization: 0.7 / 1.6 / 3.9 ms (VGA / 720p / 1080p) instead of 1.4 / 5–31 / 25–63 ms.
- **End to end at 1080p** (preprocess + generate, `results/raw/20261014-1627*_prep_cpu`, `…162815…_prep_gpu`):

  | Configuration | First token | 128 tokens |
  | --- | --- | --- |
  | HF baseline | 136.5 ms | 608 ms |
  | `fused_gemv_vcudnn` + GPU preprocessing | 101.6 ms | 368 ms |

  At 720p: 69.6 → 34.5 ms to the first token.

**Runtime change:** `StaticDecoder.generate(stop_at_eos=True)`, used when `min_new_tokens < max_new_tokens` (HF semantics).
- The EOS mask is now a device-side bias that the captured graphs read at replay, so the same graph serves fixed-length benchmarking and normal generation.
- Replays stop once every row has emitted EOS (checked after 1, 2, 4, … steps, then every 16).
- Teacher-forced check unchanged (127/127 on text and img_small; 124/127 at 1080p with flips only at exact or near ties).
- New variant `fused_gemv_vcudnn`: BF16 decode + cuDNN vision attention, the best configuration without quantization.

**Q1: quality-evaluation harness** ([benchmarks/eval_quality.py](../benchmarks/eval_quality.py), [benchmarks/eval_compare.py](../benchmarks/eval_compare.py), data via [scripts/download_eval_data.sh](../scripts/download_eval_data.sh); the server needed pyarrow, fetched with parallel range requests because uv's single connection crawled):
- Benchmarks and scoring:
  - MMStar (1500; option letter)
  - POPE (3 × 3000; yes/no, accuracy + F1)
  - OCRBench (1000; substring match as in the official scorer)
  - ChartQA test (2500; relaxed accuracy, 5 %)
  - TextVQA val shard 0 (1667; VQA accuracy, leave-one-out over the 10 human answers)
- Protocol: same prompts for every variant, greedy, stop at EOS, batch 1. Each variant can carry `+gpuprep`.
- Recorded: per-question prediction, token ids, score, preprocessing and generation time; energy per benchmark from NVML.
- `eval_compare.py` reports, against the baseline: score delta, identical-answer rate, discordant pairs and the exact McNemar p-value.
- Smoke test (20 questions per benchmark): baseline and `fused_gemv_vcudnn` score the same on all five; 2 of 100 answers differ in text and are equally right.

**Q1 result: our optimizations do not change output quality** (`results/eval/20261014-163454_RTXPRO5000Blackwell_full`; POPE subsampled to 1000 per split; `+gpuprep` = our GPU preprocessing).

| Variant | Benchmark | n | Score % | Δ (pp) | Same answer % | Ref ✓ var ✗ | Ref ✗ var ✓ | McNemar p | ms/question | J/question |
|---|---|---|---|---|---|---|---|---|---|---|
| HF baseline | MMStar | 1500 | 49.07 | | | | | | 60.2 | 10.04 |
| | POPE (acc; F1 88.95) | 3000 | 89.73 | | | | | | 51.0 | 8.94 |
| | OCRBench | 1000 | 79.70 | | | | | | 117.1 | 25.88 |
| | ChartQA | 2500 | 80.20 | | | | | | 74.3 | 15.56 |
| | TextVQA | 1667 | 82.07 | | | | | | 137.3 | 34.78 |
| **`fused_gemv_vcudnn+gpuprep`** (BF16) | MMStar | 1500 | 48.87 | −0.20 | 97.6 | 9 | 6 | 0.61 | 26.9 | 8.22 |
| | POPE | 3000 | 89.80 | +0.07 | 99.8 | 0 | 2 | 0.50 | 19.8 | 6.34 |
| | OCRBench | 1000 | 79.70 | 0.00 | 94.5 | 5 | 5 | 1.00 | 66.9 | 20.53 |
| | ChartQA | 2500 | 80.04 | −0.16 | 96.6 | 8 | 4 | 0.39 | 36.2 | 11.57 |
| | TextVQA | 1667 | 82.20 | +0.13 | 98.5 | 5 | 7 | 0.77 | 84.4 | 26.13 |
| `fused_w8_vcudnn+gpuprep` (extension, INT8 weights) | MMStar | 1500 | 49.07 | 0.00 | 97.4 | 8 | 8 | 1.00 | 24.6 | 7.56 |
| | POPE | 3000 | 89.80 | +0.07 | 99.9 | 0 | 2 | 0.50 | 18.9 | 6.07 |
| | OCRBench | 1000 | 79.40 | −0.30 | 93.3 | 7 | 4 | 0.55 | 53.9 | 16.65 |
| | ChartQA | 2500 | 80.04 | −0.16 | 96.1 | 8 | 4 | 0.39 | 33.3 | 10.74 |
| | TextVQA | 1667 | 82.13 | +0.06 | 98.3 | 5 | 6 | 1.00 | 81.3 | 25.17 |

- Baseline scores are in the published range for LFM2.5-VL-1.6B, so the prompts and scorers are sane.
- **Every difference is within ±0.3 pp and none is significant (all McNemar p ≥ 0.39).** 94–99.9 % of answers are textually identical. The rest come from BF16 near-ties (different summation order in our kernels and in cuDNN attention); they flip in both directions about equally often.
- A whole question (CPU or GPU preprocessing + generation) is **1.6–2.6× faster** and uses **18–29 % less GPU energy** with our BF16 stack. GPU energy per question includes the time the GPU waits for the CPU preprocessing, which is why the baseline loses so much here.
- The INT8 extension is also quality-neutral on these benchmarks. It is a little faster per question, because short answers are dominated by prefill, not decode.

**O7d: fused SigLIP2 vision encoder** ([src/lfm2opt/vision.py](../src/lfm2opt/vision.py), [kernels/vision_ops.cu](../kernels/vision_ops.cu); variants `vision_fused` and `fused_gemv_vfused`):
- What it does:
  - q|k|v merged into one GEMM.
  - Padding-free attention: tiles grouped into runs of equal valid length, flash kernel per run without a mask. At 1080p that is 8 full tiles plus the 1008-patch thumbnail.
  - GELU (tanh) in the fc1 GEMM epilogue (cuBLASLt `GELU_BIAS` via `torch._addmm_activation`).
  - Residual add + LayerNorm fused into one warp-per-row kernel.
- Accuracy ([tests/check_vision_fused.py](../tests/check_vision_fused.py), image features at the valid patches vs an FP32 copy of the tower): relative error 5.0 / 3.7 / 4.6 % (VGA / 720p / 1080p) vs HF BF16's own 4.9 / 3.7 / 4.9 %. So it is as accurate as HF; it only rounds in a different order.
- Time ([profiling/ttft_probe.py](../profiling/ttft_probe.py), CUDA events): vision 1080p HF 77.3 → cuDNN attention 61.7 → **fused 53.9 ms**; 720p 25.6 → 20.8 → 18.8; VGA 12.0 → 10.0 → 8.1.
- Ablation at 1080p (all on: 53.4 ms):

  | Removed | Cost |
  | --- | --- |
  | Flash-varlen (cuDNN with mask instead) | +2.5 ms |
  | GELU epilogue | +2.8 ms |
  | Fused add+LayerNorm | +1.7 ms |
  | All three (only the merged QKV left) | 59.9 ms |

**O3b: fused LM prefill** (`StaticDecoder(fused_prefill=True)`; new kernels `qk_norm_rope_kv_prefill` and `shortconv_prefill` in [kernels/lfm2_decode.cu](../kernels/lfm2_decode.cu), plus the decode `add_rmsnorm` / `silu_mul` on all T rows):
- The prompt goes through cuBLAS GEMMs on the merged q|k|v and w1|w3 weights and our kernels, writing k/v and the conv state straight into the static decode buffers (no HF cache, no copy).
- Teacher-forced check: first token matches HF on text / VGA / 1080p (max |Δlogit| 0.13–0.33), and decode agreement is 126–127/127 (flips only at exact ties).
- LM prefill: text 3.9 → 2.5 ms, VGA 5.3 → 4.3, 720p 13.3 → 12.0, **1080p 37.0 → 31.8 ms**.

**Full BF16 stack** (`fused_gemv_pf_vfused`, GPU preprocessing; `results/raw/20261014-170328_*_stack_bf16`):

| Workload | First token, baseline | First token, ours |
| --- | --- | --- |
| Text | 6.6 ms | **2.6 ms** |
| VGA | 20.0 ms | **12.3 ms** |
| 720p | 39.0 ms | **29.4 ms** |
| 1080p | 111–114 ms | **85.0 ms** |

- At 1080p, 128 tokens take 582 → **352 ms**.
- With preprocessing included, 1080p is **136.5 → 89 ms to the first token (1.53×)** and **608 → 356 ms for 128 tokens (1.71×)**.
- **Quality of the full stack** (`results/eval/20261014-170352_*_stack_bf16`, same protocol):

  | Benchmark | Score % | Δ vs baseline (pp) | Same answer % | McNemar p | ms/question | J/question |
  | --- | --- | --- | --- | --- | --- | --- |
  | MMStar | 49.27 | +0.20 | 97.1 | 0.69 | 60.2 → 21.9 | 10.0 → 6.8 |
  | POPE | 89.67 | −0.07 | 99.6 | 0.69 | 51.0 → 16.3 | 8.9 → 5.3 |
  | OCRBench | 80.00 | +0.30 | 94.4 | 0.55 | 117 → 60 | 25.9 → 18.5 |
  | ChartQA | 80.28 | +0.08 | 96.3 | 0.77 | 74 → 31 | 15.6 → 10.1 |
  | TextVQA | 82.05 | −0.02 | 99.0 | 1.00 | 137 → 74 | 34.8 → 22.9 |

  Per question it is 2.0–3.1× faster and uses 29–41 % less GPU energy, with no measurable change in quality.

**GPU preprocessing for the 3B:** the 3B's processor resizes with antialiased *bicubic* (`resample: 3`), so the first 3B stack run stopped at our assertion. Added the Keys (a = −0.5) cubic filter to the host-side weight computation (same ATen/Pillow uint8 scheme; negative weights, saturating). The kernels are unchanged. Bit-exact on all 28 cases for the 3B processor too (`tests/test_preprocess.py --model LiquidAI/LFM2.5-VL-3B`).

**O2d, decode GEMV with fused epilogue: first version slower.**
- What it does: the w1\|w3 GEMV computes SwiGLU itself, and the in_proj GEMV does the short-conv step and state update itself. That removes 26 elementwise launches per token, and the result is bit-identical (`tests/test_kernels.py` 109/109).
- Result: TPOT **2.10 → 2.16 ms** (128 tokens: 268.3 → 276.8 ms on text, 282.9 → 291.5 on img_small; same in both of two alternating rounds).
- Why: in the first version each warp computed the 2 (or 3) paired rows with 2 chunks in flight per row. That halves the number of warps and changes the load pattern, which loses more bandwidth than the saved launches gain. ncu: w1\|w3 + SwiGLU 56.6 µs at 92.6 % of DRAM peak; in_proj + conv 23.3 µs at 84.5 %.
- **Second version (kept, on by default; `LFM2_EPI=0` disables it):**
  - The paired rows are computed by different warps of one block, each exactly like the fast GEMV (1 row per warp, 4 chunks in flight). They meet in shared memory, where 4 threads apply the epilogue.
  - Still bit-identical (109/109).
  - Text 128 tokens 268.3 → 267.1 / 267.0 ms, img_small 282.9 → 282.3 / 282.3 ms (two alternating rounds): TPOT 2.096 → 2.087 ms, about 10 µs per token.
  - That is small, as expected: the BF16 step is already at about 1.09× its weight-read floor.
  - Under the PyTorch profiler (PDL off, img_small): **123 kernels per decode step (was 149)**, 2.11 ms kernel time per step, 94.6 % of it in GEMVs.

**ncu of our kernels** ([profiling/ncu/profile_ours.sh](../profiling/ncu/profile_ours.sh), 1080p request of the full stack, PDL off; `profiling/reports/20261014-171411_*_ncu_ours_stack_fhd_all`):

| Kernel | Phase | µs | DRAM % of peak | Note |
| --- | --- | --- | --- | --- |
| `gemv_direct` lm_head [65536×2048] | decode | 223 | 95.2 | |
| `gemv_epi` w1\|w3 + SwiGLU (first version) | decode | 56.7 | 92.4 | |
| `gemv_epi` in_proj + conv (first version) | decode | 23.3 | 84.4 | |
| `gemv_direct` [2048×2048] / [2048×3072] | decode | 20.8 / 13.4 | 74.7 / 73.4 | |
| `add_rmsnorm`, `qk_norm_rope_kv`, `attn_combine` | decode | 2.6–3.7 | <1 | latency-bound, a few µs each |
| `decode_attention_split` | decode, 2.3 k context | 7.9 | 4.4 | |
| `add_layernorm` [9216×1152] | vision | 49.9 | 72.0 | partly served from L2 (the GEMM output is still there) |
| `silu_mul` [2327×16384] | prefill | 92.4 | 72.4 | about 1.24 TB/s effective, at the roof |
| `add_rmsnorm` [2327×2048] | prefill | 21.5 | 69.3 | |
| `shortconv_prefill` | prefill | 30.1 | 74.2 | |
| `qk_norm_rope_kv_prefill` | prefill | **116** | **9.6** | 112 k blocks of 64 threads: too small; next to fix (about 0.7 ms per 1080p prefill) |

**Prefill qk-norm/RoPE/KV kernel, second layout:** one block per token, one warp per head, 2 elements per lane, RoPE partner via `__shfl_xor(16)`, instead of one 64-thread block per (token, head). 1080p LM prefill 31.8 → **31.2 ms** (720p 12.0 → 11.8). First token still matches HF; decode flips only at ties.

**Final repeats** (3 × full grid of baseline vs `fused_gemv_pf_vfused` + GPU preprocessing, 10 runs each; `results/raw/*_final_{base,stack}_r*`, `aggregate_runs.py --pattern 'final_*'`, mean ± std):

| Workload | TPOT baseline → ours | J/token | TTFT | First token incl. preprocessing |
| --- | --- | --- | --- | --- |
| Text | 3.697 ± 0.011 → **2.074 ± 0.000** ms | 0.84 → 0.58 | 6.54 → **2.65** ms | 6.72 → **2.83** ms (2.4×) |
| VGA | 3.702 → **2.080** | 0.87 → 0.59 | 20.06 → **12.36** | 21.41 → **13.04** (1.6×) |
| 720p | 3.711 → **2.092** | 0.87 → 0.63 | 40.22 → **30.21** | 57.1 ± 13.6 → **31.6 ± 0.4** (1.8×) |
| 1080p | 3.686 → **2.115** | 0.90 → 0.63 | 117.1 → **86.7** | 163.8 ± 14.8 → **89.9 ± 0.8** (1.8×) |

**Extension: INT8 weight-only decode on the full stack** (`fused_w8_pf_vfused`; prefill and vision stay BF16; `results/raw/*_final_w8_stack`, `results/eval/*_w8_stack`):
- Speed: TPOT 1.12 / 1.13 / 1.15 / 1.19 ms (text / VGA / 720p / 1080p), J/token 0.34–0.36. First token is the same as the BF16 stack (2.8 / 13.1 / 31.9 / 90.2 ms including preprocessing).
- Quality vs baseline:

  | Benchmark | Score % | Δ (pp) | McNemar p |
  | --- | --- | --- | --- |
  | MMStar | 48.67 | −0.40 | 0.26 |
  | POPE | 89.70 | −0.03 | 1.00 |
  | OCRBench | 80.00 | +0.30 | 0.55 |
  | ChartQA | 80.16 | −0.04 | 1.00 |
  | TextVQA | 82.09 | +0.02 | 1.00 |

  No significant change, so INT8 weight-only quantization is safe for this model on these tasks. It stays a separately reported extension.

**Nsight Systems timelines** (1080p, 32 tokens; `profiling/reports/20261014-1730*` baseline, `…-173136*` full stack; `PYTHON=.venv-ref/bin/python bash profiling/nsys/profile_nsys.sh img_fhd 32 --variant fused_gemv_pf_vfused`). The kernel times in the stack's CSV are inflated because PDL lets kernels start early and wait. Use `LFM2_PDL=0` for per-kernel numbers; the timeline is for the picture.

**Batched decode with the full stack** (img_small, `results/raw/*_batch_stack`, 5 repeats):

| Batch | TPOT | Decode throughput | J/token |
| --- | --- | --- | --- |
| 1 | 2.08 ms | 481 tok/s | 0.52 |
| 2 | 2.13 ms | 938 tok/s | 0.30 |
| 4 | 2.18 ms | 1833 tok/s | 0.17 |
| 8 | 2.60 ms | 3073 tok/s | 0.082 |
| 16 | 2.64 ms | **6058 tok/s** | 0.045 |

- HF at batch 16 reaches 3972 tok/s.
- The fused prefill handles batches without padding; batches of 8 and more decode through cuBLAS.
- First token grows linearly with the batch (16 images = 16 vision tiles: 155 ms).

**Long generation** (1024 new tokens, 3 repeats; `results/raw/*_long_base`, `*_long_stack`): TPOT averaged over the 1024 tokens.
- Text: 3.70 → **2.10 ms**.
- 1080p (context grows to 3.3 k tokens): 3.70 → **2.18 ms**. The split-K decode attention keeps TPOT almost flat as the context grows.
- GPU energy per request: 798 → 585 J (text), 877 → 635 J (1080p), i.e. −27 %.

**Figures** ([benchmarks/plot_results.py](../benchmarks/plot_results.py) → `report/figures/`):
- `decode_tpot.png`: now with the final stack; INT4 dropped; INT8 labelled as an extension.
- `ttft_breakdown.png`: first token including preprocessing, HF vs ours.
- New `quality.png`: benchmark scores of baseline / BF16 stack / INT8 extension.

**3B generalization of the full BF16 stack** (`results/raw/20261014-1712*_3b_base`, `…-1718*_3b_stack_bf16`, 5 repeats):
- Text: first token 9.8 → 5.7 ms; 128 tokens 836 → 594 ms.
- img_small: first token 25.8 → 17.5 ms; 128 tokens 855 → 608 ms.
- 1080p with preprocessing: first token 184 → 130 ms; 128 tokens 1009 → 727 ms.
- Energy for 128 tokens: 219 → 167 J (text), 277 → 209 J (1080p).
- The 3B decode (4.6 ms/token) is close to its BF16 weight-read floor (~4.2 ms), so the remaining 3B gain in BF16 is small.

 of the night's best variants, 3B, batching, FP8 vision (rejected)  (Claude)

**Full grids** (`bench.py --preset full --no-phases`, 10 repeats; `results/raw/20261014-022*`; TPOT at 128 new tokens, J/token dynamic in parentheses):

| Variant | text | img_small | img_hd | img_fhd | J/token | TTFT 1080p |
| --- | --- | --- | --- | --- | --- | --- |
| HF eager (baseline, slot 1) | 3.83 | 3.83 | 3.84 | 3.81 ms | 0.74–0.89 | 116 ms |
| `fused` (O1–O4, cuBLAS GEMV) | 2.23 | 2.24 | 2.27 | 2.32 | 0.65–0.70 | 116 |
| `fused_gemv` (+ our BF16 GEMV) | **2.08** | 2.09 | 2.10 | 2.14 | 0.61–0.63 | 118 |
| `fused_w8` (+ INT8 weights) | **1.11** | 1.13 | 1.15 | 1.19 | 0.32–0.35 | 118 |
| `fused_w4` (+ INT4 g128, lossy) | 0.76 | 0.78 | 0.80 | 0.84 | 0.22–0.26 | 118 |
| `fused_w8_vcudnn` (+ cuDNN vision attention) | 1.11 | 1.13 | 1.15 | 1.19 | 0.32–0.35 | **102 ms** (vision 73.5 → 62.9) |

- With our GEMV everywhere, the BF16 step beats cuBLAS inside the graph (2.23 → 2.08 ms). The GPU now runs at its 300 W limit during decode (it is busy streaming weights rather than waiting), so energy per token falls in proportion to the bytes: **INT8 = 2.3× less energy per token than HF eager**.
- **LFM2.5-VL-3B (generalization, `3b_fused`):** TPOT 6.50 (HF) → 4.95 (`fused`, cuBLAS) → **2.50 ms (`fused_w8`)**, J/token 1.81 → 0.74. Same kernels, unchanged (30 layers, 10752-wide MLP).
- **Batching (`fused_batch`, img_small):** the fused runtime also runs batched through the cuBLAS path: batch 4: 2.60 ms, 1538 tok/s (HF 1021); batch 16: 2.72 ms, **5878 tok/s** (HF 3972).
- **FP8 vision GEMMs (O7b, `vision_fp8`): rejected.** W8A8 E4M3 (per-channel weights, dynamic per-token activations, `torch._scaled_mm`) made the vision tower *slower* (1080p TTFT 97 → 136 ms: the eager activation-quantization kernels cost more than the FP8 GEMMs save) and inaccurate (image-feature cosine as low as 0.50, outputs diverge at token 7). Would need fused quantization and finer (per-block) activation scales.

**Batched decode with our GEMV (02:40, tag `batch_sweep_final`, img_small, tok/s at 128 tokens):** the direct GEMV now takes x [B, K] and reads each weight chunk once for up to 8 sequences (105/105 tests incl. B = 2, 3, 4, 7, 8, 13).

| batch | HF eager | `fused_gemv` (BF16) | `fused_w8` (INT8) |
| --- | --- | --- | --- |
| 1 | 272 | 480 | **895** |
| 4 | 1039 | 1819 | **2929** |
| 8 | 2051 | 3066 | **3696** |
| 16 | 3987 | **5937** | 3835 → 5900 with the hybrid rule |

From batch 8–16 the GEMV becomes compute-bound (INT8→FP32 conversion and FMA per weight per sequence) while cuBLAS uses tensor cores. Dispatch rule now: our GEMV for BF16 up to batch 4 and INT8 up to batch 8, otherwise cuBLAS on BF16 weights (the INT8 runtime keeps the merged BF16 copies, +1.1 GB). A W8A8 tensor-core GEMM would be the proper large-batch INT8 path.

**INT4, two more attempts (02:43):** (1) AWQ-style activation-aware scales (calibrated on 4 prompts *different* from the benchmark prompts, `fused_w4_awq`, `quant.quantize_int4_awq`): g64 + clip 92 % argmax agreement (91 % without AWQ), g128 89 %; median |Δlogit| still ~2. (2) Sensitivity, INT8 everywhere except one weight kind in INT4 (g64 + clip; img_small + img_fhd, 254 steps): qkv 96.5 %, o 98.4 %, in 97.6 %, out 97.6 %, w1‖w3 96.1 %, w2 96.5 %, lm_head 96.5 % (INT8 alone: 98.4 % on these two inputs). Every kind costs something and the errors add up; no cheap subset. **Conclusion: INT8 is the deployable setting; good INT4 needs GPTQ-class methods (future work).**

**`torch.compile` on the vision tower (O7c, `fused_w8_vcompile`): rejected.** 1080p TTFT 97.8 → 118 ms (img_small 15.8 → 18.4), outputs identical: inside the compiled graph Inductor's GEMMs and its SDPA choice lose to cuBLAS + cuDNN.

**Error bars (02:46–03:46, `plan_refs.sh` filler cycling the three headline variants, 13–14 full grids each, same code; `python benchmarks/aggregate_runs.py --after 20261014-0225`), all in `.venv-ref`:**

| variant | TPOT text | TPOT img_fhd | J/token text | TTFT img_fhd |
| --- | --- | --- | --- | --- |
| HF eager | 3.716 ± 0.039 ms | 3.694 ± 0.046 | 0.882 ± 0.029 | 118.9 ± 0.2 ms |
| `fused_gemv` (BF16) | **2.078 ± 0.001** (1.79×) | 2.141 ± 0.001 | 0.594 ± 0.010 | 118.7 ± 0.2 |
| `fused_w8` (INT8) | **1.110 ± 0.001** (3.35×) | 1.188 ± 0.001 | **0.334 ± 0.005** (2.6× less) | 118.2 ± 0.2 |

Our CUDA-graph runtime is also ~40× more repeatable than eager HF (σ 0.001 vs 0.04 ms): no Python/launch jitter in the decode loop.

**Night summary:** batch-1 decode on the Blackwell went from 3.83 ms (HF eager) to 2.08 ms in BF16 (1.84×, beats vLLM 2.36 and llama.cpp BF16 2.26), and to 1.11 ms with INT8 weights (3.45×, beats llama.cpp Q8_0 1.45; 98.7 % teacher-forced agreement). 1080p TTFT 116 → 102 ms. All of it is CUDA graphs plus our own kernels (fused elementwise/norm/conv/RoPE/attention, BF16/INT8/INT4 GEMV, PDL).

---

## 2026-10-14 (night, 02:00–02:25): GEMV tuning, PDL, INT4 quality sweep, vision attention, vLLM TTFT  (Claude)

**GEMV ([kernels/lfm2_decode.cu](../kernels/lfm2_decode.cu), microbenchmark [profiling/bench_gemv.py](../profiling/bench_gemv.py): real decode shapes, > 300 MB of distinct weights per shape so L2 can't help):**
- Several rows per warp (x slice reused): small gain (INT8 1.40 → 1.33 ms TPOT).
- Transposed (bank-conflict-free) x in shared memory: ~5 % *slower*. Bank conflicts were not the problem.
- **The problem was the prologue:** every block first copied x (up to 16 KB) into shared memory and synchronized before any math. Each lane loading its own x slice straight from L1/L2 (`gemv_direct_kernel`, 1 row/warp, 4 chunks in flight) brings every shape to 1.1–1.23 TB/s (INT8 qkv 8.7 → 5.4 µs, o 8.4 → 3.7 µs, w2 21.7 → 15.2 µs). **INT8 TPOT 1.33 → 1.11 ms** (3.45× HF eager); INT4 0.74 ms.
- Programmatic Dependent Launch (`griddepcontrol`, weights prefetched before the wait): correct, but only ~1 % inside the CUDA graph. Kept on (`LFM2_PDL=0` to disable); with PDL on, profiler kernel times overlap, so profile with it off.

**INT4 quality sweep** (teacher-forced argmax agreement vs HF BF16, 381 steps): g128 RTN 86 %; g128 + clip search 91 %; g64 + clip 91 %; g32 + clip 93 %; g64 + clip with lm_head and w2 in INT8 93 %; g32 + clip with lm_head, w2, o, out in INT8 93 % (median |Δlogit| 1.1–1.5). INT8: 98.7 %, median 0.25. **Round-to-nearest INT4 is too lossy for this 1.6B model; calibrated methods (AWQ/GPTQ) would be needed.** INT8 is the quality-safe configuration.

**Vision attention (O7a, [profiling/vision_attn_probe.py](../profiling/vision_attn_probe.py), 9 tiles × 1024 patches × 16 heads × 72):** with HF's padding mask PyTorch picks the sm80 memory-efficient kernel (1038 µs/layer, 42 TFLOPS); **cuDNN: 419 µs (2.5×)**, same accuracy; flash only without a mask (287 µs). Variant `vision_cudnn` → **1080p TTFT 113 → 98 ms**. Next: pack only valid patches and use flash (varlen), FP8 for the vision GEMMs (35.7 ms at ~200 TFLOPS BF16).

**vLLM, honest TTFT** (prefix cache and multimodal cache off; the first run served repeated requests from cache, "TTFT 6 ms at 1080p"): text 5.5, img_small 19.3, img_hd 49.3, **img_fhd 127.7 ms** (HF: 6.9 / 20.2 / 39.8 / 116); TPOT 2.36 ms. vLLM without CUDA graphs (`enforce_eager`): TPOT 3.8 ms, same as HF eager.

---

## 2026-10-14 (night): O2–O4 fused CUDA kernels + O6 INT8 weight-only GEMV  (Claude, overnight slots)

**Goal:** after O1 the step is GPU-bound at ~2.9 ms: ~700 kernels, of which ~600 tiny elementwise/norm/cat ops. Fuse them, then attack the weight bytes.

**Setup:** `.venv-ref` (uv's Python 3.12.15 with headers; the system Python can't build extensions), torch 2.11.0+cu130, nvcc 13.3, sm_120. Extension = [kernels/lfm2_decode.cu](../kernels/lfm2_decode.cu) (kernels + raw-pointer launchers) + [kernels/lfm2_decode.cpp](../kernels/lfm2_decode.cpp) (PyTorch bindings; nvcc 13 cannot parse ATen's `List_inl.h`, so torch headers stay out of the .cu), JIT-built by [src/lfm2opt/kernels.py](../src/lfm2opt/kernels.py). Runtime: `StaticDecoder(fused=True, gemv=...)`, variants `fused` / `fused_gemv` / `fused_w8`.

**Kernels (each replaces a chain of PyTorch ops, keeping HF's BF16 rounding points):**

| Kernel | Replaces | Per step |
| --- | --- | --- |
| `add_rmsnorm` | residual add + RMSNorm (pow, mean, rsqrt, mul, cast, mul) | 33 |
| `shortconv_step` | B·x, cat, state copy, depthwise conv, C·y, transposes | 10 |
| `qk_norm_rope_kv` | q/k head RMSNorm, RoPE (cos/sin from the device-side position), K/V cache write | 6 |
| `decode_attention_split` + combine | SDPA over the static cache: flash-decoding, grid (8 KV heads × 16 splits), the 4 query heads of a KV head share K/V loads | 12 |
| `silu_mul` | SiLU + mul on the merged w1‖w3 output | 16 |
| `gemv` (BF16 / INT8) | `nn.Linear` at batch 1: one warp per row, 16-byte `ld.global.nc.L1::no_allocate` loads, 4 in flight per lane, x in shared memory | 65 |

Plus merged projections (q‖k‖v: 1 GEMV instead of 3; w1‖w3: 1 instead of 2). Step: **~700 → 149 kernels**.

**Correctness:** [tests/test_kernels.py](../tests/test_kernels.py) 27/27 at the real shapes: norm, conv, QK-norm/RoPE/KV and SwiGLU are **bit-exact** vs the PyTorch reference; attention max error 5e-4 (one BF16 ulp); GEMVs within accumulation-order noise. End to end, teacher-forced vs HF ([tests/check_runtime_numerics.py](../tests/check_runtime_numerics.py) `--fused`): argmax agrees on 376/381 steps, max |Δlogit| 0.28, every flip at an HF top-2 margin ≤ 0.06.

**Results (quick tests, batch 1, 128 tokens; full grids are in the overnight plan):**

| Variant | TPOT text | TPOT img_fhd (ctx 2.3k) | J per 128-token request (text) |
| --- | --- | --- | --- |
| baseline (HF eager) | 3.83 ms | 3.81 ms | ~100 J |
| O1 `cudagraph` | 2.91 | 2.94 | ~88 |
| + O2–O4 `fused`, first attention kernel | 2.23 | 2.65 | 84 |
| + split-K attention | 2.23 | **2.27** | 84 |
| + our BF16 GEMV (`fused_gemv`) | 2.24 | 2.28 | 70 |
| **+ O6 INT8 weights (`fused_w8`)** | **1.40** | **1.43** | **45** |
| llama.cpp BF16 / Q8_0 (reference) | 2.26 / 1.45 | – | – |

- After fusion, `profiling/profile_decode_step.py` shows the step is **94 % GEMV** (2.10 of 2.24 ms). The practical DRAM read roof measured on this card is 1.23 TB/s (a 2 GB `sum`; the 1.34 TB/s spec is not reachable), and cuBLAS's GEMVs already reach ~1.11 TB/s (~90 %). So our own BF16 GEMV only matches cuBLAS, and the BF16 floor is ~1.9 ms.
- **O6 halves the bytes:** INT8 weights with a symmetric per-output-row scale (computed at load, decode only; prefill keeps the BF16 weights). TPOT 2.24 → 1.40 ms; energy per request roughly halves. Quality, teacher-forced vs BF16 HF: argmax 376/381, max |Δlogit| 0.52, flips only at margins ≤ 0.125. Needs a task-level check (captions / VQA accuracy) before the report claims it.
- The INT8 GEMV runs at ~75 % of the roof (1.17 GB in ~1.26 ms), so it has more headroom than the BF16 one. Next: more rows per warp so each x load is reused, `dp4a`-style integer dot or packed conversions.
- Pitfalls hit tonight: (1) `torch.compile`/Triton and extension builds fail with the system Python (no `Python.h`); (2) a 16-lane-group loop must keep the same trip count on all lanes before `__shfl_xor_sync`; (3) `bench.py` kept earlier variants' models alive in multi-variant runs (the instrumentor held a reference), inflating "peak memory". Fixed.

**Takeaway / next step:** batch-1 decode is now 2.7× faster than HF eager (3.83 → 1.40 ms) with INT8 weights, or 1.7× with BF16, and beats llama.cpp at both precisions. Next: a task-level INT8 quality eval, INT8 GEMV tuning, prefill/vision (TTFT is still HF: 116 ms at 1080p), and full-grid + energy numbers.

---

## 2026-10-13/14: O1 first cut: static decode runtime + CUDA graph  (Claude, overnight slots)

**Goal:** remove the host/launch overhead that bounds decode (703 kernels/step, GPU busy 45 %).

**Setup:** e707a4c+, Blackwell server, `.venv` (system Python 3.12.3), torch 2.11.0+cu130, BF16, variant `cudagraph` = [src/lfm2opt/runtime.py](../src/lfm2opt/runtime.py).

**What we did:** prefill stays in Hugging Face; its KV cache (6 attention layers) and conv states (10 short-conv layers) are copied into static buffers (`[B, 8, max_len, 64]` per attention layer, `max_len` rounded up to 256; `[B, 2048, 3]` per conv layer). One decode step is our own function over those buffers: K/V written in place with `index_copy_` at a device-side position, attention = matmul → softmax (FP32) → matmul over all `max_len` slots with a length mask, conv state shifted in place, greedy argmax and the output-token write inside the step. The step is captured once per (batch, max_len) as a `torch.cuda.CUDAGraph` and replayed per token; the host only reads the tokens at the end. EOS logits are masked like HF's `min_new_tokens` (first attempt didn't, and diverged by picking EOS).

**Result (`results/raw/20261013-235*_o1_cudagraph_full`, batch 1, 10 repeats):**

| Input | TPOT baseline → O1 | tok/s | TTFT |
| --- | --- | --- | --- |
| text | 3.83 → 2.91 ms | 261 → 344 | 6.9 → 4.5 ms |
| img_small | 3.83 → 2.92 ms | 261 → 343 | 20.2 → 17.8 ms |
| img_hd | 3.84 → 2.93 ms | 260 → 341 | 39.8 → 38.1 ms |
| img_fhd | 3.81 → 2.93 ms | 262 → 342 | 116 → 116 ms |

(TTFT for text/img_small drops because the first token no longer goes through `generate()`'s setup.)
- **Correctness** ([tests/check_runtime_numerics.py](../tests/check_runtime_numerics.py), teacher-forced against HF, 128 tokens × 3 inputs): argmax agrees on 377/381 steps; max |Δlogit| 0.35 (median 0.13); every disagreement is at an HF top-1/top-2 margin of 0.0–0.06, i.e. a BF16 near-tie. Free-running greedy outputs are identical for 4/6 configs, the other two branch at such a tie into equally fluent text.
- For comparison, `torch.compile(mode="reduce-overhead")` + HF static cache gives ~2.75 ms (smoke test): Inductor also fuses the elementwise ops, which our eager-op graph doesn't.
- What is left: the graph removes launch gaps, so TPOT ≈ GPU kernel time (~2.9 ms, matching the profiler's 2.98 ms/step). Against the ~1.7 ms weight-read floor, the remaining ~1.2 ms are the ~600 small elementwise/norm/cat kernels and GEMVs at ~70 % of peak bandwidth.

**Takeaway / next step:** O1 works (+31 % decode throughput, numerically equivalent). Next: O2–O4 fusions inside the graph (residual+RMSNorm, gated short-conv, QK-norm+RoPE, merged projections), then a GEMV kernel tuned for the decode shapes. Also: energy per token falls less than time, because the GPU stays at ~240 W; to investigate with clocks/power traces.

---

## 2026-10-13: Slot 1 on the server: RTX PRO 5000 Blackwell baseline + full profiling  (Jainil + Claude)

**Setup:** commit 98f6b98 → e707a4c, RTX PRO 5000 Blackwell 48 GB (sm_120, 110 SMs, 96 MB L2, 300 W), driver 595.84 (CUDA 13.2), torch 2.11.0+cu130, transformers 5.19.0, BF16 (native), Ubuntu 24.04, Core Ultra 9 285K. LFM2.5-VL-1.6B @ 919fde3 (sha256 verified), no `causal-conv1d` (PyTorch fallback, same as T4).

**What happened in the slot (lessons for the next ones):**
- Setup took 47 min instead of 20: the server's internet is capped at ~4.5 MB/s in total and **~300 KB/s per connection**, so uv timed out on big CUDA wheels (default 30 s timeout) and a single-stream model download would have taken 2.5 h. Fix: `UV_HTTP_TIMEOUT=900`, and the weights fetched with 24 parallel HTTP range requests (`pget.sh`, ~4.5 MB/s → 3 GB in 13 min). Our laptop → server LAN is even slower (~0.2 MB/s): never push big files.
- The laptop changed network mid-slot and the SSH master died, but **processes on the server survived** (only the slot end kills them). The duplicate setup job we launched then fought over uv's cache lock.
- **ncu works without root** (`RmProfilingAdminOnly=0`, counters OK as uid 1022), thanks to the TA. System Nsight Systems 2026.1 / Compute 2026.2 support sm_120.
- The system Python has no headers (`Python.h`), so anything that compiles C at runtime (Triton / `torch.compile`, `causal-conv1d`) fails in `.venv`. Fix: `.venv-ref` on uv's standalone Python 3.12.15 (same torch/transformers).
- Everything is 3–6× faster than the T4 estimates: the whole slot-1 preset + backlog (22 steps incl. 9 ncu runs) took **44 min**.

**Result (baseline, batch 1, `results/raw/20261013-2246*_RTXPRO5000Blackwell_*`):**

| Input | TTFT | vision | LM prefill | TPOT | J/token |
| --- | --- | --- | --- | --- | --- |
| text | 6.9 ms | – | 4.0 ms | 3.83 ms | 0.74 |
| img_small (1 tile) | 20.2 ms | 11.9 | 5.2 | 3.83 ms | 0.77 |
| img_hd (3 tiles) | 39.8 ms | 24.4 | 12.1 | 3.84 ms | 0.83 |
| img_fhd (9 tiles) | 116 ms | 73.5 | 33.9 | 3.81 ms | 0.89 |

- **Decode is overhead-bound, even more clearly than on the T4:** TPOT is 3.8 ms for every input and stays 3.86 ms at 1024 tokens; batch 1 → 16 only moves TPOT 3.85 → 4.05 ms (260 → 3947 tok/s, J/token 0.85 → 0.06). The weights-read floor is ~1.7 ms. Under the PyTorch profiler: 703 kernels/step, kernel time 2.98 ms/step (72 % GEMV), GPU busy 45 %.
- The GPU draws ~200–250 W at batch 1 even though it waits on the CPU most of the time, so overhead costs energy too.
- **Attention:** on Blackwell, SDPA picks the flash kernel with native GQA in the model (no mask), unlike the T4's FP32 math path. `sdpa_repeat_kv` is therefore no help here (TPOT 3.95 → 4.21 ms, slightly worse): O5 was a T4-specific problem.
- ncu (decode step, img_small): GEMVs reach ~70 % of peak DRAM bandwidth, `lm_head` 94 %; the ~600 small elementwise/reduce/cat kernels are <2 % of peak each. (The DRAM-bytes metric we collect reads 0 on sm_120: fix the metric name in `profile_ncu.sh`.)
- Reproducibility: `bench_repeat` 40 min after `bench_full` matches within ~1 %.

**First reference baseline (O0b, `torch.compile` + static cache, smoke test):** compiles to one CUDA graph without graph breaks once our hooks are fully detached (`--no-phases` used to leave them attached; fixed). TPOT 3.76 → ~2.75 ms. The remaining gap to the ~1.7 ms floor is `generate()`'s own per-token Python work (logits processors, stopping check with a host sync, `cat` of `input_ids`): the case for O1 (our own static decode loop + CUDA graph) is now measured.

**Takeaway / next step:** Eval-1 baseline and profiling on the real GPU are done. Overnight (extra slots): O0a `causal-conv1d`, O0b/O0a+b in full, vLLM and llama.cpp references, 3B generalization run. Then O1.

---

## 2026-10-13: Dress rehearsals for the first server slot (Colab T4) + backlog results

**Goal:** run everything tonight's slot will run, end to end, before touching the server.

**Rehearsal 1, `SUITE=slot1 SLOT_MINUTES=100`:** all 11 steps DONE, none failed or skipped, 98 of 100 min. Step times (T4): timing block 22 min, PyTorch profiler 2.5, Nsight Systems 1.2, attention probe 0.6, ncu decode 28.5, ncu vision 15.5, ncu prefill 27.7 (its timeout was correctly capped to the 29 min left).

**Rehearsal 2:** (a) the no-root Nsight 2026.3 install (`dpkg -x` into a user folder) profiles kernels with both `ncu` and `nsys`; (b) a too-short deadline correctly SKIPs `bench_full` and continues; (c) an epoch `DEADLINE` (what `remote.sh slot` passes) works; (d) all backlog steps run: `sdpa_rkv` 2.5 min, `bench_long` 6.3, `bench_batch_big` 4.2, `model_3b` 16.8 (incl. 6.2 GB download). Raw: `results/raw/20261013-*_T4_*`.

**New results from the backlog runs (T4, FP16; this VM was ~10–15 % slower than the 7 Oct one, so compare only within a run):**

| Experiment | Result |
| --- | --- |
| `sdpa_repeat_kv` vs baseline, img_fhd | LM prefill 512 → 293 ms (−43 %), TTFT 1070 → 868 ms (−19 %); TPOT unchanged (decode is overhead-bound); **outputs token-identical** (4/4) |
| `sdpa_repeat_kv`, img_small | prefill 34 → 31 ms; TPOT 24.4 → 22.2 ms; outputs identical |
| 1024-token answers | TPOT averages 25.4 ms over 1024 tokens vs ~21–23 ms over 128 → decode slows as the context grows |
| Batch 1 / 16 / 32 / 64 | 43 / 525 / 831 / 1195 tok/s; no OOM at 64 |
| LFM2.5-VL-3B baseline | TPOT 42–47 ms (≈ 2× the 1.6B: 30 layers → more launches per token); TTFT img_fhd 1835 ms (LM prefill 1149 ms) |

**Takeaway:** the slot-1 job and its backlog are rehearsed end to end. The O5 quick win is real for long prompts (−43 % prefill at 2300 tokens) and doesn't change outputs.

---

## 2026-10-13: Attention-path probe on the T4 corrects our explanation of the FP32 math path

**Setup:** `profiling/sdpa_probe.py`, first run (inside the Colab dress rehearsal of `slot1`), T4, FP16. Raw: `results/raw/20261013-*_T4_sdpa_probe.json` (on Colab; pulled with the rehearsal).

**Results:**

- **Inside generate() at batch 1, transformers passes no attention mask** and therefore uses `enable_gqa=True` (prefill 6/6 calls, decode 42/42 calls).
- **On the T4, `enable_gqa=True` itself forces the FP32 math backend:** neither flash (not on sm_75) nor memory-efficient attention supports GQA there.
- Expanding K/V (`repeat_kv`) instead lets SDPA use the memory-efficient kernel:

  | Case | `enable_gqa` (today) | `repeat_kv` + mem-efficient | Speed-up |
  | --- | --- | --- | --- |
  | Prefill 2327 tokens, causal | 45.6 ms | 1.9 ms | ~23× |
  | Prefill 252 tokens, causal | 0.60 ms | 0.04 ms | ~15× |
  | Decode, context 2304 | 0.63 ms | 0.18 ms | 3.6× |
  | Decode, context 256 | 0.68 ms | 0.05 ms | ~15× |

**Correction:** the 2026-10-08 entry said the math path comes from an attention mask + `repeat_kv`. That was wrong: no mask is passed at batch 1; the cause is `enable_gqa=True` on a GPU without a GQA-capable fused kernel. The large per-step K/V copies are the math path's FP16→FP32 casts, not `repeat_kv`.

**Takeaway:** on the T4, O5 has an almost free first step (force `repeat_kv` + memory-efficient SDPA); on sm_80+ the flash backend may support GQA natively, which tonight's server probe will show. A proper GQA-aware kernel (no K/V expansion) remains the real O5.

---

## 2026-10-13: Measurement GPU changed again: course "RTX 5000" server, 3 × 2-hour slots/week

**Change:** instead of the L40 (6 h/week) we use the course "RTX 5000" server: team account over SSH, **three 2-hour slots per week**. The exact card (Quadro RTX 5000 / RTX 5000 Ada / RTX PRO 5000 Blackwell) is not confirmed yet; `scripts/preflight.sh` will tell. The team password is never stored in the repo; access will be via SSH key (`ssh-copy-id`).

**What changed for 2-hour slots:**

- `run_suite.sh` rewritten: fine-grained steps run in **priority order**; `SLOT_MINUTES` / `DEADLINE` → a step starts only if its estimate fits, every step has a timeout (2× estimate, capped by time left); the log ends with `DONE / FAILED / SKIPPED` so skipped steps carry over to the next slot; `EST_SCALE` rescales the T4-based estimates once the server is calibrated. New presets `slot1`, `slot2`; the attention probe is a suite step (`sdpa`).
- `remote.sh`: generic `gpu` alias, `slot <preset> <min>` (one command per slot, in tmux), `watch <job>` (syncs results every 10 min until the job ends), `stop`, one-time key setup and a ControlMaster fallback if the server refuses keys.
- Session guide renamed `notes/l40_sessions.md` → [notes/gpu_sessions.md](notes/gpu_sessions.md) and rewritten for 2-hour slots (slot-1 minute plan, following slots, failure playbook). Docs made hardware-neutral; card-specific numbers live in its §1 table.
- **Dress rehearsal:** `SUITE=slot1 SLOT_MINUTES=100` started on the Colab T4 to test the new suite, deadline logic and `sdpa_probe.py` before any real slot.

---

## 2026-10-11: T4 Nsight Compute at long context (decode step 512, 1080p input)

**Goal:** close the two profiling gaps of 2026-10-07: decode cost late in a generation / at long context, and vision + prefill on the 9-tile 1080p input.

**Setup:** same as 2026-10-07 (T4, FP16, torch 2.11.0+cu130, transformers 5.19.0, baseline). New option `run_once.py --start-at-decode-step N`. Reports: `profiling/reports/20261011-*_T4_ncu_*` (CSVs in git, `.ncu-rep` local only).

**Results (Nsight Compute; clocks locked to base, so use the ratios):**

| Decode step | Context | GPU time / step | DRAM / step | GEMVs (105) | Elementwise (578) | Attention FP32 bmm (6) | KV `cat` copies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1, img_small | ~250 | 17.3 ms | 3.70 GB | 11.5 ms (80 % BW) | 3.4 ms | 0.11 ms | 0.09 ms |
| 512, img_small | ~760 | 18.2 ms | 3.92 GB | 11.5 ms | 4.0 ms | 0.27 ms | 0.12 ms |
| 1, img_fhd | ~2330 | **21.2 ms** | **4.63 GB** | 11.9 ms | **6.0 ms** | 0.73 ms | 0.24 ms |

- Decode GPU time grows **+23 %** from 250 to 2330 tokens of context; the weight GEMVs stay flat, so all of the growth is attention-related.
- DRAM traffic grows by **0.93 GB per step**, while the actual KV cache at 2330 tokens is only ~28 MB (12 KB/token): **~33× more traffic than the cache size**, from `repeat_kv` expanding K/V to 32 heads, FP16→FP32 casts of the math path, the FP32 score tensors and the `torch.cat` re-allocation. A GQA-aware attention over a static cache (O1 + O5) should remove almost all of it.
- **Vision, 9 tiles:** same pattern as 1 tile, scaled ~linearly (8.5× time for 9 tiles): attention (mem-efficient FMHA) **43 % of vision time** at SM 23 %, DRAM 6 %, occupancy 25 %; GEMMs 49 % at SM 72 %.
- **Prefill, complete captures (796 kernels = all of prefill + lm_head; `20261011-1*_T4_ncu_full_prefill_*`):**

  | LM prefill | GEMMs (FP16 tensor cores) | FP32 math-path attention (softmax + FP32 bmm) | Elementwise / copy / reduce |
  | --- | --- | --- | --- |
  | img_small, 252 tokens | 67 % | ~4 % | ~23 % |
  | img_fhd, 2327 tokens | 37 % | **30 %** (softmax 13 %, sgemm 17 %) | ~30 % (incl. mask add / where / isneginf) |

  So at long prompts the attention math path is the second-largest prefill cost (O5); at short prompts prefill is GEMM-bound.

**Lesson:** the `LAUNCHES` caps were too low for prefill: the PyTorch profiler counts 795–845 prefill kernels and 430–460 vision + 7–63 projector kernels, but prefill was capped at 500 (vision at 500 was enough for 1 tile, missed the last projector call for 9 tiles). Caps raised in `run_suite.sh` (prefill 1000, vision 600) and prefill re-captured completely for both inputs (the partial 500-kernel captures are kept but superseded).

**Status:** T4 baseline profiling is complete.

---

## 2026-10-11: Measurement GPU changed to L40 (6 h/week over SSH)

**Change:** we get an **NVIDIA L40 48 GB** (Ada, sm_89, 864 GB/s, 300 W), reached over SSH, **6 hours per team per week**, instead of the RTX PRO 5000 Blackwell (8 h/week) assumed so far. Earlier log entries mentioning the RTX PRO 5000 are kept as written.

**Consequences:**

- Decode floor 2.7 ms/token (was 1.7 ms assumed); baseline precision BF16.
- FP8 weights still possible (Ada FP8 tensor cores); NVFP4 dropped (Blackwell-only).
- The SDPA flash backend exists on sm_89, so whether the T4's FP32 math attention path also happens there is an explicit session-1 question (`profiling/sdpa_probe.py`).
- 6 h is tight, so slots are planned to the minute with priorities, and nothing is debugged on the L40: [notes/l40_sessions.md](notes/l40_sessions.md).

**Tooling added:** `scripts/remote/remote.sh` (push / setup / tmux `bg` / log / incremental `sync`), `scripts/preflight.sh` (GPU, other users, driver, nvcc, sudo, ncu counter access, internet, disk), driver-aware and idempotent `setup_env.sh` (uses `uv` if present, pins torch 2.11.0), `run_suite.sh` presets (`SUITE=timing|profile|ncu|variant`) and automatic ncu skip without counter access, `profiling/sdpa_probe.py`.
None of the new L40 tooling has run against the real server yet (no access details); `sdpa_probe.py` will be rehearsed on Colab first.

**Lesson (Colab):** the `colab.sh bg` launcher used `mkdir … && setsid … &`, which backgrounds the whole `&&` list in a subshell that holds the output pipe, so the launching call never returned and blocked the Colab kernel for the job's whole run. Fixed with `;`. A kernel restart freed it without killing the `setsid` job. The VM of 2026-10-08 expired before its `ncu_ctx` reports were pulled; they are being re-run.

---

## 2026-10-08: Optimization plan written

**What we did:** turned the T4 profiling into a step-by-step plan with exact code locations, evidence, design, checks and open questions: [notes/optimization_plan.md](notes/optimization_plan.md).

**New details found while writing it:**

- Per-op count of one decode step (791 kernels): 93 GEMV, ~360 RMSNorm pieces, ~130 attention non-GEMM (RoPE, KV `cat`, `repeat_kv`, math-path SDPA), ~70 short-conv non-GEMM, 32 SwiGLU, 32 residual adds, ~30 generate() glue.
- ~~Cause of the FP32 math attention path: mask → `repeat_kv`~~ **Wrong, corrected 2026-10-13:** at batch 1 no mask is passed and `enable_gqa=True` is what forces the math backend on the T4 (see the 2026-10-13 probe entry).

**Next step:** O1 (static cache + CUDA graphs) and O2 (fused RMSNorm) on the T4; O0 reference baselines in the same Colab run.

---

## 2026-10-07: Baseline characterization on Colab T4

**Goal:** Build the benchmark/profiling harness, debug it on the free Colab T4, and get a first baseline + bottleneck picture before our limited RTX PRO 5000 hours.

**Setup:** Tesla T4 (sm_75, 70 W cap, 320 GB/s), driver 580.82.07, CUDA 13.0, torch 2.11.0+cu130, transformers 5.19.0, LFM2.5-VL-1.6B @ `919fde3`, **FP16** (T4 has no BF16), SDPA attention, `causal-conv1d` **not** installed (torch fallback for the conv). Greedy decoding, fixed output length. Commit `23f4db7-dirty` / `18d519f`.
Raw data: `results/raw/20261007-*_T4_baseline_*` (summary.md in each), profiles in `profiling/reports/20261007-14*_T4_*`.

**What we did:** `scripts/run_suite.sh` = benchmark grid (4 workloads × gen {1,32,128,512} × 10 repeats), batch sweep (1–16), FP32-vs-FP16 output check, hook-overhead check, PyTorch-profiler kernel attribution (3 workloads), Nsight Systems (2 workloads), Nsight Compute (decode step, vision, prefill).

**Results (medians, batch 1):**

| Workload | Tiles | Image tokens | TTFT ms | Vision ms | LM prefill ms | TPOT ms | Decode tok/s | Decode J/token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text | 0 | 0 | 32 | – | 20 | 20.0 | 50 | 1.43 |
| img_small (640×480) | 1 | 234 | 121 | 54 | 44 | 21.3 | 47 | 1.47 |
| img_hd (1280×720) | 3 | 764 | 402 | 226 | 158 | 20.1 | 50 | 1.42 |
| img_fhd (1920×1080) | 9 | 2300 | 1319 | 663 | 634 | 20.7 | 48 | 1.47 |

(TPOT/J from gen=128 vs gen=1. Idle power 14.4 W; average power during inference ~65 W.)

Batch sweep (img_small, 128 tokens): TPOT 20.3 → 25.5 ms from bs 1 → 16, i.e. 49 → 627 tok/s and 1.43 → 0.11 J/token.

**Findings:**

1. **Decode is launch/CPU-overhead bound, not GPU bound.** 788 kernels per decode step; GPU kernel time ≈ 11 ms of a ~20 ms step (profiler: GPU busy 32–34 %). TPOT is the same (~20–22 ms) whether the SM clock is ~600 or ~1560 MHz, and batching 16× costs only +25 % step time.
2. **The weight GEMVs are already efficient:** 92 GEMVs/step (exactly the 92 linear layers) are 85 % of decode kernel time and run at ~80 % of T4 peak DRAM bandwidth (lm_head 96 %, Nsight Compute). Not the place to win.
3. **~690 small kernels per step use only 1–5 % of peak bandwidth.** Main sources: RMSNorm decomposed into 8 kernels × 45 norms/step = ~360 kernels (fp32 cast, pow, mean, add eps, rsqrt, mul, cast back, mul weight; corrected 2026-10-08 from the per-op counts, first estimate was ~315), elementwise gates in the short-conv blocks, dtype copies, KV-cache `torch.cat`.
4. **SDPA falls back to the *math* backend for the LM attention** (GQA + mask, no flash on Turing): FP32 bmm + softmax + `isneginf/where/all` safe-softmax kernels. Cheap in decode for short contexts, but for the 1080p image it materializes 32×2327×2327 FP32 scores in prefill: ~230 ms of the 634 ms LM prefill (softmax 90 ms, mask add 50 ms, where 37 ms, isneginf 19 ms, casts ~30 ms), and copies the whole KV cache to FP32 every decode step. Likely T4-specific (flash backend supports GQA on sm_80+) → verify on RTX PRO 5000.
5. **TTFT for high-res images is vision + prefill compute:** ~70 ms per tile in SigLIP2 (GEMMs 321 ms + mem-efficient attention 274 ms for 9 tiles) and LM prefill grows with image tokens.
6. **Energy:** the T4 sits at its 70 W power cap (avg ~65 W) during inference and throttles (SM clock 465–1590 MHz). Decode ≈ 1.45 J/token (≈ 1.1 J/token above idle). Since time is overhead-bound, removing overhead should cut energy/token roughly proportionally.
7. **FP16 is numerically safe on T4:** greedy outputs identical to FP32 for 64 tokens (text and image).
8. **Instrumentation overhead:** phase hooks cost ≤ ~7 % TPOT (20.75 vs 22.14 ms, within run-to-run noise); headline TPOT should come from `--no-phases` runs.

**Nsight Compute (img_small; clocks locked to base, so times are inflated; use the ratios):**
Reports: `profiling/reports/20261007-1*_T4_ncu_*` (`.ncu-rep` local only, `*_metrics.csv` in git).

| Phase / kernel | Count | Share of phase time | DRAM % of peak | SM % of peak | Occupancy % | Grid |
| --- | --- | --- | --- | --- | --- | --- |
| Decode: cuBLAS GEMV (weights) | 105 | 67 % | 89 (median) | 55 | 56 | 1536 blocks |
| Decode: lm_head GEMV | 1 | 8 % | 96 | – | – | – |
| Decode: elementwise kernels | ~580 | ~20 % | 1–4 | 0.1 | 13 | **1 block** |
| Decode: reduce (RMSNorm mean) | 54 | 3 % | 1.7 | 0.3 | 46 | **1 block** |
| Vision: SigLIP2 attention (mem-efficient FMHA, sm75) | 27 | **43 %** | 5.5 | 21.6 | 24 | 512 blocks |
| Vision: GEMMs (tensor cores) | 165 | 48 % | 17 | 69 | 25 | 36 blocks |
| Vision: LayerNorm | 55 | 3 % | 31 | 52 | 86 | 1024 blocks |
| LM prefill (252 tokens): GEMMs | 59 | 70 % | 31–39 | – | – | – |
| LM prefill: elementwise/copy/reduce | ~400 | 22 % | 30–45 | – | – | – |

- The decode elementwise/reduce kernels are launched with a **single thread block** (1 of 40 SMs): they are pure launch latency, which confirms the fusion + CUDA-graph direction.
- **Vision attention is the biggest single vision cost and is badly utilized** (neither compute- nor memory-bound, 24 % occupancy). Head dim 72 (1152 / 16 heads) is an awkward size for attention kernels; each 512×512 tile is a 1024-token sequence (936 real + padding). A new optimization candidate for TTFT.
- One decode step under ncu: 800 kernels, 3.7 GB DRAM traffic (≈ the 2.34 GB of weights + lm_head + activations/copies).

**Tooling lessons:**

- Nsight Compute `--set full` over a whole decode step (~800 kernels) needed >9 GB host RAM and >75 min on Colab and was OOM-killed (exit 137). Now: `basic` set + explicit DRAM/SM metrics over whole phases, `full` set only on the first ~150 decode kernels (`ncu_deep` step).
- `ncu` must be pointed at NVTX ranges with `--profile-from-start off` + `cudaProfilerStart`, else it profiles model loading. Prefill and decode `lm_head` are separate ranges so decode captures stay clean.
- Nsight Compute locks clocks to base and serializes kernels: absolute times are ~1.5× real; use it for bandwidth/efficiency ratios, not latency.
- `nsys` is not preinstalled on Colab (`cuda-nsight-systems-13-0` via apt, handled by `scripts/setup_profilers.sh`); `ncu` is, but not on PATH.
- `pkill -f 'ncu '` also killed the remote shell running it (its own command line matched). Kill by PID.
- Colab runs vary: occasional repeats are 1.5× slower (shared VM); always report medians.

**Next step:** optimization candidates by expected payoff: (a) remove launch overhead (CUDA graphs + static cache), (b) fused RMSNorm/residual and fused gated short-conv to cut kernel count, (c) fix the attention path (no FP32 math fallback), (d) vision attention (head dim 72, 24 % occupancy). Prepare the RTX PRO 5000 session.

---

## 2026-10-07: Model switch and code reading

**Goal:** Pick the model variant and understand the inference pipeline before setting up the baseline.

**What we did:**

- Switched from Qwen2-VL (in the proposal) to LFM2.5-VL. Compared the 1.6B and 3B variants and chose **1.6B**; the 3B is kept as a generalization check. Reasoning in [model_selection.md](model_selection.md).
- Cloned reference code into `third_party/`: transformers v5.19.0, vLLM, llama.cpp, and the HF model repo (weights still to be downloaded on the GPU machine).
- Traced the full inference path. Walkthrough in [inference_pipeline.md](inference_pipeline.md).

**Findings (from reading code, not measured yet):**

- Language model = 10 gated short-conv layers + 6 GQA layers. The KV cache is only about 12 KB/token, so KV-cache compression is not a useful target.
- Batch-1 decode reads about 2.34 GB/token, giving a bandwidth floor of about 1.7 ms/token on the RTX PRO 5000.
- The transformers baseline grows the KV cache with `torch.cat` every step, runs eagerly with no CUDA graphs, pads every vision tile to 1024 patches, and loops over tiles in Python.
- The short conv silently falls back to `F.conv1d` if `causal-conv1d` is not installed. The baseline must pin this.
- No framework (transformers, vLLM, llama.cpp) fuses `B·x → conv1d → C·y` into one kernel. This is our candidate custom kernel.

**Next step:** Set up the environment on the Blackwell GPU, download the weights, and write the baseline benchmark (TTFT, TPOT, tokens/s, J/token).
