#!/usr/bin/env bash
# The full Jetson study after the reference baselines (scripts/jetson/refs.sh), one guarded step at a time
# (the board has no fan). Same power mode for everything (check `nvpmodel -q`, 40 W by default).
#
#   STEPS="tests ablation sweep_len sweep_img batch gemv quality_int8 quality_llama" \
#       bash scripts/jetson/study.sh > jobs/study.log 2>&1
#
# tests          kernel unit tests + token-by-token checks vs HF (BF16, INT8, GPTQ INT4) on this board
# ablation       one optimization at a time (scripts/ablation.sh), text / 640x480 / 1080p, 128 words
# sweep_len      time per word vs answer length (32 / 128 / 512 words): HF, ours BF16, ours INT4
# sweep_img      first word vs image size (text, 640x480, 1280x720, 1920x1080): HF, CUDA graph only, ours BF16,
#                ours INT8 everywhere
# batch          batch 1 / 2 / 4 / 8 (several streams on one board): HF, ours BF16, ours INT8
# gemv           GEMV microbenchmark at the model's shapes: cuBLAS vs ours, BF16 / INT8 / INT4
# quality_int8   INT8 decode on the 1,000-question subset (HF, BF16, INT8 everywhere, INT4 exist from Nov 17)
# quality_llama  llama.cpp Q4_0 / Q4_K_M / Q8_0 on the same 1,000 questions, paired against HF
# sysmem         whole-process system memory for one 1080p request, every engine (profiling/peak_sysmem.py)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH="$PWD/.venv-ref/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1 \
       PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error
T="${TAG:-jetson_study}"
G="env START_C=${START_C:-60} MAX_C=${MAX_C:-85} bash scripts/jetson/thermal_guard.sh"
PY=.venv-ref/bin/python
B="$PY benchmarks/bench.py --batch-sizes 1 --warmup 2 --repeats 5 --no-phases --idle-seconds 3"
SUBSET="$(ls -d results/eval/*_Orin_jetson_subset | tail -1)"      # HF + ours BF16, 200 per benchmark
EVAL="$PY benchmarks/eval_quality.py --benches mmstar,pope,ocrbench,chartqa,textvqa --limit 200"
for s in ${STEPS:-tests ablation sweep_len sweep_img batch gemv quality_int8 quality_llama}; do
    echo "== $s $(date +%T) $(nvpmodel -q 2>/dev/null | head -1)"
    case $s in
        tests)
            $G $PY tests/test_kernels.py
            $G $PY tests/test_preprocess.py
            $G $PY tests/test_int8_gemm.py
            $G $PY tests/test_gptq.py
            $G $PY tests/check_runtime_numerics.py --fused --gemv bf16 --fused-prefill --vision-fused
            $G $PY tests/check_runtime_numerics.py --fused --gemv int8 --fused-prefill
            $G $PY tests/check_runtime_numerics.py --fused --gemv int4 --fused-prefill --gptq --w4-group 128
            $G $PY tests/check_vision_graph.py --repeats 5 ;;
        ablation)   $G env TAG="$T" bash scripts/ablation.sh ;;
        sweep_len)  $G $B --workloads text --gen-lens 1,32,128,512 \
                        --variants baseline,fused_gemv_pf_vfused,fused_w4gptq_pf_vfused --preprocess gpu --tag "${T}_len" ;;
        sweep_img)  $G $B --workloads text,img_small,img_hd,img_fhd --gen-lens 1 --variants baseline,cudagraph --tag "${T}_img_hf"
                    $G $B --workloads text,img_small,img_hd,img_fhd --gen-lens 1 \
                        --variants fused_gemv_pf_vfused,fused_w8all_pf_vfused --preprocess gpu --tag "${T}_img_ours" ;;
        batch)      $G $PY benchmarks/bench.py --workloads text --gen-lens 1,128 --batch-sizes 1,2,4,8 --warmup 2 \
                        --repeats 5 --no-phases --idle-seconds 3 --variants baseline,fused_gemv_pf_vfused,fused_w8_pf_vfused \
                        --tag "${T}_batch" ;;
        gemv)       $G $PY profiling/bench_gemv.py | tee "results/raw/$(date +%Y%m%d-%H%M%S)_Orin_${T}_gemv.txt" ;;
        quality_int8)
                    $G $EVAL --variants fused_w8_pf_vfused+gpuprep --tag "${T}_subset_w8" ;;
        quality_llama)
                    $G $PY benchmarks/eval_llamacpp.py --quants Q4_0,Q4_K_M,Q8_0 --limit 200 --ref-run "$SUBSET" \
                        --tag "${T}_subset_llamacpp" ;;
        sysmem)     # whole-process system memory for one 1080p request, every engine (unified memory: the fair edge metric)
                    O="results/raw/$(date +%Y%m%d-%H%M%S)_Orin_${T}_sysmem.jsonl"
                    M="$PY profiling/peak_sysmem.py --out $O"
                    BQ="benchmarks/bench.py --workloads img_fhd --gen-lens 1 --batch-sizes 1 --warmup 1 --repeats 1 --no-phases --idle-seconds 0 --out /tmp/paa_sysmem"
                    $G $M --label "HF transformers" -- $PY $BQ --variants baseline
                    $G $M --label "Ours BF16" -- $PY $BQ --variants fused_gemv_pf_vfused --preprocess gpu
                    $G $M --label "Ours INT8 decode" -- $PY $BQ --variants fused_w8_pf_vfused --preprocess gpu
                    $G $M --label "Ours INT8 everywhere" -- $PY $BQ --variants fused_w8all_pf_vfused --preprocess gpu
                    $G $M --label "Ours INT4 GPTQ" -- $PY $BQ --variants fused_w4gptq_pf_vfused --preprocess gpu
                    for q in BF16 Q8_0 Q4_0 Q4_K_M; do
                        $G $M --label "llama.cpp $q" -- $PY benchmarks/ref_llamacpp_server.py --quants $q --workloads img_fhd \
                            --gen-lens 1 --warmup 1 --repeats 1 --tag sysmem_scratch
                    done
                    [[ -x .venv-vllm/bin/python ]] && $G $M --label "vLLM (gpu_memory_utilization 0.6)" -- .venv-vllm/bin/python \
                        benchmarks/ref_vllm.py --workloads img_fhd --gen-lens 1 --warmup 1 --repeats 1 --tag sysmem_scratch
                    rm -rf results/raw/*_sysmem_scratch ;;
        *)          echo "unknown step $s" ;;
    esac
    echo "== $s rc=$? $(date +%T)"
done
for d in results/raw/*_"${T}"_*/; do [[ -f "$d/runs.jsonl" ]] && $PY benchmarks/summarize.py "$d" > /dev/null; done
echo STUDY_DONE
