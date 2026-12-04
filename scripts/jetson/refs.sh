#!/usr/bin/env bash
# Reference baselines on the Jetson, one process each, every one under the thermal guard (the board has no fan),
# same grid for all: text / 640x480 / 1080p, 1 and 128 new tokens, 2 warm-ups + median of 5, batch 1, greedy.
#
#   STEPS="hf compile graph ours vllm vllm_eager llama" bash scripts/jetson/refs.sh > jobs/refs.log 2>&1
#
# hf          HF transformers eager (the baseline)
# compile     HF static cache + torch.compile(mode="reduce-overhead"): CUDA graphs + Inductor's fused kernels
# graph       our static decode loop as one CUDA graph, HF's own kernels: CUDA graphs only, no custom kernels
# ours        full stack: BF16, INT8 decode, INT8 everywhere, GPTQ INT4 (GPU preprocessing)
# vllm        vLLM (CUDA graphs on), own venv;  vllm_eager: enforce_eager (no CUDA graphs)
# llama       llama.cpp via llama-server: BF16, Q8_0, Q4_0, Q4_K_M (setup: scripts/jetson/setup_refs.sh)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH="$PWD/.venv-ref/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1 \
       PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error
T="${TAG:-jetson_refs}"
G="env START_C=${START_C:-60} MAX_C=${MAX_C:-85} bash scripts/jetson/thermal_guard.sh"
GRID="--workloads text,img_small,img_fhd --gen-lens 1,128"
B=".venv-ref/bin/python benchmarks/bench.py $GRID --batch-sizes 1 --warmup 2 --repeats 5 --no-phases --idle-seconds 3"
for s in ${STEPS:-hf compile graph ours vllm vllm_eager llama}; do
    echo "== $s $(date +%T) $(nvpmodel -q 2>/dev/null | head -1)"
    case $s in
        hf)         $G $B --variants baseline --tag "${T}_hf" ;;
        compile)    $G $B --variants compile_static --tag "${T}_compile" ;;
        graph)      $G $B --variants cudagraph --tag "${T}_graph" ;;
        ours)       $G $B --variants fused_gemv_pf_vfused,fused_w8_pf_vfused,fused_w8all_pf_vfused,fused_w4gptq_pf_vfused \
                        --preprocess gpu --tag "${T}_ours" ;;
        vllm)       $G .venv-vllm/bin/python benchmarks/ref_vllm.py $GRID --warmup 2 --repeats 5 --tag "${T}_vllm" ;;
        vllm_eager) $G .venv-vllm/bin/python benchmarks/ref_vllm.py $GRID --warmup 2 --repeats 5 --eager --tag "${T}_vllm_eager" ;;
        llama)      $G .venv-ref/bin/python benchmarks/ref_llamacpp_server.py --quants BF16,Q8_0,Q4_0,Q4_K_M \
                        --workloads text,img_small,img_fhd --gen-lens 1,128 --tag "${T}_llamacpp" ;;
        *)          echo "unknown step $s" ;;
    esac
    echo "== $s rc=$? $(date +%T)"
done
for d in results/raw/*_"${T}"_{hf,compile,graph,ours}/; do [[ -d "$d" ]] && .venv-ref/bin/python benchmarks/summarize.py "$d" > /dev/null; done
echo REFS_DONE
