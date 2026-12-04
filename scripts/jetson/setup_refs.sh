#!/usr/bin/env bash
# Reference engines on the Jetson, next to the project (no sudo): llama.cpp (CUDA, sm_87) + the LiquidAI GGUFs, and
# vLLM in its own venv (it pins its own torch). Everything lands in ~/ext and ~/PAA_Project/.venv-vllm.
#
#   bash scripts/jetson/setup_refs.sh [llama|gguf|vllm]...      (default: all three)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXT="${EXT:-$ROOT/../ext}"
UV="$ROOT/.tools/uv"
MIRROR="https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple"
HF="https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main"
VLLM_VERSION="${VLLM_VERSION:-0.20.0}"
mkdir -p "$EXT/gguf"
export PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda UV_CACHE_DIR="$ROOT/.tools/uv-cache"

step_llama() {
    # cmake from PyPI (the board has no cmake and we have no sudo)
    [[ -x "$EXT/tools/bin/cmake" ]] || { "$UV" venv -q "$EXT/tools" --python 3.12 && "$UV" pip install -q -p "$EXT/tools" cmake ninja; }
    export PATH="$EXT/tools/bin:$PATH"
    [[ -d "$EXT/llama.cpp" ]] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp "$EXT/llama.cpp"
    git -C "$EXT/llama.cpp" log -1 --format='%h %cd' > "$EXT/llama.cpp/LLAMA_COMMIT.txt"
    cmake -S "$EXT/llama.cpp" -B "$EXT/llama.cpp/build" -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
        -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON > "$EXT/llama_configure.log" 2>&1
    # few jobs: the board has no fan and nvcc on 8 cores heats it as much as a benchmark
    nice -n 10 cmake --build "$EXT/llama.cpp/build" -j "${JOBS:-4}" --target llama-bench llama-mtmd-cli llama-server 2>&1 | tail -2
    ls -la "$EXT"/llama.cpp/build/bin/llama-{bench,mtmd-cli,server}
}

step_gguf() {
    for f in LFM2.5-VL-1.6B-BF16.gguf LFM2.5-VL-1.6B-Q8_0.gguf LFM2.5-VL-1.6B-Q4_0.gguf LFM2.5-VL-1.6B-Q4_K_M.gguf \
             mmproj-LFM2.5-VL-1.6b-BF16.gguf; do
        if [[ ! -s "$EXT/gguf/$f" ]]; then
            curl -sSfL --retry 3 -o "$EXT/gguf/$f.part" "$HF/$f" && mv -f "$EXT/gguf/$f.part" "$EXT/gguf/$f"
        fi
    done
    ls -la "$EXT/gguf"
}

step_vllm() {
    # own venv: vLLM's aarch64/cu130 wheel from the Jetson AI Lab mirror brings the torch build it was made for
    [[ -x "$ROOT/.venv-vllm/bin/python" ]] || "$UV" venv -q "$ROOT/.venv-vllm" --python 3.12
    "$UV" pip install -q -p "$ROOT/.venv-vllm" --index-url "$MIRROR" --extra-index-url https://pypi.org/simple \
        --index-strategy unsafe-best-match "vllm==$VLLM_VERSION" pynvml pillow
    # the mirror's vLLM 0.20 wheel declares no torch version but is built against torch 2.10 (its _C.abi3.so needs
    # c10::MessageLogger(const char*, int, int, bool) and the at::Tag overload of torch::Library::_def): the resolver
    # picks torch 2.15 from PyPI otherwise, and the import fails with an undefined symbol
    "$UV" pip install -q -p "$ROOT/.venv-vllm" --no-deps --reinstall-package torch --reinstall-package triton \
        --index-url https://download.pytorch.org/whl/cu130 "torch==2.10.0+cu130" "triton==3.5.1"
    "$ROOT/.venv-vllm/bin/python" -c "import torch, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
}

for s in "${@:-llama gguf vllm}"; do for t in $s; do "step_$t"; done; done
