#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/bin"

if nvcc -O3 -std=c++17 -arch=native \
    -Xcompiler "-O3 -march=native -fopenmp -fno-math-errno" \
    "$SCRIPT_DIR/src/main.cu" -o "$SCRIPT_DIR/bin/prism_align_gpu" 2>/dev/null; then
    exit 0
fi

nvcc -O3 -std=c++17 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120 \
    -Xcompiler "-O3 -fopenmp -fno-math-errno" \
    "$SCRIPT_DIR/src/main.cu" -o "$SCRIPT_DIR/bin/prism_align_gpu"
