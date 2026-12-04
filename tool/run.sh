#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.fasta> <out.afa> [threads]" >&2
    exit 1
fi

IN_FASTA="$1"
OUT_AFA="$2"
THREADS="${3:-8}"

BIN="$SCRIPT_DIR/bin/prism_align_gpu"
if [ ! -x "$BIN" ]; then
    "$SCRIPT_DIR/build.sh" >&2
fi

OUT_DIR="$(dirname "$OUT_AFA")"
if [ -n "$OUT_DIR" ] && [ ! -d "$OUT_DIR" ]; then
    mkdir -p "$OUT_DIR"
fi

export OMP_NUM_THREADS="$THREADS"
export CUDA_MODULE_LOADING=LAZY
exec "$BIN" "$IN_FASTA" "$OUT_AFA" "$THREADS"
