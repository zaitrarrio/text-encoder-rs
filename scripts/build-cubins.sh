#!/bin/sh
# AOT-compile crates/encoder-cuda/kernels/kernels.cu to per-SM cubins.
# Usage: scripts/build-cubins.sh [out-dir] [sm ...]
#   default out-dir: /usr/local/share/text-encoder/kernels
#   default SMs: 80 86 89 90 120 (A100, 3090/A10, L4/4090, H100, RTX PRO 6000)
# Flags mirror the runtime NVRTC CompileOptions in cuda.rs: no fast-math,
# ftz off, precise div/sqrt, fmad on — AOT and JIT kernels must agree.
# Needs nvcc (CUDA 13.4 devel image in Docker; any local toolkit works).
set -eu
OUT="${1:-/usr/local/share/text-encoder/kernels}"
if [ $# -gt 0 ]; then shift; fi
SMS="${*:-80 86 89 90 120}"
SRC="$(dirname "$0")/../crates/encoder-cuda/kernels/kernels.cu"
mkdir -p "$OUT"
for sm in $SMS; do
  echo "nvcc sm_$sm -> $OUT/sm$sm.cubin"
  nvcc -O3 -std=c++17 -cubin -arch="sm_$sm" \
    -ftz=false -prec-div=true -prec-sqrt=true -fmad=true \
    -o "$OUT/sm$sm.cubin" "$SRC"
done
