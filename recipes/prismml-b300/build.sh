#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d ./build.XXXXXX)
trap 'rm -f "$tmp/engine.so" "$tmp/nucleus.so"; rmdir "$tmp"' EXIT
cc=("${NVCC:-nvcc}" -O3 -std=c++17 -shared -Xcompiler -fPIC -gencode arch=compute_100,code=sm_100)
"${cc[@]}" --use_fast_math -DTR_PAIR_PREFILL -DTR_QUAD_PREFILL src/engine.cu -o "$tmp/engine.so"
"${cc[@]}" src/nucleus.cu -o "$tmp/nucleus.so"
mv "$tmp/engine.so" tritrun/libtritrun.so
mv "$tmp/nucleus.so" tritrun/nucleus.so
