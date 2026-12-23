#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
patch -s -F0 -o "$tmp/padded.cu" ../../src/engine.cu < padded.patch
python3 probes.py "$tmp"
cp sources.sha256 "$tmp"
(cd "$tmp" && sha256sum -c sources.sha256)
if [ "${1:-}" = --compile ]; then
    for variant in padded b1 b2; do
        nvcc -O3 --use_fast_math -std=c++17 -arch=sm_100 -I../../src -cubin \
            "$tmp/$variant.cu" -o "$tmp/$variant.cubin" -Xptxas=-v
        cuobjdump --dump-sass "$tmp/$variant.cubin"
    done
fi
