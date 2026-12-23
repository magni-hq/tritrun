#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp frag.cu warp.cu sources.sha256 "$tmp"
for variant in four one lut packed stock combo; do
    patch -s -o - frag.cu < "$variant.patch" > "$tmp/$variant.cu"
done
(cd "$tmp" && sha256sum -c sources.sha256)
