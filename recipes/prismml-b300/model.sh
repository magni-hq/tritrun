#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha=929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe
verify() { printf '%s  %s\n' "$sha" "$1" | sha256sum -c -; }
if [[ -e bonsai.gguf ]]; then
    verify bonsai.gguf
    exit
fi
tmp=$(mktemp ./bonsai.part.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
curl -fL --retry 3 -o "$tmp" https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
verify "$tmp"
mv "$tmp" bonsai.gguf
