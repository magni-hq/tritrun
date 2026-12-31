#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
for key in "${!TR_@}" "${!TRITRUN_@}"; do unset "$key"; done
export TR_KV8=0 OPENBLAS_NUM_THREADS=1 BONSAI_MODE=${2:-tiles}
case "$BONSAI_MODE" in
  stock) ;;
  exact|paired|quad|tiles) export TR_BATCH_EXACT=1 ;;
  *) echo "unknown mode" >&2; exit 2 ;;
esac
if [[ $BONSAI_MODE == tiles ]]; then
    for width in 128 256; do
        for shape in 136_5120_6_0_0 40_14336_2_0_1 40_16384_2_0_1 40_34816_1_17408_1 48_5120_6_0_0; do
            export "TR_TILE_${width}_${shape}=324"
        done
    done
    export TR_TILE_128_40_34816_1_17408_1=328
    export TR_TILE_256_40_16384_2_0_1=328
fi
case "${1:-serve}" in
  setup)
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip check
    bash build.sh
    bash model.sh ;;
  test) exec .venv/bin/python -B -m unittest discover ;;
  serve) bash model.sh; exec .venv/bin/python -Bs serve.py ;;
  parity) bash model.sh >&2; exec .venv/bin/python -Bs -m bench.pair_equal bonsai.gguf 8 --quad --ctx 4096 --slots 128 ;;
  accept) exec .venv/bin/python -Bs acceptance.py "${EVIDENCE:?set EVIDENCE to a new directory}" ;;
  smoke) exec .venv/bin/python -Bs smoke.py ;;
  *) echo 'usage: bash run.sh setup|test|serve|smoke|parity|accept' >&2; exit 2 ;;
esac
