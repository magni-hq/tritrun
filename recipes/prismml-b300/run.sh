#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
for key in "${!TR_@}" "${!TRITRUN_@}"; do unset "$key"; done
export TR_KV8=0 TR_BATCH_EXACT=1 OPENBLAS_NUM_THREADS=1
case "${1:-serve}" in
  setup)
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip check
    bash build.sh
    bash model.sh ;;
  test) exec .venv/bin/python -B -m unittest discover ;;
  serve) bash model.sh; exec .venv/bin/python -Bs serve.py ;;
  parity) bash model.sh; exec .venv/bin/python -Bs -m bench.pair_equal bonsai.gguf 8 --quad ;;
  smoke) exec .venv/bin/python -Bs smoke.py ;;
  *) echo 'usage: bash run.sh setup|test|serve|smoke|parity' >&2; exit 2 ;;
esac
