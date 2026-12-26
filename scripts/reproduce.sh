#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "${1:-smoke}" in
smoke)
./desk doctor --profile cpu
python3 scripts/generate_demo.py
./desk ingest --collection demo --input data/synthetic
./desk read --collection demo --reader tesseract --resume
./desk index --collection demo --variant A
run="smoke-$(date +%s)-$$"
./desk predict --collection demo --variant A --run "$run"
./desk score --run "$run"
./desk report --run "$run"
echo "artifacts/runs/$run"
python3 -m pytest -q -m 'not gpu'
ruff check .
;;
gpu) exec scripts/gpu.sh smoke;;
full) shift; exec scripts/public.sh "$@";;
*) exit 2;;
esac
