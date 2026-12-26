#!/usr/bin/env bash
set -euo pipefail
set +x
cd "$(dirname "$0")/.."
umask 077
mode=${1:-doctor}
shift || true
if [[ "$mode" == setup ]]; then
  command -v uv
  command -v nvidia-smi || { echo "CUDA host required. Missing nvidia-smi" >&2; exit 1; }
  nvidia-smi
  tesseract --list-langs | grep -x eng
  if [[ ! -f uv.lock ]]; then uv lock --python 3.11; fi
  uv sync --python 3.11 --frozen --extra dev --extra gpu --extra benchmark
  exit
fi
if [[ ! -x .venv/bin/python ]]; then echo "Run scripts/gpu.sh setup on the CUDA host" >&2; exit 1; fi
source .venv/bin/activate
if [[ "$mode" == prepare ]]; then
  if [[ -z "${HF_TOKEN:-}" ]]; then
    read -rs -p "Read-only HF_TOKEN: " HF_TOKEN
    echo
    export HF_TOKEN
  fi
  exec python scripts/prepare_gpu.py "$@"
fi
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
desk doctor --profile gpu
case "$mode" in
 doctor) ;;
 smoke)
 python scripts/generate_demo.py
 desk ingest --collection demo --input data/synthetic
 desk read --collection demo --reader tesseract --resume
 desk index --collection demo --variant A
 python -m pytest -q -m gpu
 ;;
 demo)
 python -m circular_desk.worker gate
 desk read --collection demo --reader patram --resume
 desk index --collection demo --variant B,C
 desk ask --collection demo --variant C --question "What is the revised annual income ceiling?"
 ;;
 hybrid) desk index --collection demo --variant D ;;
 *) echo 'Expected setup, prepare, doctor, smoke, demo or hybrid' >&2;exit 2;;
esac
