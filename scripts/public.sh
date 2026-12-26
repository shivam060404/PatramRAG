#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
run=${1:?Provide a new run ID}
resume=()
if [[ ${2:-} == --resume ]]; then resume=(--resume); fi
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
desk doctor --profile gpu
python -m circular_desk.worker gate
desk prepare --dataset vidore-energy --config configs/evaluation.yaml
for reader in tesseract patram; do
  desk read --collection vidore-energy --reader "$reader" "${resume[@]}"
done
desk index --collection vidore-energy --variant A,B,C
desk predict --collection vidore-energy --variant A,B,C --run "$run"
desk score --run "$run"
desk report --run "$run"
