#!/usr/bin/env bash
set -euo pipefail

# Edit these values directly before running the script.
# Format: "/absolute/path/to/config.yaml|experiment_name"
EXPERIMENTS=(
  "/home/zxl/zxl/ESAM-model/configs/cod-sam-vit-b-pvp-esam.yaml|pvp_esam"
  # "/home/zxl/zxl/ESAM-model/configs/cod-sam-vit-b-air-pv-esam.yaml|airpv_esam"
  # "/home/zxl/zxl/ESAM-model/configs/cod-sam-vit-b-pv01-esam.yaml|pv01_esam"
  # "/home/zxl/zxl/ESAM-model/configs/cod-sam-vit-b-pv03-esam.yaml|pv03_esam"
  # "/home/zxl/zxl/ESAM-model/configs/cod-sam-vit-b-pv08-esam.yaml|pv08_esam"
)
SEEDS=(42)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${REPO_ROOT}"

echo "Using seeds: ${SEEDS[*]}"

# Optional CLI override:
#   bash scripts/run_multi_seed.sh /path/to/config1.yaml exp1 /path/to/config2.yaml exp2 --seeds 3407 3408
if [ "$#" -gt 0 ]; then
  EXPERIMENTS=()
  while [ "$#" -gt 0 ]; do
    if [ "$1" = "--seeds" ]; then
      shift
      SEEDS=("$@")
      break
    fi
    if [ "$#" -lt 2 ]; then
      echo 'CLI override requires pairs: <config> <experiment_name>'
      exit 1
    fi
    EXPERIMENTS+=("$1|$2")
    shift 2
  done
fi

for experiment in "${EXPERIMENTS[@]}"; do
  IFS="|" read -r CONFIG BASE_NAME <<< "${experiment}"

  if [ -z "${CONFIG}" ] || [ -z "${BASE_NAME}" ]; then
    echo "Invalid experiment entry: ${experiment}"
    echo 'Each item must be in the format "/path/to/config.yaml|experiment_name"'
    exit 1
  fi

  echo "----------------------------------------"
  echo "Experiment: ${BASE_NAME}"
  echo "Config: ${CONFIG}"

  for seed in "${SEEDS[@]}"; do
    run_name="${BASE_NAME}_seed${seed}"
    echo "========================================"
    echo "Starting ${run_name}"
    echo "Config: ${CONFIG}"
    echo "Seed: ${seed}"
    "${PYTHON_BIN}" train.py --config "${CONFIG}" --name "${run_name}" --seed "${seed}"
  done
done
