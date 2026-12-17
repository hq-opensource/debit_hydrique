#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
# Build the model-ready dataset from the raw data in data/:
#   ffill -> SWOT quality filter -> Kalman filter (MLE) -> NeuralHydrology dataset
# Usage: bash preprocessing/prepare_data.sh [OUTPUT_DIR] [N_WORKERS]  (paths relative to the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."

RAW=data
OUT=${1:-processed_data}
WORKERS=${2:-8}
WORK="${OUT}_work"
export OMP_NUM_THREADS=1

case "${OUT}" in
    ""|"/"|"."|".."|"data"|"data/"|"preprocessing"|"models"|"results")
        echo "Refusing to overwrite OUTPUT_DIR='${OUT}'" >&2; exit 1 ;;
esac
rm -rf "${WORK}" "${OUT}"
mkdir -p "${WORK}"

echo "=== 1/4 Gap-filling of the SWOT variables ==="
python preprocessing/ffill_dataset.py --input "${RAW}" --output "${WORK}/ffill"

echo "=== 2/4 Quality-aware SWOT outlier filter ==="
python preprocessing/dynamic_swot_filter.py --input "${WORK}/ffill" --output "${WORK}/filtered"

echo "=== 3/4 Kalman filter (pooled MLE variances) ==="
python preprocessing/kalman.py --input "${WORK}/filtered" --output "${WORK}/kalman" \
    --scope pooled --h-mode global --workers "${WORKERS}"

echo "=== 4/4 NeuralHydrology dataset ==="
python preprocessing/build_nh_dataset.py --input "${WORK}/kalman" --splits "${RAW}/splits" \
    --output "${OUT}"
cp "${WORK}/filtered/filtering_report.json" "${WORK}/kalman/params.csv" \
   "${WORK}/kalman/run_metadata.json" "${OUT}/"

rm -rf "${WORK}"
echo "Done -> ${OUT}"
