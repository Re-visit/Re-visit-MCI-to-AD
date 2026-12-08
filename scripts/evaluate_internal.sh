#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${MODEL_PATH:?Set MODEL_PATH to calibrated_model.pt.}"
: "${DATA_PATH:?Set DATA_PATH to the ADNI split pickle.}"
: "${CLINICAL_NAMES_CSV:?Set CLINICAL_NAMES_CSV to the 79-channel feature-name CSV.}"

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/adni_eval}"
DEVICE="${DEVICE:-cuda}"

ARGS=(
  --model_path "${MODEL_PATH}"
  --data_path "${DATA_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --batch_size "${BATCH_SIZE:-16}"
  --max_visits 10
  --device "${DEVICE}"
  --n_mc "${N_MC:-0}"
)
ARGS+=(--clinical_names_csv "${CLINICAL_NAMES_CSV}")
if [[ -n "${MMSE_STATS_JSON:-}" ]]; then
  ARGS+=(--mmse_stats_json "${MMSE_STATS_JSON}")
fi

exec "${PYTHON_BIN}" -u -m revisit_ad.evaluation "${ARGS[@]}"
