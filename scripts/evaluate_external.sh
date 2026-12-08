#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${MODEL_PATH:?Set MODEL_PATH to calibrated_model.pt.}"
: "${DATA_PATH:?Set DATA_PATH to the aligned NACC pickle.}"
: "${CLINICAL_NAMES_CSV:?Set CLINICAL_NAMES_CSV to the 79-channel feature-name CSV.}"

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/nacc_external}"
DEVICE="${DEVICE:-cuda}"
mkdir -p "${OUTPUT_DIR}"

ARGS=(
  --nacc_pkl "${DATA_PATH}"
  --model_paths "${MODEL_PATH}"
  --summary_path "${OUTPUT_DIR}/nacc_external_summary.json"
  --d_clinical_base 79
  --batch_size "${BATCH_SIZE:-16}"
  --max_visits 10
  --device "${DEVICE}"
  --n_mc "${N_MC:-0}"
)
ARGS+=(--clinical_names_csv "${CLINICAL_NAMES_CSV}")
if [[ -n "${MMSE_STATS_JSON:-}" ]]; then
  ARGS+=(--mmse_stats_json "${MMSE_STATS_JSON}")
fi

exec "${PYTHON_BIN}" -u -m revisit_ad.external_validation "${ARGS[@]}"
