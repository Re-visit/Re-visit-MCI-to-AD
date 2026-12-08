#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

: "${DATA_PATH:?Set DATA_PATH to the ADNI training pickle.}"
: "${CLINICAL_NAMES_CSV:?Set CLINICAL_NAMES_CSV to the 79-channel feature-name CSV.}"
: "${MMSE_STATS_JSON:?Set MMSE_STATS_JSON to the training preprocessing statistics JSON.}"

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/revisit_ad}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
SEED="${SEED:-42}"
SPLIT_SEED="${SPLIT_SEED:-42}"

mkdir -p "${OUTPUT_DIR}"

exec "${PYTHON_BIN}" -u -m revisit_ad.training \
  --data_path "${DATA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --d_mri_latent 512 \
  --d_clinical_latent 128 \
  --d_roi_latent 64 \
  --d_clinical 79 \
  --d_roi 20 \
  --d_hidden_ode 256 \
  --n_layers_ode 3 \
  --d_hidden_risk 128 \
  --d_hidden_tau 64 \
  --film_hidden 64 \
  --use_mmse_head \
  --lambda_mmse 0.3 \
  --mmse_target delta \
  --mmse_feature_index 3 \
  --mmse_stats_json "${MMSE_STATS_JSON}" \
  --mmse_feature_name MMSE \
  --mmse_huber_beta 1.0 \
  --mmse_lr_scale 0.5 \
  --stage3_survival_first_mmse \
  --epochs_mmse_head 50 \
  --mmse_head_patience 10 \
  --mmse_head_select_metric loss \
  --use_history_transformer \
  --history_transformer_dim 384 \
  --history_transformer_heads 6 \
  --history_transformer_layers 1 \
  --history_transformer_dropout 0.15 \
  --use_gated_history_ode_hazard \
  --history_ode_gate_init -2.5 \
  --use_last_clinical_context \
  --use_patient_adaptive_ode_gate \
  --adaptive_ode_gate_hidden 16 \
  --adaptive_ode_gate_min 0.02 \
  --adaptive_ode_gate_max 0.18 \
  --adaptive_ode_gate_reg_weight 0.03 \
  --adaptive_ode_gate_smooth_weight 0.01 \
  --hazard_grad_clip 1.0 \
  --mmse_grad_clip 1.0 \
  --rank_loss_weight 0.2 \
  --rank_temperature 0.1 \
  --rank_loss_warmup_epochs 5 \
  --stage3_unfreeze_temporal_dynamics \
  --stage3_temporal_lr_scale 0.05 \
  --stage3_temporal_warmup_epochs 5 \
  --lambda_impute 0.5 \
  --clinical_self_mask_prob 0.2 \
  --epochs_stage1 50 \
  --epochs_stage2 30 \
  --epochs_stage3 100 \
  --lr_stage1 1e-4 \
  --lr_stage2 5e-5 \
  --lr_stage3 1e-3 \
  --tau_nll_weight 0.1 \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --patience 15 \
  --max_visits 10 \
  --landmark_mode rolling \
  --prediction_horizon 60 \
  --rolling_risk_set mci \
  --clinical_feature_profile standard \
  --clinical_names_csv "${CLINICAL_NAMES_CSV}" \
  --n_mc 0 \
  --device "${DEVICE}" \
  --seed "${SEED}" \
  --split_seed "${SPLIT_SEED}"
