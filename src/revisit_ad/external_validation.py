import argparse
import copy
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import evaluation as eval_lib
from .survival import (
    LandmarkTemporalSurvivalDataset,
    build_landmark_samples,
    collate_landmark_batch,
    collate_landmark_batch_trimmed,
    landmark_policy_from_config,
)

DEFAULT_RUNS = []


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value

try:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ModuleNotFoundError:                    
    accuracy_score = balanced_accuracy_score = confusion_matrix = None
    f1_score = precision_score = recall_score = roc_auc_score = None


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


TIME_BINS = [12, 24, 36, 48, 60]


def hazards_to_survival(hazards):
    hazards = np.asarray(hazards, dtype=np.float64)
    return np.cumprod(1.0 - np.clip(hazards, 1e-6, 1.0 - 1e-6), axis=1)


def binary_calibration_error(y_true, prob, n_bins=10):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    valid = np.isfinite(prob)
    y_true, prob = y_true[valid], prob[valid]
    if prob.size == 0:
        return float('nan'), float('nan')

    ece = 0.0
    mce = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (prob >= edges[i]) & (prob <= edges[i + 1])
        else:
            mask = (prob >= edges[i]) & (prob < edges[i + 1])
        if not mask.any():
            continue
        conf = float(prob[mask].mean())
        acc = float(y_true[mask].mean())
        gap = abs(acc - conf)
        ece += gap * float(mask.mean())
        mce = max(mce, gap)
    return float(ece), float(mce)


def compute_external_metrics(risks, times, events, survivals, time_bins, time_horizon=36.0):
    risks = np.asarray(risks, dtype=float).reshape(-1)
    times = np.asarray(times, dtype=float).reshape(-1)
    events = np.asarray(events).astype(int).reshape(-1)
    survivals = np.asarray(survivals, dtype=float)
    horizon = float(time_horizon)
    y_horizon = ((events > 0) & (times <= horizon)).astype(int)

    metrics = {
        'n_samples': int(len(risks)),
        'n_events': int(events.sum()),
        'event_rate': float(events.mean()) if len(events) else float('nan'),
        'c_index': float(eval_lib.concordance_index(times, -risks, events)),
        'auc_roc': float('nan'),
        'accuracy': float('nan'),
        'balanced_accuracy': float('nan'),
        'ece': float('nan'),
        'mce': float('nan'),
        'sensitivity': float('nan'),
        'specificity': float('nan'),
        'precision': float('nan'),
        'f1_score': float('nan'),
    }

    if roc_auc_score is not None and len(np.unique(y_horizon)) == 2:
        metrics['auc_roc'] = float(roc_auc_score(y_horizon, risks))
        pred = (risks >= np.median(risks)).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_horizon, pred, labels=[0, 1]).ravel()
        metrics.update({
            'accuracy': float(accuracy_score(y_horizon, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_horizon, pred)),
            'sensitivity': float(recall_score(y_horizon, pred, zero_division=0)),
            'specificity': float(tn / (tn + fp)) if (tn + fp) else float('nan'),
            'precision': float(precision_score(y_horizon, pred, zero_division=0)),
            'f1_score': float(f1_score(y_horizon, pred, zero_division=0)),
        })
        metrics['ece'], metrics['mce'] = binary_calibration_error(y_horizon, risks)

    try:
        idx = int(np.argmin(np.abs(np.asarray(time_bins, dtype=float) - horizon)))
        pred_surv = survivals[:, idx]
        metrics['brier_36m'] = float(np.mean((1.0 - y_horizon - pred_surv) ** 2))
    except Exception:
        metrics['brier_36m'] = float('nan')

    return metrics


def _sample_get(sample, key, default=None):
    if isinstance(sample, dict):
        return sample.get(key, default)
    return getattr(sample, key, default)


def _sample_visits(sample):
    return _sample_get(sample, 'visits', []) or []


def _raw_sample_id_candidates(sample):
    candidates = set()
    for key in ('patient_id', 'subject_id', 'ptid', 'rid', 'NACCID'):
        value = _sample_get(sample, key, None)
        if value is not None:
            candidates.add(str(value))
    visits = _sample_visits(sample)
    if visits:
        first_visit = visits[0]
        for key in ('patient_id', 'subject_id', 'ptid', 'rid', 'NACCID'):
            if isinstance(first_visit, dict):
                value = first_visit.get(key)
            else:
                value = getattr(first_visit, key, None)
            if value is not None:
                candidates.add(str(value))
    return {value for value in candidates if value and value != 'None'}


def filter_raw_samples_by_ids(samples, patient_ids):
    patient_ids = {str(value) for value in patient_ids}
    if not patient_ids:
        raise ValueError('NACC patient-ID cohort is empty.')
    filtered = []
    matched_ids = set()
    for sample in samples:
        matches = _raw_sample_id_candidates(sample) & patient_ids
        if matches:
            filtered.append(sample)
            matched_ids.update(matches)
    missing_count = len(patient_ids - matched_ids)
    logger.info(
        'Applied raw NACC patient-ID cohort: kept %d/%d samples from %d requested IDs',
        len(filtered),
        len(samples),
        len(patient_ids),
    )
    if missing_count > 0:
        logger.warning('Raw NACC patient-ID cohort had %d IDs not matched in the pkl', missing_count)
    if not filtered:
        raise ValueError('NACC patient-ID cohort filter kept 0 raw samples.')
    return filtered


def load_nacc_data(nacc_pkl, patient_ids=None):
    raw = eval_lib.load_pickle_compat(nacc_pkl)
    samples = raw.get('test', []) + raw.get('train', []) + raw.get('val', []) \
        if isinstance(raw, dict) else raw
    if patient_ids is not None:
        samples = filter_raw_samples_by_ids(samples, patient_ids)
    dicts = eval_lib.adapt_samples(samples)
    logger.info(
        'Loaded NACC: %d samples, events=%d',
        len(dicts),
        sum(d['event'] for d in dicts),
    )
    return dicts


def read_patient_ids(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'NACC patient ID cohort CSV not found: {path}')
    text = path.read_text(encoding='utf-8-sig').strip()
    if not text:
        return set()
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            has_header = csv.Sniffer().has_header(sample) if sample else False
        except csv.Error:
            has_header = False
        if has_header:
            rows = list(csv.DictReader(f))
            if not rows:
                return set()
            preferred = [
                'patient_id',
                'subject_id',
                'ptid',
                'rid',
                'NACCID',
                'id',
            ]
            column = next((c for c in preferred if c in rows[0]), None)
            if column is None:
                column = next(iter(rows[0].keys()))
            return {
                str(row.get(column, '')).strip()
                for row in rows
                if str(row.get(column, '')).strip()
            }
        return {
            line.split(',')[0].strip()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith('#')
        }


def _nacc_row_id_candidates(row):
    candidates = {
        str(row.get('patient_id', '')),
        str(row.get('subject_id', '')),
        str(row.get('ptid', '')),
        str(row.get('rid', '')),
    }
    visits = row.get('visits') or []
    if visits:
        first_visit = visits[0]
        for key in ('ptid', 'rid', 'NACCID'):
            value = first_visit.get(key)
            if value is not None:
                candidates.add(str(value))
    return {value for value in candidates if value and value != 'None'}


def filter_nacc_data_by_ids(nacc_data, patient_ids):
    patient_ids = {str(value) for value in patient_ids}
    if not patient_ids:
        raise ValueError('NACC patient-ID cohort is empty.')
    filtered = []
    matched_ids = set()
    for row in nacc_data:
        candidates = _nacc_row_id_candidates(row)
        matches = candidates & patient_ids
        if matches:
            filtered.append(row)
            matched_ids.update(matches)
    missing_count = len(patient_ids - matched_ids)
    logger.info(
        'Applied NACC patient-ID cohort: kept %d/%d samples from %d requested IDs',
        len(filtered),
        len(nacc_data),
        len(patient_ids),
    )
    if missing_count > 0:
        logger.warning('NACC patient-ID cohort had %d IDs not matched in the pkl', missing_count)
    if not filtered:
        raise ValueError('NACC patient-ID cohort filter kept 0 samples.')
    return filtered


def build_nacc_loader(nacc_data, config, args):
    cfg_d_clinical = config.get('d_clinical', None)
    d_clinical = int(cfg_d_clinical) if cfg_d_clinical is not None else 47
    dataset_d_clinical = d_clinical
    feat_idx = None

    if args.clinical_keep_csv:
        base_dim = args.d_clinical_base or int(config.get('d_clinical_base', d_clinical))
        feat_idx = eval_lib.load_feature_indices_from_csv(
            args.clinical_keep_csv,
            args.clinical_names_csv,
            base_dim,
        )
        d_clinical = len(feat_idx)
        dataset_d_clinical = base_dim
        if cfg_d_clinical is not None and int(cfg_d_clinical) != d_clinical:
            raise ValueError(
                f"Checkpoint config d_clinical={cfg_d_clinical}, but "
                f"--clinical_keep_csv selects {d_clinical} features."
            )
    elif config.get('clinical_feature_indices') is not None or config.get(
        'clinical_feature_profile'
    ) not in (None, 'all'):
        base_dim = int(config.get('d_clinical_base', d_clinical))
        feat_idx = eval_lib.feature_indices_from_config(config, base_dim)
        if feat_idx is None:
            raise ValueError('Checkpoint clinical feature profile resolved to no indices')
        d_clinical = len(feat_idx)
        dataset_d_clinical = base_dim
        if cfg_d_clinical is not None and int(cfg_d_clinical) != d_clinical:
            raise ValueError(
                f"Checkpoint config d_clinical={cfg_d_clinical}, but its stored "
                f"clinical feature selection contains {d_clinical} features."
            )
        logger.info(
            'NACC clinical selection restored from checkpoint: %s (%d/%d)',
            config.get('clinical_feature_profile') or 'stored_indices',
            d_clinical,
            base_dim,
        )
    elif args.d_clinical_base and d_clinical != args.d_clinical_base:
        raise ValueError(
            f"Checkpoint expects d_clinical={d_clinical}, but NACC base dimension is "
            f"{args.d_clinical_base}. Pass --clinical_keep_csv with the same feature "
            "selection used during training."
        )

    effective_max_visits = int(config.get('max_visits', args.max_visits))
    landmark_policy = landmark_policy_from_config(config)
    landmark_audit = {}
    dataset_class = eval_lib.TemporalSurvivalDataset
    trim_batch_padding = bool(config.get('trim_batch_padding', False))
    collate_fn = (
        eval_lib.collate_temporal_batch_trimmed
        if trim_batch_padding else eval_lib.collate_temporal_batch
    )
    if landmark_policy['mode'] != 'none':
        nacc_data, landmark_audit = build_landmark_samples(
            nacc_data,
            max_visits=effective_max_visits,
            **landmark_policy,
        )
        if not nacc_data:
            raise RuntimeError(
                'NACC landmark evaluation produced an empty risk set; check '
                'the checkpoint landmark month and NACC visit availability.'
            )
        dataset_class = LandmarkTemporalSurvivalDataset
        collate_fn = (
            collate_landmark_batch_trimmed
            if trim_batch_padding else collate_landmark_batch
        )
        logger.info('NACC landmark policy: %s', landmark_policy)
        logger.info('NACC landmark audit: %s', landmark_audit)

    dataset = dataset_class(
        nacc_data,
        max_visits=effective_max_visits,
        min_visits=1,
        d_clinical=dataset_d_clinical,
        d_roi=config.get('d_roi', 20),
        feature_indices=feat_idx,
        time_bins=config.get('time_bins', TIME_BINS),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    return loader, d_clinical, dataset_d_clinical, landmark_audit


def load_model(model_dir, checkpoint, config, d_clinical, device):
    use_tau_uncertainty = config.get('use_tau_uncertainty', True)
    clinical_mask_kwargs = eval_lib.clinical_masks_from_config(config)
    model = eval_lib.ReVisitAD(
        d_mri_latent=config.get('d_mri_latent', 512),
        d_clinical_latent=config.get('d_clinical_latent', 128),
        d_roi_latent=config.get('d_roi_latent', 64),
        d_clinical=d_clinical,
        d_roi=config.get('d_roi', 20),
        d_hidden_ode=config.get('d_hidden_ode', 256),
        n_layers_ode=config.get('n_layers_ode', 3),
        d_hidden_risk=config.get('d_hidden_risk', 128),
        d_hidden_tau=config.get('d_hidden_tau', 64),
        time_bins=config.get('time_bins', TIME_BINS),
        use_film=config.get('use_film', True),
        film_hidden=config.get('film_hidden', 64),
        clinical_self_mask_prob=config.get('clinical_self_mask_prob', 0.25),
        use_tau_uncertainty=use_tau_uncertainty,
        use_mmse_head=config.get('use_mmse_head', False),
        mmse_feature_index=config.get('mmse_feature_index_model', -1),
        use_history_transformer=config.get('use_history_transformer', False),
        history_transformer_dim=config.get('history_transformer_dim', 256),
        history_transformer_heads=config.get('history_transformer_heads', 4),
        history_transformer_layers=config.get('history_transformer_layers', 1),
        history_transformer_dropout=config.get('history_transformer_dropout', 0.1),
        history_transformer_affects_tau=config.get('history_transformer_affects_tau', False),
        history_time_mode=config.get('history_time_mode', 'absolute'),
        history_pooling=config.get('history_pooling', 'mean'),
        history_residual_max=config.get('history_residual_max', 1.0),
        ode_start_from_raw_last=config.get('ode_start_from_raw_last', False),
        encode_valid_visits_only=config.get('encode_valid_visits_only', False),
        use_modality_availability_gating=config.get(
            'use_modality_availability_gating', False
        ),
        use_anchored_tau=config.get('use_anchored_tau', False),
        use_gated_history_ode_hazard=config.get('use_gated_history_ode_hazard', False),
        hazard_fusion_mode=config.get('hazard_fusion_mode', 'logit'),
        history_ode_gate_init=config.get('history_ode_gate_init', -2.5),
        use_last_clinical_context=config.get('use_last_clinical_context', False),
        hazard_heads_use_clinical_context=config.get(
            'hazard_heads_use_clinical_context', True
        ),
        use_patient_adaptive_ode_gate=config.get(
            'use_patient_adaptive_ode_gate', False
        ),
        adaptive_ode_gate_hidden=config.get('adaptive_ode_gate_hidden', 32),
        adaptive_ode_gate_min=config.get('adaptive_ode_gate_min', 0.02),
        adaptive_ode_gate_max=config.get('adaptive_ode_gate_max', 0.25),
        use_causal_cognitive_trends=config.get(
            'use_causal_cognitive_trends', False
        ),
        causal_cognitive_trend_indices=config.get(
            'causal_cognitive_trend_indices', []
        ),
        causal_cognitive_trend_hidden=config.get(
            'causal_cognitive_trend_hidden', 32
        ),
        use_per_bin_temperature=config.get('use_per_bin_temperature', False),
        strict_disable_mri_branch=config.get(
            'strict_disable_mri_branch', False
        ),
        strict_disable_roi_branch=config.get(
            'strict_disable_roi_branch', False
        ),
        strict_disable_clinical_branch=config.get(
            'strict_disable_clinical_branch', False
        ),
        **clinical_mask_kwargs,
    ).to(device)

    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    missing, unexpected, skipped = eval_lib.load_state_dict_flexible(model, state_dict)
    if skipped and any(key.startswith('mmse_head.') for key, _, _ in skipped):
        model.use_mmse_head = False
    model.eval()

    load_report = {
        'missing_keys': missing,
        'unexpected_keys': unexpected,
        'skipped_shape_mismatches': [
            {'key': key, 'checkpoint_shape': old, 'model_shape': new}
            for key, old, new in skipped
        ],
        'mmse_enabled_after_load': bool(getattr(model, 'use_mmse_head', False)),
    }
    return model, load_report


def _safe_filename(name):
    return ''.join(c if c.isalnum() or c in ('-', '_', '.') else '_' for c in str(name))[:160]


def _pack_survival_arrays(
    risks, hazards, events, times, source_patient_ids=None, landmark_times=None
):
    survivals = hazards_to_survival(hazards)
    arrays = {
        'risks': np.asarray(risks),
        'hazards': np.asarray(hazards),
        'survivals': survivals,
        'events': np.asarray(events),
        'times': np.asarray(times),
    }
    if source_patient_ids is not None:
        arrays['source_patient_ids'] = np.asarray(source_patient_ids)
    if landmark_times is not None:
        arrays['landmark_times'] = np.asarray(landmark_times, dtype=np.float32)
    return arrays


def evaluate_point_external(model, loader, device, time_bins, return_arrays=False):
    model.eval()
    hazards_all, events_all, times_all = [], [], []
    source_patient_ids, landmark_times = [], []
    total_batches = len(loader)
    logger.info('Point-risk inference started: %d batches', total_batches)
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            batch = eval_lib._batch_to_device(batch, device)
            outputs = model.forward_stage3(batch)
            hazards_all.append(outputs['hazard'].cpu().numpy())
            events_all.append(batch['event'].cpu().numpy())
            times_all.append(batch['event_time'].cpu().numpy())
            if 'source_patient_id' in batch:
                source_patient_ids.extend(str(value) for value in batch['source_patient_id'])
            if 'landmark_time' in batch:
                landmark_times.append(batch['landmark_time'].cpu().numpy())
            logger.info('Point-risk inference progress: %d/%d batches', batch_idx, total_batches)

    hazards = np.concatenate(hazards_all)
    events = np.concatenate(events_all)
    times = np.concatenate(times_all)
    survivals = hazards_to_survival(hazards)
    risks = 1.0 - survivals[:, -1]
    metrics = compute_external_metrics(risks, times, events, survivals, time_bins)
    if return_arrays:
        return metrics, _pack_survival_arrays(
            risks, hazards, events, times,
            source_patient_ids=(source_patient_ids or None),
            landmark_times=(np.concatenate(landmark_times) if landmark_times else None),
        )
    return metrics


def evaluate_mc_external(model, loader, device, time_bins, n_mc, return_arrays=False):
    model.eval()
    hazards_all, hazard_stds_all = [], []
    events_all, times_all = [], []
    conv_times_all, rmsts_all, confidences_all = [], [], []
    source_patient_ids, landmark_times = [], []
    total_batches = len(loader)
    logger.info('Monte Carlo inference started: %d batches, n_mc=%d', total_batches, n_mc)
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            batch = eval_lib._batch_to_device(batch, device)
            outputs = model.forward_stage3_mc(batch, n_mc=n_mc)
            hazards_all.append(outputs['hazard_mean'].cpu().numpy())
            hazard_stds_all.append(outputs['hazard_std'].cpu().numpy())
            confidences_all.append(outputs['confidence'].cpu().numpy())
            events_all.append(batch['event'].cpu().numpy())
            times_all.append(batch['event_time'].cpu().numpy())
            conv_times_all.append(outputs['conversion_time'].cpu().numpy())
            rmsts_all.append(outputs['rmst'].cpu().numpy())
            if 'source_patient_id' in batch:
                source_patient_ids.extend(str(value) for value in batch['source_patient_id'])
            if 'landmark_time' in batch:
                landmark_times.append(batch['landmark_time'].cpu().numpy())
            logger.info(
                'Monte Carlo inference progress: %d/%d batches',
                batch_idx,
                total_batches,
            )

    hazards = np.concatenate(hazards_all)
    hazard_stds = np.concatenate(hazard_stds_all)
    confidences = np.concatenate(confidences_all)
    events = np.concatenate(events_all)
    times = np.concatenate(times_all)
    conv_times = np.concatenate(conv_times_all)
    rmsts = np.concatenate(rmsts_all)

    survivals = hazards_to_survival(hazards)
    risks = 1.0 - survivals[:, -1]
    metrics = compute_external_metrics(risks, times, events, survivals, time_bins)
    metrics.update({
        'hazard_std_mean': float(hazard_stds.mean()),
        'hazard_std_max': float(hazard_stds.max()),
        'confidence_mean': float(confidences.mean()),
        'conversion_time_mean': float(conv_times.mean()),
        'conversion_time_median': float(np.median(conv_times)),
        'rmst_mean': float(rmsts.mean()),
        'rmst_median': float(np.median(rmsts)),
    })
    for k, t in enumerate(time_bins):
        metrics[f'hazard_std_t{t}'] = float(hazard_stds[:, k].mean())
        metrics[f'confidence_t{t}'] = float(confidences[:, k].mean())

    event_mask = events > 0
    if event_mask.any():
        metrics['conv_time_event_mean'] = float(conv_times[event_mask].mean())
        metrics['conv_time_event_median'] = float(np.median(conv_times[event_mask]))
        metrics['rmst_event_mean'] = float(rmsts[event_mask].mean())
    if (~event_mask).any():
        metrics['conv_time_censor_mean'] = float(conv_times[~event_mask].mean())
        metrics['conv_time_censor_median'] = float(np.median(conv_times[~event_mask]))
        metrics['rmst_censor_mean'] = float(rmsts[~event_mask].mean())

    if return_arrays:
        extras = {
            'hazards': hazards,
            'survivals': survivals,
            'risks': risks,
            'events': events,
            'times': times,
            'hazard_stds': hazard_stds,
            'confidences': confidences,
            'conv_times': conv_times,
            'rmsts': rmsts,
        }
        if source_patient_ids:
            extras['source_patient_ids'] = np.asarray(source_patient_ids)
        if landmark_times:
            extras['landmark_times'] = np.concatenate(landmark_times).astype(np.float32)
        return metrics, extras
    return metrics


def extract_key_metrics(result):
    point = result.get('nacc_point', {}) or {}
    mc = result.get('nacc_mc', {}) or {}
    mmse = result.get('nacc_mmse', {}) or {}
    return {
        'name': result.get('name'),
        'status': result.get('status'),
        'checkpoint': result.get('checkpoint'),
        'temperature': result.get('temperature'),
        'sigma_base': result.get('sigma_base'),
        'nacc_cindex_point': point.get('c_index'),
        'nacc_cindex_mc': mc.get('c_index'),
        'nacc_auc_point': point.get('auc_roc'),
        'nacc_auc_mc': mc.get('auc_roc'),
        'nacc_ece_point': point.get('ece'),
        'nacc_ece_mc': mc.get('ece'),
        'nacc_brier36_point': point.get('brier_36m'),
        'nacc_hazard_std_mc': mc.get('hazard_std_mean'),
        'mmse_target': mmse.get('mmse_target'),
        'nacc_mmse_mae': mmse.get('mmse_mae'),
        'nacc_mmse_rmse': mmse.get('mmse_rmse'),
        'nacc_mmse_points': mmse.get('mmse_observed_points'),
        'nacc_mmse_score_from_delta_mae': mmse.get('mmse_score_from_delta_mae'),
        'nacc_mmse_score_from_delta_rmse': mmse.get('mmse_score_from_delta_rmse'),
        'nacc_mmse_score_from_delta_points': mmse.get('mmse_score_from_delta_points'),
        'nacc_mmse_raw_mae': mmse.get('mmse_raw_mae'),
        'nacc_mmse_raw_rmse': mmse.get('mmse_raw_rmse'),
        'nacc_mmse_score_from_delta_raw_mae': mmse.get('mmse_score_from_delta_raw_mae'),
        'nacc_mmse_score_from_delta_raw_rmse': mmse.get('mmse_score_from_delta_raw_rmse'),
    }


def evaluate_one(name, model_dir, nacc_data, args):
    model_dir = Path(model_dir)
    explicit_checkpoint = model_dir if model_dir.is_file() else None
    artifact_dir = model_dir.parent if explicit_checkpoint is not None else model_dir
    logger.info('=' * 80)
    logger.info('NACC external: %s', name)
    logger.info('Checkpoint source: %s', model_dir)

    try:
        model_path = (
            explicit_checkpoint
            if explicit_checkpoint is not None
            else eval_lib.find_best_checkpoint(artifact_dir)
        )
        checkpoint = torch.load(model_path, map_location=args.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            config = checkpoint.get('config', {})
        else:
            config = {}
        if not config:
            config_path = artifact_dir / 'config.json'
            if config_path.exists():
                with config_path.open() as f:
                    config = json.load(f)

        time_bins = config.get('time_bins', TIME_BINS)
        eval_nacc_data = copy.deepcopy(nacc_data)
        sidecar_stats = None
        if args.nacc_clinical_sidecar_dir or args.nacc_clinical_sidecar_csv:
            base_feature_names = eval_lib.infer_clinical_feature_names(
                eval_nacc_data,
                args=args,
                config=config,
            )
            transformer = eval_lib.ClinicalSidecarTransformer(
                base_feature_names,
                sidecar_dir=args.nacc_clinical_sidecar_dir,
                sidecar_csv=args.nacc_clinical_sidecar_csv,
                mapping_output_csv=None,
            ).load()
            sidecar_stats = transformer.transform_splits(eval_nacc_data)
            logger.info('NACC clinical sidecar applied: %s', sidecar_stats)

        loader, d_clinical, dataset_d_clinical, landmark_audit = build_nacc_loader(
            eval_nacc_data, config, args
        )
        model, load_report = load_model(artifact_dir, checkpoint, config, d_clinical, args.device)

        point, point_arrays = evaluate_point_external(
            model, loader, args.device, time_bins, return_arrays=True
        )
        mmse_target = config.get('mmse_target', 'score')
        mmse = eval_lib.evaluate_mmse(
            model,
            loader,
            args.device,
            mmse_target=mmse_target,
            mmse_normalizer=getattr(args, 'mmse_normalizer', None),
        )

        mc = None
        mc_arrays = None
        if config.get('use_tau_uncertainty', True) and args.n_mc > 0:
            mc, mc_arrays = evaluate_mc_external(
                model, loader, args.device, time_bins, args.n_mc, return_arrays=True
            )

        sigma_base = None
        if config.get('use_tau_uncertainty', True):
            sigma_base = eval_lib.get_sigma_base_value(model)

        survival_npz = None
        mmse_npz = None
        if not args.stdout_only:
            prediction_dir = Path(args.summary_path).parent / 'nacc_external_predictions' / _safe_filename(name)
            prediction_dir.mkdir(parents=True, exist_ok=True)
            survival_arrays = {}
            for key, value in point_arrays.items():
                survival_arrays[f'test_point_{key}'] = value
            if mc_arrays is not None:
                for key, value in mc_arrays.items():
                    survival_arrays[f'test_mc_{key}'] = value
            survival_npz = prediction_dir / 'survival_predictions.npz'
            np.savez_compressed(survival_npz, **survival_arrays)

            mmse_arrays = eval_lib.collect_mmse_predictions(
                model,
                loader,
                args.device,
                mmse_normalizer=getattr(args, 'mmse_normalizer', None),
            )
            if mmse_arrays:
                mmse_npz = prediction_dir / 'mmse_predictions.npz'
                np.savez_compressed(
                    mmse_npz,
                    **{f'test_{key}': value for key, value in mmse_arrays.items()},
                )

        result = {
            'name': name,
            'status': 'ok',
            'output_dir': str(artifact_dir),
            'checkpoint': str(model_path),
            'temperature': (
                model.temperature_values()
                if hasattr(model, 'temperature_values')
                else float(model.temperature.item())
            ),
            'sigma_base': sigma_base,
            'd_clinical': d_clinical,
            'd_clinical_base': dataset_d_clinical,
            'config': config,
            'load_report': load_report,
            'nacc_clinical_sidecar_stats': sidecar_stats,
            'temporal_input_policy': config.get('temporal_input_policy'),
            'landmark_evaluation_audit': landmark_audit,
            'history_ode_gate_weights': (
                torch.sigmoid(
                    model.history_ode_gate_logits.detach()
                ).cpu().tolist()
                if getattr(model, 'use_gated_history_ode_hazard', False)
                else None
            ),
            'nacc_point': point,
            'nacc_mc': mc,
            'nacc_mmse': mmse,
            'test_point': point,
            'test_mc': mc,
            'test_mmse': mmse,
            'mmse_target': mmse_target,
            'survival_predictions_npz': str(survival_npz) if survival_npz else None,
            'mmse_predictions_npz': str(mmse_npz) if mmse_npz else None,
        }
        result['key_metrics'] = extract_key_metrics(result)
        if not args.stdout_only:
            with (prediction_dir / 'evaluation_results.json').open('w', encoding='utf-8') as f:
                json.dump(to_jsonable(result), f, indent=2)
        raw_score_mae = None
        if mmse:
            raw_score_mae = mmse.get('mmse_score_from_delta_raw_mae')
            if raw_score_mae is None:
                raw_score_mae = mmse.get('mmse_raw_mae')
        logger.info(
            '%s: NACC C=%.4f, MC C=%s, AUC=%.4f, MMSE=%s, scoreMMSE=%s, rawScoreMMSE=%s',
            name,
            point.get('c_index', float('nan')),
            f"{mc.get('c_index'):.4f}" if mc else 'N/A',
            point.get('auc_roc', float('nan')),
            f"{mmse.get('mmse_mae'):.4f}" if mmse else 'N/A',
            f"{mmse.get('mmse_score_from_delta_mae'):.4f}"
            if mmse and mmse.get('mmse_score_from_delta_mae') is not None else 'N/A',
            f"{raw_score_mae:.4f}" if raw_score_mae is not None else 'N/A',
        )
        if point.get('direct_history_cindex') is not None:
            logger.info(
                '%s branch audit: direct-history C=%.4f, ODE-only C=%.4f, gated C=%.4f',
                name,
                point['direct_history_cindex'],
                point['ode_path_cindex'],
                point.get('c_index', float('nan')),
            )
        return result
    except Exception as exc:
        logger.exception('Failed NACC external evaluation for %s', name)
        result = {
            'name': name,
            'status': 'failed',
            'output_dir': str(artifact_dir),
            'error': repr(exc),
        }
        result['key_metrics'] = extract_key_metrics(result)
        return result


def resolve_model_dirs(args):
    if args.model_paths:
        return [(Path(p).stem, Path(p)) for p in args.model_paths]
    if args.model_dirs:
        return [(Path(p).name, Path(p)) for p in args.model_dirs]
    base_dir = Path(args.base_dir)
    return [(name, base_dir / name) for name in DEFAULT_RUNS]


def print_summary_table(key_metrics):
    logger.info('\nNACC External Summary')
    logger.info('-' * 150)
    logger.info(
        '%-78s %8s %8s %8s %8s %8s %8s %10s %10s',
        'model',
        'C',
        'MC-C',
        'AUC',
        'ECE',
        'target',
        'MMSE',
        'scoreMMSE',
        'rawScore',
    )
    logger.info('-' * 150)
    for row in key_metrics:
        raw_score = row.get('nacc_mmse_score_from_delta_raw_mae')
        if raw_score is None:
            raw_score = row.get('nacc_mmse_raw_mae')
        logger.info(
            '%-78s %8s %8s %8s %8s %8s %8s %10s %10s',
            (row.get('name') or '')[:78],
            f"{row['nacc_cindex_point']:.4f}" if row.get('nacc_cindex_point') is not None else 'N/A',
            f"{row['nacc_cindex_mc']:.4f}" if row.get('nacc_cindex_mc') is not None else 'N/A',
            f"{row['nacc_auc_point']:.4f}" if row.get('nacc_auc_point') is not None else 'N/A',
            f"{row['nacc_ece_point']:.4f}" if row.get('nacc_ece_point') is not None else 'N/A',
            row.get('mmse_target') or 'N/A',
            f"{row['nacc_mmse_mae']:.4f}" if row.get('nacc_mmse_mae') is not None else 'N/A',
            f"{row['nacc_mmse_score_from_delta_mae']:.4f}" if row.get('nacc_mmse_score_from_delta_mae') is not None else 'N/A',
            f"{raw_score:.4f}" if raw_score is not None else 'N/A',
        )
    logger.info('-' * 150)


def main():
    parser = argparse.ArgumentParser(description='ReVisit-AD NACC external evaluation')
    parser.add_argument('--nacc_pkl', type=str, required=True)
    parser.add_argument(
        '--nacc_patient_ids_csv',
        type=str,
        default='',
        help='Optional patient-ID CSV/text cohort. The original NACC pkl is loaded, then filtered in memory.',
    )
    parser.add_argument('--base_dir', type=str, default='.')
    parser.add_argument(
        '--model_paths',
        nargs='*',
        default=None,
        help='Exact checkpoint path(s); preferred for reproducible evaluation.',
    )
    parser.add_argument('--model_dirs', nargs='*', default=None)
    parser.add_argument('--summary_path', type=str,
                        default='./outputs/nacc_external_summary.json')
    parser.add_argument(
        '--stdout_only',
        action='store_true',
        help='Print metrics only; do not write summary JSON or prediction files.',
    )
    parser.add_argument('--clinical_keep_csv', type=str, default='')
    parser.add_argument('--clinical_names_csv', type=str, required=True)
    parser.add_argument('--d_clinical_base', type=int, default=79)
    parser.add_argument('--nacc_clinical_sidecar_dir', type=str, default='',
                        help='NACC external sidecar directory. Only use a NACC-matched directory; '
                             'do not pass the ADNI sidecar here.')
    parser.add_argument('--nacc_clinical_sidecar_csv', type=str, default='',
                        help='Optional NACC external wide-table sidecar CSV with PTID/VISCODE or EXAMDATE keys.')
    parser.add_argument('--mmse_stats_json', type=str, default='',
                        help='Preprocess stats JSON used to invert z-scored MMSE to raw 0-30 points.')
    parser.add_argument('--mmse_feature_name', type=str, default='MMSE')
    parser.add_argument('--mmse_mean', type=float, default=None)
    parser.add_argument('--mmse_std', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_visits', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n_mc', type=int, default=20)
    args = parser.parse_args()

    args.device = args.device if torch.cuda.is_available() else 'cpu'
    args.mmse_normalizer = eval_lib.load_mmse_normalizer(
        args.mmse_stats_json,
        mean=args.mmse_mean,
        std=args.mmse_std,
        feature_name=args.mmse_feature_name,
    )
    nacc_pkl = Path(args.nacc_pkl)
    if not nacc_pkl.exists():
        raise FileNotFoundError(f'NACC pkl not found: {nacc_pkl}')

    logger.info('=' * 80)
    logger.info('ReVisit-AD — NACC external evaluation')
    logger.info('=' * 80)
    logger.info('NACC data: %s', nacc_pkl)
    if args.nacc_patient_ids_csv:
        logger.info('NACC patient-ID cohort: %s', args.nacc_patient_ids_csv)
    logger.info('Device: %s', args.device)
    if args.mmse_normalizer is not None:
        logger.info(
            'MMSE raw inverse: %s raw = z * %.6f + %.6f (%s)',
            args.mmse_normalizer.get('feature', 'MMSE'),
            args.mmse_normalizer['std'],
            args.mmse_normalizer['mean'],
            args.mmse_normalizer.get('source'),
        )

    patient_ids = read_patient_ids(args.nacc_patient_ids_csv) if args.nacc_patient_ids_csv else None
    nacc_data = load_nacc_data(nacc_pkl, patient_ids=patient_ids)
    runs = resolve_model_dirs(args)
    if not runs:
        parser.error('Provide at least one --model_paths or --model_dirs value.')

    results = []
    for name, model_dir in runs:
        results.append(evaluate_one(name, model_dir, nacc_data, args))

    key_metrics = [r['key_metrics'] for r in results]
    summary = {
        'eval_time': datetime.now().isoformat(),
        'nacc_pkl': str(nacc_pkl),
        'nacc_patient_ids_csv': args.nacc_patient_ids_csv or None,
        'nacc_n_samples_after_filter': len(nacc_data),
        'clinical_keep_csv': args.clinical_keep_csv or None,
        'clinical_names_csv': args.clinical_names_csv or None,
        'd_clinical_base': args.d_clinical_base,
        'nacc_clinical_sidecar_dir': args.nacc_clinical_sidecar_dir or None,
        'nacc_clinical_sidecar_csv': args.nacc_clinical_sidecar_csv or None,
        'mmse_normalizer': args.mmse_normalizer,
        'n_mc': args.n_mc,
        'key_metrics': key_metrics,
        'results': results,
    }

    print_summary_table(key_metrics)
    if args.stdout_only:
        logger.info('stdout_only=1: skipped writing summary JSON and prediction files.')
    else:
        summary_path = Path(args.summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open('w', encoding='utf-8') as f:
            json.dump(to_jsonable(summary), f, indent=2)
        logger.info('Wrote NACC external summary to %s', summary_path)


if __name__ == '__main__':
    main()
