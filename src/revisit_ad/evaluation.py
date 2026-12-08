import sys

import torch
from torch.utils.data import DataLoader
import numpy as np
import pickle
import importlib
import argparse
import logging
import json
import csv
from pathlib import Path
from datetime import datetime

from .model import ReVisitAD
from .data import (
    TemporalSurvivalDataset,
    collate_temporal_batch,
    collate_temporal_batch_trimmed,
)
from .survival import (
    LandmarkTemporalSurvivalDataset,
    build_landmark_samples,
    collate_landmark_batch,
    collate_landmark_batch_trimmed,
    landmark_policy_from_config,
)
from .schema import (
    ClinicalSidecarTransformer,
    build_schema_info,
    make_clinical_input_film_mask,
    read_feature_names,
)
from .feature_profiles import feature_indices_from_config
from .metrics import (
    Surv,
    brier_score,
    concordance_index,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def clinical_masks_from_config(config: dict):
    schema = config.get('clinical_schema') or {}
    feature_names = schema.get('feature_names') or config.get('feature_names')
    if not feature_names:
        return {}
    info = build_schema_info(feature_names)
    return {
        'clinical_self_mask_allowed': info.self_mask_allowed,
        'clinical_impute_allowed': info.impute_allowed,
        'clinical_film_mask': make_clinical_input_film_mask(info.film_allowed),
    }


def infer_clinical_feature_names(data, args=None, config=None):
    config = config or {}
    if config.get('clinical_base_feature_names'):
        return [str(v) for v in config['clinical_base_feature_names']]
    if args is not None:
        names = read_feature_names(getattr(args, 'clinical_names_csv', ''))
        if names:
            return names
    sample = None
    if isinstance(data, dict):
        for key in ('train', 'val', 'test'):
            if data.get(key):
                sample = data[key][0]
                break
    elif data:
        sample = data[0]
    if sample is None:
        d_base = config.get('d_clinical_base') or config.get('d_clinical') or 0
        return [f'clinical_{i}' for i in range(int(d_base))]
    for attr in ('clinical_feature_names', 'clinical_extra_feature_names'):
        if hasattr(sample, attr):
            values = getattr(sample, attr)
            if values:
                return [str(v) for v in values]
        if isinstance(sample, dict) and sample.get(attr):
            return [str(v) for v in sample[attr]]
    visits = sample.visits if hasattr(sample, 'visits') else sample.get('visits', [])
    if visits:
        first_visit = visits[0]
        if isinstance(first_visit, dict) and first_visit.get('clinical_feature_names'):
            return [str(v) for v in first_visit['clinical_feature_names']]
    d_base = config.get('d_clinical_base') or config.get('d_clinical') or 0
    return [f'clinical_{i}' for i in range(int(d_base))]


def apply_clinical_sidecar_from_config(data_splits, base_feature_names, config):
    sidecar_dir = config.get('clinical_sidecar_dir')
    sidecar_csv = config.get('clinical_sidecar_csv')
    if not sidecar_dir and not sidecar_csv:
        return None
    transformer = ClinicalSidecarTransformer(
        base_feature_names,
        sidecar_dir=sidecar_dir,
        sidecar_csv=sidecar_csv,
        mapping_output_csv=None,
    ).load()
    return transformer.transform_splits(*data_splits)


def get_sigma_base_value(model):
    tau_network = getattr(model, 'tau_network', None)
    if not hasattr(tau_network, 'log_sigma_base'):
        return None
    return float(tau_network.log_sigma_base.exp().item())


def install_numpy_pickle_compat():
                                                                
    try:
        importlib.import_module('numpy._core')
        return
    except ModuleNotFoundError:
        pass

    import numpy.core as np_core
    sys.modules.setdefault('numpy._core', np_core)
    for name in (
        'multiarray',
        'numeric',
        'umath',
        '_multiarray_umath',
        'fromnumeric',
        'arrayprint',
        'records',
        'defchararray',
        'shape_base',
        'function_base',
        'getlimits',
    ):
        try:
            mod = importlib.import_module(f'numpy.core.{name}')
        except ModuleNotFoundError:
            continue
        sys.modules.setdefault(f'numpy._core.{name}', mod)


class NumpyCompatUnpickler(pickle.Unpickler):
                                                                          

    def find_class(self, module, name):
        if module == 'numpy._core' or module.startswith('numpy._core.'):
            module = module.replace('numpy._core', 'numpy.core', 1)
        return super().find_class(module, name)


def load_pickle_compat(path):
    install_numpy_pickle_compat()
    with open(path, 'rb') as f:
        return NumpyCompatUnpickler(f).load()


import types
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class ODEImputationSample:
    subject_id: str
    ptid: str
    visits: List[Dict]
    event: int
    event_time: float
    clinical_full: np.ndarray
    clinical_mask: np.ndarray

for _mod_name in ('build_ode_dataset', 'data.load_from_csv', 'data.build_ode_dataset',
                  'precompute_nacc_mri_latent', 'precompute_mri_latents'):
    _stub = sys.modules.get(_mod_name) or types.ModuleType(_mod_name)
    _stub.ODEImputationSample = ODEImputationSample
    sys.modules[_mod_name] = _stub
sys.modules['__main__'].ODEImputationSample = ODEImputationSample


def adapt_samples(samples):
    result = []
    for s in samples:
        visits = s.visits if hasattr(s, 'visits') else s['visits']
        adapted_visits = []
        for i, v in enumerate(visits):
            av = {}
            for meta_key in (
                'viscode', 'examdate', 'rid', 'ptid',
                'diagnosis', 'diagnosis_raw', 'dx', 'DX', 'dx_bl', 'DX_bl',
                'current_diagnosis', 'clinical_diagnosis',
            ):
                if meta_key in v:
                    av[meta_key] = v[meta_key]
            if 'mri_data' in v and v['mri_data'] is not None:
                mri = np.array(v['mri_data'], dtype=np.float32)
                if mri.size > 0 and mri.ndim in (3, 4):
                    av['mri_data'] = mri.copy()
            if 'roi_features' in v:
                av['roi_features'] = np.array(v['roi_features'], dtype=np.float32).copy()
            for ckey in ('clinical_features', 'clinical_imputed', 'clinical', 'clinical_full'):
                if ckey in v:
                    c = np.array(v[ckey], dtype=np.float32)
                    av['clinical_features'] = np.nan_to_num(c, nan=0.0)
                    break
                                                                                      
            if 'clinical_mask' in v and v['clinical_mask'] is not None:
                av['clinical_mask'] = np.array(v['clinical_mask'], dtype=np.float32).copy()
            if 'mri_available' in v:
                av['mri_available'] = int(v['mri_available'])
            if 'roi_available' in v:
                av['roi_available'] = int(v['roi_available'])
            for tkey in ('time', 'visit_time', 'bl_months', 'time_bl', 'months_bl'):
                if tkey in v:
                    av['time'] = float(v[tkey])
                    break
            else:
                av['time'] = float(i * 6)
            adapted_visits.append(av)
        event = s.event if hasattr(s, 'event') else s.get('event', 0)
        event_time = s.event_time if hasattr(s, 'event_time') else s.get('event_time', 60.0)
        if hasattr(s, 'subject_id'):
            patient_id = s.subject_id
            subject_id = getattr(s, 'subject_id', None)
            ptid = getattr(s, 'ptid', None)
        else:
            patient_id = s.get(
                'patient_id', s.get('subject_id', s.get('ptid', str(id(s))))
            )
            subject_id = s.get('subject_id')
            ptid = s.get('ptid')
        result.append({
            'patient_id': patient_id,
            'subject_id': subject_id,
            'ptid': ptid,
            'visits': adapted_visits, 'event': event, 'event_time': event_time,
        })
    return result


def _batch_to_device(batch, device):
    return {
        k: [vi.to(device) if isinstance(vi, torch.Tensor) else vi for vi in v]
        if isinstance(v, list)
        else v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def load_state_dict_flexible(model, state_dict):
                                                                                 
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for key, value in state_dict.items():
        if key in model_state and getattr(value, 'shape', None) != model_state[key].shape:
            skipped.append((key, tuple(value.shape), tuple(model_state[key].shape)))
            continue
        filtered[key] = value
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    return missing, unexpected, skipped


def _read_csv_or_txt(path: Path):
    suffix = path.suffix.lower()
    if suffix in ('.csv', '.tsv'):
        sep = '\t' if suffix == '.tsv' else ','
        with path.open('r', encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f, delimiter=sep))
    lines = [
        line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines()
        if line.strip() and not line.strip().startswith('#')
    ]
    if lines and lines[0].lower() in {'feature', 'feature_name', 'name', 'index'}:
        header = lines[0].lower()
        return [{header: line} for line in lines[1:]]
    return [{'feature': line} for line in lines]


def _read_feature_names(path: str):
    if not path:
        return None
    rows = _read_csv_or_txt(Path(path))
    if not rows:
        return []
    preferred_cols = ('feature', 'feature_name', 'name', 'clinical_name')
    col = next((c for c in preferred_cols if c in rows[0]), None)
    if col is None:
        values = list(rows[0].values())
        if len(values) == 1:
            col = next(iter(rows[0].keys()))
        else:
            raise ValueError(f"Cannot infer feature-name column from {path}: {list(rows[0].keys())}")
    return [str(row[col]).strip() for row in rows if str(row.get(col, '')).strip()]


def load_feature_indices_from_csv(keep_csv: str, names_csv: str, base_dim: int):
    if not keep_csv:
        return None

    keep_path = Path(keep_csv)
    if not keep_path.exists():
        raise FileNotFoundError(f"--clinical_keep_csv not found: {keep_path}")
    if base_dim <= 0:
        raise ValueError("--d_clinical_base must be set when using --clinical_keep_csv")

    rows = _read_csv_or_txt(keep_path)
    if not rows:
        raise ValueError(f"No rows found in --clinical_keep_csv: {keep_path}")

    indices = []
    unknown = []
    first = rows[0]
    if 'index' in first:
        for row in rows:
            raw = str(row.get('index', '')).strip()
            if not raw:
                continue
            idx = int(raw)
            if 0 <= idx < base_dim:
                indices.append(idx)
            else:
                unknown.append(raw)
    else:
        name_col = next((c for c in ('feature', 'feature_name', 'name', 'clinical_name') if c in first), None)
        if name_col is None:
            raise ValueError(
                f"--clinical_keep_csv must contain 'index' or feature-name column; got {list(first.keys())}"
            )
        feature_names = _read_feature_names(names_csv)
        if feature_names is None:
            raise ValueError("--clinical_names_csv is required when --clinical_keep_csv uses feature names")
        if len(feature_names) < base_dim:
            logger.warning("Feature-name file has %d names, but --d_clinical_base=%d",
                           len(feature_names), base_dim)
        name_to_idx = {name: i for i, name in enumerate(feature_names)}
        for row in rows:
            name = str(row.get(name_col, '')).strip()
            if not name:
                continue
            idx = name_to_idx.get(name)
            if idx is not None and idx < base_dim:
                indices.append(idx)
            else:
                unknown.append(name)

    indices = list(dict.fromkeys(indices))
    if not indices:
        raise ValueError(f"No valid feature indices found from {keep_path}")
    if unknown:
        logger.warning("Ignored %d unknown/out-of-range feature entries: %s%s",
                       len(unknown), unknown[:10], '...' if len(unknown) > 10 else '')

    logger.info("  Clinical keep CSV: %s", keep_path)
    logger.info("  Selected clinical features: %d/%d", len(indices), base_dim)
    return np.asarray(indices, dtype=np.int64)


def load_mmse_normalizer(stats_json: str = '', mean=None, std=None, feature_name: str = 'MMSE'):
                                                                   
    if (mean is None) != (std is None):
        raise ValueError('--mmse_mean and --mmse_std must be provided together')
    if mean is not None and std is not None:
        sigma = float(std)
        if sigma <= 0:
            raise ValueError('--mmse_std must be positive')
        return {
            'feature': feature_name,
            'mean': float(mean),
            'std': sigma,
            'source': 'cli',
        }

    if not stats_json:
        return None

    stats_path = Path(stats_json)
    if not stats_path.exists():
        raise FileNotFoundError(f'--mmse_stats_json not found: {stats_path}')
    with stats_path.open('r', encoding='utf-8') as f:
        payload = json.load(f)

    continuous = payload.get('stats', {}).get('continuous', {})
    entry = continuous.get(feature_name)
    if entry is None:
        lower_name = feature_name.lower()
        for name, candidate in continuous.items():
            if str(name).lower() == lower_name:
                entry = candidate
                feature_name = name
                break
    if entry is None:
        raise ValueError(f'Feature {feature_name!r} not found in stats.continuous: {stats_path}')

    mu = entry.get('train_mean_after_clip', entry.get('mean'))
    sigma = entry.get('train_std_after_clip', entry.get('std'))
    if mu is None or sigma is None:
        raise ValueError(
            f'Feature {feature_name!r} in {stats_path} lacks mean/std fields '
            '(expected train_mean_after_clip/train_std_after_clip or mean/std)'
        )
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError(f'Invalid MMSE std in {stats_path}: {sigma}')
    return {
        'feature': feature_name,
        'mean': float(mu),
        'std': sigma,
        'source': str(stats_path),
    }


def apply_mmse_normalizer(values, mmse_normalizer):
    return values * float(mmse_normalizer['std']) + float(mmse_normalizer['mean'])


def compute_survival_metrics(all_risks, all_hazards, all_events, all_times, time_bins):
    cindex = concordance_index(all_times, -all_risks, all_events)
    try:
        auc_roc = roc_auc_score(all_events, all_risks)
    except Exception:
        auc_roc = 0.0

              
    time_dependent_aucs = {}
    try:
        surv_test = Surv.from_arrays(all_events.astype(bool), all_times)
        t_min, t_max = all_times.min(), all_times.max()
        eval_times = np.array([t for t in time_bins if t_min < t < t_max], dtype=float)
        if len(eval_times) > 0:
            auc_vals, mean_auc = cumulative_dynamic_auc(surv_test, surv_test, all_risks, eval_times)
            for t, av in zip(eval_times, auc_vals):
                time_dependent_aucs[f't={int(t)}m'] = float(av)
            time_dependent_aucs['mean'] = float(mean_auc)
    except Exception as e:
        logger.warning(f"td AUC failed: {e}")

                    
    try:
        from sklearn.metrics import roc_curve
        fpr_, tpr_, th_ = roc_curve(all_events, all_risks)
        threshold = float(th_[np.argmax(tpr_ - fpr_)])
    except Exception:
        threshold = float(np.median(all_risks))
    pred_labels = (all_risks >= threshold).astype(int)

    accuracy = accuracy_score(all_events, pred_labels)
    tn, fp, fn, tp = confusion_matrix(all_events, pred_labels).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
    balanced_accuracy = (sensitivity + specificity) / 2
    mcc_num = tp * tn - fp * fn
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float(mcc_num / mcc_den) if mcc_den > 0 else 0.0

                           
    survival_probs = np.cumprod(1 - all_hazards, axis=1)
    time_bins_array = np.array(time_bins, dtype=float)
    surv_struct = Surv.from_arrays(all_events.astype(bool), all_times)
    t_min_event = all_times[all_events == 1].min() if all_events.sum() > 0 else all_times.min()
    t_max = all_times.max()

                                                                                  
                                                                                   
    ece_by_time = {}
    mce_by_time = {}
    ece_values = []
    brier_by_time = {}
    bins_arr = np.linspace(0, 1, 11)
    for k, t in enumerate(time_bins):
        pred_risk_t = 1.0 - survival_probs[:, k]
        observed_t = ((all_events == 1) & (all_times <= t)).astype(float)
        valid = ((all_events == 1) & (all_times <= t)) | (all_times > t)
        if valid.sum() == 0:
            ece_by_time[f't={int(t)}m'] = -1.0
            mce_by_time[f't={int(t)}m'] = -1.0
            continue

        p = pred_risk_t[valid].clip(0.0, 1.0)
        y = observed_t[valid]
        bi = np.clip(np.digitize(p, bins_arr) - 1, 0, 9)
        ece_t = 0.0
        mce_t = 0.0
        for i in range(10):
            m = bi == i
            if m.sum() > 0:
                err = abs(y[m].mean() - p[m].mean())
                ece_t += (m.sum() / len(y)) * err
                mce_t = max(mce_t, err)
        ece_by_time[f't={int(t)}m'] = float(ece_t)
        mce_by_time[f't={int(t)}m'] = float(mce_t)
        ece_values.append(ece_t)

                
    brier_score_val = 0.0
    try:
        if t_min_event < 36.0 < t_max:
            idx_36m = min(np.searchsorted(time_bins_array, 36.0), survival_probs.shape[1] - 1)
            _, bs_vals = brier_score(surv_struct, surv_struct,
                                     survival_probs[:, idx_36m][:, np.newaxis], np.array([36.0]))
            brier_score_val = float(bs_vals[0])
    except Exception as e:
        logger.warning(f"Brier @36m failed: {e}")

                       
    for t in time_bins:
        brier_by_time[f't={int(t)}m'] = -1.0
    try:
        valid_bins_bs = [t for t in time_bins if t_min_event < t < t_max]
        if valid_bins_bs:
            eval_times_bs = np.array(valid_bins_bs, dtype=float)
            surv_matrix = np.zeros((len(all_times), len(eval_times_bs)))
            for j, t in enumerate(eval_times_bs):
                bi_idx = list(time_bins).index(int(t))
                surv_matrix[:, j] = survival_probs[:, bi_idx]
            _, bs_vals = brier_score(surv_struct, surv_struct, surv_matrix, eval_times_bs)
            for t, bs in zip(eval_times_bs, bs_vals):
                brier_by_time[f't={int(t)}m'] = float(bs)
    except Exception as e:
        logger.warning(f"Brier by time failed: {e}")

         
    ibs_val = -1.0
    try:
        valid_bins = [t for t in time_bins if t_min_event < t < t_max]
        if len(valid_bins) >= 2:
            eval_times_ibs = np.array(valid_bins)
            surv_matrix = np.zeros((len(all_times), len(eval_times_ibs)))
            for j, t in enumerate(eval_times_ibs):
                bi_idx = list(time_bins).index(int(t))
                surv_matrix[:, j] = survival_probs[:, bi_idx]
            ibs_val = float(integrated_brier_score(surv_struct, surv_struct, surv_matrix, eval_times_ibs))
    except Exception as e:
        logger.warning(f"IBS failed: {e}")

             
    unos_c = -1.0
    try:
        tau = all_times[all_events == 1].max() if all_events.sum() > 0 else t_max
        c_val, _, _, _, _ = concordance_index_ipcw(surv_struct, surv_struct, all_risks, tau=tau)
        unos_c = float(c_val)
    except Exception as e:
        logger.warning(f"Uno's C failed: {e}")

              
    logrank_stat = logrank_p = -1.0
    try:
        from lifelines.statistics import logrank_test
        median_risk = np.median(all_risks)
        high = all_risks >= median_risk
        low = ~high
        if high.sum() > 0 and low.sum() > 0:
            lr = logrank_test(all_times[high], all_times[low],
                              event_observed_A=all_events[high], event_observed_B=all_events[low])
            logrank_stat = float(lr.test_statistic)
            logrank_p = float(lr.p_value)
    except Exception as e:
        logger.warning(f"Log-rank failed: {e}")

    return {
        'c_index': float(cindex), 'cindex': float(cindex), 'unos_c_index': float(unos_c),
        'auc_roc': float(auc_roc), 'time_dependent_auc': time_dependent_aucs,
        'ibs': float(ibs_val),
        'accuracy': float(accuracy), 'balanced_accuracy': float(balanced_accuracy),
        'sensitivity': float(sensitivity), 'specificity': float(specificity),
        'precision': float(precision), 'ppv': float(precision), 'npv': float(npv),
        'f1': float(f1), 'f1_score': float(f1), 'mcc': float(mcc),
        'brier_score': float(brier_score_val), 'brier_by_time': brier_by_time,
        'ece': float(np.mean(ece_values)) if ece_values else -1.0,
        'mce': float(max(mce_by_time.values())) if ece_values else -1.0,
        'survival_ece_by_time': ece_by_time,
        'survival_mce_by_time': mce_by_time,
        'logrank_stat': float(logrank_stat), 'logrank_p': float(logrank_p),
        'confusion_matrix': {'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)},
    }


def compute_dnll_loss_np(hazard, events, event_times, time_bins):
    hazard_t = torch.as_tensor(hazard, dtype=torch.float32)
    events_t = torch.as_tensor(events, dtype=torch.float32)
    event_times_t = torch.as_tensor(event_times, dtype=torch.float32)
    device = hazard_t.device
    time_bins_tensor = torch.tensor(time_bins, dtype=torch.float32, device=device)
    survival = torch.cumprod(1.0 - hazard_t.clamp(1e-6, 1 - 1e-6), dim=1)
    survival_prev = torch.cat([
        torch.ones(survival.shape[0], 1, device=device), survival[:, :-1]
    ], dim=1)

    event_mask = events_t > 0
    per_sample_loss = torch.zeros_like(event_times_t)
    if event_mask.any():
        bi = torch.bucketize(
            event_times_t[event_mask], time_bins_tensor, right=False
        ).clamp(0, len(time_bins) - 1).long()
        h = hazard_t[event_mask].gather(1, bi.unsqueeze(1)).squeeze(1)
        s = survival_prev[event_mask].gather(1, bi.unsqueeze(1)).squeeze(1)
        per_sample_loss[event_mask] = -torch.log((h * s).clamp(min=1e-8))

    censor_mask = ~event_mask
    if censor_mask.any():
        survival_with_origin = torch.cat([
            torch.ones(survival.shape[0], 1, device=device), survival
        ], dim=1)
        completed_bins = torch.bucketize(
            event_times_t[censor_mask], time_bins_tensor, right=True
        ).clamp(0, len(time_bins)).long()
        s = survival_with_origin[censor_mask].gather(
            1, completed_bins.unsqueeze(1)
        ).squeeze(1)
        per_sample_loss[censor_mask] = -torch.log(s.clamp(min=1e-8))

    return float(per_sample_loss.mean().item())


@torch.no_grad()
def evaluate_mmse(model, data_loader, device, mmse_target='score', mmse_normalizer=None):
    if not getattr(model, 'use_mmse_head', False):
        return {}

    model.eval()
    abs_errs, sq_errs = [], []
    score_abs_errs, score_sq_errs = [], []
    raw_abs_errs, raw_sq_errs = [], []
    score_raw_abs_errs, score_raw_sq_errs = [], []
    for batch in data_loader:
        batch = _batch_to_device(batch, device)
        if 'mmse_gt' not in batch:
            continue
        outputs = model.forward_stage3(batch)
        if 'mmse_pred' not in outputs:
            continue
        if mmse_target == 'delta':
            if 'mmse_delta_pred' not in outputs or 'mmse_delta_gt' not in batch:
                continue
            pred = outputs['mmse_delta_pred']
            target = batch['mmse_delta_gt']
            mask = batch['mmse_delta_mask']
            if 'mmse_gt' in batch and 'mmse_mask' in batch:
                score_pred = outputs.get('mmse_pred')
                if score_pred is None and 'mmse_baseline_gt' in batch:
                    score_pred = batch['mmse_baseline_gt'].unsqueeze(1) + outputs['mmse_delta_pred']
                if score_pred is not None:
                    score_valid = batch['mmse_mask'] > 0
                    if score_valid.any():
                        score_diff = score_pred[score_valid] - batch['mmse_gt'][score_valid]
                        score_abs_errs.append(score_diff.abs().cpu().numpy())
                        score_sq_errs.append((score_diff ** 2).cpu().numpy())
                        if mmse_normalizer is not None:
                            score_raw_diff = score_diff * float(mmse_normalizer['std'])
                            score_raw_abs_errs.append(score_raw_diff.abs().cpu().numpy())
                            score_raw_sq_errs.append((score_raw_diff ** 2).cpu().numpy())
        else:
            pred = outputs['mmse_pred']
            target = batch['mmse_gt']
            mask = batch['mmse_mask']
        valid = mask > 0
        if valid.any():
            diff = pred[valid] - target[valid]
            abs_errs.append(diff.abs().cpu().numpy())
            sq_errs.append((diff ** 2).cpu().numpy())
            if mmse_normalizer is not None:
                raw_diff = diff * float(mmse_normalizer['std'])
                raw_abs_errs.append(raw_diff.abs().cpu().numpy())
                raw_sq_errs.append((raw_diff ** 2).cpu().numpy())

    if not abs_errs:
        return {
            'mmse_target': mmse_target,
            'mmse_mae': float('nan'),
            'mmse_rmse': float('nan'),
            'mmse_observed_points': 0,
        }

    abs_all = np.concatenate(abs_errs)
    sq_all = np.concatenate(sq_errs)
    metrics = {
        'mmse_target': mmse_target,
        'mmse_mae': float(abs_all.mean()),
        'mmse_rmse': float(np.sqrt(sq_all.mean())),
        'mmse_observed_points': int(abs_all.size),
    }
    if mmse_normalizer is not None:
        raw_abs_all = np.concatenate(raw_abs_errs)
        raw_sq_all = np.concatenate(raw_sq_errs)
        metrics.update({
            'mmse_raw_scale': 'original_mmse_points',
            'mmse_raw_feature': mmse_normalizer.get('feature', 'MMSE'),
            'mmse_raw_mean': float(mmse_normalizer['mean']),
            'mmse_raw_std': float(mmse_normalizer['std']),
            'mmse_raw_source': mmse_normalizer.get('source'),
            'mmse_raw_mae': float(raw_abs_all.mean()),
            'mmse_raw_rmse': float(np.sqrt(raw_sq_all.mean())),
            'mmse_raw_observed_points': int(raw_abs_all.size),
        })
    if mmse_target == 'delta':
        metrics.update({
            'mmse_delta_mae': metrics['mmse_mae'],
            'mmse_delta_rmse': metrics['mmse_rmse'],
            'mmse_delta_points': metrics['mmse_observed_points'],
        })
        if mmse_normalizer is not None:
            metrics.update({
                'mmse_delta_raw_mae': metrics['mmse_raw_mae'],
                'mmse_delta_raw_rmse': metrics['mmse_raw_rmse'],
                'mmse_delta_raw_points': metrics['mmse_raw_observed_points'],
            })
        if score_abs_errs:
            score_abs_all = np.concatenate(score_abs_errs)
            score_sq_all = np.concatenate(score_sq_errs)
            metrics.update({
                'mmse_score_from_delta_mae': float(score_abs_all.mean()),
                'mmse_score_from_delta_rmse': float(np.sqrt(score_sq_all.mean())),
                'mmse_score_from_delta_points': int(score_abs_all.size),
            })
            if mmse_normalizer is not None and score_raw_abs_errs:
                score_raw_abs_all = np.concatenate(score_raw_abs_errs)
                score_raw_sq_all = np.concatenate(score_raw_sq_errs)
                metrics.update({
                    'mmse_score_from_delta_raw_mae': float(score_raw_abs_all.mean()),
                    'mmse_score_from_delta_raw_rmse': float(np.sqrt(score_raw_sq_all.mean())),
                    'mmse_score_from_delta_raw_points': int(score_raw_abs_all.size),
                })
    return metrics


@torch.no_grad()
def collect_mmse_predictions(model, data_loader, device, mmse_normalizer=None):
    if not getattr(model, 'use_mmse_head', False):
        return {}

    model.eval()
    buckets = {
        'mmse_pred': [],
        'mmse_gt': [],
        'mmse_mask': [],
        'mmse_delta_pred': [],
        'mmse_delta_gt': [],
        'mmse_delta_mask': [],
        'mmse_pred_from_last': [],
        'source_patient_ids': [],
        'landmark_times': [],
    }
    total_batches = len(data_loader)
    logger.info('MMSE inference started: %d batches', total_batches)
    for batch_idx, batch in enumerate(data_loader, start=1):
        batch = _batch_to_device(batch, device)
        if 'mmse_gt' not in batch:
            continue
        outputs = model.forward_stage3(batch)
        if 'mmse_pred' not in outputs:
            continue
        logger.info('MMSE inference progress: %d/%d batches', batch_idx, total_batches)

        buckets['mmse_pred'].append(outputs['mmse_pred'].cpu().numpy())
        buckets['mmse_gt'].append(batch['mmse_gt'].cpu().numpy())
        buckets['mmse_mask'].append(batch['mmse_mask'].cpu().numpy())
        if 'source_patient_id' in batch:
            buckets['source_patient_ids'].append(
                np.asarray([str(value) for value in batch['source_patient_id']])
            )
        if 'landmark_time' in batch:
            buckets['landmark_times'].append(
                batch['landmark_time'].detach().cpu().numpy()
            )

        if 'mmse_delta_pred' in outputs and 'mmse_delta_gt' in batch:
            buckets['mmse_delta_pred'].append(outputs['mmse_delta_pred'].cpu().numpy())
            buckets['mmse_delta_gt'].append(batch['mmse_delta_gt'].cpu().numpy())
            buckets['mmse_delta_mask'].append(batch['mmse_delta_mask'].cpu().numpy())
        if 'mmse_pred_from_last' in outputs:
            buckets['mmse_pred_from_last'].append(outputs['mmse_pred_from_last'].cpu().numpy())

    arrays = {
        key: np.concatenate(values, axis=0)
        for key, values in buckets.items()
        if values
    }
    if not arrays or mmse_normalizer is None:
        return arrays

    arrays['mmse_raw_mean'] = np.asarray([float(mmse_normalizer['mean'])], dtype=np.float32)
    arrays['mmse_raw_std'] = np.asarray([float(mmse_normalizer['std'])], dtype=np.float32)
    arrays['mmse_pred_raw'] = apply_mmse_normalizer(arrays['mmse_pred'], mmse_normalizer)
    arrays['mmse_pred_raw_clipped_0_30'] = np.clip(arrays['mmse_pred_raw'], 0.0, 30.0)
    arrays['mmse_gt_raw'] = apply_mmse_normalizer(arrays['mmse_gt'], mmse_normalizer)
    if 'mmse_delta_pred' in arrays:
        sigma = float(mmse_normalizer['std'])
        arrays['mmse_delta_pred_raw'] = arrays['mmse_delta_pred'] * sigma
        arrays['mmse_delta_gt_raw'] = arrays['mmse_delta_gt'] * sigma
    if 'mmse_pred_from_last' in arrays:
        arrays['mmse_pred_from_last_raw'] = apply_mmse_normalizer(
            arrays['mmse_pred_from_last'], mmse_normalizer
        )
        arrays['mmse_pred_from_last_raw_clipped_0_30'] = np.clip(
            arrays['mmse_pred_from_last_raw'], 0.0, 30.0
        )
    return arrays


def _pack_survival_arrays(
    risks, hazards, events, times, source_patient_ids=None, landmark_times=None
):
    survivals = np.cumprod(1 - np.clip(hazards, 1e-6, 1 - 1e-6), axis=1)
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


def evaluate_point(model, data_loader, device, time_bins, return_arrays=False):
                              
    model.eval()
    all_risks, all_hazards, all_events, all_times = [], [], [], []
    all_direct_hazards, all_ode_hazards = [], []
    all_history_ode_gates = []
    all_source_patient_ids, all_landmark_times = [], []

    with torch.no_grad():
        for batch in data_loader:
            batch = _batch_to_device(batch, device)
            outputs = model.forward_stage3(batch)
            hazard = outputs['hazard']
            survival = torch.cumprod(1.0 - hazard.clamp(1e-6, 1 - 1e-6), dim=1)
            risk = 1.0 - survival[:, -1]
            all_risks.append(risk.cpu().numpy())
            all_hazards.append(hazard.cpu().numpy())
            if outputs.get('history_ode_gate') is not None:
                all_history_ode_gates.append(
                    outputs['history_ode_gate'].detach().cpu().numpy()
                )
            if (
                outputs.get('direct_hazard_raw') is not None
                and outputs.get('ode_hazard_raw') is not None
            ):
                temperature = model.temperature.clamp(min=0.1)
                direct_hazard = torch.sigmoid(
                    torch.logit(
                        outputs['direct_hazard_raw'].clamp(1e-6, 1 - 1e-6)
                    ) / temperature
                )
                ode_hazard = torch.sigmoid(
                    torch.logit(
                        outputs['ode_hazard_raw'].clamp(1e-6, 1 - 1e-6)
                    ) / temperature
                )
                all_direct_hazards.append(direct_hazard.cpu().numpy())
                all_ode_hazards.append(ode_hazard.cpu().numpy())
            all_events.append(batch['event'].cpu().numpy())
            all_times.append(batch['event_time'].cpu().numpy())
            if 'source_patient_id' in batch:
                all_source_patient_ids.extend(
                    str(value) for value in batch['source_patient_id']
                )
            if 'landmark_time' in batch:
                all_landmark_times.append(batch['landmark_time'].cpu().numpy())

    risks = np.concatenate(all_risks)
    hazards = np.concatenate(all_hazards)
    events = np.concatenate(all_events)
    times = np.concatenate(all_times)

    metrics = compute_survival_metrics(risks, hazards, events, times, time_bins)
    metrics['dnll'] = compute_dnll_loss_np(
        hazards,
        events,
        times,
        time_bins,
    )
    if all_direct_hazards and all_ode_hazards:
        direct_hazards = np.concatenate(all_direct_hazards)
        ode_hazards = np.concatenate(all_ode_hazards)
        direct_risk = 1.0 - np.cumprod(
            1.0 - np.clip(direct_hazards, 1e-6, 1 - 1e-6), axis=1
        )[:, -1]
        ode_risk = 1.0 - np.cumprod(
            1.0 - np.clip(ode_hazards, 1e-6, 1 - 1e-6), axis=1
        )[:, -1]
        metrics['direct_history_cindex'] = float(
            concordance_index(times, -direct_risk, events)
        )
        metrics['ode_path_cindex'] = float(
            concordance_index(times, -ode_risk, events)
        )
    if all_history_ode_gates:
        gate_values = np.concatenate(all_history_ode_gates, axis=0)
        metrics['history_ode_gate_mean_by_time'] = gate_values.mean(
            axis=0
        ).tolist()
        metrics['history_ode_gate_std_by_time'] = gate_values.std(
            axis=0
        ).tolist()
        metrics['history_ode_gate_min_by_time'] = gate_values.min(
            axis=0
        ).tolist()
        metrics['history_ode_gate_max_by_time'] = gate_values.max(
            axis=0
        ).tolist()
    if return_arrays:
        return metrics, _pack_survival_arrays(
            risks, hazards, events, times,
            source_patient_ids=(all_source_patient_ids or None),
            landmark_times=(
                np.concatenate(all_landmark_times) if all_landmark_times else None
            ),
        )
    return metrics


def evaluate_mc(model, data_loader, device, time_bins, n_mc=20):
                               
    model.eval()
    all_hazard_means, all_hazard_stds = [], []
    all_events, all_times = [], []
    all_conv_times, all_rmsts, all_confidences = [], [], []
    all_source_patient_ids, all_landmark_times = [], []

    with torch.no_grad():
        for batch in data_loader:
            batch = _batch_to_device(batch, device)
            outputs = model.forward_stage3_mc(batch, n_mc=n_mc)

            all_hazard_means.append(outputs['hazard_mean'].cpu().numpy())
            all_hazard_stds.append(outputs['hazard_std'].cpu().numpy())
            all_confidences.append(outputs['confidence'].cpu().numpy())
            all_events.append(batch['event'].cpu().numpy())
            all_times.append(batch['event_time'].cpu().numpy())
            all_conv_times.append(outputs['conversion_time'].cpu().numpy())
            all_rmsts.append(outputs['rmst'].cpu().numpy())
            if 'source_patient_id' in batch:
                all_source_patient_ids.extend(
                    str(value) for value in batch['source_patient_id']
                )
            if 'landmark_time' in batch:
                all_landmark_times.append(batch['landmark_time'].cpu().numpy())

    hazards = np.concatenate(all_hazard_means)
    hazard_stds = np.concatenate(all_hazard_stds)
    confidences = np.concatenate(all_confidences)
    events = np.concatenate(all_events)
    times = np.concatenate(all_times)
    conv_times = np.concatenate(all_conv_times)
    rmsts = np.concatenate(all_rmsts)

    survivals = np.cumprod(1 - hazards, axis=1)
    risks = 1.0 - survivals[:, -1]

    metrics = compute_survival_metrics(risks, hazards, events, times, time_bins)
    metrics['dnll'] = compute_dnll_loss_np(hazards, events, times, time_bins)

            
    metrics['hazard_std_mean'] = float(hazard_stds.mean())
    metrics['hazard_std_max'] = float(hazard_stds.max())
    metrics['confidence_mean'] = float(confidences.mean())
    for k, t in enumerate(time_bins):
        metrics[f'hazard_std_t{t}'] = float(hazard_stds[:, k].mean())
        metrics[f'confidence_t{t}'] = float(confidences[:, k].mean())

            
    metrics['conversion_time_mean'] = float(conv_times.mean())
    metrics['conversion_time_median'] = float(np.median(conv_times))
    metrics['rmst_mean'] = float(rmsts.mean())
    metrics['rmst_median'] = float(np.median(rmsts))

    event_mask = events > 0
    if event_mask.any():
        metrics['conv_time_event_mean'] = float(conv_times[event_mask].mean())
        metrics['conv_time_event_median'] = float(np.median(conv_times[event_mask]))
        metrics['rmst_event_mean'] = float(rmsts[event_mask].mean())
    if (~event_mask).any():
        metrics['conv_time_censor_mean'] = float(conv_times[~event_mask].mean())
        metrics['conv_time_censor_median'] = float(np.median(conv_times[~event_mask]))
        metrics['rmst_censor_mean'] = float(rmsts[~event_mask].mean())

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
    if all_source_patient_ids:
        extras['source_patient_ids'] = np.asarray(all_source_patient_ids)
    if all_landmark_times:
        extras['landmark_times'] = np.concatenate(all_landmark_times).astype(np.float32)
    return metrics, extras


def print_results(results, split_name):
    logger.info(f"\n{split_name} Metrics:")
    logger.info("-" * 60)
    logger.info(f"  C-index:       {results['cindex']:.4f}")
    if 'direct_history_cindex' in results:
        logger.info(
            "  Direct history C-index: %.4f", results['direct_history_cindex']
        )
        logger.info(
            "  ODE-only path C-index:  %.4f", results['ode_path_cindex']
        )
    if results.get('unos_c_index', -1) >= 0:
        logger.info(f"  Uno's C:       {results['unos_c_index']:.4f}")
    if results.get('dnll', -1) >= 0:
        logger.info(f"  DNLL:          {results['dnll']:.4f}")
    logger.info(f"  AUC-ROC:       {results['auc_roc']:.4f}")
    for tk, av in results.get('time_dependent_auc', {}).items():
        logger.info(f"  IPCW AUC ({tk}): {av:.4f}")
    if results.get('ibs', -1) >= 0:
        logger.info(f"  IBS:           {results['ibs']:.4f}")
    logger.info(f"  Brier @36m:    {results['brier_score']:.4f}")
    logger.info(f"  ECE:           {results['ece']:.4f}")
    logger.info(f"  MCE:           {results['mce']:.4f}")
    for tk, ev in results.get('survival_ece_by_time', {}).items():
        if ev >= 0:
            logger.info(f"  Survival ECE ({tk}): {ev:.4f}")
    for tk, bv in results.get('brier_by_time', {}).items():
        if bv >= 0:
            logger.info(f"  Brier ({tk}):  {bv:.4f}")
    logger.info(f"  Accuracy:      {results['accuracy']:.4f}")
    logger.info(f"  Balanced Acc:  {results['balanced_accuracy']:.4f}")
    logger.info(f"  Sensitivity:   {results['sensitivity']:.4f}")
    logger.info(f"  Specificity:   {results['specificity']:.4f}")
    logger.info(f"  Precision:     {results['precision']:.4f}")
    logger.info(f"  NPV:           {results['npv']:.4f}")
    logger.info(f"  F1:            {results['f1']:.4f}")
    logger.info(f"  MCC:           {results['mcc']:.4f}")
    if results.get('logrank_p', -1) >= 0:
        logger.info(f"  Log-rank p:    {results['logrank_p']:.2e}")
    cm = results['confusion_matrix']
    logger.info(f"  CM: TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}")
    if 'mmse_mae' in results:
        logger.info(f"  --- MMSE ---")
        logger.info(f"  MMSE target:   {results.get('mmse_target', 'score')}")
        logger.info(f"  MMSE MAE:      {results['mmse_mae']:.4f}")
        logger.info(f"  MMSE RMSE:     {results['mmse_rmse']:.4f}")
        logger.info(f"  MMSE points:   {results['mmse_observed_points']}")
        if 'mmse_raw_mae' in results:
            raw_label = 'MMSE delta raw' if results.get('mmse_target') == 'delta' else 'MMSE raw'
            logger.info(
                f"  {raw_label} MAE:  {results['mmse_raw_mae']:.4f} "
                f"(mean={results['mmse_raw_mean']:.4f}, std={results['mmse_raw_std']:.4f})"
            )
            logger.info(f"  {raw_label} RMSE: {results['mmse_raw_rmse']:.4f}")
        if 'mmse_score_from_delta_mae' in results:
            logger.info(f"  MMSE score-from-delta MAE:  {results['mmse_score_from_delta_mae']:.4f}")
            logger.info(f"  MMSE score-from-delta RMSE: {results['mmse_score_from_delta_rmse']:.4f}")
            logger.info(f"  MMSE score-from-delta pts:  {results['mmse_score_from_delta_points']}")
            if 'mmse_score_from_delta_raw_mae' in results:
                logger.info(
                    f"  MMSE score-from-delta raw MAE:  "
                    f"{results['mmse_score_from_delta_raw_mae']:.4f}"
                )
                logger.info(
                    f"  MMSE score-from-delta raw RMSE: "
                    f"{results['mmse_score_from_delta_raw_rmse']:.4f}"
                )

                       
    if 'hazard_std_mean' in results:
        logger.info(f"  --- Uncertainty ---")
        logger.info(f"  Hazard std:    {results['hazard_std_mean']:.4f}")
        logger.info(f"  Confidence:    {results['confidence_mean']:.4f}")
        logger.info(f"  --- Conversion Time ---")
        logger.info(f"  Conv time:     mean={results['conversion_time_mean']:.1f}m, "
                     f"median={results['conversion_time_median']:.1f}m")
        logger.info(f"  RMST:          mean={results['rmst_mean']:.1f}m, "
                     f"median={results['rmst_median']:.1f}m")
        if 'conv_time_event_mean' in results:
            logger.info(f"  Conv (event):  mean={results['conv_time_event_mean']:.1f}m, "
                         f"median={results['conv_time_event_median']:.1f}m")
        if 'conv_time_censor_mean' in results:
            logger.info(f"  Conv (censor): mean={results['conv_time_censor_mean']:.1f}m, "
                         f"median={results['conv_time_censor_median']:.1f}m")
    logger.info("-" * 60)


def find_best_checkpoint(model_dir: Path) -> Path:
                                                    
    candidates = ['calibrated_model.pt', 'stage3_best.pt', 'final_model.pt']
    for name in candidates:
        p = model_dir / name
        if p.exists():
            return p
    pts = sorted(model_dir.glob('*.pt'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pts:
        raise FileNotFoundError(f'No .pt checkpoint found in {model_dir}')
    return pts[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='',
                        help='Model checkpoint path. If omitted, search output_dir automatically.')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_visits', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n_mc', type=int, default=20,
                        help='Number of Monte Carlo samples (0 for point estimates only).')
    parser.add_argument('--clinical_keep_csv', type=str, default='',
                        help="CSV/TSV/TXT specifying clinical features to keep, same as training.")
    parser.add_argument('--clinical_names_csv', type=str, default='',
                        help="Feature-name CSV/TSV/TXT used to resolve --clinical_keep_csv names.")
    parser.add_argument('--d_clinical_base', type=int, default=0,
                        help='Raw clinical dimension before --clinical_keep_csv selection.')
    parser.add_argument('--mmse_stats_json', type=str, default='',
                        help='Preprocess stats JSON used to invert z-scored MMSE to raw 0-30 points.')
    parser.add_argument('--mmse_feature_name', type=str, default='MMSE',
                        help='Feature name inside --mmse_stats_json for MMSE.')
    parser.add_argument('--mmse_mean', type=float, default=None,
                        help='Manual MMSE z-score mean; overrides --mmse_stats_json when paired with --mmse_std.')
    parser.add_argument('--mmse_std', type=float, default=None,
                        help='Manual MMSE z-score std; overrides --mmse_stats_json when paired with --mmse_mean.')
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("mri_ode+mask learned-imputation — ADNI Evaluation")
    logger.info("=" * 60)

    data = load_pickle_compat(args.data_path)

    if isinstance(data, dict) and 'val' in data:
        val_data, test_data = data['val'], data['test']
    else:
        rng = np.random.RandomState(42)
        indices = np.arange(len(data))
        rng.shuffle(indices)
        n_train = int(len(data) * 0.70)
        n_val = int(len(data) * 0.15)
        val_data = [data[i] for i in indices[n_train:n_train + n_val]]
        test_data = [data[i] for i in indices[n_train + n_val:]]

    if val_data and not isinstance(val_data[0], dict):
        val_data = adapt_samples(val_data)
        test_data = adapt_samples(test_data)

                   
    if args.model_path:
        model_path = Path(args.model_path)
    else:
        model_path = find_best_checkpoint(Path(args.output_dir))
    logger.info(f"  Checkpoint: {model_path}")

    checkpoint = torch.load(model_path, map_location=args.device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        config = checkpoint.get('config', {})
    else:
        state_dict = checkpoint
        config = {}

    if not config:
                                                                           
                                                                           
                                                                             
                                                                           
                                                        
        config_candidates = [
            model_path.parent / 'config.json',
            Path(args.output_dir) / 'config.json',
        ]
        for config_path in config_candidates:
            if config_path.exists():
                with config_path.open(encoding='utf-8') as f:
                    config = json.load(f)
                logger.info("  Config restored from: %s", config_path)
                break

    base_feature_names = infer_clinical_feature_names(data, args=args, config=config)
    sidecar_stats = apply_clinical_sidecar_from_config(
        [val_data, test_data],
        base_feature_names,
        config,
    )
    if sidecar_stats:
        logger.info("  Clinical sidecar reapplied from config: %s", sidecar_stats)

    time_bins = config.get('time_bins', [12, 24, 36, 48, 60])
    effective_max_visits = int(config.get('max_visits', args.max_visits))
    landmark_policy = landmark_policy_from_config(config)
    landmark_audit = {}
    dataset_class = TemporalSurvivalDataset
    trim_batch_padding = bool(config.get('trim_batch_padding', False))
    collate_fn = (
        collate_temporal_batch_trimmed
        if trim_batch_padding else collate_temporal_batch
    )
    if landmark_policy['mode'] != 'none':
        val_data, landmark_audit['validation'] = build_landmark_samples(
            val_data,
            max_visits=effective_max_visits,
            **landmark_policy,
        )
        test_data, landmark_audit['test'] = build_landmark_samples(
            test_data,
            max_visits=effective_max_visits,
            **landmark_policy,
        )
        if not val_data or not test_data:
            raise RuntimeError(
                'Landmark evaluation produced an empty validation or test risk set; '
                'check checkpoint policy and cohort visit availability.'
            )
        dataset_class = LandmarkTemporalSurvivalDataset
        collate_fn = (
            collate_landmark_batch_trimmed
            if trim_batch_padding else collate_landmark_batch
        )
        logger.info('  Landmark evaluation policy: %s', landmark_policy)
        logger.info('  Landmark validation audit: %s', landmark_audit['validation'])
        logger.info('  Landmark test audit: %s', landmark_audit['test'])
    cfg_d_clinical = config.get('d_clinical', None)
    d_clinical = int(cfg_d_clinical) if cfg_d_clinical is not None else 47
    dataset_d_clinical = d_clinical

    _feat_idx = None
    if args.clinical_keep_csv:
        base_dim = args.d_clinical_base or int(config.get('d_clinical_base', d_clinical))
        _feat_idx = load_feature_indices_from_csv(
            args.clinical_keep_csv, args.clinical_names_csv, base_dim
        )
        d_clinical = len(_feat_idx)
        dataset_d_clinical = base_dim
        if cfg_d_clinical is not None and int(cfg_d_clinical) != d_clinical:
            raise ValueError(
                f"Checkpoint config d_clinical={cfg_d_clinical}, but "
                f"--clinical_keep_csv selects {d_clinical} features. "
                "Use the same CSV used during training."
            )
    elif config.get('clinical_feature_indices') is not None or config.get(
        'clinical_feature_profile'
    ) not in (None, 'all'):
        base_dim = int(config.get('d_clinical_base', d_clinical))
        _feat_idx = feature_indices_from_config(config, base_dim)
        if _feat_idx is None:
            raise ValueError('Checkpoint clinical feature profile resolved to no indices')
        d_clinical = len(_feat_idx)
        dataset_d_clinical = base_dim
        if cfg_d_clinical is not None and int(cfg_d_clinical) != d_clinical:
            raise ValueError(
                f"Checkpoint config d_clinical={cfg_d_clinical}, but its stored "
                f"clinical feature selection contains {d_clinical} features."
            )
        logger.info(
            "  Clinical feature selection restored from checkpoint: %s (%d/%d)",
            config.get('clinical_feature_profile') or 'stored_indices',
            d_clinical,
            base_dim,
        )
    use_tau_uncertainty = config.get('use_tau_uncertainty', True)

    val_dataset = dataset_class(
        val_data, max_visits=effective_max_visits, min_visits=1,
        d_clinical=dataset_d_clinical, d_roi=config.get('d_roi', 20),
        feature_indices=_feat_idx, time_bins=time_bins,
    )
    test_dataset = dataset_class(
        test_data, max_visits=effective_max_visits, min_visits=1,
        d_clinical=dataset_d_clinical, d_roi=config.get('d_roi', 20),
        feature_indices=_feat_idx, time_bins=time_bins,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=0, collate_fn=collate_fn)

    clinical_mask_kwargs = clinical_masks_from_config(config)
    model = ReVisitAD(
        d_mri_latent=config.get('d_mri_latent', 512),
        d_clinical_latent=config.get('d_clinical_latent', 128),
        d_roi_latent=config.get('d_roi_latent', 64),
        d_clinical=d_clinical,
        d_roi=config.get('d_roi', 20),
        d_hidden_ode=config.get('d_hidden_ode', 256),
        n_layers_ode=config.get('n_layers_ode', 3),
        d_hidden_risk=config.get('d_hidden_risk', 128),
        d_hidden_tau=config.get('d_hidden_tau', 64),
        time_bins=time_bins,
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
    ).to(args.device)
    missing, unexpected, skipped = load_state_dict_flexible(model, state_dict)
    model.eval()

    temperature_values = (
        model.temperature_values()
        if hasattr(model, 'temperature_values')
        else model.temperature.item()
    )
    logger.info(
        "  FiLM: %s, Temperature: %s",
        config.get('use_film', True),
        temperature_values,
    )
    logger.info(f"  τ uncertainty: {use_tau_uncertainty}")
    logger.info(f"  MMSE head: {config.get('use_mmse_head', False)}")
    logger.info(f"  History Transformer: {config.get('use_history_transformer', False)}")
    logger.info(f"  History Transformer affects tau: {config.get('history_transformer_affects_tau', False)}")
    logger.info(f"  Gated Transformer/ODE hazard: {config.get('use_gated_history_ode_hazard', False)}")
    logger.info(f"  Hazard fusion mode: {config.get('hazard_fusion_mode', 'logit')}")
    logger.info(f"  Last-visit clinical context: {config.get('use_last_clinical_context', False)}")
    logger.info(
        "  Raw clinical context in hazard heads: %s",
        config.get('hazard_heads_use_clinical_context', True),
    )
    logger.info(
        "  Strict modality ablation: MRI=%s, ROI=%s, clinical=%s",
        config.get('strict_disable_mri_branch', False),
        config.get('strict_disable_roi_branch', False),
        config.get('strict_disable_clinical_branch', False),
    )
    logger.info(
        "  Causal cognitive trends: %s (%s)",
        config.get('use_causal_cognitive_trends', False),
        config.get('causal_cognitive_trend_features', []),
    )
    if getattr(model, 'use_gated_history_ode_hazard', False):
        logger.info(
            "  Learned ODE gate weights: %s",
            [
                round(float(value), 4)
                for value in torch.sigmoid(
                    model.history_ode_gate_logits.detach()
                ).cpu().tolist()
            ],
        )
    logger.info(f"  MMSE target: {config.get('mmse_target', 'score')}")
    logger.info(f"  d_clinical: {d_clinical} (base={dataset_d_clinical})")
    if missing:
        logger.info(f"  Missing keys: {missing}")
    if unexpected:
        logger.info(f"  Unexpected keys: {unexpected}")
    if skipped:
        logger.warning("  Skipped %d shape-mismatched tensors during load", len(skipped))
        for key, old_shape, new_shape in skipped[:10]:
            logger.warning("    %s: checkpoint%s != model%s", key, old_shape, new_shape)
        if any(key.startswith('mmse_head.') for key, _, _ in skipped):
            logger.warning(
                "  MMSE head weights are not architecture-compatible; "
                "MMSE metrics will be skipped for this checkpoint."
            )
            model.use_mmse_head = False
    sigma_base_value = get_sigma_base_value(model)
    if use_tau_uncertainty and sigma_base_value is not None:
        logger.info(f"  σ_base: {sigma_base_value:.4f}")
    elif use_tau_uncertainty:
        logger.info("  σ_base: N/A (tau uncertainty module absent)")

    mmse_normalizer = load_mmse_normalizer(
        args.mmse_stats_json,
        mean=args.mmse_mean,
        std=args.mmse_std,
        feature_name=args.mmse_feature_name,
    )
    if mmse_normalizer is not None:
        logger.info(
            "  MMSE raw inverse: %s raw = z * %.6f + %.6f (%s)",
            mmse_normalizer.get('feature', 'MMSE'),
            mmse_normalizer['std'],
            mmse_normalizer['mean'],
            mmse_normalizer.get('source'),
        )

               
    logger.info("\n[Point Estimate]")
    mmse_target = config.get('mmse_target', 'score')
    val_results, val_point_arrays = evaluate_point(
        model, val_loader, args.device, time_bins, return_arrays=True
    )
    val_mmse = evaluate_mmse(
        model, val_loader, args.device,
        mmse_target=mmse_target,
        mmse_normalizer=mmse_normalizer,
    )
    if val_mmse:
        val_results.update(val_mmse)
    print_results(val_results, "Validation (Point)")

    test_results, test_point_arrays = evaluate_point(
        model, test_loader, args.device, time_bins, return_arrays=True
    )
    test_mmse = evaluate_mmse(
        model, test_loader, args.device,
        mmse_target=mmse_target,
        mmse_normalizer=mmse_normalizer,
    )
    if test_mmse:
        test_results.update(test_mmse)
    print_results(test_results, "Test (Point)")

        
    val_mc, test_mc = None, None
    val_extras, test_extras = None, None
    if use_tau_uncertainty and args.n_mc > 0:
        logger.info(f"\n[MC Sampling, n_mc={args.n_mc}]")
        val_mc, val_extras = evaluate_mc(model, val_loader, args.device, time_bins, args.n_mc)
        print_results(val_mc, "Validation (MC)")

        test_mc, test_extras = evaluate_mc(model, test_loader, args.device, time_bins, args.n_mc)
        print_results(test_mc, "Test (MC)")

        
    save_dir = Path(args.output_dir) / 'adni_eval'
    save_dir.mkdir(parents=True, exist_ok=True)

    mmse_prediction_npz = None
    mmse_prediction_arrays = {}
    for split_name, loader in (('val', val_loader), ('test', test_loader)):
        split_arrays = collect_mmse_predictions(
            model,
            loader,
            args.device,
            mmse_normalizer=mmse_normalizer,
        )
        for key, value in split_arrays.items():
            mmse_prediction_arrays[f'{split_name}_{key}'] = value
    if mmse_prediction_arrays:
        mmse_prediction_npz = save_dir / 'mmse_predictions.npz'
        np.savez_compressed(mmse_prediction_npz, **mmse_prediction_arrays)

    survival_prediction_npz = save_dir / 'survival_predictions.npz'
    survival_prediction_arrays = {}
    for split_name, arrays in (('val', val_point_arrays), ('test', test_point_arrays)):
        for key, value in arrays.items():
            survival_prediction_arrays[f'{split_name}_point_{key}'] = value
    for split_name, extras in (('val', val_extras), ('test', test_extras)):
        if extras is None:
            continue
        for key, value in extras.items():
            survival_prediction_arrays[f'{split_name}_mc_{key}'] = value
    np.savez_compressed(survival_prediction_npz, **survival_prediction_arrays)

    save_data = {
        'validation_point': val_results,
        'test_point': test_results,
        'validation_mmse': val_mmse,
        'test_mmse': test_mmse,
        'model': str(model_path),
        'temperature': temperature_values,
        'use_tau_uncertainty': use_tau_uncertainty,
        'd_clinical': d_clinical,
        'd_clinical_base': dataset_d_clinical,
        'clinical_keep_csv': args.clinical_keep_csv or None,
        'clinical_feature_profile': config.get('clinical_feature_profile'),
        'clinical_feature_indices': config.get('clinical_feature_indices'),
        'clinical_names_csv': args.clinical_names_csv or None,
        'mmse_target': mmse_target,
        'mmse_normalizer': mmse_normalizer,
        'mmse_predictions_npz': str(mmse_prediction_npz) if mmse_prediction_npz else None,
        'survival_predictions_npz': str(survival_prediction_npz),
        'n_mc': args.n_mc,
        'history_ode_gate_weights': (
            torch.sigmoid(model.history_ode_gate_logits.detach()).cpu().tolist()
            if getattr(model, 'use_gated_history_ode_hazard', False)
            else None
        ),
        'temporal_input_policy': config.get('temporal_input_policy'),
        'landmark_evaluation_audit': landmark_audit,
        'eval_time': datetime.now().isoformat(),
    }
    if val_mc is not None:
        save_data['validation_mc'] = val_mc
        save_data['test_mc'] = test_mc
    if use_tau_uncertainty:
        save_data['sigma_base'] = sigma_base_value

    with open(save_dir / 'evaluation_results.json', 'w') as f:
        json.dump(save_data, f, indent=2)

          
    if test_extras is not None:
        np.savez_compressed(
            save_dir / 'uncertainty_details.npz',
            test_hazard_stds=test_extras['hazard_stds'],
            test_confidences=test_extras['confidences'],
            test_conv_times=test_extras['conv_times'],
            test_rmsts=test_extras['rmsts'],
            val_hazard_stds=val_extras['hazard_stds'] if val_extras else np.array([]),
            val_confidences=val_extras['confidences'] if val_extras else np.array([]),
            val_conv_times=val_extras['conv_times'] if val_extras else np.array([]),
            val_rmsts=val_extras['rmsts'] if val_extras else np.array([]),
        )

          
    with open(save_dir / 'evaluation_results.txt', 'w', encoding='utf-8') as f:
        f.write('=' * 70 + '\n')
        f.write('mri_ode+mask learned-imputation — ADNI Evaluation\n')
        f.write('=' * 70 + '\n')
        f.write(f'Time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'Model: {model_path}\n')
        f.write(f'Temperature: {temperature_values}\n')
        f.write(f'τ uncertainty: {use_tau_uncertainty}\n')
        f.write(f'MMSE target: {mmse_target}\n')
        if mmse_normalizer is not None:
            f.write(
                f'MMSE raw inverse: {mmse_normalizer.get("feature", "MMSE")} '
                f'raw = z * {mmse_normalizer["std"]:.6f} + {mmse_normalizer["mean"]:.6f}\n'
            )
            f.write(f'MMSE raw source: {mmse_normalizer.get("source")}\n')
        f.write(f'd_clinical: {d_clinical}\n')
        f.write(f'd_clinical_base: {dataset_d_clinical}\n')
        if args.clinical_keep_csv:
            f.write(f'Clinical keep CSV: {args.clinical_keep_csv}\n')
        if args.clinical_names_csv:
            f.write(f'Clinical names CSV: {args.clinical_names_csv}\n')
        if use_tau_uncertainty:
            if sigma_base_value is None:
                f.write('σ_base: N/A (tau uncertainty module absent)\n')
            else:
                f.write(f'σ_base: {sigma_base_value:.4f}\n')
        f.write(f'MC samples: {args.n_mc}\n\n')
        if mmse_prediction_npz is not None:
            f.write(f'MMSE predictions NPZ: {mmse_prediction_npz}\n\n')
        f.write(f'Survival predictions NPZ: {survival_prediction_npz}\n\n')

        for name, res_point, res_mc in [
            ('Validation', val_results, val_mc),
            ('Test', test_results, test_mc),
        ]:
            f.write(f'[{name} — Point]\n')
            f.write(f'  C-index:    {res_point["cindex"]:.4f}\n')
            if res_point.get('unos_c_index', -1) >= 0:
                f.write(f'  Uno\'s C:    {res_point["unos_c_index"]:.4f}\n')
            if res_point.get('dnll', -1) >= 0:
                f.write(f'  DNLL:       {res_point["dnll"]:.4f}\n')
            f.write(f'  AUC-ROC:    {res_point["auc_roc"]:.4f}\n')
            td = res_point.get('time_dependent_auc', {})
            for tk, av in td.items():
                f.write(f'  IPCW({tk}): {av:.4f}\n')
            if res_point.get('ibs', -1) >= 0:
                f.write(f'  IBS:        {res_point["ibs"]:.4f}\n')
            f.write(f'  Brier @36m: {res_point["brier_score"]:.4f}\n')
            f.write(f'  ECE:        {res_point["ece"]:.4f}\n')
            f.write(f'  MCE:        {res_point["mce"]:.4f}\n')
            for tk, ev in res_point.get('survival_ece_by_time', {}).items():
                if ev >= 0:
                    f.write(f'  Surv ECE {tk}: {ev:.4f}\n')
            for tk, bv in res_point.get('brier_by_time', {}).items():
                if bv >= 0:
                    f.write(f'  Brier {tk}:   {bv:.4f}\n')
            f.write(f'  Sensitivity:{res_point["sensitivity"]:.4f}\n')
            f.write(f'  Specificity:{res_point["specificity"]:.4f}\n')
            f.write(f'  F1:         {res_point["f1"]:.4f}\n')
            f.write(f'  MCC:        {res_point["mcc"]:.4f}\n')
            if res_point.get('logrank_p', -1) >= 0:
                f.write(f'  Log-rank p: {res_point["logrank_p"]:.2e}\n')
            cm = res_point['confusion_matrix']
            f.write(f'  CM: TP={cm["tp"]} FP={cm["fp"]} FN={cm["fn"]} TN={cm["tn"]}\n')
            if 'mmse_mae' in res_point:
                f.write(f'  MMSE target:{res_point.get("mmse_target", "score")}\n')
                f.write(f'  MMSE MAE:   {res_point["mmse_mae"]:.4f}\n')
                f.write(f'  MMSE RMSE:  {res_point["mmse_rmse"]:.4f}\n')
                f.write(f'  MMSE pts:   {res_point["mmse_observed_points"]}\n')
                if 'mmse_raw_mae' in res_point:
                    raw_label = 'MMSE delta raw' if res_point.get('mmse_target') == 'delta' else 'MMSE raw'
                    f.write(f'  {raw_label} MAE:   {res_point["mmse_raw_mae"]:.4f}\n')
                    f.write(f'  {raw_label} RMSE:  {res_point["mmse_raw_rmse"]:.4f}\n')
                    f.write(f'  {raw_label} pts:   {res_point["mmse_raw_observed_points"]}\n')
                if 'mmse_score_from_delta_mae' in res_point:
                    f.write(f'  MMSE score-from-delta MAE:  {res_point["mmse_score_from_delta_mae"]:.4f}\n')
                    f.write(f'  MMSE score-from-delta RMSE: {res_point["mmse_score_from_delta_rmse"]:.4f}\n')
                    f.write(f'  MMSE score-from-delta pts:  {res_point["mmse_score_from_delta_points"]}\n')
                    if 'mmse_score_from_delta_raw_mae' in res_point:
                        f.write(
                            f'  MMSE score-from-delta raw MAE:  '
                            f'{res_point["mmse_score_from_delta_raw_mae"]:.4f}\n'
                        )
                        f.write(
                            f'  MMSE score-from-delta raw RMSE: '
                            f'{res_point["mmse_score_from_delta_raw_rmse"]:.4f}\n'
                        )
                        f.write(
                            f'  MMSE score-from-delta raw pts:  '
                            f'{res_point["mmse_score_from_delta_raw_points"]}\n'
                        )

            if res_mc is not None:
                f.write(f'\n[{name} — MC]\n')
                f.write(f'  C-index:    {res_mc["cindex"]:.4f}\n')
                if res_mc.get('dnll', -1) >= 0:
                    f.write(f'  DNLL:       {res_mc["dnll"]:.4f}\n')
                f.write(f'  AUC-ROC:    {res_mc["auc_roc"]:.4f}\n')
                f.write(f'  ECE:        {res_mc["ece"]:.4f}\n')
                f.write(f'  Hazard std: {res_mc["hazard_std_mean"]:.4f}\n')
                f.write(f'  Conv time:  mean={res_mc["conversion_time_mean"]:.1f}m, '
                        f'median={res_mc["conversion_time_median"]:.1f}m\n')
                f.write(f'  RMST:       mean={res_mc["rmst_mean"]:.1f}m, '
                        f'median={res_mc["rmst_median"]:.1f}m\n')
                if 'conv_time_event_mean' in res_mc:
                    f.write(f'  Conv(event):mean={res_mc["conv_time_event_mean"]:.1f}m, '
                            f'median={res_mc["conv_time_event_median"]:.1f}m\n')
                if 'conv_time_censor_mean' in res_mc:
                    f.write(f'  Conv(cens): mean={res_mc["conv_time_censor_mean"]:.1f}m, '
                            f'median={res_mc["conv_time_censor_median"]:.1f}m\n')
            f.write('\n')

    logger.info(f"\n✓ Results saved to {save_dir}")


if __name__ == '__main__':
    main()
