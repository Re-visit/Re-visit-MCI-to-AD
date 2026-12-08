   

import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import pickle
import importlib
import argparse
import logging
import json
import random
import csv
import shutil
from pathlib import Path
from datetime import datetime

from .model import ReVisitAD
from .data import (
    TemporalMRIDataset,
    TemporalSurvivalDataset,
    collate_temporal_batch,
    collate_temporal_batch_trimmed,
)
from .metrics import concordance_index
from .schema import (
    ClinicalSidecarTransformer,
    build_schema_info,
    make_clinical_input_film_mask,
    read_feature_names,
    write_onehot_mapping_csv,
)
from .feature_profiles import (
    DEFAULT_CLINICAL_FEATURE_PROFILE,
    available_profiles,
    profile_feature_indices,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def setup_output_logging(output_dir: Path):
                                                            
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'training.log'
    root_logger = logging.getLogger()
    resolved_log_path = str(log_path.resolve())
    for handler in root_logger.handlers:
        if isinstance(handler, logging.FileHandler) and getattr(handler, 'baseFilename', None) == resolved_log_path:
            return log_path
    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger.addHandler(file_handler)
    return log_path


def save_checkpoint(payload, path: Path, mirror_dir: str = ''):
                                                                                  
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)
    if mirror_dir:
        mirror = Path(mirror_dir)
        mirror.mkdir(parents=True, exist_ok=True)
        target = mirror / path.name
        mirror_temporary = target.with_suffix(target.suffix + '.tmp')
        shutil.copy2(path, mirror_temporary)
        mirror_temporary.replace(target)
        logger.info("  Checkpoint mirror updated: %s", target)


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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


                                                                             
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
            'visits': adapted_visits,
            'event': event,
            'event_time': event_time,
        })
    return result


def _batch_to_device(batch, device):
    return {
        k: [vi.to(device, non_blocking=True) if isinstance(vi, torch.Tensor) else vi for vi in v]
        if isinstance(v, list)
        else v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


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


def load_feature_indices_from_csv(args):
    if not args.clinical_keep_csv:
        return None

    keep_path = Path(args.clinical_keep_csv)
    if not keep_path.exists():
        raise FileNotFoundError(f"--clinical_keep_csv not found: {keep_path}")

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
            if 0 <= idx < args.d_clinical:
                indices.append(idx)
            else:
                unknown.append(raw)
    else:
        name_col = next((c for c in ('feature', 'feature_name', 'name', 'clinical_name') if c in first), None)
        if name_col is None:
            raise ValueError(
                f"--clinical_keep_csv must contain 'index' or feature-name column; got {list(first.keys())}"
            )
        feature_names = _read_feature_names(args.clinical_names_csv)
        if feature_names is None:
            raise ValueError("--clinical_names_csv is required when --clinical_keep_csv uses feature names")
        name_to_idx = {name: i for i, name in enumerate(feature_names)}
        for row in rows:
            name = str(row.get(name_col, '')).strip()
            if not name:
                continue
            if name in name_to_idx and name_to_idx[name] < args.d_clinical:
                indices.append(name_to_idx[name])
            else:
                unknown.append(name)

    indices = list(dict.fromkeys(indices))
    if not indices:
        raise ValueError(f"No valid feature indices found from {keep_path}")
    if unknown:
        logger.warning("Ignored %d unknown/out-of-range feature entries: %s%s",
                       len(unknown), unknown[:10], '...' if len(unknown) > 10 else '')

    logger.info("  Clinical keep CSV: %s", keep_path)
    logger.info("  Selected clinical features: %d/%d", len(indices), args.d_clinical)
    return np.asarray(indices, dtype=np.int64)


def infer_clinical_feature_names(data, args):
                                                                               
    names = read_feature_names(args.clinical_names_csv)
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
        return [f'clinical_{i}' for i in range(args.d_clinical)]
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
    return [f'clinical_{i}' for i in range(args.d_clinical)]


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


def load_data(args):
              
    logger.info("Loading data from %s", args.data_path)
    data = load_pickle_compat(args.data_path)
    base_feature_names = infer_clinical_feature_names(data, args)
    if len(base_feature_names) != args.d_clinical:
        logger.warning(
            "The clinical feature-name count (%d) differs from --d_clinical (%d); building the schema from the feature-name file",
            len(base_feature_names),
            args.d_clinical,
        )

    if isinstance(data, dict) and 'train' in data:
        train_data, val_data, test_data = data['train'], data['val'], data['test']
    else:
        if isinstance(data, list) and not isinstance(data[0], dict):
            data = adapt_samples(data)
                                                                             
                                                                              
                                                           
        split_seed = args.seed if args.split_seed is None else args.split_seed
        rng = np.random.RandomState(split_seed)
        indices = np.arange(len(data))
        rng.shuffle(indices)
        n_train = int(len(data) * 0.70)
        n_val = int(len(data) * 0.15)
        train_data = [data[i] for i in indices[:n_train]]
        val_data = [data[i] for i in indices[n_train:n_train + n_val]]
        test_data = [data[i] for i in indices[n_train + n_val:]]

    if train_data and not isinstance(train_data[0], dict):
        train_data = adapt_samples(train_data)
        val_data = adapt_samples(val_data)
        test_data = adapt_samples(test_data)

    sidecar_stats = None
    if args.clinical_sidecar_dir or args.clinical_sidecar_csv:
        mapping_output = args.clinical_mapping_output_csv
        if not mapping_output:
            output_root = Path(getattr(args, 'resolved_output_dir', args.output_dir))
            mapping_output = str(output_root / 'clinical_schema_mapping.csv')
        transformer = ClinicalSidecarTransformer(
            base_feature_names,
            sidecar_dir=args.clinical_sidecar_dir,
            sidecar_csv=args.clinical_sidecar_csv,
            mapping_output_csv=mapping_output,
        ).load()
        sidecar_stats = transformer.transform_splits(train_data, val_data, test_data)
        args.clinical_mapping_output_csv = mapping_output
    elif args.write_clinical_mapping_csv:
        mapping_output = args.clinical_mapping_output_csv
        if not mapping_output:
            output_root = Path(getattr(args, 'resolved_output_dir', args.output_dir))
            mapping_output = str(output_root / 'clinical_schema_mapping.csv')
        write_onehot_mapping_csv(mapping_output)
        args.clinical_mapping_output_csv = mapping_output

    landmark_audit = {}
    if getattr(args, 'landmark_mode', 'none') != 'none':
        from .survival import build_landmark_samples

        transformed = {}
        for split, samples in (
            ('train', train_data), ('val', val_data), ('test', test_data)
        ):
            transformed[split], landmark_audit[split] = build_landmark_samples(
                samples,
                mode=args.landmark_mode,
                prediction_horizon=args.prediction_horizon,
                max_visits=args.max_visits,
                fixed_landmark=args.fixed_landmark,
                visit_tolerance=args.landmark_visit_tolerance,
                rolling_risk_set=args.rolling_risk_set,
            )
            logger.info("  Landmark %s: %s", split, landmark_audit[split])
            if not transformed[split]:
                raise RuntimeError(
                    f"Landmark construction produced zero {split} samples; "
                    "check the landmark month and visit tolerance."
                )
        if landmark_audit['train']['events_within_horizon'] == 0:
            raise RuntimeError(
                "Landmark training risk set contains no events within the "
                "prediction horizon."
            )
        train_data = transformed['train']
        val_data = transformed['val']
        test_data = transformed['test']
    args.landmark_audit = landmark_audit

          
    _feat_idx = None
    d_clinical = args.d_clinical
    if args.clinical_keep_csv:
        _feat_idx = load_feature_indices_from_csv(args)
        d_clinical = len(_feat_idx)
        args.resolved_clinical_feature_profile = None
        args.clinical_feature_selection_source = 'csv'
        logger.info("  Feature subset: clinical_keep_csv (%d dimensions)", d_clinical)
    elif args.clinical_feature_profile != 'all':
        _feat_idx = profile_feature_indices(
            args.clinical_feature_profile,
            args.d_clinical,
            base_feature_names=base_feature_names,
        )
        d_clinical = len(_feat_idx)
        args.resolved_clinical_feature_profile = args.clinical_feature_profile
        args.clinical_feature_selection_source = 'built_in_profile'
        logger.info(
            "  Feature subset: built-in profile=%s (%d/%d dimensions)",
            args.clinical_feature_profile,
            d_clinical,
            args.d_clinical,
        )
    else:
        args.resolved_clinical_feature_profile = 'all'
        args.clinical_feature_selection_source = 'all_raw_features'

    schema_info = build_schema_info(base_feature_names).selected(_feat_idx)
    logger.info(
        "  Clinical schema: self-mask blocked=%d, imputation blocked=%d, FiLM blocked=%d",
        int((schema_info.self_mask_allowed <= 0).sum()),
        int((schema_info.impute_allowed <= 0).sum()),
        int((schema_info.film_allowed <= 0).sum()),
    )

    logger.info(
        "  Data split: train=%d, validation=%d, test=%d",
        len(train_data), len(val_data), len(test_data),
    )

    train_ds_temporal = TemporalMRIDataset(
        train_data, max_visits=args.max_visits, min_visits=2,
        d_clinical=d_clinical, d_roi=args.d_roi, feature_indices=_feat_idx)
    val_ds_temporal = TemporalMRIDataset(
        val_data, max_visits=args.max_visits, min_visits=2,
        d_clinical=d_clinical, d_roi=args.d_roi, feature_indices=_feat_idx)

    survival_dataset_class = TemporalSurvivalDataset
    if getattr(args, 'landmark_mode', 'none') != 'none':
        from .survival import LandmarkTemporalSurvivalDataset
        survival_dataset_class = LandmarkTemporalSurvivalDataset

    train_ds_survival = survival_dataset_class(
        train_data, max_visits=args.max_visits, min_visits=1,
        d_clinical=d_clinical, d_roi=args.d_roi, feature_indices=_feat_idx)
    val_ds_survival = survival_dataset_class(
        val_data, max_visits=args.max_visits, min_visits=1,
        d_clinical=d_clinical, d_roi=args.d_roi, feature_indices=_feat_idx)
    test_ds_survival = survival_dataset_class(
        test_data, max_visits=args.max_visits, min_visits=1,
        d_clinical=d_clinical, d_roi=args.d_roi, feature_indices=_feat_idx)

    return (train_ds_temporal, val_ds_temporal,
            train_ds_survival, val_ds_survival, test_ds_survival,
            d_clinical, _feat_idx, schema_info, sidecar_stats, base_feature_names)


def resolve_mmse_feature_index(args, feature_indices, d_clinical):
                                    
    raw_idx = args.mmse_feature_index
    if raw_idx < 0:
        return -1
    if feature_indices is None:
        if raw_idx < d_clinical:
            return raw_idx
        logger.warning("Raw MMSE feature index %d is outside d_clinical=%d", raw_idx, d_clinical)
        return -1

    matches = np.where(np.asarray(feature_indices) == raw_idx)[0]
    if len(matches) == 0:
        logger.warning(
            "Raw MMSE feature index %d is not present in the selected clinical features; "
            "the residual MMSE head will predict change directly.",
            raw_idx,
        )
        return -1
    return int(matches[0])


def resolve_causal_cognitive_trend_features(args, selected_feature_names):
                                                                             
    if not args.use_causal_cognitive_trends:
        return [], []
    requested = [
        token.strip()
        for token in args.causal_cognitive_trend_features.split(",")
        if token.strip()
    ]
    if not requested:
        raise ValueError(
            "--use_causal_cognitive_trends requires at least one feature name"
        )
    name_to_index = {
        str(name).casefold(): index
        for index, name in enumerate(selected_feature_names)
    }
    indices, resolved, missing = [], [], []
    for name in requested:
        index = name_to_index.get(name.casefold())
        if index is None:
            missing.append(name)
            continue
        if index not in indices:
            indices.append(index)
            resolved.append(str(selected_feature_names[index]))
    if missing:
        logger.warning(
            "Causal trend features absent from selected schema: %s",
            missing,
        )
    if not indices:
        raise ValueError(
            "None of the requested causal cognitive trend features are "
            "present in the selected clinical schema"
        )
    return indices, resolved


def compute_dnll_loss(
    hazard, events, event_times, time_bins, sample_weight=None
):
       
    device = hazard.device
    time_bins_tensor = torch.tensor(time_bins, dtype=torch.float32, device=device)
    survival = torch.cumprod(1.0 - hazard.clamp(1e-6, 1 - 1e-6), dim=1)
    survival_prev = torch.cat([
        torch.ones(survival.shape[0], 1, device=device), survival[:, :-1]
    ], dim=1)

    if sample_weight is None:
        sample_weight = torch.ones_like(event_times, dtype=hazard.dtype)
    else:
        sample_weight = sample_weight.to(device=device, dtype=hazard.dtype)

    event_mask = events > 0
    per_sample_loss = torch.zeros_like(event_times, dtype=hazard.dtype)
    if event_mask.any():
        bi = torch.bucketize(
            event_times[event_mask].float(), time_bins_tensor, right=False
        ).clamp(0, len(time_bins) - 1).long()
        h = hazard[event_mask].gather(1, bi.unsqueeze(1)).squeeze(1)
        s = survival_prev[event_mask].gather(1, bi.unsqueeze(1)).squeeze(1)
        per_sample_loss[event_mask] = -torch.log((h * s).clamp(min=1e-8))

    censor_mask = ~event_mask
    if censor_mask.any():
        survival_with_origin = torch.cat([
            torch.ones(survival.shape[0], 1, device=device), survival
        ], dim=1)
        completed_bins = torch.bucketize(
            event_times[censor_mask].float(), time_bins_tensor, right=True
        ).clamp(0, len(time_bins)).long()
        s = survival_with_origin[censor_mask].gather(
            1, completed_bins.unsqueeze(1)
        ).squeeze(1)
        per_sample_loss[censor_mask] = -torch.log(s.clamp(min=1e-8))

    return (
        per_sample_loss * sample_weight
    ).sum() / sample_weight.sum().clamp(min=1e-8)


def apply_training_modality_dropout(
    batch,
    mri_drop_prob=0.0,
    roi_drop_prob=0.0,
):
       
    dropped = dict(batch)
    statistics = {}
    for name, probability in (
        ('mri', float(mri_drop_prob)),
        ('roi', float(roi_drop_prob)),
    ):
        key = f'{name}_available_sequence'
        available = batch.get(key)
        if available is None:
            if probability > 0:
                raise KeyError(
                    f'Modality dropout requires batch[{key!r}]'
                )
            continue
        available = available.clone()
        original = available > 0
        if probability > 0:
            keep = torch.rand_like(available.float()) >= probability
            available = available * keep.to(dtype=available.dtype)
        dropped[key] = available
        hidden = original & (available <= 0)
        statistics[f'{name}_observed'] = int(original.sum().item())
        statistics[f'{name}_hidden'] = int(hidden.sum().item())
    return dropped, statistics


def cumulative_risk_from_hazard(hazard):
                                                                           
    return 1.0 - torch.cumprod(
        1.0 - hazard.clamp(1e-6, 1.0 - 1e-6), dim=1
    )


def compute_modality_consistency_loss(
    masked_hazard,
    reference_hazard,
    sample_weight=None,
):
                                                                               
    masked_risk = cumulative_risk_from_hazard(masked_hazard)
    reference_risk = cumulative_risk_from_hazard(reference_hazard).detach()
    per_sample = (masked_risk - reference_risk).square().mean(dim=1)
    if sample_weight is None:
        return per_sample.mean()
    weight = sample_weight.to(
        device=per_sample.device, dtype=per_sample.dtype
    ).reshape(-1)
    return (per_sample * weight).sum() / weight.sum().clamp(min=1e-8)


def compute_patient_pairwise_ranking_loss(
    hazard,
    events,
    event_times,
    source_patient_ids=None,
    sample_weight=None,
    temperature=0.1,
    time_bins=None,
    horizon=None,
):
       
    if temperature <= 0:
        raise ValueError("Ranking temperature must be positive")

    device = hazard.device
    dtype = hazard.dtype
    if horizon is not None:
        if time_bins is None:
            raise ValueError("time_bins are required for horizon ranking")
        selected = [
            index for index, value in enumerate(time_bins)
            if float(value) <= float(horizon)
        ]
        if not selected:
            raise ValueError(f"No time bin is available at horizon={horizon}")
        last_index = selected[-1]
    else:
        last_index = hazard.shape[1] - 1
    survival_final = torch.cumprod(
        1.0 - hazard[:, :last_index + 1].clamp(1e-6, 1 - 1e-6),
        dim=1,
    )[:, -1]
    risk = 1.0 - survival_final
    if horizon is None:
        comparable = (
            (events.reshape(-1, 1) > 0)
            & (event_times.reshape(-1, 1) < event_times.reshape(1, -1))
        )
    else:
                                                                        
        case = (events > 0) & (event_times <= float(horizon))
        control = (event_times >= float(horizon)) & ~(
            (events > 0) & (event_times <= float(horizon))
        )
        comparable = case.reshape(-1, 1) & control.reshape(1, -1)

    batch_size = hazard.shape[0]
    if source_patient_ids is not None:
        patient_ids = [str(value) for value in source_patient_ids]
        different_patient = torch.tensor(
            [
                [patient_ids[i] != patient_ids[j] for j in range(batch_size)]
                for i in range(batch_size)
            ],
            device=device,
            dtype=torch.bool,
        )
        comparable = comparable & different_patient
    else:
        comparable = comparable & ~torch.eye(
            batch_size, device=device, dtype=torch.bool
        )

    pair_count = int(comparable.sum().detach().item())
    if pair_count == 0:
        return risk.sum() * 0.0, 0

    if sample_weight is None:
        weight = torch.ones(batch_size, device=device, dtype=dtype)
    else:
        weight = sample_weight.to(device=device, dtype=dtype).reshape(-1)
    pair_weight = weight.reshape(-1, 1) * weight.reshape(1, -1)
    risk_margin = (
        risk.reshape(-1, 1) - risk.reshape(1, -1)
    ) / float(temperature)
    pair_loss = F.softplus(-risk_margin)
    effective_weight = pair_weight * comparable.to(dtype=dtype)
    return (
        (pair_loss * effective_weight).sum()
        / effective_weight.sum().clamp(min=1e-8)
    ), pair_count


def compute_mmse_loss(
    mmse_pred, mmse_gt, mmse_mask, beta=1.0, sample_weight=None
):
                                         
    if mmse_mask.sum() == 0:
        return torch.tensor(0.0, device=mmse_pred.device)
    loss = F.smooth_l1_loss(mmse_pred, mmse_gt, reduction='none', beta=beta)
    if sample_weight is None:
        weight = torch.ones(
            (mmse_pred.shape[0], 1), device=mmse_pred.device, dtype=loss.dtype
        )
    else:
        weight = sample_weight.to(mmse_pred.device, loss.dtype).reshape(-1, 1)
    weighted_mask = mmse_mask * weight
    return (loss * weighted_mask).sum() / weighted_mask.sum().clamp(min=1e-8)


def select_mmse_tensors(outputs, batch, mmse_target='score'):
                                       
    if mmse_target == 'delta':
        return (
            outputs['mmse_delta_pred'],
            batch['mmse_delta_gt'],
            batch['mmse_delta_mask'],
        )
    return outputs['mmse_pred'], batch['mmse_gt'], batch['mmse_mask']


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
        if mmse_target == 'delta' and 'mmse_delta_pred' not in outputs:
            continue
        pred, target, mask = select_mmse_tensors(outputs, batch, mmse_target)
        if mmse_target == 'delta' and 'mmse_gt' in batch and 'mmse_mask' in batch:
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



def evaluate_cindex(model, data_loader, device):
                      
    model.eval()
    all_risks, all_events, all_times = [], [], []
    all_weights = []
    all_source_patient_ids = []
    with torch.no_grad():
        for batch in data_loader:
            batch = _batch_to_device(batch, device)
            outputs = model.forward_stage3(batch)
            hazard = outputs['hazard']
            survival = torch.cumprod(1.0 - hazard.clamp(1e-6, 1 - 1e-6), dim=1)
            risk = 1.0 - survival[:, -1]
            all_risks.append(risk.cpu().numpy())
            all_events.append(batch['event'].cpu().numpy())
            all_times.append(batch['event_time'].cpu().numpy())
            if 'sample_weight' in batch:
                all_weights.append(batch['sample_weight'].cpu().numpy())
            if 'source_patient_id' in batch:
                all_source_patient_ids.extend(
                    str(value) for value in batch['source_patient_id']
                )
    all_risks = np.concatenate(all_risks)
    all_events = np.concatenate(all_events)
    all_times = np.concatenate(all_times)
    if all_weights:
        weights = np.concatenate(all_weights).astype(float)
        source_ids = (
            np.asarray(all_source_patient_ids)
            if all_source_patient_ids else None
        )
        concordant = 0.0
        comparable = 0.0
        for index in np.flatnonzero(all_events > 0):
            later = all_times > all_times[index]
            if source_ids is not None:
                later &= source_ids != source_ids[index]
            if not later.any():
                continue
            pair_weight = weights[index] * weights[later]
            risk_difference = all_risks[index] - all_risks[later]
            concordant += float(pair_weight[risk_difference > 0].sum())
            concordant += 0.5 * float(pair_weight[risk_difference == 0].sum())
            comparable += float(pair_weight.sum())
        if comparable > 0:
            return concordant / comparable
    return concordance_index(all_times, -all_risks, all_events)


def evaluate_survival_selection_metrics(
    model, data_loader, device, horizon=36.0, additional_horizons=None
):
       
    model.eval()
    hazards, events, times, weights = [], [], [], []
    source_patient_ids = []
    with torch.no_grad():
        for batch in data_loader:
            batch = _batch_to_device(batch, device)
            output = model.forward_stage3(batch)
            hazards.append(output['hazard'].detach().cpu().numpy())
            events.append(batch['event'].detach().cpu().numpy())
            times.append(batch['event_time'].detach().cpu().numpy())
            weights.append(batch.get(
                'sample_weight',
                torch.ones_like(batch['event_time'], dtype=torch.float32),
            ).detach().cpu().numpy())
            if 'source_patient_id' in batch:
                source_patient_ids.extend(
                    str(value) for value in batch['source_patient_id']
                )

    hazard = np.concatenate(hazards)
    event = np.concatenate(events).astype(int)
    event_time = np.concatenate(times).astype(float)
    sample_weight = np.concatenate(weights).astype(float)
    survival = np.cumprod(1.0 - np.clip(hazard, 1e-6, 1 - 1e-6), axis=1)
    risk_final = 1.0 - survival[:, -1]
    time_bins_array = np.asarray(model.time_bins, dtype=float)

    source_ids = (
        np.asarray(source_patient_ids, dtype=str)
        if source_patient_ids else None
    )
    concordant = 0.0
    comparable = 0.0
    for index in np.flatnonzero(event > 0):
        later = event_time > event_time[index]
        if source_ids is not None:
            later &= source_ids != source_ids[index]
        if not later.any():
            continue
        pair_weight = sample_weight[index] * sample_weight[later]
        difference = risk_final[index] - risk_final[later]
        concordant += float(pair_weight[difference > 0].sum())
        concordant += 0.5 * float(pair_weight[difference == 0].sum())
        comparable += float(pair_weight.sum())
    patient_weighted_cindex = (
        concordant / comparable if comparable > 0
        else concordance_index(event_time, -risk_final, event)
    )

    from paper.evaluate_paper_metrics import horizon_ipcw_components
    requested_horizons = [float(horizon)]
    for extra in additional_horizons or []:
        extra = float(extra)
        if extra not in requested_horizons:
            requested_horizons.append(extra)

    metrics = {
        'patient_weighted_cindex': float(patient_weighted_cindex),
        'horizon': float(horizon),
    }
    for requested_horizon in requested_horizons:
        horizon_index = int(np.searchsorted(
            time_bins_array, requested_horizon, side='left'
        ))
        horizon_index = min(horizon_index, hazard.shape[1] - 1)
        risk_horizon = 1.0 - survival[:, horizon_index]
        y, ipcw_weight, included, _ = horizon_ipcw_components(
            event, event_time, requested_horizon
        )
        effective_weight = sample_weight * ipcw_weight
        case = included & (y == 1)
        control = included & (y == 0)
        if case.any() and control.any():
            case_risk = risk_horizon[case]
            control_risk = risk_horizon[control]
            pair_concordance = (
                (case_risk[:, None] > control_risk[None, :]).astype(float)
                + 0.5 * (case_risk[:, None] == control_risk[None, :])
            )
            pair_weights = (
                effective_weight[case, None]
                * effective_weight[None, control]
            )
            auc = float(
                (pair_concordance * pair_weights).sum()
                / max(float(pair_weights.sum()), 1e-12)
            )
        else:
            auc = float('nan')
        brier = float(
            (effective_weight * (y - risk_horizon) ** 2).sum()
            / max(float(sample_weight.sum()), 1e-12)
        )
        suffix = f'{int(round(requested_horizon))}'
        metrics[f'auc{suffix}_ipcw'] = auc
        metrics[f'brier{suffix}_ipcw'] = brier
    return metrics


                                                                       

def train_stage1(model, train_loader, val_loader, args, device, output_dir):
    logger.info("=" * 60)
    logger.info("Stage 1: structured ODE, multimodal reconstruction, and FiLM")
    logger.info("=" * 60)
    if args.epochs_stage1 <= 0:
        logger.info("  S1 skipped: epochs_stage1 <= 0")
        return model

    model.unfreeze_all()
    optimizer = torch.optim.AdamW(model.get_trainable_params(), lr=args.lr_stage1, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(args.epochs_stage1):
        model.train()
        train_losses = {'ode': [], 'mri_recon': [], 'clin_recon': [], 'clin_impute': [], 'film': [], 'total': []}

        for batch in train_loader:
            batch = _batch_to_device(batch, device)
            optimizer.zero_grad()

            outputs = model.forward_stage1(batch)
            ode_loss = outputs['ode_loss']
            mri_recon = outputs['mri_recon_loss']
            clin_recon = outputs['clinical_recon_loss']
            clin_impute = outputs.get('clinical_impute_loss', torch.tensor(0.0, device=device))
            film_reg = outputs['film_reg_loss']

            total = (ode_loss + mri_recon + 0.5 * clin_recon
                     + args.lambda_impute * clin_impute + 0.01 * film_reg)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses['ode'].append(ode_loss.item())
            train_losses['mri_recon'].append(mri_recon.item())
            train_losses['clin_recon'].append(clin_recon.item())
            train_losses['clin_impute'].append(clin_impute.item())
            train_losses['film'].append(film_reg.item())
            train_losses['total'].append(total.item())

                      
        model.eval()
        val_losses = {'total': []}
        with torch.no_grad():
            for batch in val_loader:
                batch = _batch_to_device(batch, device)
                outputs = model.forward_stage1(batch)
                total = (outputs['ode_loss'] + outputs['mri_recon_loss']
                         + 0.5 * outputs['clinical_recon_loss']
                         + args.lambda_impute * outputs.get('clinical_impute_loss', torch.tensor(0.0, device=device))
                         + 0.01 * outputs['film_reg_loss'])
                val_losses['total'].append(total.item())

        avg_train = np.mean(train_losses['total'])
        avg_val = np.mean(val_losses['total'])
        scheduler.step(avg_val)

        logger.info(f"  S1 Ep {epoch+1}: train_total={avg_train:.4f} "
                     f"(ode={np.mean(train_losses['ode']):.4f}, "
                     f"mri={np.mean(train_losses['mri_recon']):.4f}, "
                     f"clin={np.mean(train_losses['clin_recon']):.4f}, "
                     f"impute={np.mean(train_losses['clin_impute']):.4f}) "
                     f"val_total={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            save_checkpoint({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_loss': avg_val,
                'stage': 1,
            }, output_dir / 'stage1_best.pt', args.checkpoint_mirror_dir)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("  Stage 1 early stopping at epoch %d", epoch + 1)
                break

    ckpt = torch.load(output_dir / 'stage1_best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    logger.info("  Best Stage 1 validation loss: %.4f", best_val_loss)
    return model


                                                                        

def train_stage2_tau(model, train_loader, val_loader, args, device, output_dir):
    logger.info("=" * 60)
    logger.info("Stage 2: tau network, ODE fine-tuning, and tau-NLL uncertainty")
    logger.info("=" * 60)
    if args.epochs_stage2 <= 0:
        logger.info("  S2 skipped: epochs_stage2 <= 0")
        return model

    model.freeze_encoder_decoder()
    trainable = []
    for module_name in ('ode_func', 'tau_network', 'time_embed'):
        module = getattr(model, module_name, None)
        if module is not None:
            trainable.extend(module.parameters())
    if getattr(model, 'history_transformer_affects_tau', False):
        history_params = (
            list(model.history_transformer_parameters())
            if hasattr(model, 'history_transformer_parameters')
            else []
        )
        if history_params:
            trainable.extend(history_params)
            logger.info(
                "  History Transformer affects tau: training %d parameters in Stage 2.",
                sum(p.numel() for p in history_params),
            )
    if not trainable:
        logger.info("  S2 skipped: no ODE/tau/time parameters are present")
        save_checkpoint({
            'model_state_dict': model.state_dict(),
            'epoch': -1,
            'val_loss': 0.0,
            'stage': 2,
            'stage2_skipped_no_temporal_parameters': True,
        }, output_dir / 'stage2_best.pt', args.checkpoint_mirror_dir)
        return model
    optimizer = torch.optim.AdamW(trainable, lr=args.lr_stage2, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(args.epochs_stage2):
        model.train()
        train_losses = {'ode': [], 'tau_reg': [], 'tau_nll': [], 'total': []}

        for batch in train_loader:
            batch = _batch_to_device(batch, device)
            optimizer.zero_grad()

            outputs = model.forward_stage2_tau(batch)
            ode_loss = outputs['ode_loss']
            tau_reg = outputs['tau_reg_loss']
            tau_nll = outputs['tau_nll_loss']

            total = ode_loss + 0.1 * tau_reg + args.tau_nll_weight * tau_nll
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            train_losses['ode'].append(ode_loss.item())
            train_losses['tau_reg'].append(tau_reg.item())
            train_losses['tau_nll'].append(tau_nll.item() if isinstance(tau_nll, torch.Tensor) else tau_nll)
            train_losses['total'].append(total.item())

                      
        model.eval()
        val_losses = {'total': []}
        with torch.no_grad():
            for batch in val_loader:
                batch = _batch_to_device(batch, device)
                outputs = model.forward_stage2_tau(batch)
                total = (outputs['ode_loss'] + 0.1 * outputs['tau_reg_loss']
                         + args.tau_nll_weight * outputs['tau_nll_loss'])
                val_losses['total'].append(total.item())

        avg_train = np.mean(train_losses['total'])
        avg_val = np.mean(val_losses['total'])
        scheduler.step(avg_val)

        logger.info(f"  S2 Ep {epoch+1}: train_total={avg_train:.4f} "
                     f"(ode={np.mean(train_losses['ode']):.4f}, "
                     f"tau_reg={np.mean(train_losses['tau_reg']):.4f}, "
                     f"tau_nll={np.mean(train_losses['tau_nll']):.4f}, "
                     f"α_std={outputs.get('alpha_std', 0.0):.4f}, "
                     f"σ_base={outputs['sigma_base']:.4f}) "
                     f"val_total={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            save_checkpoint({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_loss': avg_val,
                'stage': 2,
            }, output_dir / 'stage2_best.pt', args.checkpoint_mirror_dir)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("  Stage 2 early stopping at epoch %d", epoch + 1)
                break

    ckpt = torch.load(output_dir / 'stage2_best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    logger.info("  Best Stage 2 validation loss: %.4f", best_val_loss)
    tau_network = getattr(model, 'tau_network', None)
    if hasattr(tau_network, 'log_sigma_base'):
        logger.info("  Learned Stage 2 sigma_base: %.4f", tau_network.log_sigma_base.exp().item())
    else:
        logger.info("  S2 σ_base: N/A (tau uncertainty module absent)")
    return model


                                                                      

def train_stage3(model, train_loader, val_loader, args, device, output_dir, time_bins):
    logger.info("=" * 60)
    logger.info("Stage 3: ODE extrapolation, interval-specific hazards, and DNLL")
    logger.info("=" * 60)

    model.freeze_encoder_decoder_ode_tau()
                                                                           
                                                                            
                                                                          
    model.temperature.requires_grad = False
    tau_network = getattr(model, 'tau_network', None)
    if hasattr(tau_network, 'log_sigma_base'):
        tau_network.log_sigma_base.requires_grad = False
    if hasattr(model, 'stage3_primary_hazard_parameters'):
        prediction_params = list(model.stage3_primary_hazard_parameters())
    else:
        prediction_params = list(model.hazard_head.parameters())
    if not prediction_params:
        raise RuntimeError('Stage 3 has no trainable primary hazard head')
    history_params = (
        list(model.history_transformer_parameters())
        if hasattr(model, 'history_transformer_parameters')
        else []
    )
    if history_params:
        prediction_params.extend(history_params)
        logger.info(
            "  History Transformer enabled: training %d parameters with the hazard objective.",
            sum(p.numel() for p in history_params),
        )
    gated_residual_params = (
        list(model.gated_history_ode_parameters())
        if hasattr(model, 'gated_history_ode_parameters')
        else []
    )
    if gated_residual_params:
        prediction_params.extend(gated_residual_params)
        logger.info(
            "  Gated direct/ODE hazard enabled: training %d direct-head/gate parameters; "
            "initial ODE weights=%s.",
            sum(p.numel() for p in gated_residual_params),
            [
                round(float(value), 4)
                for value in torch.sigmoid(
                    model.history_ode_gate_logits.detach()
                ).cpu().tolist()
            ],
        )
    trend_params = (
        list(model.causal_cognitive_trend_parameters())
        if hasattr(model, 'causal_cognitive_trend_parameters')
        else []
    )
    if trend_params:
        prediction_params.extend(trend_params)
        logger.info(
            "  Causal cognitive trend adapter enabled: training %d parameters.",
            sum(p.numel() for p in trend_params),
        )

    temporal_params = []
    if getattr(args, 'stage3_unfreeze_temporal_dynamics', False):
        seen = {id(p) for p in prediction_params}
        for module_name in ('ode_func', 'time_embed'):
            module = getattr(model, module_name, None)
            if module is None:
                continue
            for parameter in module.parameters():
                parameter.requires_grad = (
                    args.stage3_temporal_warmup_epochs == 0
                )
                if id(parameter) not in seen:
                    temporal_params.append(parameter)
                    seen.add(id(parameter))
        logger.info(
            "  Controlled temporal adaptation: %d ODE/time-embedding parameters, "
            "lr_scale=%.3f, head-only warm-up=%d epoch(s).",
            sum(p.numel() for p in temporal_params),
            args.stage3_temporal_lr_scale,
            args.stage3_temporal_warmup_epochs,
        )
        logger.info(
            "  Encoders, decoder, tau network, temperature and tau uncertainty remain frozen."
        )
    mmse_params = []
    has_mmse_head = getattr(model, 'use_mmse_head', False) and hasattr(model, 'mmse_head')
    survival_first_mmse = (
        getattr(args, 'stage3_survival_first_mmse', False)
        and has_mmse_head
    )
    if has_mmse_head:
        mmse_params = list(model.mmse_head.parameters())
        if survival_first_mmse:
            logger.info(
                "  Survival-first MMSE mode: Stage 3 trains the hazard objective only; "
                "the best survival checkpoint is then loaded before MMSE-head training."
            )
            logger.info(
                "  Stage 3 hazard optimizer: hazard_lr=%.2e, hazard_clip=%.2f",
                args.lr_stage3,
                args.hazard_grad_clip,
            )
        else:
            logger.info(
                "  Auxiliary task: MMSE %s prediction (lambda=%.3f)",
                args.mmse_target,
                args.lambda_mmse,
            )
            logger.info(
                "  Stage 3 separate optimizer groups: hazard_lr=%.2e, mmse_lr=%.2e, "
                "hazard_clip=%.2f, mmse_clip=%.2f",
                args.lr_stage3,
                args.lr_stage3 * args.mmse_lr_scale,
                args.hazard_grad_clip,
                args.mmse_grad_clip,
            )
    optimizer_groups = [{
        'params': prediction_params,
        'lr': args.lr_stage3,
        'weight_decay': 1e-4,
        'name': 'prediction',
    }]
    if temporal_params:
        initial_temporal_lr = (
            0.0 if args.stage3_temporal_warmup_epochs > 0
            else args.lr_stage3 * args.stage3_temporal_lr_scale
        )
        optimizer_groups.append({
            'params': temporal_params,
            'lr': initial_temporal_lr,
            'weight_decay': 1e-5,
            'name': 'temporal_dynamics',
        })
    optimizer = torch.optim.AdamW(optimizer_groups)
    mmse_optimizer = (
        torch.optim.AdamW(mmse_params, lr=args.lr_stage3 * args.mmse_lr_scale, weight_decay=1e-4)
        if mmse_params and not survival_first_mmse else None
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=7, factor=0.5)

    best_val_cindex = 0.0
    best_selection_score = -float('inf')
    best_selection_metrics = None
    patience_counter = 0

    for epoch in range(args.epochs_stage3):
        if (
            temporal_params
            and epoch == args.stage3_temporal_warmup_epochs
            and optimizer.param_groups[1]['lr'] == 0.0
        ):
            for parameter in temporal_params:
                parameter.requires_grad = True
            optimizer.param_groups[1]['lr'] = (
                optimizer.param_groups[0]['lr']
                * args.stage3_temporal_lr_scale
            )
            logger.info(
                "  S3 Ep %d: temporal adaptation activated at lr=%.2e",
                epoch + 1,
                optimizer.param_groups[1]['lr'],
            )
        model.train()
                                                                             
                                                                          
                                                                            
        for module_name in (
            'clinical_imputer', 'encoder', 'decoder', 'tau_network'
        ):
            module = getattr(model, module_name, None)
            if module is not None:
                module.eval()
        if not temporal_params:
            for module_name in ('ode_func', 'time_embed'):
                module = getattr(model, module_name, None)
                if module is not None:
                    module.eval()
        train_losses = []
        dnll_losses = []
        rank_losses = []
        rank36_losses, rank60_losses = [], []
        rank_pairs = 0
        rank36_pairs, rank60_pairs = 0, 0
        adaptive_gate_reg_losses = []
        adaptive_gate_smooth_losses = []
        adaptive_gate_means = []
        modality_consistency_losses = []
        modality_observed = {'mri': 0, 'roi': 0}
        modality_hidden = {'mri': 0, 'roi': 0}
        mmse_losses = []

        rank_warmup = 1.0
        if args.rank_loss_warmup_epochs > 0:
            rank_warmup = min(
                1.0, float(epoch + 1) / args.rank_loss_warmup_epochs
            )
        rank_weight = args.rank_loss_weight * rank_warmup
        rank36_weight = args.rank36_weight * rank_warmup
        rank60_weight = args.rank60_weight * rank_warmup

        for batch in train_loader:
            batch = _batch_to_device(batch, device)
            optimizer.zero_grad()
            if mmse_optimizer is not None:
                mmse_optimizer.zero_grad()

            augmented_batch = batch
            if (
                args.train_mri_dropout_prob > 0
                or args.train_roi_dropout_prob > 0
            ):
                augmented_batch, dropout_statistics = (
                    apply_training_modality_dropout(
                        batch,
                        mri_drop_prob=args.train_mri_dropout_prob,
                        roi_drop_prob=args.train_roi_dropout_prob,
                    )
                )
                for modality in ('mri', 'roi'):
                    modality_observed[modality] += dropout_statistics.get(
                        f'{modality}_observed', 0
                    )
                    modality_hidden[modality] += dropout_statistics.get(
                        f'{modality}_hidden', 0
                    )

            outputs = model.forward_stage3(augmented_batch)
            augmented_dnll = compute_dnll_loss(
                outputs['hazard'], batch['event'], batch['event_time'],
                time_bins, sample_weight=batch.get('sample_weight')
            )
            loss_dnll = augmented_dnll
            consistency_loss = None
            if args.modality_consistency_weight > 0:
                complete_outputs = model.forward_stage3(batch)
                complete_dnll = compute_dnll_loss(
                    complete_outputs['hazard'],
                    batch['event'],
                    batch['event_time'],
                    time_bins,
                    sample_weight=batch.get('sample_weight'),
                )
                                                                        
                                                                           
                loss_dnll = 0.5 * (augmented_dnll + complete_dnll)
                consistency_loss = compute_modality_consistency_loss(
                    outputs['hazard'],
                    complete_outputs['hazard'],
                    sample_weight=batch.get('sample_weight'),
                )
            loss = loss_dnll
            if consistency_loss is not None:
                loss = (
                    loss
                    + args.modality_consistency_weight * consistency_loss
                )
                modality_consistency_losses.append(
                    consistency_loss.item()
                )
            dnll_losses.append(loss_dnll.item())
            if args.use_multiscale_rank_loss:
                if rank36_weight > 0:
                    loss_rank36, comparable_pairs36 = compute_patient_pairwise_ranking_loss(
                        outputs['hazard'],
                        batch['event'],
                        batch['event_time'],
                        source_patient_ids=batch.get('source_patient_id'),
                        sample_weight=batch.get('sample_weight'),
                        temperature=args.rank_temperature,
                        time_bins=time_bins,
                        horizon=36.0,
                    )
                    loss = loss + rank36_weight * loss_rank36
                    if comparable_pairs36 > 0:
                        rank36_losses.append(loss_rank36.item())
                        rank36_pairs += comparable_pairs36
                if rank60_weight > 0:
                    loss_rank60, comparable_pairs60 = compute_patient_pairwise_ranking_loss(
                        outputs['hazard'],
                        batch['event'],
                        batch['event_time'],
                        source_patient_ids=batch.get('source_patient_id'),
                        sample_weight=batch.get('sample_weight'),
                        temperature=args.rank_temperature,
                        time_bins=time_bins,
                        horizon=60.0,
                    )
                    loss = loss + rank60_weight * loss_rank60
                    if comparable_pairs60 > 0:
                        rank60_losses.append(loss_rank60.item())
                        rank60_pairs += comparable_pairs60
            elif rank_weight > 0:
                loss_rank, comparable_pairs = compute_patient_pairwise_ranking_loss(
                    outputs['hazard'],
                    batch['event'],
                    batch['event_time'],
                    source_patient_ids=batch.get('source_patient_id'),
                    sample_weight=batch.get('sample_weight'),
                    temperature=args.rank_temperature,
                )
                loss = loss + rank_weight * loss_rank
                if comparable_pairs > 0:
                    rank_losses.append(loss_rank.item())
                    rank_pairs += comparable_pairs
            if (
                args.use_patient_adaptive_ode_gate
                and outputs.get('history_ode_gate') is not None
                and outputs.get('history_ode_gate_global') is not None
            ):
                adaptive_gate = outputs['history_ode_gate']
                global_gate = outputs['history_ode_gate_global']
                gate_reg = (adaptive_gate - global_gate).square().mean()
                if outputs.get('history_ode_gate_delta') is not None:
                    gate_reg = gate_reg + 0.1 * outputs[
                        'history_ode_gate_delta'
                    ].square().mean()
                gate_smooth = (
                    adaptive_gate[:, 1:] - adaptive_gate[:, :-1]
                ).square().mean()
                loss = (
                    loss
                    + args.adaptive_ode_gate_reg_weight * gate_reg
                    + args.adaptive_ode_gate_smooth_weight * gate_smooth
                )
                adaptive_gate_reg_losses.append(gate_reg.item())
                adaptive_gate_smooth_losses.append(gate_smooth.item())
                adaptive_gate_means.append(
                    adaptive_gate.detach().mean(dim=0).cpu().numpy()
                )
            if (
                getattr(model, 'use_mmse_head', False)
                and not survival_first_mmse
                and 'mmse_gt' in batch
            ):
                mmse_pred, mmse_target, mmse_mask = select_mmse_tensors(
                    outputs,
                    batch,
                    args.mmse_target,
                )
                loss_mmse = compute_mmse_loss(
                    mmse_pred,
                    mmse_target,
                    mmse_mask,
                    beta=args.mmse_huber_beta,
                    sample_weight=batch.get('sample_weight'),
                )
                loss = loss + args.lambda_mmse * loss_mmse
                mmse_losses.append(loss_mmse.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                prediction_params + temporal_params, args.hazard_grad_clip
            )
            if mmse_params:
                torch.nn.utils.clip_grad_norm_(mmse_params, args.mmse_grad_clip)
            optimizer.step()
            if mmse_optimizer is not None:
                mmse_optimizer.step()
            train_losses.append(loss.item())

        selection_metrics = evaluate_survival_selection_metrics(
            model, val_loader, device, horizon=36.0,
            additional_horizons=[60.0],
        )
        val_cindex = selection_metrics['patient_weighted_cindex']
        if args.use_composite_checkpoint_selection:
            selection_score = (
                args.selection_cindex_weight * val_cindex
                + args.selection_auc36_weight * selection_metrics['auc36_ipcw']
                + args.selection_auc60_weight * selection_metrics['auc60_ipcw']
                - args.selection_brier36_weight * selection_metrics['brier36_ipcw']
                - args.selection_brier60_weight * selection_metrics['brier60_ipcw']
            )
            if not np.isfinite(selection_score):
                logger.warning(
                    'Composite validation score is non-finite; falling back to C-index.'
                )
                selection_score = val_cindex
        else:
            selection_score = val_cindex
        scheduler.step(selection_score)
        best_val_cindex = max(best_val_cindex, val_cindex)

        msg = (f"  S3 Ep {epoch+1}: train_loss={np.mean(train_losses):.4f}, "
               f"dnll={np.mean(dnll_losses):.4f}")
        if rank_losses:
            msg += (
                f", rank={np.mean(rank_losses):.4f}"
                f" (weight={rank_weight:.3f}, pairs={rank_pairs})"
            )
        if rank36_losses:
            msg += (
                f", rank36={np.mean(rank36_losses):.4f}"
                f" (weight={rank36_weight:.3f}, pairs={rank36_pairs})"
            )
        if rank60_losses:
            msg += (
                f", rank60={np.mean(rank60_losses):.4f}"
                f" (weight={rank60_weight:.3f}, pairs={rank60_pairs})"
            )
        if adaptive_gate_reg_losses:
            msg += (
                f", gate_reg={np.mean(adaptive_gate_reg_losses):.6f}"
                f", gate_smooth={np.mean(adaptive_gate_smooth_losses):.6f}"
            )
            patient_gate_mean = np.stack(adaptive_gate_means).mean(axis=0)
            msg += ", patient_ode_gate_mean=[" + ",".join(
                f"{value:.3f}" for value in patient_gate_mean
            ) + "]"
        if modality_consistency_losses:
            msg += (
                f", modality_consistency="
                f"{np.mean(modality_consistency_losses):.6f}"
                f" (weight={args.modality_consistency_weight:.3f})"
            )
        if args.train_mri_dropout_prob > 0 or args.train_roi_dropout_prob > 0:
            hidden_rates = []
            for modality in ('mri', 'roi'):
                denominator = max(modality_observed[modality], 1)
                hidden_rates.append(
                    f"{modality}={modality_hidden[modality] / denominator:.3f}"
                )
            msg += ", train_modality_hidden=[" + ",".join(hidden_rates) + "]"
        if mmse_losses:
            msg += f", mmse={np.mean(mmse_losses):.4f}"
        if getattr(model, 'use_gated_history_ode_hazard', False):
            gate_values = torch.sigmoid(
                model.history_ode_gate_logits.detach()
            ).cpu().tolist()
            msg += ", global_ode_gate=[" + ",".join(
                f"{value:.3f}" for value in gate_values
            ) + "]"
        if getattr(model, 'use_causal_cognitive_trends', False):
            trend_scale = torch.sigmoid(
                model.causal_cognitive_trend_scale_logit.detach()
            ).item()
            msg += f", cognitive_trend_scale={trend_scale:.3f}"
        msg += (
            f", val_cindex={val_cindex:.4f}"
            f", val_auc36_ipcw={selection_metrics['auc36_ipcw']:.4f}"
            f", val_brier36_ipcw={selection_metrics['brier36_ipcw']:.4f}"
            f", val_auc60_ipcw={selection_metrics['auc60_ipcw']:.4f}"
            f", val_brier60_ipcw={selection_metrics['brier60_ipcw']:.4f}"
            f", selection_score={selection_score:.4f}"
        )
        logger.info(msg)

        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_selection_metrics = dict(selection_metrics)
            patience_counter = 0
            save_checkpoint({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_cindex': val_cindex,
                'val_auc36_ipcw': selection_metrics['auc36_ipcw'],
                'val_brier36_ipcw': selection_metrics['brier36_ipcw'],
                'val_auc60_ipcw': selection_metrics['auc60_ipcw'],
                'val_brier60_ipcw': selection_metrics['brier60_ipcw'],
                'selection_score': selection_score,
                'composite_checkpoint_selection': bool(
                    args.use_composite_checkpoint_selection
                ),
                'stage': 3,
                'stage3_unfreeze_temporal_dynamics': bool(temporal_params),
                'stage3_temporal_lr_scale': args.stage3_temporal_lr_scale,
                'stage3_temporal_warmup_epochs': args.stage3_temporal_warmup_epochs,
                'rank_loss_weight': args.rank_loss_weight,
                'rank_temperature': args.rank_temperature,
                'rank_loss_warmup_epochs': args.rank_loss_warmup_epochs,
                'use_multiscale_rank_loss': args.use_multiscale_rank_loss,
                'rank36_weight': args.rank36_weight,
                'rank60_weight': args.rank60_weight,
                'train_mri_dropout_prob': args.train_mri_dropout_prob,
                'train_roi_dropout_prob': args.train_roi_dropout_prob,
                'modality_consistency_weight': args.modality_consistency_weight,
            }, output_dir / 'stage3_best.pt', args.checkpoint_mirror_dir)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("  Stage 3 early stopping at epoch %d", epoch + 1)
                break

    ckpt = torch.load(output_dir / 'stage3_best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    logger.info(
        "  S3 best selection_score=%.4f; max val_cindex=%.4f; selected metrics=%s",
        best_selection_score,
        best_val_cindex,
        best_selection_metrics,
    )
    return model


def train_mmse_head_only(model, train_loader, val_loader, args, device, output_dir):
    if not getattr(model, 'use_mmse_head', False) or not hasattr(model, 'mmse_head'):
        return model

    logger.info("=" * 60)
    logger.info("Stage 3b: freeze the survival model and fine-tune the MMSE head")
    logger.info("=" * 60)

    for p in model.parameters():
        p.requires_grad = False
    mmse_params = list(model.mmse_head.parameters())
    for p in mmse_params:
        p.requires_grad = True
    model.temperature.requires_grad = False

    mmse_lr = args.lr_stage3 * args.mmse_lr_scale
    optimizer = torch.optim.AdamW(mmse_params, lr=mmse_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5)

    select_metric = getattr(args, 'mmse_head_select_metric', 'loss')
    logger.info(
        "  MMSE-only optimizer: target=%s, lr=%.2e, clip=%.2f, epochs=%d, patience=%d, selection=%s",
        args.mmse_target,
        mmse_lr,
        args.mmse_grad_clip,
        args.epochs_mmse_head,
        args.mmse_head_patience,
        select_metric,
    )

    best_score = float('inf')
    best_val_loss = float('inf')
    best_val_mae = float('nan')
    patience_counter = 0

    for epoch in range(args.epochs_mmse_head):
        model.eval()
        model.mmse_head.train()
        train_losses = []

        for batch in train_loader:
            batch = _batch_to_device(batch, device)
            if 'mmse_gt' not in batch:
                continue

            optimizer.zero_grad()
            outputs = model.forward_stage3(batch)
            mmse_pred, mmse_target, mmse_mask = select_mmse_tensors(
                outputs,
                batch,
                args.mmse_target,
            )
            if mmse_mask.sum() == 0:
                continue
            loss_mmse = compute_mmse_loss(
                mmse_pred,
                mmse_target,
                mmse_mask,
                beta=args.mmse_huber_beta,
                sample_weight=batch.get('sample_weight'),
            )
            loss_mmse.backward()
            torch.nn.utils.clip_grad_norm_(mmse_params, args.mmse_grad_clip)
            optimizer.step()
            train_losses.append(loss_mmse.item())

        model.eval()
        val_losses = []
        val_abs_errs = []
        with torch.no_grad():
            for batch in val_loader:
                batch = _batch_to_device(batch, device)
                if 'mmse_gt' not in batch:
                    continue
                outputs = model.forward_stage3(batch)
                mmse_pred, mmse_target, mmse_mask = select_mmse_tensors(
                    outputs,
                    batch,
                    args.mmse_target,
                )
                if mmse_mask.sum() == 0:
                    continue
                loss_mmse = compute_mmse_loss(
                    mmse_pred,
                    mmse_target,
                    mmse_mask,
                    beta=args.mmse_huber_beta,
                    sample_weight=batch.get('sample_weight'),
                )
                val_losses.append(loss_mmse.item())
                valid = mmse_mask > 0
                if valid.any():
                    diff = mmse_pred[valid] - mmse_target[valid]
                    val_abs_errs.append(diff.abs().cpu().numpy())

        avg_train = float(np.mean(train_losses)) if train_losses else float('nan')
        avg_val = float(np.mean(val_losses)) if val_losses else float('inf')
        val_mae = (
            float(np.concatenate(val_abs_errs).mean())
            if val_abs_errs else float('nan')
        )
        score = val_mae if select_metric == 'mae' else avg_val
        if not np.isfinite(score):
            score = float('inf')
        scheduler.step(score)

        logger.info(
            "  S3b Ep %d: train_mmse=%.4f, val_mmse=%.4f, val_mae=%.4f",
            epoch + 1,
            avg_train,
            avg_val,
            val_mae,
        )

        if score < best_score:
            best_score = score
            best_val_loss = avg_val
            best_val_mae = val_mae
            patience_counter = 0
            save_checkpoint({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_mmse_loss': avg_val,
                'val_mmse_mae': val_mae,
                'best_metric': select_metric,
                'best_score': best_score,
                'stage': '3b_mmse_head_only',
            }, output_dir / 'stage3b_mmse_best.pt', args.checkpoint_mirror_dir)
        else:
            patience_counter += 1
            if patience_counter >= args.mmse_head_patience:
                logger.info("  Stage 3b early stopping at epoch %d", epoch + 1)
                break

    best_path = output_dir / 'stage3b_mmse_best.pt'
    if not best_path.exists():
        logger.warning("  Stage 3b found no usable MMSE labels; retaining the survival checkpoint.")
        return model

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    logger.info(
        "  Best Stage 3b %s: %.4f (validation MMSE loss=%.4f, validation MAE=%.4f)",
        select_metric,
        best_score,
        best_val_loss,
        best_val_mae,
    )
    return model


                                                                          

def calibrate_temperature(model, val_loader, device, output_dir, config, args):
    logger.info("=" * 60)
    logger.info("Stage 4: temperature-scaling calibration")
    logger.info("=" * 60)

    T_opt = model.calibrate_temperature(
        val_loader,
        device,
        l2_weight=(
            args.per_bin_temperature_l2
            if args.use_per_bin_temperature else 0.0
        ),
        smooth_weight=(
            args.per_bin_temperature_smooth
            if args.use_per_bin_temperature else 0.0
        ),
    )
    logger.info("  Optimal temperature: %s", T_opt)

    save_checkpoint({
        'model_state_dict': model.state_dict(),
        'config': config,
        'temperature': T_opt,
    }, output_dir / 'calibrated_model.pt', args.checkpoint_mirror_dir)
    logger.info("  Saved the calibrated model")
    return T_opt


def normalize_checkpoint_state_for_model(state, model):
                                                                          
    model_state = model.state_dict()
    model_keys = set(model_state)
    normalized = {}
    remapped = []
    legacy = 'encoder.clinical_film.module.'
    current = 'encoder.clinical_film.'
    for key, value in state.items():
        target = key
        if legacy in key:
            candidate = key.replace(legacy, current, 1)
            if candidate in model_keys and key not in model_keys:
                target = candidate
                remapped.append((key, candidate))
        if (
            target == 'temperature'
            and target in model_state
            and getattr(value, 'numel', lambda: 0)() == 1
            and model_state[target].numel() > 1
        ):
            value = value.reshape(1).expand_as(model_state[target]).clone()
            remapped.append(('temperature[scalar]', 'temperature[per_bin]'))
        if target in normalized:
            raise RuntimeError(f'Checkpoint key collision after migration: {target}')
        normalized[target] = value
    return normalized, remapped


def main(defaults=None, argv=None):
    parser = argparse.ArgumentParser(
        description='ReVisit-AD: mask-aware clinical input + MMSE-delta + survival-first training'
    )
    parser.add_argument('--data_path', type=str, default='./data/adni_dataset.pkl')
    parser.add_argument('--output_dir', type=str, default='./outputs/revisit_ad')
    parser.add_argument('--run_name', type=str, default='',
                        help='Optional run subdirectory created below output_dir.')
    parser.add_argument('--timestamp_run_dir', action='store_true',
                        help='Append a timestamp to output_dir/run_name to avoid overwriting prior runs.')
        
    parser.add_argument('--d_mri_latent', type=int, default=512)
    parser.add_argument('--d_clinical_latent', type=int, default=128)
    parser.add_argument('--d_roi_latent', type=int, default=64)
    parser.add_argument('--d_clinical', type=int, default=79)
    parser.add_argument('--d_roi', type=int, default=20)
    parser.add_argument('--d_hidden_ode', type=int, default=256)
    parser.add_argument('--n_layers_ode', type=int, default=3)
    parser.add_argument('--d_hidden_risk', type=int, default=128)
    parser.add_argument('--d_hidden_tau', type=int, default=64)
    parser.add_argument('--no_film', action='store_true')
    parser.add_argument('--film_hidden', type=int, default=64)
    parser.add_argument('--no_tau_uncertainty', action='store_true',
                        help='Disable tau uncertainty and use deterministic biological time.')
    parser.add_argument('--use_mmse_head', action='store_true', default=True,
                        help='Enable the MMSE trajectory head; enabled by default.')
    parser.add_argument(
        '--no_mmse_head',
        dest='use_mmse_head',
        action='store_false',
        help=(
            'Disable the MMSE auxiliary head and Stage 3b training. This is intended '
            'for negative controls where auxiliary cognitive outcomes must not reintroduce clinical values.'
        ),
    )
    parser.add_argument('--lambda_mmse', type=float, default=0.3,
                        help='MMSE loss weight for joint Stage 3 training; recorded only in survival-first mode.')
    parser.add_argument('--mmse_target', type=str, default='delta', choices=['score', 'delta'],
                        help='MMSE target: score for future absolute score, delta for future-minus-reference score.')
    parser.add_argument('--mmse_feature_index', type=int, default=3,
                        help='MMSE index in the raw clinical vector before feature selection.')
    parser.add_argument('--mmse_stats_json', type=str, default='',
                        help='Preprocessing statistics JSON used to invert z-scored MMSE to the 0-30 scale.')
    parser.add_argument('--mmse_feature_name', type=str, default='MMSE',
                        help='MMSE feature name in the preprocessing statistics JSON.')
    parser.add_argument('--mmse_mean', type=float, default=None,
                        help='Manual MMSE normalization mean; must be paired with --mmse_std.')
    parser.add_argument('--mmse_std', type=float, default=None,
                        help='Manual MMSE normalization standard deviation; must be paired with --mmse_mean.')
    parser.add_argument('--mmse_huber_beta', type=float, default=1.0,
                        help='Beta parameter for the MMSE Huber/SmoothL1 loss.')
    parser.add_argument('--mmse_lr_scale', type=float, default=0.5,
                        help='MMSE-head learning-rate multiplier; default 0.5.')
    parser.add_argument('--stage3_survival_first_mmse', action='store_true', default=True,
                        help='Train survival first, then freeze it and train only the MMSE head; enabled by default.')
    parser.add_argument('--epochs_mmse_head', type=int, default=50,
                        help='Maximum epochs for MMSE-head-only Stage 3b training.')
    parser.add_argument('--mmse_head_patience', type=int, default=10,
                        help='Early-stopping patience for MMSE-head-only Stage 3b training.')
    parser.add_argument('--mmse_head_select_metric', type=str, default='loss',
                        choices=['loss', 'mae'],
                        help='Stage 3b checkpoint metric: loss for Huber loss or mae for validation MAE.')
    parser.add_argument('--use_history_transformer', action='store_true',
                        help='Aggregate all valid visit states with a Transformer before ODE extrapolation.')
    parser.add_argument('--history_transformer_dim', type=int, default=256,
                        help='History Transformer hidden dimension.')
    parser.add_argument('--history_transformer_heads', type=int, default=4,
                        help='Number of History Transformer attention heads.')
    parser.add_argument('--history_transformer_layers', type=int, default=1,
                        help='Number of History Transformer encoder layers.')
    parser.add_argument('--history_transformer_dropout', type=float, default=0.1,
                        help='History Transformer dropout.')
    parser.add_argument('--history_transformer_affects_tau', action='store_true',
                        help='Allow the aggregated history representation to affect Stage 2 tau/alpha training.')
    parser.add_argument(
        '--history_time_mode',
        choices=['absolute', 'relative_landmark'],
        default='absolute',
        help='Transformer time encoding: absolute baseline time or time relative to the prediction landmark.',
    )
    parser.add_argument(
        '--history_pooling',
        choices=['mean', 'last_query'],
        default='mean',
        help='History pooling: valid-visit mean or last-visit query attention with learned recency bias.',
    )
    parser.add_argument(
        '--history_residual_max',
        type=float,
        default=1.0,
        help=(
            'Maximum History Transformer residual-gate amplitude in [0, 1]; '
            'smaller values emphasize the latest visit.'
        ),
    )
    parser.add_argument(
        '--ode_start_from_raw_last',
        action='store_true',
        help='Start the ODE from the raw latest-visit state; use the Transformer state only in the direct hazard path.',
    )
    parser.add_argument(
        '--encode_valid_visits_only',
        action='store_true',
        help='Encode only valid visits and skip padded MRI inputs.',
    )
    parser.add_argument(
        '--use_modality_availability_gating',
        action='store_true',
        help=(
            'Use visit-level MRI/ROI availability: zero missing-modality states and FiLM context, '
            'and exclude missing placeholders from reconstruction and corresponding ODE losses.'
        ),
    )
    parser.add_argument(
        '--train_mri_dropout_prob', type=float, default=0.0,
        help=(
            'Randomly hide available MRI visits during Stage 3 training only; no validation/test augmentation.'
        ),
    )
    parser.add_argument(
        '--train_roi_dropout_prob', type=float, default=0.0,
        help=(
            'Randomly hide available ROI visits during Stage 3 training only; no validation/test augmentation.'
        ),
    )
    parser.add_argument(
        '--modality_consistency_weight', type=float, default=0.0,
        help=(
            'Consistency-loss weight between complete and randomly masked cumulative risks; zero disables dual-view training.'
        ),
    )
    parser.add_argument(
        '--use_anchored_tau', action='store_true',
        help='Use an anchored individualized time transform with tau(0)=0 by removing the beta offset.',
    )
    parser.add_argument(
        '--trim_batch_padding',
        action='store_true',
        help='Trim trailing time steps that are padding for every patient in a batch.',
    )
    parser.add_argument(
        '--use_gated_history_ode_hazard', action='store_true',
        help=(
            'Add a time-conditioned direct Transformer hazard path and use interval-specific gates '
            'to interpolate between direct and ODE logits; gates initially favor the direct path.'
        ),
    )
    parser.add_argument(
        '--hazard_fusion_mode',
        choices=['logit', 'survival_geometric'],
        default='logit',
        help=(
            'Direct/ODE hazard fusion: logit interpolates logits; survival_geometric performs '
            'geometric interpolation in conditional-survival space.'
        ),
    )
    parser.add_argument(
        '--history_ode_gate_init', type=float, default=-2.5,
        help='Initial direct/ODE gate logit; -2.5 corresponds to approximately 7.6%% ODE weight.',
    )
    parser.add_argument(
        '--use_last_clinical_context', action='store_true',
        help='Use the latest valid clinical state before prediction as the Stage 3 ODE/hazard context.',
    )
    parser.add_argument(
        '--no_hazard_head_clinical_context',
        dest='hazard_heads_use_clinical_context',
        action='store_false',
        default=True,
        help=(
            'Remove raw clinical values and observation masks from direct and ODE hazard heads. '
            'Encoded clinical states, history aggregation, ODE conditioning, and tau remain unchanged.'
        ),
    )
    parser.add_argument(
        '--use_patient_adaptive_ode_gate', action='store_true',
        help='Generate patient- and horizon-specific ODE gate adjustments from visible history.',
    )
    parser.add_argument('--adaptive_ode_gate_hidden', type=int, default=32)
    parser.add_argument('--adaptive_ode_gate_min', type=float, default=0.02)
    parser.add_argument('--adaptive_ode_gate_max', type=float, default=0.25)
    parser.add_argument(
        '--adaptive_ode_gate_reg_weight', type=float, default=0.01,
        help='L2 penalty for patient-specific gate deviation from the global gate.',
    )
    parser.add_argument(
        '--adaptive_ode_gate_smooth_weight', type=float, default=0.005,
        help='Smoothness penalty between adjacent patient-specific horizon gates.',
    )
    parser.add_argument(
        '--use_causal_cognitive_trends', action='store_true',
        help=(
            'Compute cognitive deltas and annualized slopes from observations available before prediction '
            'and inject them through a low-capacity residual adapter.'
        ),
    )
    parser.add_argument(
        '--causal_cognitive_trend_features',
        type=str,
        default='CDRSB,MMSE,MOCA,FAQ',
        help='Comma-separated clinical features used for causal cognitive trends.',
    )
    parser.add_argument(
        '--causal_cognitive_trend_hidden',
        type=int,
        default=32,
        help='Hidden dimension of the causal cognitive-trend residual adapter.',
    )
    parser.add_argument(
        '--use_per_bin_temperature', action='store_true',
        help='Fit regularized horizon-specific temperatures on the validation set during Stage 4.',
    )
    parser.add_argument(
        '--strict_disable_mri_branch', action='store_true',
        help='Strict MRI ablation: bypass MRI encoding and zero MRI states and FiLM context.',
    )
    parser.add_argument(
        '--strict_disable_roi_branch', action='store_true',
        help='Strict ROI ablation: bypass ROI encoding and zero ROI states and FiLM context.',
    )
    parser.add_argument(
        '--strict_disable_clinical_branch', action='store_true',
        help='Strict clinical ablation: bypass clinical encoding and zero clinical ODE/tau/hazard/MMSE context.',
    )
    parser.add_argument('--per_bin_temperature_l2', type=float, default=0.01)
    parser.add_argument('--per_bin_temperature_smooth', type=float, default=0.01)
    parser.add_argument('--hazard_grad_clip', type=float, default=1.0,
                        help='Stage 3 hazard-head gradient clipping threshold.')
    parser.add_argument('--mmse_grad_clip', type=float, default=1.0,
                        help='Stage 3/3b MMSE-head gradient clipping threshold.')
    parser.add_argument(
        '--stage3_unfreeze_temporal_dynamics', action='store_true',
        help=(
            'Unfreeze ODE and time-embedding parameters at a reduced learning rate after a head-only warm-up; '
            'encoders, decoder, and tau network remain frozen.'
        ),
    )
    parser.add_argument(
        '--stage3_temporal_lr_scale', type=float, default=0.05,
        help='ODE/time-embedding learning-rate multiplier relative to --lr_stage3; default 0.05.',
    )
    parser.add_argument(
        '--stage3_temporal_warmup_epochs', type=int, default=5,
        help='Head-only warm-up epochs before temporal-dynamics fine-tuning starts.',
    )
    parser.add_argument(
        '--rank_loss_weight', type=float, default=0.0,
        help='Stage 3 patient-level comparable-pair ranking-loss weight; zero disables it.',
    )
    parser.add_argument(
        '--rank_temperature', type=float, default=0.1,
        help='Risk-difference temperature for the smooth pairwise ranking loss; default 0.1.',
    )
    parser.add_argument(
        '--rank_loss_warmup_epochs', type=int, default=5,
        help='Epochs over which the ranking-loss weight increases linearly to its target.',
    )
    parser.add_argument(
        '--use_multiscale_rank_loss', action='store_true',
        help='Use a dual-horizon ranking loss based on 36- and 60-month cumulative risk.',
    )
    parser.add_argument('--rank36_weight', type=float, default=0.15)
    parser.add_argument('--rank60_weight', type=float, default=0.05)
    parser.add_argument(
        '--use_composite_checkpoint_selection', action='store_true',
        help=(
            'Select checkpoints using validation patient-weighted C-index and configurable '
            '36/60-month IPCW AUC and Brier terms.'
        ),
    )
    parser.add_argument('--selection_cindex_weight', type=float, default=0.60)
    parser.add_argument('--selection_auc36_weight', type=float, default=0.40)
    parser.add_argument('--selection_brier36_weight', type=float, default=0.20)
    parser.add_argument('--selection_auc60_weight', type=float, default=0.0)
    parser.add_argument('--selection_brier60_weight', type=float, default=0.0)
    parser.add_argument('--lambda_impute', type=float, default=0.5,
                        help='Stage 1 learned clinical-imputation denoising-loss weight.')
    parser.add_argument('--clinical_self_mask_prob', type=float, default=0.20,
                        help='Probability of masking an observed clinical value during Stage 1; default 0.20.')
        
    parser.add_argument('--epochs_stage1', type=int, default=50)
    parser.add_argument('--epochs_stage2', type=int, default=30)
    parser.add_argument('--epochs_stage3', type=int, default=100)
    parser.add_argument('--lr_stage1', type=float, default=1e-4)
    parser.add_argument('--lr_stage2', type=float, default=5e-5)
    parser.add_argument('--lr_stage3', type=float, default=1e-3)
    parser.add_argument('--tau_nll_weight', type=float, default=0.1,
                        help='Stage 2 tau-NLL loss weight.')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--pin_memory', action='store_true')
    parser.add_argument(
        '--use_patient_balanced_landmark_sampler',
        action='store_true',
        help=(
            'During rolling-landmark training, include each source patient at most once per batch '
            'and sample the same number of landmarks per patient per epoch.'
        ),
    )
    parser.add_argument(
        '--landmarks_per_patient_per_epoch',
        type=int,
        default=2,
        help='Landmarks sampled per patient per epoch under patient-balanced sampling.',
    )
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--max_visits', type=int, default=5)
    parser.add_argument(
        '--landmark_mode', type=str, default='none',
        choices=['none', 'baseline', 'fixed', 'rolling'],
        help=(
            'Leakage-controlled prediction origin. fixed retains only visits '
            'at/before --fixed_landmark and predicts time after that origin.'
        ),
    )
    parser.add_argument('--fixed_landmark', type=float, default=24.0,
                        help='Fixed cohort landmark month when --landmark_mode=fixed.')
    parser.add_argument('--prediction_horizon', type=float, default=60.0,
                        help='Administrative follow-up horizon after the landmark.')
    parser.add_argument('--landmark_visit_tolerance', type=float, default=3.0,
                        help='Maximum gap from the latest input visit to a fixed landmark.')
    parser.add_argument(
        '--rolling_risk_set', type=str, default='mci', choices=['mci', 'not_ad'],
        help=(
            'Eligibility for rolling landmarks. mci requires the latest '
            'diagnosis known at that visit to be MCI; not_ad includes CN/MCI.'
        ),
    )
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--split_seed', type=int, default=None,
        help=(
            'Patient-split seed, separated from the optimization seed. Set to 42 '
            'for publication multiseed runs so train/validation/test membership '
            'does not change across training seeds.'
        ),
    )
    parser.add_argument(
        '--clinical_feature_profile',
        type=str,
        default=DEFAULT_CLINICAL_FEATURE_PROFILE,
        choices=['all', *available_profiles()],
        help=(
            'Built-in clinical feature profile. The default selects the 37-channel primary profile; '
            'an explicit clinical_keep_csv takes precedence.'
        ),
    )
    parser.add_argument('--clinical_keep_csv', type=str, default='',
                        help="CSV/TSV/TXT defining retained clinical features by index or by name with --clinical_names_csv.")
    parser.add_argument('--clinical_names_csv', type=str, default='',
                        help="Clinical feature-name file used to resolve names in --clinical_keep_csv.")
    parser.add_argument('--clinical_sidecar_dir', type=str, default='',
                        help='Directory containing raw clinical sidecars used to reconstruct one-hot clinical columns.')
    parser.add_argument('--clinical_sidecar_csv', type=str, default='',
                        help='Optional wide sidecar CSV with participant and visit/date keys.')
    parser.add_argument('--clinical_mapping_output_csv', type=str, default='',
                        help='Output path for the one-hot/schema mapping CSV.')
    parser.add_argument('--write_clinical_mapping_csv', action='store_true',
                        help='Write the active one-hot/schema mapping even when no sidecar is used.')
             
    parser.add_argument('--skip_stage1', action='store_true')
    parser.add_argument('--skip_stage2', action='store_true')
    parser.add_argument('--skip_stage3', action='store_true',
                        help='Skip hazard Stage 3 and fine-tune only the MMSE head from an existing survival checkpoint.')
    parser.add_argument('--skip_calibration', action='store_true',
                        help='Skip temperature-scaling calibration.')
    parser.add_argument('--resume_from', type=str, default='',
                        help='Resume from a checkpoint with flexible state-dictionary loading.')
    parser.add_argument('--strict_resume', action='store_true',
                        help='Require --resume_from to match the current architecture after supported key migration.')
    parser.add_argument('--reset_prediction_heads_after_resume', action='store_true',
                        help='Reinitialize history, hazard, MMSE, gate, and temperature modules after restoring the backbone.')
    parser.add_argument('--stage3_checkpoint', type=str, default='',
                        help='Survival checkpoint loaded with --skip_stage3; defaults to --resume_from or output_dir/stage3_best.pt.')
    parser.add_argument(
        '--checkpoint_mirror_dir',
        type=str,
        default='',
        help='Atomically mirror each stage checkpoint to this persistent directory.',
    )
           
    parser.add_argument('--n_mc', type=int, default=20,
                        help='Monte Carlo samples used for final evaluation.')
    if defaults:
        known_destinations = {action.dest for action in parser._actions}
        unknown_defaults = sorted(set(defaults) - known_destinations)
        if unknown_defaults:
            raise ValueError(
                'Unknown embedded training defaults: '
                + ', '.join(unknown_defaults)
            )
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.stage3_temporal_lr_scale <= 0:
        parser.error('--stage3_temporal_lr_scale must be positive.')
    if args.stage3_temporal_warmup_epochs < 0:
        parser.error('--stage3_temporal_warmup_epochs must be non-negative.')
    if args.num_workers < 0:
        parser.error('--num_workers must be non-negative.')
    if args.rank_loss_weight < 0:
        parser.error('--rank_loss_weight must be non-negative.')
    if args.rank_temperature <= 0:
        parser.error('--rank_temperature must be positive.')
    if args.rank_loss_warmup_epochs < 0:
        parser.error('--rank_loss_warmup_epochs must be non-negative.')
    if args.rank36_weight < 0 or args.rank60_weight < 0:
        parser.error('--rank36_weight and --rank60_weight must be non-negative.')
    if not 0.0 <= args.history_residual_max <= 1.0:
        parser.error('--history_residual_max must be in [0, 1].')
    if args.use_multiscale_rank_loss and args.rank_loss_weight > 0:
        logger.warning(
            '--use_multiscale_rank_loss ignores legacy --rank_loss_weight; '
            'using rank36/rank60 weights instead.'
        )
    if args.use_patient_adaptive_ode_gate and not args.use_gated_history_ode_hazard:
        parser.error(
            '--use_patient_adaptive_ode_gate requires '
            '--use_gated_history_ode_hazard.'
        )
    if args.adaptive_ode_gate_hidden <= 0:
        parser.error('--adaptive_ode_gate_hidden must be positive.')
    if args.causal_cognitive_trend_hidden <= 0:
        parser.error('--causal_cognitive_trend_hidden must be positive.')
    if args.landmarks_per_patient_per_epoch <= 0:
        parser.error('--landmarks_per_patient_per_epoch must be positive.')
    if not 0 <= args.adaptive_ode_gate_min < args.adaptive_ode_gate_max <= 1:
        parser.error('adaptive ODE gate bounds must satisfy 0 <= min < max <= 1.')
    for name in (
        'adaptive_ode_gate_reg_weight',
        'adaptive_ode_gate_smooth_weight',
        'per_bin_temperature_l2',
        'per_bin_temperature_smooth',
        'selection_cindex_weight',
        'selection_auc36_weight',
        'selection_brier36_weight',
        'selection_auc60_weight',
        'selection_brier60_weight',
        'modality_consistency_weight',
    ):
        if getattr(args, name) < 0:
            parser.error(f'--{name} must be non-negative.')
    for name in ('train_mri_dropout_prob', 'train_roi_dropout_prob'):
        value = getattr(args, name)
        if not 0.0 <= value < 1.0:
            parser.error(f'--{name} must be in [0, 1).')
    if (
        args.train_mri_dropout_prob > 0
        or args.train_roi_dropout_prob > 0
        or args.modality_consistency_weight > 0
    ) and not args.use_modality_availability_gating:
        parser.error(
            'Modality dropout/consistency requires '
            '--use_modality_availability_gating.'
        )
    if args.modality_consistency_weight > 0 and not (
        args.train_mri_dropout_prob > 0
        or args.train_roi_dropout_prob > 0
    ):
        parser.error(
            '--modality_consistency_weight requires a positive MRI or ROI '
            'training dropout probability.'
        )
    if args.use_gated_history_ode_hazard and not args.use_history_transformer:
        parser.error(
            '--use_gated_history_ode_hazard requires --use_history_transformer.'
        )
    if args.use_causal_cognitive_trends and not args.use_history_transformer:
        parser.error(
            '--use_causal_cognitive_trends requires --use_history_transformer.'
        )
    if (
        args.use_patient_balanced_landmark_sampler
        and args.landmark_mode != 'rolling'
    ):
        parser.error(
            '--use_patient_balanced_landmark_sampler requires '
            '--landmark_mode rolling.'
        )
    if args.landmark_mode != 'none' and not args.use_history_transformer:
        parser.error(
            '--landmark_mode requires --use_history_transformer so the '
            'landmark-aware ODE extrapolation path is used.'
        )
    if args.landmark_mode != 'none' and args.prediction_horizon < 60.0:
        parser.error(
            '--prediction_horizon must be at least 60 months for the fixed '
            '12/24/36/48/60-month hazard grid.'
        )
    if args.reset_prediction_heads_after_resume and not args.resume_from:
        parser.error('--reset_prediction_heads_after_resume requires --resume_from.')
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    if args.run_name:
        output_dir = output_dir / args.run_name
    if args.timestamp_run_dir:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = output_dir.parent / f'{output_dir.name}_{stamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    args.resolved_output_dir = str(output_dir)
    log_path = setup_output_logging(output_dir)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info("Device: %s", device)
    logger.info("Output directory: %s", output_dir)
    logger.info("Training log: %s", log_path)
    logger.info("Command-line arguments: %s", vars(args))

          
    (train_ds_temporal, val_ds_temporal,
     train_ds_survival, val_ds_survival, test_ds_survival,
     d_clinical, _feat_idx, clinical_schema_info,
     clinical_sidecar_stats, base_feature_names) = load_data(args)
    mmse_model_feature_index = resolve_mmse_feature_index(args, _feat_idx, d_clinical)
    causal_trend_indices, causal_trend_feature_names = (
        resolve_causal_cognitive_trend_features(
            args, clinical_schema_info.feature_names
        )
    )
    mmse_normalizer = load_mmse_normalizer(
        args.mmse_stats_json,
        mean=args.mmse_mean,
        std=args.mmse_std,
        feature_name=args.mmse_feature_name,
    )

    loader_kwargs = {
        'num_workers': args.num_workers,
        'pin_memory': bool(args.pin_memory and device.type == 'cuda'),
    }
    if args.num_workers > 0:
        loader_kwargs['persistent_workers'] = True
    temporal_collate_fn = (
        collate_temporal_batch_trimmed
        if args.trim_batch_padding else collate_temporal_batch
    )
    train_loader_temporal = DataLoader(
        train_ds_temporal, batch_size=args.batch_size, shuffle=True,
        collate_fn=temporal_collate_fn, **loader_kwargs)
    val_loader_temporal = DataLoader(
        val_ds_temporal, batch_size=args.batch_size, shuffle=False,
        collate_fn=temporal_collate_fn, **loader_kwargs)
    survival_collate_fn = temporal_collate_fn
    if args.landmark_mode != 'none':
        from .survival import (
            collate_landmark_batch,
            collate_landmark_batch_trimmed,
        )
        survival_collate_fn = (
            collate_landmark_batch_trimmed
            if args.trim_batch_padding else collate_landmark_batch
        )
    if args.use_patient_balanced_landmark_sampler:
        if args.landmark_mode != 'rolling':
            raise ValueError(
                "Patient-balanced landmark sampling requires "
                "--landmark_mode rolling"
            )
        from .survival import (
            PatientBalancedLandmarkBatchSampler,
            collate_patient_balanced_landmark_batch,
            collate_patient_balanced_landmark_batch_trimmed,
        )
        patient_batch_sampler = PatientBalancedLandmarkBatchSampler(
            train_ds_survival,
            batch_size=args.batch_size,
            landmarks_per_patient=args.landmarks_per_patient_per_epoch,
            seed=args.seed,
        )
        train_loader_survival = DataLoader(
            train_ds_survival,
            batch_sampler=patient_batch_sampler,
            collate_fn=(
                collate_patient_balanced_landmark_batch_trimmed
                if args.trim_batch_padding
                else collate_patient_balanced_landmark_batch
            ),
            **loader_kwargs,
        )
        logger.info(
            "  Patient-balanced landmark sampler: %d patients, "
            "%d landmark(s)/patient/epoch, %d batch(es)/epoch",
            patient_batch_sampler.n_patients,
            args.landmarks_per_patient_per_epoch,
            len(patient_batch_sampler),
        )
    else:
        train_loader_survival = DataLoader(
            train_ds_survival, batch_size=args.batch_size, shuffle=True,
            collate_fn=survival_collate_fn, **loader_kwargs)
    val_loader_survival = DataLoader(
        val_ds_survival, batch_size=args.batch_size, shuffle=False,
        collate_fn=survival_collate_fn, **loader_kwargs)
    test_loader_survival = DataLoader(
        test_ds_survival, batch_size=args.batch_size, shuffle=False,
        collate_fn=survival_collate_fn, **loader_kwargs)

    time_bins = [12, 24, 36, 48, 60]
    use_tau_uncertainty = not args.no_tau_uncertainty

                                                                     
    model = ReVisitAD(
        d_mri_latent=args.d_mri_latent,
        d_clinical_latent=args.d_clinical_latent,
        d_roi_latent=args.d_roi_latent,
        d_clinical=d_clinical,
        d_roi=args.d_roi,
        d_hidden_ode=args.d_hidden_ode,
        n_layers_ode=args.n_layers_ode,
        d_hidden_risk=args.d_hidden_risk,
        d_hidden_tau=args.d_hidden_tau,
        time_bins=time_bins,
        use_film=not args.no_film,
        film_hidden=args.film_hidden,
        clinical_self_mask_prob=args.clinical_self_mask_prob,
        clinical_self_mask_allowed=clinical_schema_info.self_mask_allowed,
        clinical_impute_allowed=clinical_schema_info.impute_allowed,
        clinical_film_mask=make_clinical_input_film_mask(clinical_schema_info.film_allowed),
        use_tau_uncertainty=use_tau_uncertainty,
        use_mmse_head=args.use_mmse_head,
        mmse_feature_index=mmse_model_feature_index,
        use_history_transformer=args.use_history_transformer,
        history_transformer_dim=args.history_transformer_dim,
        history_transformer_heads=args.history_transformer_heads,
        history_transformer_layers=args.history_transformer_layers,
        history_transformer_dropout=args.history_transformer_dropout,
        history_transformer_affects_tau=args.history_transformer_affects_tau,
        history_time_mode=args.history_time_mode,
        history_pooling=args.history_pooling,
        history_residual_max=args.history_residual_max,
        ode_start_from_raw_last=args.ode_start_from_raw_last,
        encode_valid_visits_only=args.encode_valid_visits_only,
        use_modality_availability_gating=args.use_modality_availability_gating,
        use_anchored_tau=args.use_anchored_tau,
        use_gated_history_ode_hazard=args.use_gated_history_ode_hazard,
        hazard_fusion_mode=args.hazard_fusion_mode,
        history_ode_gate_init=args.history_ode_gate_init,
        use_last_clinical_context=args.use_last_clinical_context,
        hazard_heads_use_clinical_context=(
            args.hazard_heads_use_clinical_context
        ),
        use_patient_adaptive_ode_gate=args.use_patient_adaptive_ode_gate,
        adaptive_ode_gate_hidden=args.adaptive_ode_gate_hidden,
        adaptive_ode_gate_min=args.adaptive_ode_gate_min,
        adaptive_ode_gate_max=args.adaptive_ode_gate_max,
        use_causal_cognitive_trends=args.use_causal_cognitive_trends,
        causal_cognitive_trend_indices=causal_trend_indices,
        causal_cognitive_trend_hidden=args.causal_cognitive_trend_hidden,
        use_per_bin_temperature=args.use_per_bin_temperature,
        strict_disable_mri_branch=args.strict_disable_mri_branch,
        strict_disable_roi_branch=args.strict_disable_roi_branch,
        strict_disable_clinical_branch=args.strict_disable_clinical_branch,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_at_initialization = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    logger.info("Model parameters: %s", f"{total_params:,}")
    logger.info(f"FiLM: {not args.no_film}")
    logger.info(f"τ uncertainty: {use_tau_uncertainty}")
    logger.info(f"Anchored τ(0)=0: {args.use_anchored_tau}")
    logger.info(f"MMSE head: {args.use_mmse_head}")
    logger.info(
        "Strict modality ablation: MRI=%s, ROI=%s, clinical=%s",
        args.strict_disable_mri_branch,
        args.strict_disable_roi_branch,
        args.strict_disable_clinical_branch,
    )
    logger.info(
        "History Transformer: %s (dim=%d, heads=%d, layers=%d, dropout=%.2f, affects_tau=%s, time=%s, pooling=%s, residual_max=%.3f)",
        args.use_history_transformer,
        args.history_transformer_dim,
        args.history_transformer_heads,
        args.history_transformer_layers,
        args.history_transformer_dropout,
        args.history_transformer_affects_tau,
        args.history_time_mode,
        args.history_pooling,
        args.history_residual_max,
    )
    logger.info(
        "Temporal efficiency/alignment: raw_ode_start=%s, valid_visit_encoding=%s, "
        "modality_availability_gating=%s, trim_batch_padding=%s, workers=%d, pin_memory=%s",
        args.ode_start_from_raw_last,
        args.encode_valid_visits_only,
        args.use_modality_availability_gating,
        args.trim_batch_padding,
        args.num_workers,
        args.pin_memory,
    )
    logger.info(
        "Stage 3 modality robustness: MRI dropout=%.2f, ROI dropout=%.2f, "
        "consistency_weight=%.3f",
        args.train_mri_dropout_prob,
        args.train_roi_dropout_prob,
        args.modality_consistency_weight,
    )
    logger.info(
        "Gated Transformer/ODE hazard: %s (fusion=%s, gate_logit_init=%.2f, ODE_weight_init=%.3f)",
        args.use_gated_history_ode_hazard,
        args.hazard_fusion_mode,
        args.history_ode_gate_init,
        float(torch.sigmoid(torch.tensor(args.history_ode_gate_init)).item()),
    )
    logger.info(
        "Stage 3 clinical context: %s",
        'last valid visit' if args.use_last_clinical_context else 'baseline visit',
    )
    logger.info(
        "Raw clinical context in hazard heads: %s",
        args.hazard_heads_use_clinical_context,
    )
    logger.info(
        "Causal cognitive trends: %s (features=%s, indices=%s, hidden=%d)",
        args.use_causal_cognitive_trends,
        causal_trend_feature_names,
        causal_trend_indices,
        args.causal_cognitive_trend_hidden,
    )
    if args.use_mmse_head:
        logger.info(
            "MMSE head mode: residual clinical skip (target=%s, raw_idx=%d, model_idx=%d, Huber beta=%.2f)",
            args.mmse_target,
            args.mmse_feature_index,
            mmse_model_feature_index,
            args.mmse_huber_beta,
        )
        if mmse_normalizer is not None:
            logger.info(
                "MMSE raw-score inverse transform: %s raw = z * %.6f + %.6f (%s)",
                mmse_normalizer.get('feature', 'MMSE'),
                mmse_normalizer['std'],
                mmse_normalizer['mean'],
                mmse_normalizer.get('source'),
            )
        logger.info(f"Stage 3 survival-first MMSE: {args.stage3_survival_first_mmse}")
    logger.info("Learned clinical imputation: enabled (Stage 1 denoising, lambda=%.4f)", args.lambda_impute)
    logger.info("Clinical self-masking probability: %.2f", args.clinical_self_mask_prob)
    logger.info(
        "Clinical self-mask/imputation exclusions: self_mask_blocked=%d, imputation_blocked=%d",
        int((clinical_schema_info.self_mask_allowed <= 0).sum()),
        int((clinical_schema_info.impute_allowed <= 0).sum()),
    )
    logger.info(
        "Clinical FiLM exclusions: blocked=%d (%s)",
        int((clinical_schema_info.film_allowed <= 0).sum()),
        ', '.join(clinical_schema_info.film_excluded_features) or 'none',
    )
    logger.info("Stage 1 encoder denoising: enabled; learned values replace artificially masked inputs")
    logger.info(
        "Mask-aware clinical input: [learned_imputed_clinical, observed_mask], %d -> %d",
        d_clinical, model.d_clinical_input,
    )
    logger.info(f"d_state: {model.d_state}")

                                               
    fresh_prediction_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if key == 'temperature'
        or key.startswith('history_transformer.')
        or key.startswith('hazard_head.')
        or key.startswith('direct_history_hazard_head.')
        or key == 'history_ode_gate_logits'
        or key.startswith('patient_adaptive_ode_gate.')
        or key.startswith('causal_cognitive_trend_adapter.')
        or key == 'causal_cognitive_trend_scale_logit'
        or key.startswith('mmse_head.')
    }
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            state = ckpt['model_state_dict']
        else:
            state = ckpt
        state, remapped = normalize_checkpoint_state_for_model(state, model)
        if args.reset_prediction_heads_after_resume:
                                                                             
                                                                              
                                                                           
            removed_prediction_keys = [
                key for key in state if key in fresh_prediction_state
            ]
            state = {
                key: value for key, value in state.items()
                if key not in fresh_prediction_state
            }
            logger.info(
                "  Removed %d prediction-module tensors before restoring the backbone",
                len(removed_prediction_keys),
            )
        missing, unexpected = model.load_state_dict(state, strict=False)
        if remapped:
            logger.info("  Checkpoint namespace migrations: %d", len(remapped))
        if missing:
            logger.info("  Missing keys accepted during backbone warm start: %s", missing)
        if unexpected:
            logger.info("  Unexpected checkpoint keys: %s", unexpected)
        strict_missing = list(missing)
        if args.reset_prediction_heads_after_resume:
            strict_missing = [
                key for key in strict_missing
                if key not in fresh_prediction_state
            ]
        if args.strict_resume and (strict_missing or unexpected):
            raise RuntimeError(
                "--strict_resume requires an exact representation-backbone match; "
                "new prediction-module tensors are allowed only with "
                "--reset_prediction_heads_after_resume: "
                f"missing={strict_missing}, unexpected={list(unexpected)}"
            )
        if args.reset_prediction_heads_after_resume:
            current_state = model.state_dict()
            with torch.no_grad():
                for key, fresh_value in fresh_prediction_state.items():
                    current_state[key].copy_(fresh_value)
            logger.info(
                "  Reinitialized history, direct/ODE hazard, gate, MMSE, and temperature modules (%d tensors)",
                len(fresh_prediction_state),
            )
        logger.info("Restored checkpoint from %s", args.resume_from)

                                                               
    config = {
        'd_mri_latent': args.d_mri_latent,
        'd_clinical_latent': args.d_clinical_latent,
        'd_roi_latent': args.d_roi_latent,
        'd_clinical': d_clinical,
        'd_clinical_base': len(base_feature_names),
        'd_clinical_input': model.d_clinical_input,
        'clinical_feature_profile': getattr(
            args, 'resolved_clinical_feature_profile', None
        ),
        'clinical_feature_selection_source': getattr(
            args, 'clinical_feature_selection_source', None
        ),
        'clinical_feature_indices': (
            [int(index) for index in _feat_idx]
            if _feat_idx is not None else None
        ),
        'clinical_selected_feature_names': list(
            clinical_schema_info.feature_names
        ),
        'clinical_keep_csv': args.clinical_keep_csv or None,
        'use_clinical_mask_input': True,
        'use_learned_clinical_imputation': True,
        'stage1_encoder_uses_denoised_imputation': True,
        'clinical_mask_semantics': 'clinical_mask uses 1=missing and 0=observed; model observed_mask uses 1=observed and 0=missing',
        'clinical_schema_version': 'aligned_clinical_schema_1',
        'clinical_base_feature_names': base_feature_names,
        'clinical_sidecar_dir': args.clinical_sidecar_dir or None,
        'clinical_sidecar_csv': args.clinical_sidecar_csv or None,
        'clinical_sidecar_stats': clinical_sidecar_stats,
        'clinical_mapping_output_csv': args.clinical_mapping_output_csv or None,
        'clinical_schema': clinical_schema_info.as_config(),
        'clinical_self_mask_blocked_features': [
            name for name, ok in zip(clinical_schema_info.feature_names, clinical_schema_info.self_mask_allowed)
            if ok <= 0
        ],
        'clinical_impute_blocked_features': [
            name for name, ok in zip(clinical_schema_info.feature_names, clinical_schema_info.impute_allowed)
            if ok <= 0
        ],
        'clinical_film_blocked_features': [
            name for name, ok in zip(clinical_schema_info.feature_names, clinical_schema_info.film_allowed)
            if ok <= 0
        ],
        'd_roi': args.d_roi,
        'd_hidden_ode': args.d_hidden_ode,
        'n_layers_ode': args.n_layers_ode,
        'd_hidden_risk': args.d_hidden_risk,
        'd_hidden_tau': args.d_hidden_tau,
        'total_parameter_count': int(total_params),
        'trainable_parameter_count_at_initialization': int(
            trainable_params_at_initialization
        ),
        'time_bins': time_bins,
        'max_visits': args.max_visits,
        'use_film': not args.no_film,
        'film_hidden': args.film_hidden,
        'use_tau_uncertainty': use_tau_uncertainty,
        'use_anchored_tau': args.use_anchored_tau,
        'use_mmse_head': args.use_mmse_head,
        'use_history_transformer': args.use_history_transformer,
        'history_transformer_dim': args.history_transformer_dim,
        'history_transformer_heads': args.history_transformer_heads,
        'history_transformer_layers': args.history_transformer_layers,
        'history_transformer_dropout': args.history_transformer_dropout,
        'history_transformer_affects_tau': args.history_transformer_affects_tau,
        'history_time_mode': args.history_time_mode,
        'history_pooling': args.history_pooling,
        'history_residual_max': args.history_residual_max,
        'ode_start_from_raw_last': args.ode_start_from_raw_last,
        'encode_valid_visits_only': args.encode_valid_visits_only,
        'use_modality_availability_gating': (
            args.use_modality_availability_gating
        ),
        'stage3_modality_augmentation': {
            'training_only': True,
            'mri_dropout_probability': args.train_mri_dropout_prob,
            'roi_dropout_probability': args.train_roi_dropout_prob,
            'consistency_weight': args.modality_consistency_weight,
            'consistency_target': 'detached_complete_view_cumulative_risk',
            'dnll_views': (
                'mean_complete_and_augmented'
                if args.modality_consistency_weight > 0
                else 'augmented_only'
                if (
                    args.train_mri_dropout_prob > 0
                    or args.train_roi_dropout_prob > 0
                )
                else 'complete_only'
            ),
        },
        'trim_batch_padding': args.trim_batch_padding,
        'num_workers': args.num_workers,
        'pin_memory': args.pin_memory,
        'use_gated_history_ode_hazard': args.use_gated_history_ode_hazard,
        'hazard_fusion_mode': args.hazard_fusion_mode,
        'history_ode_gate_init': args.history_ode_gate_init,
        'use_last_clinical_context': args.use_last_clinical_context,
        'hazard_heads_use_clinical_context': (
            args.hazard_heads_use_clinical_context
        ),
        'hazard_head_clinical_context_definition': (
            'latest_or_baseline_imputed_values_plus_observed_mask'
            if args.hazard_heads_use_clinical_context
            else 'disabled; clinical_information_retained_only_upstream'
        ),
        'use_patient_adaptive_ode_gate': args.use_patient_adaptive_ode_gate,
        'adaptive_ode_gate_hidden': args.adaptive_ode_gate_hidden,
        'adaptive_ode_gate_min': args.adaptive_ode_gate_min,
        'adaptive_ode_gate_max': args.adaptive_ode_gate_max,
        'adaptive_ode_gate_reg_weight': args.adaptive_ode_gate_reg_weight,
        'adaptive_ode_gate_smooth_weight': args.adaptive_ode_gate_smooth_weight,
        'use_causal_cognitive_trends': args.use_causal_cognitive_trends,
        'causal_cognitive_trend_features': causal_trend_feature_names,
        'causal_cognitive_trend_indices': causal_trend_indices,
        'causal_cognitive_trend_hidden': args.causal_cognitive_trend_hidden,
        'causal_cognitive_trend_definition': {
            'inputs': [
                'observed_delta',
                'annualized_observed_slope',
                'observed_time_span',
                'observation_fraction',
            ],
            'uses_imputed_values': False,
            'prediction_origin_or_earlier_only': True,
        },
        'use_per_bin_temperature': args.use_per_bin_temperature,
        'strict_modality_ablation': bool(
            args.strict_disable_mri_branch
            or args.strict_disable_roi_branch
            or args.strict_disable_clinical_branch
        ),
        'strict_disable_mri_branch': args.strict_disable_mri_branch,
        'strict_disable_roi_branch': args.strict_disable_roi_branch,
        'strict_disable_clinical_branch': args.strict_disable_clinical_branch,
        'per_bin_temperature_l2': args.per_bin_temperature_l2,
        'per_bin_temperature_smooth': args.per_bin_temperature_smooth,
        'history_ode_fusion': (
            'per_bin_convex_logit_gate_with_transformer_direct_fallback'
            if args.use_gated_history_ode_hazard else 'legacy_ode_only'
        ),
        'ode_initial_state': (
            'last_raw_visit_state'
            if args.ode_start_from_raw_last else 'history_fused_state'
        ),
        'tau_stage3_context': (
            'history_fused_state'
            if args.history_transformer_affects_tau
            and not args.ode_start_from_raw_last
            else 'last_raw_visit_state'
        ),
        'lambda_mmse': args.lambda_mmse,
        'mmse_head_mode': 'residual_clinical_skip_huber',
        'mmse_target': args.mmse_target,
        'mmse_target_description': (
            'future absolute MMSE score'
            if args.mmse_target == 'score'
            else (
                'future MMSE minus MMSE available at the prediction landmark; negative values indicate decline'
                if args.landmark_mode != 'none'
                else 'future MMSE minus baseline MMSE; negative values indicate decline'
            )
        ),
        'mmse_feature_index_raw': args.mmse_feature_index,
        'mmse_feature_index_model': mmse_model_feature_index,
        'mmse_normalizer': mmse_normalizer,
        'mmse_huber_beta': args.mmse_huber_beta,
        'stage3_survival_first_mmse': args.stage3_survival_first_mmse,
        'epochs_mmse_head': args.epochs_mmse_head,
        'mmse_head_patience': args.mmse_head_patience,
        'mmse_head_select_metric': args.mmse_head_select_metric,
        'stage3_mmse_training_mode': (
            'MMSE-head-only training after survival-first optimization'
            if args.stage3_survival_first_mmse and args.use_mmse_head
            else 'joint hazard/MMSE training with separate optimizer groups'
        ),
        'skip_stage3': args.skip_stage3,
        'stage3_checkpoint': args.stage3_checkpoint or None,
        'stage3_decoupled_head_optimizers': (
            args.use_mmse_head and not args.stage3_survival_first_mmse
        ),
        'mmse_lr_scale': args.mmse_lr_scale,
        'hazard_grad_clip': args.hazard_grad_clip,
        'mmse_grad_clip': args.mmse_grad_clip,
        'stage3_unfreeze_temporal_dynamics': bool(
            args.stage3_unfreeze_temporal_dynamics
        ),
        'stage3_temporal_lr_scale': args.stage3_temporal_lr_scale,
        'stage3_temporal_warmup_epochs': args.stage3_temporal_warmup_epochs,
        'stage3_trainable_backbone_scope': (
            'ode_func+time_embed_after_head_warmup'
            if args.stage3_unfreeze_temporal_dynamics
            else 'frozen_backbone'
        ),
        'stage3_landmark_sampling': {
            'patient_balanced': bool(
                args.use_patient_balanced_landmark_sampler
            ),
            'batch_patient_unique': bool(
                args.use_patient_balanced_landmark_sampler
            ),
            'landmarks_per_patient_per_epoch': (
                args.landmarks_per_patient_per_epoch
                if args.use_patient_balanced_landmark_sampler
                else None
            ),
            'equal_patient_weight_within_training_batch': bool(
                args.use_patient_balanced_landmark_sampler
            ),
        },
        'discrete_survival_likelihood': (
            'patient_weighted_proper_nll_interval_endpoints_v2'
        ),
        'patient_pairwise_ranking': {
            'enabled': (
                args.use_multiscale_rank_loss or args.rank_loss_weight > 0
            ),
            'weight': args.rank_loss_weight,
            'multiscale': args.use_multiscale_rank_loss,
            'rank36_weight': args.rank36_weight,
            'rank60_weight': args.rank60_weight,
            'temperature': args.rank_temperature,
            'warmup_epochs': args.rank_loss_warmup_epochs,
            'score': (
                'cumulative_risk_at_36m_and_60m'
                if args.use_multiscale_rank_loss
                else 'cumulative_risk_at_60m'
            ),
            'comparable_pair': 'earlier_observed_event_vs_later_followup',
            'exclude_same_source_patient': True,
            'inverse_landmark_pair_weighting': True,
        },
        'checkpoint_selection': {
            'composite_enabled': args.use_composite_checkpoint_selection,
            'validation_only': True,
            'cindex_weight': args.selection_cindex_weight,
            'auc36_ipcw_weight': args.selection_auc36_weight,
            'brier36_ipcw_penalty': args.selection_brier36_weight,
            'auc60_ipcw_weight': args.selection_auc60_weight,
            'brier60_ipcw_penalty': args.selection_brier60_weight,
        },
        'lambda_impute': args.lambda_impute,
        'clinical_self_mask_prob': args.clinical_self_mask_prob,
        'tau_nll_weight': args.tau_nll_weight,
        'seed': args.seed,
        'split_seed': args.seed if args.split_seed is None else args.split_seed,
        'source_checkpoint': args.resume_from or None,
        'strict_source_checkpoint_load': bool(args.strict_resume),
        'prediction_heads_reset_after_resume': bool(
            args.reset_prediction_heads_after_resume
        ),
        'warm_start_scope': (
            'encoder_decoder_ode_tau_only; prediction modules reinitialized'
            if args.reset_prediction_heads_after_resume
            else 'all structurally compatible checkpoint tensors'
        ),
        'temporal_input_policy': {
            'landmark_mode': args.landmark_mode,
            'fixed_landmark_month': (
                args.fixed_landmark if args.landmark_mode == 'fixed' else None
            ),
            'prediction_horizon_months': args.prediction_horizon,
            'landmark_visit_tolerance_months': args.landmark_visit_tolerance,
            'rolling_risk_set': (
                args.rolling_risk_set if args.landmark_mode == 'rolling' else None
            ),
            'event_time_scale': (
                'months_after_landmark'
                if args.landmark_mode != 'none'
                else 'original_dataset_scale'
            ),
            'temporally_causal': args.landmark_mode != 'none',
            'audit': getattr(args, 'landmark_audit', {}),
        },
        'mmse_landmark_target': (
            'future score minus MMSE at prediction landmark'
            if args.landmark_mode != 'none' and args.mmse_target == 'delta'
            else None
        ),
        'model_type': 'ReVisitAD',
        'solution': 'primary_multimodal_survival',
    }
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    if args.checkpoint_mirror_dir:
        mirror_dir = Path(args.checkpoint_mirror_dir)
        mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_dir / 'config.json', mirror_dir / 'config.json')
    if getattr(args, 'landmark_audit', {}):
        with open(output_dir / 'landmark_audit.json', 'w') as f:
            json.dump(args.landmark_audit, f, indent=2)

                       
    if not args.skip_stage1:
        model = train_stage1(model, train_loader_temporal, val_loader_temporal,
                              args, device, output_dir)
    else:
        logger.info("Skipping Stage 1")

                       
    if not args.skip_stage2:
        model = train_stage2_tau(model, train_loader_temporal, val_loader_temporal,
                                  args, device, output_dir)
    else:
        logger.info("Skipping Stage 2")

                                             
    if not args.skip_stage3:
        model = train_stage3(model, train_loader_survival, val_loader_survival,
                              args, device, output_dir, time_bins)
    else:
        stage3_path = Path(args.stage3_checkpoint or args.resume_from or (output_dir / 'stage3_best.pt'))
        if not stage3_path.exists():
            raise FileNotFoundError(
                f"--skip_stage3 requires an existing Stage 3 checkpoint: {stage3_path}"
            )
        ckpt = torch.load(stage3_path, map_location=device, weights_only=False)
        state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        state, remapped = normalize_checkpoint_state_for_model(state, model)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if remapped:
            logger.info("  Stage 3 checkpoint namespace migrations: %d", len(remapped))
        if missing:
            logger.info("  Missing Stage 3 checkpoint keys: %s", missing)
        if unexpected:
            logger.info("  Unexpected Stage 3 checkpoint keys: %s", unexpected)
        logger.info("Skipping Stage 3; loaded survival checkpoint: %s", stage3_path)
    if args.stage3_survival_first_mmse and args.use_mmse_head:
        model = train_mmse_head_only(model, train_loader_survival, val_loader_survival,
                                     args, device, output_dir)

                                 
    if not args.skip_calibration:
        T_opt = calibrate_temperature(
            model, val_loader_survival, device, output_dir, config, args
        )
    else:
        T_opt = (
            model.temperature_values()
            if hasattr(model, 'temperature_values')
            else model.temperature.item()
        )
        logger.info("Skipping calibration; temperature=%s", T_opt)

          
    logger.info("=" * 60)
    logger.info("Final test-set evaluation")
    logger.info("=" * 60)

                 
    test_cindex = evaluate_cindex(model, test_loader_survival, device)
    logger.info("  Test C-index (point estimate): %.4f", test_cindex)
    test_mmse_metrics = evaluate_mmse(
        model,
        test_loader_survival,
        device,
        mmse_target=args.mmse_target,
        mmse_normalizer=mmse_normalizer,
    )
    if test_mmse_metrics:
        logger.info("  Test MMSE target: %s", test_mmse_metrics['mmse_target'])
        logger.info("  Test MMSE MAE: %.4f", test_mmse_metrics['mmse_mae'])
        logger.info("  Test MMSE RMSE: %.4f", test_mmse_metrics['mmse_rmse'])
        logger.info("  Test MMSE observed labels: %s", test_mmse_metrics['mmse_observed_points'])
        if 'mmse_raw_mae' in test_mmse_metrics:
            raw_label = 'MMSE delta on the raw scale' if args.mmse_target == 'delta' else 'raw MMSE score'
            logger.info(
                f"  Test {raw_label} MAE: "
                f"{test_mmse_metrics['mmse_raw_mae']:.4f}"
            )
            logger.info(
                f"  Test {raw_label} RMSE: "
                f"{test_mmse_metrics['mmse_raw_rmse']:.4f}"
            )
        if 'mmse_score_from_delta_mae' in test_mmse_metrics:
            logger.info(
                f"  Test reconstructed MMSE-score MAE: "
                f"{test_mmse_metrics['mmse_score_from_delta_mae']:.4f}"
            )
            logger.info(
                f"  Test reconstructed MMSE-score RMSE: "
                f"{test_mmse_metrics['mmse_score_from_delta_rmse']:.4f}"
            )
            logger.info(
                f"  Test reconstructed MMSE-score observations: "
                f"{test_mmse_metrics['mmse_score_from_delta_points']}"
            )
            if 'mmse_score_from_delta_raw_mae' in test_mmse_metrics:
                logger.info(
                    f"  Test reconstructed MMSE MAE on the raw scale: "
                    f"{test_mmse_metrics['mmse_score_from_delta_raw_mae']:.4f}"
                )
                logger.info(
                    f"  Test reconstructed MMSE RMSE on the raw scale: "
                    f"{test_mmse_metrics['mmse_score_from_delta_raw_rmse']:.4f}"
                )

                             
    if use_tau_uncertainty and args.n_mc > 0:
        logger.info("  Running Monte Carlo evaluation (n_mc=%d)", args.n_mc)
        model.eval()
        all_risks_mc, all_events, all_times = [], [], []
        all_conv_times, all_rmsts = [], []
        all_hazard_stds = []
        with torch.no_grad():
            for batch in test_loader_survival:
                batch = _batch_to_device(batch, device)
                outputs = model.forward_stage3_mc(batch, n_mc=args.n_mc)
                all_risks_mc.append(outputs['risk'].cpu().numpy())
                all_events.append(batch['event'].cpu().numpy())
                all_times.append(batch['event_time'].cpu().numpy())
                all_conv_times.append(outputs['conversion_time'].cpu().numpy())
                all_rmsts.append(outputs['rmst'].cpu().numpy())
                all_hazard_stds.append(outputs['hazard_std'].cpu().numpy())

        risks_mc = np.concatenate(all_risks_mc)
        events = np.concatenate(all_events)
        times = np.concatenate(all_times)
        conv_times = np.concatenate(all_conv_times)
        rmsts = np.concatenate(all_rmsts)
        hazard_stds = np.concatenate(all_hazard_stds)

        mc_cindex = concordance_index(times, -risks_mc, events)
        logger.info("  Test C-index (Monte Carlo): %.4f", mc_cindex)
        logger.info(f"  Predicted conversion time: mean={conv_times.mean():.1f}m, "
                     f"median={np.median(conv_times):.1f}m")
        logger.info(f"  RMST: mean={rmsts.mean():.1f}m, median={np.median(rmsts):.1f}m")
        logger.info(f"  Hazard standard deviation: mean={hazard_stds.mean():.4f}, "
                     f"max={hazard_stds.max():.4f}")

                        
        for k, t in enumerate(time_bins):
            logger.info(f"    bin={t}m: hazard_std={hazard_stds[:, k].mean():.4f}")
    else:
        mc_cindex = test_cindex
        conv_times = np.array([])
        rmsts = np.array([])
        hazard_stds = np.array([])

            
    save_checkpoint({
        'model_state_dict': model.state_dict(),
        'config': config,
        'test_cindex': test_cindex,
        'test_cindex_mc': mc_cindex,
        'temperature': (
            model.temperature_values()
            if hasattr(model, 'temperature_values')
            else model.temperature.item()
        ),
        'test_mmse_metrics': test_mmse_metrics,
    }, output_dir / 'final_model.pt', args.checkpoint_mirror_dir)

          
    tau_network = getattr(model, 'tau_network', None)
    sigma_base_value = (
        tau_network.log_sigma_base.exp().item()
        if use_tau_uncertainty and hasattr(tau_network, 'log_sigma_base')
        else None
    )
    results = {
        'test_cindex': test_cindex,
        'test_cindex_mc': mc_cindex,
        'temperature': (
            T_opt if not args.skip_calibration
            else model.temperature_values()
            if hasattr(model, 'temperature_values')
            else model.temperature.item()
        ),
        'sigma_base': sigma_base_value,
        'n_mc': args.n_mc,
        'use_mmse_head': args.use_mmse_head,
        'use_history_transformer': args.use_history_transformer,
        'history_transformer_affects_tau': args.history_transformer_affects_tau,
        'use_gated_history_ode_hazard': args.use_gated_history_ode_hazard,
        'use_last_clinical_context': args.use_last_clinical_context,
        'lambda_mmse': args.lambda_mmse if args.use_mmse_head else None,
        'mmse_target': args.mmse_target if args.use_mmse_head else None,
        'lambda_impute': args.lambda_impute,
        'config': config,
        'timestamp': datetime.now().isoformat(),
    }
    results.update(test_mmse_metrics)
    if conv_times.size > 0:
        results['conversion_time_mean'] = float(conv_times.mean())
        results['conversion_time_median'] = float(np.median(conv_times))
        results['rmst_mean'] = float(rmsts.mean())
        results['rmst_median'] = float(np.median(rmsts))
        results['hazard_std_per_bin'] = {
            str(t): float(hazard_stds[:, k].mean()) for k, t in enumerate(time_bins)
        }

    with open(output_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    logger.info("All results saved to %s", output_dir)
    logger.info("Training completed")


if __name__ == '__main__':
    main()
