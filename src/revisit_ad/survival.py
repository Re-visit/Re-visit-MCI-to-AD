   

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import Sampler

from .data import (
    TemporalSurvivalDataset,
    collate_temporal_batch,
    trim_collated_temporal_batch,
)
from .dataset import MMSE_FEATURE_INDEX


LANDMARK_MODES = (
    "none", "baseline", "baseline_first_mci", "fixed", "last", "rolling"
)
ROLLING_RISK_SETS = ("mci", "not_ad")


def landmark_policy_from_config(config: dict[str, Any] | None) -> dict[str, Any]:
                                                                             
    config = config or {}
    raw = config.get("temporal_input_policy") or {}
    mode = str(raw.get("landmark_mode", "none"))
    if mode not in LANDMARK_MODES:
        raise ValueError(
            f"Checkpoint has unsupported landmark_mode={mode!r}; "
            f"expected one of {LANDMARK_MODES}"
        )
    return {
        "mode": mode,
        "fixed_landmark": float(raw.get("fixed_landmark_month") or 0.0),
        "prediction_horizon": float(
            raw.get("prediction_horizon_months")
            or max(config.get("time_bins", [60]))
        ),
        "visit_tolerance": float(
            raw.get("landmark_visit_tolerance_months") or 3.0
        ),
        "rolling_risk_set": str(raw.get("rolling_risk_set") or "mci"),
    }


def visit_time(visit: dict[str, Any], fallback: float = 0.0) -> float:
    return float(
        visit.get("time", visit.get("visit_time", visit.get("bl_months", fallback)))
    )


def _finite_time(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _sorted_visits(sample: dict[str, Any]) -> list[dict[str, Any]]:
    visits = list(sample.get("visits", []))
    return sorted(
        visits,
        key=lambda visit_and_index: visit_time(visit_and_index, 0.0),
    )


def _normalized_diagnosis(value: Any) -> str | None:
                                                                               
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    text = str(value).strip().upper()
    if text in {"", "NAN", "NONE", "NULL", "UNKNOWN", "UNK"}:
        return None
    if "MCI" in text:
        return "MCI"
    if any(token in text for token in ("AD", "ALZHEIMER", "DEMENTIA")):
        return "AD"
    if text in {"CN", "HC", "NORMAL", "COGNITIVELY NORMAL", "NL"}:
        return "CN"
    return text


def _visit_diagnosis(visit: dict[str, Any]) -> str | None:
    for key in (
        "diagnosis", "diagnosis_raw", "dx", "DX", "dx_bl", "DX_bl",
        "current_diagnosis", "clinical_diagnosis",
    ):
        if key in visit:
            diagnosis = _normalized_diagnosis(visit.get(key))
            if diagnosis is not None:
                return diagnosis
    return None


def _rolling_candidates(
    timed_visits: list[tuple[float, dict[str, Any]]],
    original_time: float,
    min_followup: float,
    risk_set: str,
) -> tuple[list[tuple[float, int]], Counter[str]]:
                                                                                   
    if risk_set not in ROLLING_RISK_SETS:
        raise ValueError(
            f"Unsupported rolling_risk_set={risk_set!r}; use {ROLLING_RISK_SETS}"
        )
    candidates: list[tuple[float, int]] = []
    excluded: Counter[str] = Counter()
    current_diagnosis: str | None = None
    seen_times: set[float] = set()
    for visit_index, (time, visit) in enumerate(timed_visits):
        diagnosis = _visit_diagnosis(visit)
        if diagnosis is not None:
            current_diagnosis = diagnosis
        if time >= original_time - min_followup:
            excluded["visit_at_or_after_outcome_not_input"] += 1
            continue
        if time in seen_times:
            excluded["duplicate_landmark_time"] += 1
            continue
        seen_times.add(time)
        if current_diagnosis is None:
            excluded["landmark_without_known_diagnosis"] += 1
            continue
        eligible = (
            current_diagnosis == "MCI"
            if risk_set == "mci"
            else current_diagnosis != "AD"
        )
        if not eligible:
            excluded[f"landmark_outside_{risk_set}_risk_set"] += 1
            continue
        candidates.append((float(time), visit_index))
    return candidates, excluded


def build_landmark_samples(
    samples: Iterable[dict[str, Any]],
    *,
    mode: str,
    prediction_horizon: float,
    max_visits: int,
    fixed_landmark: float = 0.0,
    visit_tolerance: float = 3.0,
    rolling_risk_set: str = "mci",
    min_followup: float = 1e-3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
       
    if mode not in LANDMARK_MODES:
        raise ValueError(f"Unsupported landmark mode {mode!r}; use {LANDMARK_MODES}")
    if prediction_horizon <= 0:
        raise ValueError("prediction_horizon must be positive")
    if max_visits <= 0:
        raise ValueError("max_visits must be positive")
    if visit_tolerance < 0:
        raise ValueError("visit_tolerance must be non-negative")
    if rolling_risk_set not in ROLLING_RISK_SETS:
        raise ValueError(
            f"Unsupported rolling_risk_set={rolling_risk_set!r}; "
            f"use {ROLLING_RISK_SETS}"
        )

    source_samples = list(samples)
    if mode == "none":
        audit = {
            "mode": "none",
            "source_patients": len(source_samples),
            "landmark_samples": len(source_samples),
            "excluded": {},
            "prediction_horizon": float(prediction_horizon),
            "temporally_causal": False,
        }
        return source_samples, audit

    transformed: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    event_count = 0
    event_patients: set[str] = set()
    max_input_after_landmark = -float("inf")
    min_residual_followup = float("inf")

    for source_index, sample in enumerate(source_samples):
        original_time = _finite_time(sample.get("event_time"))
        if original_time is None:
            excluded["invalid_event_time"] += 1
            continue
        original_event = int(float(sample.get("event", 0)) > 0)
        visits = _sorted_visits(sample)
        if not visits:
            excluded["no_visits"] += 1
            continue

        timed_visits = [(visit_time(visit, index * 6.0), visit) for index, visit in enumerate(visits)]
        timed_visits = [(time, visit) for time, visit in timed_visits if np.isfinite(time)]
        if not timed_visits:
            excluded["no_finite_visit_time"] += 1
            continue

        if mode == "rolling":
            landmark_origins, rolling_excluded = _rolling_candidates(
                timed_visits, original_time, min_followup, rolling_risk_set
            )
            excluded.update(rolling_excluded)
            if not landmark_origins:
                excluded["patient_without_eligible_rolling_landmark"] += 1
                continue
        elif mode == "baseline_first_mci":
            first_mci_candidates, first_mci_excluded = _rolling_candidates(
                timed_visits, original_time, min_followup, "mci"
            )
            excluded.update(first_mci_excluded)
            if not first_mci_candidates:
                excluded["patient_without_eligible_first_mci_visit"] += 1
                continue
            landmark_origins = [first_mci_candidates[0]]
            excluded["later_mci_visits_not_selected"] += max(
                len(first_mci_candidates) - 1, 0
            )
        elif mode == "baseline":
            landmark_origins = [(float(timed_visits[0][0]), 0)]
        elif mode == "fixed":
            landmark = float(fixed_landmark)
            if original_time <= landmark + min_followup:
                excluded["not_at_risk_at_fixed_landmark"] += 1
                continue
            before = [index for index, (time, _) in enumerate(timed_visits) if time <= landmark + 1e-8]
            if not before:
                excluded["no_visit_before_fixed_landmark"] += 1
                continue
            last_index = before[-1]
            last_observed_time = float(timed_visits[last_index][0])
            if landmark - last_observed_time > visit_tolerance:
                excluded["no_recent_visit_at_fixed_landmark"] += 1
                continue
            landmark_origins = [(landmark, last_index)]
        else:                                
            before = [
                index for index, (time, _) in enumerate(timed_visits)
                if time < original_time - min_followup
            ]
            if not before:
                excluded["no_visit_strictly_before_outcome"] += 1
                continue
            last_index = before[-1]
            landmark_origins = [(float(timed_visits[last_index][0]), last_index)]

        source_patient_id = sample.get("patient_id", source_index)
        patient_records: list[dict[str, Any]] = []
        for landmark_number, (landmark, last_index) in enumerate(landmark_origins):
            residual_time = original_time - landmark
            if residual_time <= min_followup:
                excluded["nonpositive_residual_followup"] += 1
                continue

            if mode == "baseline_first_mci":
                                                                           
                                                                            
                eligible = [timed_visits[last_index]]
            else:
                eligible = [
                    (time, visit) for time, visit in timed_visits
                    if time <= landmark + 1e-8
                ][-max_visits:]
            retained_visits = [visit for _, visit in eligible]
            retained_times = [float(time) for time, _ in eligible]
            latest_input_time = max(retained_times)
            if latest_input_time > landmark + 1e-8:
                raise RuntimeError("Landmark construction retained a future visit")
            if original_event and landmark >= original_time - min_followup:
                raise RuntimeError("Outcome-time visit entered a landmark input")

            within_horizon_event = bool(
                original_event and residual_time <= prediction_horizon
            )
            analysis_time = min(float(residual_time), float(prediction_horizon))
            sample_id = f"{source_patient_id}::lm={landmark:g}::n={landmark_number}"
            transformed_sample = dict(sample)
            transformed_sample.update({
                "patient_id": sample_id if mode == "rolling" else sample.get("patient_id", source_index),
                "visits": retained_visits,
                                                                           
                "landmark_target_visits": [visit for _, visit in timed_visits],
                "event": int(within_horizon_event),
                "event_time": float(analysis_time),
                "landmark_time": float(landmark),
                "landmark_mode": mode,
                "landmark_sample_id": sample_id,
                "source_patient_id": source_patient_id,
                "original_event": int(original_event),
                "original_event_time": float(original_time),
                "last_input_visit_time": float(latest_input_time),
                "prediction_horizon": float(prediction_horizon),
                "landmark_visit_tolerance": float(visit_tolerance),
                "rolling_risk_set": rolling_risk_set if mode == "rolling" else None,
                "temporal_leakage_controlled": True,
            })
            patient_records.append(transformed_sample)
            event_count += int(within_horizon_event)
            if within_horizon_event:
                event_patients.add(str(source_patient_id))
            max_input_after_landmark = max(
                max_input_after_landmark, latest_input_time - landmark
            )
            min_residual_followup = min(min_residual_followup, residual_time)

        if patient_records:
            patient_weight = 1.0 / len(patient_records)
            for record in patient_records:
                record["sample_weight"] = patient_weight
            transformed.extend(patient_records)

    patient_ids = [str(sample.get("source_patient_id")) for sample in transformed]
    if mode != "rolling" and len(patient_ids) != len(set(patient_ids)):
        raise RuntimeError(
            "Expected one landmark sample per patient, but duplicate patient IDs were produced"
        )
    patient_weight_sums: dict[str, float] = {}
    for sample in transformed:
        patient_id = str(sample.get("source_patient_id"))
        patient_weight_sums[patient_id] = (
            patient_weight_sums.get(patient_id, 0.0)
            + float(sample.get("sample_weight", 1.0))
        )
    if patient_weight_sums and not all(
        abs(weight - 1.0) <= 1e-6 for weight in patient_weight_sums.values()
    ):
        raise RuntimeError("Landmark sample weights do not sum to one per patient")

    audit = {
        "mode": mode,
        "fixed_landmark": float(fixed_landmark) if mode == "fixed" else None,
        "visit_tolerance": float(visit_tolerance),
        "prediction_horizon": float(prediction_horizon),
        "source_patients": len(source_samples),
        "landmark_samples": len(transformed),
        "events_within_horizon": int(event_count),
        "event_source_patients_within_horizon": len(event_patients),
        "excluded": dict(sorted(excluded.items())),
        "max_input_visit_minus_landmark": (
            float(max_input_after_landmark) if transformed else None
        ),
        "min_original_followup_after_landmark": (
            float(min_residual_followup) if transformed else None
        ),
        "one_sample_per_patient": mode != "rolling",
        "rolling_risk_set": rolling_risk_set if mode == "rolling" else None,
        "single_visit_input": mode == "baseline_first_mci",
        "landmark_definition": (
            "first_eligible_mci_visit"
            if mode == "baseline_first_mci" else mode
        ),
        "unique_source_patients": len(set(patient_ids)),
        "patient_normalized_sample_weights": True,
        "patient_weight_sum_min": (
            min(patient_weight_sums.values()) if patient_weight_sums else None
        ),
        "patient_weight_sum_max": (
            max(patient_weight_sums.values()) if patient_weight_sums else None
        ),
        "temporally_causal": True,
        "event_time_scale": "months_after_landmark",
    }
    return transformed, audit


class LandmarkTemporalSurvivalDataset(TemporalSurvivalDataset):
                                                                           

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        sample = self.data[idx]
        self._replace_mmse_targets(item, sample)
        item["landmark_time"] = torch.tensor(
            float(sample.get("landmark_time", 0.0)), dtype=torch.float32
        )
        item["source_patient_id"] = sample.get(
            "source_patient_id", sample.get("patient_id", idx)
        )
        item["landmark_sample_id"] = sample.get(
            "landmark_sample_id", sample.get("patient_id", idx)
        )
        item["sample_weight"] = torch.tensor(
            float(sample.get("sample_weight", 1.0)), dtype=torch.float32
        )
        return item

    @staticmethod
    def _mmse_value(visit):
        if visit.get("mmse_raw") is not None:
            value = float(visit["mmse_raw"])
            return value if np.isfinite(value) else None
        clinical = visit.get("clinical_features")
        if clinical is None or len(clinical) <= MMSE_FEATURE_INDEX:
            return None
        missing = visit.get("clinical_mask")
        if (
            missing is not None
            and len(missing) > MMSE_FEATURE_INDEX
            and float(missing[MMSE_FEATURE_INDEX]) >= 0.5
        ):
            return None
        value = float(clinical[MMSE_FEATURE_INDEX])
        return value if np.isfinite(value) else None

    def _replace_mmse_targets(self, item, sample):
                                                                              
        target_visits = list(sample.get("landmark_target_visits", []))
        if not target_visits:
            return
        landmark = float(sample.get("landmark_time", 0.0))
        tolerance = float(sample.get("landmark_visit_tolerance", 3.0))
        baseline_value = None
        baseline_distance = float("inf")
        values = []
        for visit_index, visit in enumerate(target_visits):
            value = self._mmse_value(visit)
            if value is None:
                continue
            time = visit_time(visit, visit_index * 6.0)
            values.append((time, value))
            distance = abs(time - landmark)
                                                                             
                                                                            
                                                                   
            if (
                time <= landmark + 1e-8
                and distance <= tolerance
                and distance < baseline_distance
            ):
                baseline_value = value
                baseline_distance = distance

        k_bins = len(self.time_bins)
        score = torch.zeros(k_bins, dtype=torch.float32)
        score_mask = torch.zeros(k_bins, dtype=torch.float32)
        for bin_index, horizon in enumerate(self.time_bins):
            target_time = landmark + float(horizon)
            candidates = [
                (abs(time - target_time), value)
                for time, value in values
                if abs(time - target_time) <= tolerance
            ]
            if candidates:
                _, value = min(candidates, key=lambda pair: pair[0])
                score[bin_index] = float(value)
                score_mask[bin_index] = 1.0

        delta = torch.zeros_like(score)
        delta_mask = torch.zeros_like(score_mask)
        if baseline_value is not None:
            delta_mask = score_mask.clone()
            valid = delta_mask > 0
            delta[valid] = score[valid] - float(baseline_value)
            baseline_tensor = torch.tensor(float(baseline_value), dtype=torch.float32)
        else:
            baseline_tensor = torch.tensor(0.0, dtype=torch.float32)
        item.update({
            "mmse_gt": score,
            "mmse_mask": score_mask,
            "mmse_delta_gt": delta,
            "mmse_delta_mask": delta_mask,
            "mmse_baseline_gt": baseline_tensor,
        })


class PatientBalancedLandmarkBatchSampler(Sampler[list[int]]):
       

    def __init__(
        self,
        dataset: LandmarkTemporalSurvivalDataset,
        batch_size: int,
        landmarks_per_patient: int = 2,
        seed: int = 42,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if landmarks_per_patient <= 0:
            raise ValueError("landmarks_per_patient must be positive")
        groups: dict[str, list[int]] = defaultdict(list)
        for index, sample in enumerate(dataset.data):
            patient_id = sample.get(
                "source_patient_id", sample.get("patient_id", index)
            )
            groups[str(patient_id)].append(index)
        if not groups:
            raise ValueError("patient-balanced sampler received an empty dataset")
        self.groups = dict(groups)
        self.patient_ids = sorted(self.groups)
        self.batch_size = int(batch_size)
        self.landmarks_per_patient = int(landmarks_per_patient)
        self.seed = int(seed)
        self.epoch = 0

    @property
    def n_patients(self) -> int:
        return len(self.patient_ids)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        landmark_orders = {
            patient_id: rng.permutation(indices).tolist()
            for patient_id, indices in self.groups.items()
        }
        for cycle in range(self.landmarks_per_patient):
            patients = list(self.patient_ids)
            rng.shuffle(patients)
            selected = []
            for patient_id in patients:
                order = landmark_orders[patient_id]
                selected.append(order[cycle % len(order)])
            for start in range(0, len(selected), self.batch_size):
                yield selected[start:start + self.batch_size]

    def __len__(self) -> int:
        batches_per_cycle = (
            len(self.patient_ids) + self.batch_size - 1
        ) // self.batch_size
        return batches_per_cycle * self.landmarks_per_patient


def collate_landmark_batch(batch):
    result = collate_temporal_batch(batch)
    result["landmark_time"] = torch.stack(
        [item["landmark_time"] for item in batch]
    )
    result["source_patient_id"] = [item["source_patient_id"] for item in batch]
    result["landmark_sample_id"] = [item["landmark_sample_id"] for item in batch]
    result["sample_weight"] = torch.stack(
        [item["sample_weight"] for item in batch]
    )
    return result


def collate_landmark_batch_trimmed(batch):
    return trim_collated_temporal_batch(collate_landmark_batch(batch))


def collate_patient_balanced_landmark_batch(batch):
                                                                             
    result = collate_landmark_batch(batch)
    result["sample_weight"] = torch.ones_like(result["sample_weight"])
    return result


def collate_patient_balanced_landmark_batch_trimmed(batch):
    return trim_collated_temporal_batch(
        collate_patient_balanced_landmark_batch(batch)
    )
