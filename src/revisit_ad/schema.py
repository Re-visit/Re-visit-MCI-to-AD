   

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


ID_COLUMNS = {
    "flat_index",
    "rid",
    "RID",
    "ptid",
    "PTID",
    "subject_id",
    "split",
    "event",
    "event_time",
    "visit_index",
    "time",
    "months_from_baseline",
    "viscode",
    "VISCODE",
    "examdate",
    "EXAMDATE",
    "mri_available",
    "SITE",
    "Month",
    "DX",
    "USERDATE",
    "USERDATE2",
}


ONEHOT_GROUPS = {
    "APOE4": [
        ("APOE4_0", "0", "0"),
        ("APOE4_1", "1", "1"),
        ("APOE4_2", "2", "2"),
    ],
    "PTGENDER": [
        ("PTGENDER_Male", "1", "Male"),
        ("PTGENDER_Female", "2", "Female"),
    ],
    "marital_status": [
        ("marital_status_Divorced", "3", "Divorced"),
        ("marital_status_Married", "1", "Married"),
        ("marital_status_Never married", "4", "Never married"),
        ("marital_status_Widowed", "2", "Widowed"),
    ],
    "residence": [
        ("residence_private", "1", "private"),
        ("residence_retirement_community", "2", "retirement_community"),
        ("residence_assisted_living", "3", "assisted_living"),
        ("residence_skilled_nursing", "4", "skilled_nursing"),
        ("residence_other_unknown", "5", "other_unknown"),
    ],
}


RAW_SOURCE_COLUMNS = {
    "APOE4": "APOE4",
    "PTGENDER": "PTGENDER",
    "marital_status": "PTMARRY",
    "residence": "PTHOME",
}


RAW_SOURCE_ALIASES = {
    "APOE4": ("APOE4", "NACCAPOE", "APOE", "APOEGENO"),
    "PTGENDER": ("PTGENDER", "SEX", "GENDER", "NACCSEX"),
    "marital_status": ("PTMARRY", "MARISTAT", "NACCMAR", "MARITAL"),
    "residence": ("PTHOME", "RESIDENC", "NACCRESID", "LIVSIT", "LIVING"),
}


BINARY_HISTORY_FEATURES = {
    "psychiatric_history",
    "neurologic_history_other_than_ad",
    "cardiovascular_history",
    "endocrine_metabolic_history",
    "alcohol_abuse_history",
    "drug_abuse_history",
    "smoking_history",
    "malignancy_history",
    "npiq_depression_binary",
    "hypertension_history",
    "stroke_history",
    "mri_infarct_record",
    "family_history_first_degree_dementia",
}


MRI_SCALAR_FEATURES = {
    "Ventricles",
    "Hippocampus",
    "WholeBrain",
    "Entorhinal",
    "Fusiform",
    "MidTemp",
    "ICV",
}


def read_feature_names(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    rows = list(_read_csv(Path(path)))
    if not rows:
        return []
    for col in ("feature", "feature_name", "name", "clinical_name"):
        if col in rows[0]:
            return [str(row[col]).strip() for row in rows if str(row.get(col, "")).strip()]
    if len(rows[0]) == 1:
        col = next(iter(rows[0].keys()))
        return [str(row[col]).strip() for row in rows if str(row.get(col, "")).strip()]
    raise ValueError(f"Cannot infer feature-name column from {path}: {list(rows[0].keys())}")


def _read_csv(path: Path) -> Iterable[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def _norm_key(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "na", "n/a"}:
        return ""
    return text


def _norm_code(value) -> str:
    text = _norm_key(value)
    if not text:
        return ""
    try:
        numeric = float(text)
    except ValueError:
        return text.lower()
    if numeric.is_integer():
        return str(int(numeric))
    return str(numeric)


def _row_lookup(row: Mapping[str, str], *names: str) -> str:
    for name in names:
        if name in row:
            return _norm_key(row.get(name))
    return ""


def _row_lookup_with_column(row: Mapping[str, str], names: Sequence[str]) -> Tuple[str, str]:
    lower_to_key = {str(k).lower(): k for k in row.keys()}
    for name in names:
        key = name if name in row else lower_to_key.get(str(name).lower())
        if key is None:
            continue
        value = _norm_key(row.get(key))
        if value:
            return value, str(key)
    return "", ""


@dataclass(frozen=True)
class ClinicalSchemaInfo:
    feature_names: List[str]
    self_mask_allowed: np.ndarray
    impute_allowed: np.ndarray
    film_allowed: np.ndarray
    categorical_groups: Dict[str, List[str]]
    binary_history_features: List[str]
    film_excluded_features: List[str]

    def selected(self, indices: Optional[Sequence[int]]) -> "ClinicalSchemaInfo":
        if indices is None:
            return self
        idx = np.asarray(indices, dtype=np.int64)
        names = [self.feature_names[i] for i in idx]
        return build_schema_info(names)

    def as_config(self) -> Dict:
        return {
            "feature_names": self.feature_names,
            "self_mask_allowed_indices": np.where(self.self_mask_allowed > 0)[0].tolist(),
            "self_mask_blocked_features": [
                name for name, ok in zip(self.feature_names, self.self_mask_allowed) if ok <= 0
            ],
            "impute_blocked_features": [
                name for name, ok in zip(self.feature_names, self.impute_allowed) if ok <= 0
            ],
            "film_blocked_features": [
                name for name, ok in zip(self.feature_names, self.film_allowed) if ok <= 0
            ],
            "categorical_groups": self.categorical_groups,
            "binary_history_features": self.binary_history_features,
            "film_excluded_features": self.film_excluded_features,
        }


def build_schema_info(feature_names: Sequence[str]) -> ClinicalSchemaInfo:
    feature_names = [str(name) for name in feature_names]
    name_set = set(feature_names)
    self_mask_allowed = np.ones(len(feature_names), dtype=np.float32)
    impute_allowed = np.ones(len(feature_names), dtype=np.float32)
    film_allowed = np.ones(len(feature_names), dtype=np.float32)

    categorical_groups = {
        group: [feature for feature, _, _ in specs if feature in name_set]
        for group, specs in ONEHOT_GROUPS.items()
    }
    categorical_features = {f for fs in categorical_groups.values() for f in fs}
    binary_features = sorted(BINARY_HISTORY_FEATURES & name_set)
    blocked_impute = categorical_features | set(binary_features)
    film_excluded = sorted(MRI_SCALAR_FEATURES & name_set)

    for i, name in enumerate(feature_names):
        if name in blocked_impute:
            self_mask_allowed[i] = 0.0
            impute_allowed[i] = 0.0
        if name in MRI_SCALAR_FEATURES:
            film_allowed[i] = 0.0

    return ClinicalSchemaInfo(
        feature_names=feature_names,
        self_mask_allowed=self_mask_allowed,
        impute_allowed=impute_allowed,
        film_allowed=film_allowed,
        categorical_groups=categorical_groups,
        binary_history_features=binary_features,
        film_excluded_features=film_excluded,
    )


def make_clinical_input_film_mask(feature_film_allowed: np.ndarray) -> np.ndarray:
                                                                             
    allowed = np.asarray(feature_film_allowed, dtype=np.float32)
    return np.concatenate([allowed, allowed], axis=0)


class ClinicalSidecarTransformer:
                                                                              

    def __init__(
        self,
        feature_names: Sequence[str],
        sidecar_dir: Optional[str] = None,
        sidecar_csv: Optional[str] = None,
        mapping_output_csv: Optional[str] = None,
    ):
        self.feature_names = [str(name) for name in feature_names]
        self.name_to_index = {name: i for i, name in enumerate(self.feature_names)}
        self.sidecar_dir = Path(sidecar_dir) if sidecar_dir else None
        self.sidecar_csv = Path(sidecar_csv) if sidecar_csv else None
        self.mapping_output_csv = Path(mapping_output_csv) if mapping_output_csv else None
        self.raw_by_ptid_viscode: Dict[Tuple[str, str], Dict[str, str]] = {}
        self.raw_by_ptid_examdate: Dict[Tuple[str, str], Dict[str, str]] = {}
        self.raw_by_rid_viscode: Dict[Tuple[str, str], Dict[str, str]] = {}
        self.ptid_to_rid: Dict[str, str] = {}

    def load(self) -> "ClinicalSidecarTransformer":
        if self.sidecar_csv:
            self._load_wide_csv(self.sidecar_csv, source_label=self.sidecar_csv.name)
        if self.sidecar_dir:
            candidate_names = (
                "raw_adnimerge_selected_features.csv",
                "raw_ptdemog_selected_features.csv",
                "raw_nacc_pkl_clinical_selected_features.csv",
                "raw_investigator_ftldlbd_nacc71_selected_features.csv",
                "raw_investigator_scan_mrisbm_nacc71_selected_features.csv",
                "nacc_nacc_ordered_visit_feature_values.csv",
            )
            loaded = 0
            for name in candidate_names:
                path = self.sidecar_dir / name
                if path.exists():
                    self._load_wide_csv(path, source_label=path.name)
                    loaded += 1
            if loaded == 0:
                logger.warning("No recognized clinical sidecar CSVs found under %s", self.sidecar_dir)
        logger.info(
            "Clinical sidecar loaded: ptid+viscode=%d, ptid+examdate=%d, rid+viscode=%d",
            len(self.raw_by_ptid_viscode),
            len(self.raw_by_ptid_examdate),
            len(self.raw_by_rid_viscode),
        )
        if self.mapping_output_csv:
            write_onehot_mapping_csv(self.mapping_output_csv)
        return self

    def _load_wide_csv(self, path: Path, source_label: str):
        if not path.exists():
            raise FileNotFoundError(f"clinical sidecar CSV not found: {path}")
        count = 0
        for row in _read_csv(path):
            raw = {"source_file": source_label}
            for group, specs in ONEHOT_GROUPS.items():
                for output_feature, _, _ in specs:
                    value = _row_lookup(row, output_feature)
                    if value:
                        raw[f"direct::{output_feature}"] = value
            for group, aliases in RAW_SOURCE_ALIASES.items():
                value, source_col = _row_lookup_with_column(row, aliases)
                canonical_col = RAW_SOURCE_COLUMNS[group]
                raw[canonical_col] = value
                raw[f"{canonical_col}_source_column"] = source_col
            ptid = _row_lookup(row, "ptid", "PTID", "subject_id", "SUBJECT_ID", "NACCID", "naccid")
            rid = _row_lookup(row, "rid", "RID")
            viscode = _row_lookup(row, "viscode", "VISCODE", "VISITCODE", "visit_code", "VISITMO")
            examdate = _row_lookup(row, "examdate", "EXAMDATE", "VISITDATE", "date", "DATE")

            if ptid and rid:
                self.ptid_to_rid.setdefault(ptid, rid)
            if ptid and viscode:
                self.raw_by_ptid_viscode.setdefault((ptid, viscode), {}).update(raw)
            if ptid and examdate:
                self.raw_by_ptid_examdate.setdefault((ptid, examdate), {}).update(raw)
            if rid and viscode:
                self.raw_by_rid_viscode.setdefault((rid, viscode), {}).update(raw)
            count += 1
        logger.info("  loaded %d rows from %s", count, path)

    def transform_splits(self, *splits: List[Dict]) -> Dict[str, int]:
        stats = {"visits_seen": 0, "visits_updated": 0, "onehot_groups_updated": 0}
        for split in splits:
            for patient in split:
                for visit in patient.get("visits", []):
                    stats["visits_seen"] += 1
                    if self.transform_visit(patient, visit):
                        stats["visits_updated"] += 1
                        stats["onehot_groups_updated"] += int(
                            visit.get("_clinical_sidecar_groups_updated", 0)
                        )
        logger.info(
            "Clinical sidecar applied: visits=%d, updated=%d, onehot_groups=%d",
            stats["visits_seen"],
            stats["visits_updated"],
            stats["onehot_groups_updated"],
        )
        return stats

    def transform_visit(self, patient: Mapping, visit: Dict) -> bool:
        raw = self._lookup_raw(patient, visit)
        if not raw:
            return False

        clinical = self._get_clinical_array(visit)
        if clinical is None:
            return False
        mask = visit.get("clinical_mask")
        if mask is None:
            mask_arr = np.zeros_like(clinical, dtype=np.float32)
        else:
            mask_arr = np.asarray(mask, dtype=np.float32).copy()

        updated_groups = 0
        for group, specs in ONEHOT_GROUPS.items():
            if self._write_direct_onehot_group(clinical, mask_arr, specs, raw):
                updated_groups += 1
                continue
            source_col = RAW_SOURCE_COLUMNS[group]
            value = self._raw_group_value(group, raw.get(source_col, ""))
            if not value:
                continue
            if self._write_onehot_group(clinical, mask_arr, specs, value):
                updated_groups += 1

        if updated_groups <= 0:
            return False
        self._set_clinical_array(visit, clinical)
        visit["clinical_mask"] = mask_arr
        visit["_clinical_sidecar_groups_updated"] = updated_groups
        return True

    def _lookup_raw(self, patient: Mapping, visit: Mapping) -> Dict[str, str]:
        ptid = _norm_key(patient.get("ptid") or patient.get("patient_id") or visit.get("ptid"))
        subject_id = _norm_key(patient.get("subject_id") or patient.get("patient_id"))
        viscode = _norm_key(visit.get("viscode"))
        examdate = _norm_key(visit.get("examdate"))
        candidates = []
        for pid in (ptid, subject_id):
            if pid and viscode:
                candidates.append(self.raw_by_ptid_viscode.get((pid, viscode), {}))
            if pid and examdate:
                candidates.append(self.raw_by_ptid_examdate.get((pid, examdate), {}))
            rid = self.ptid_to_rid.get(pid, "")
            if rid and viscode:
                candidates.append(self.raw_by_rid_viscode.get((rid, viscode), {}))
        merged: Dict[str, str] = {}
        for item in candidates:
            for key, value in item.items():
                if _norm_key(value):
                    merged[key] = value
        return merged

    def _get_clinical_array(self, visit: Mapping) -> Optional[np.ndarray]:
        for key in ("clinical_features", "clinical_imputed", "clinical", "clinical_full"):
            if key in visit and visit[key] is not None:
                return np.asarray(visit[key], dtype=np.float32).copy()
        return None

    def _set_clinical_array(self, visit: Dict, clinical: np.ndarray):
        for key in ("clinical_features", "clinical_imputed", "clinical", "clinical_full"):
            if key in visit and visit[key] is not None:
                visit[key] = clinical.copy()
        if "clinical_features" not in visit:
            visit["clinical_features"] = clinical.copy()

    def _raw_group_value(self, group: str, value) -> str:
        code = _norm_code(value)
        if not code:
            return ""
        if group == "marital_status":
                                                                              
                                                                              
                                               
            if code == "5":
                return "4"
        label_to_code = {
            "male": "1",
            "female": "2",
            "married": "1",
            "widowed": "2",
            "divorced": "3",
            "never married": "4",
            "never_married": "4",
            "private": "1",
            "retirement_community": "2",
            "assisted_living": "3",
            "skilled_nursing": "4",
            "other_unknown": "5",
        }
        return label_to_code.get(code, code)

    def _write_onehot_group(
        self,
        clinical: np.ndarray,
        mask: np.ndarray,
        specs: Sequence[Tuple[str, str, str]],
        value: str,
    ) -> bool:
        indices = [(self.name_to_index.get(name), code) for name, code, _ in specs]
        indices = [(idx, code) for idx, code in indices if idx is not None and idx < len(clinical)]
        if not indices:
            return False
        valid_codes = {code for _, code in indices}
        if value not in valid_codes:
            return False
        for idx, code in indices:
            clinical[idx] = 1.0 if code == value else 0.0
            mask[idx] = 0.0
        return True

    def _write_direct_onehot_group(
        self,
        clinical: np.ndarray,
        mask: np.ndarray,
        specs: Sequence[Tuple[str, str, str]],
        raw: Mapping[str, str],
    ) -> bool:
        values = []
        for output_feature, _, _ in specs:
            idx = self.name_to_index.get(output_feature)
            raw_value = raw.get(f"direct::{output_feature}", "")
            if idx is None or not _norm_key(raw_value):
                continue
            try:
                value = float(raw_value)
            except ValueError:
                continue
            if not np.isfinite(value):
                continue
            values.append((idx, value))
        if not values:
            return False
                                                                        
                                                                        
                                          
        for idx, value in values:
            clinical[idx] = float(value)
            mask[idx] = 0.0
        return True


def write_onehot_mapping_csv(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, specs in ONEHOT_GROUPS.items():
        for output_feature, value, label in specs:
            rows.append({
                "output_feature": output_feature,
                "source_feature": group,
                "source_column": RAW_SOURCE_COLUMNS[group],
                "source_value": value,
                "source_label": label,
                "encoding": "one_hot",
                "allow_self_mask": 0,
                "allow_learned_impute": 0,
                "allow_film": 1,
            })
    for feature in sorted(BINARY_HISTORY_FEATURES):
        rows.append({
            "output_feature": feature,
            "source_feature": feature,
            "source_column": "",
            "source_value": "",
            "source_label": "",
            "encoding": "binary",
            "allow_self_mask": 0,
            "allow_learned_impute": 0,
            "allow_film": 1,
        })
    for feature in sorted(MRI_SCALAR_FEATURES):
        rows.append({
            "output_feature": feature,
            "source_feature": feature,
            "source_column": "",
            "source_value": "",
            "source_label": "",
            "encoding": "continuous_mri_scalar",
            "allow_self_mask": 1,
            "allow_learned_impute": 1,
            "allow_film": 0,
        })
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote clinical one-hot/schema mapping: %s", path)
