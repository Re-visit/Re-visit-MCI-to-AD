   

from __future__ import annotations

from typing import Mapping, Optional, Sequence


DEFAULT_CLINICAL_FEATURE_PROFILE = "standard"

                                                                
                                                                        
                                       
STANDARD_CLINICAL_FEATURES = (
    (0, "CDRSB"),
    (3, "MMSE"),
    (4, "MOCA"),
    (5, "FAQ"),
    (6, "LDELTOTAL"),
    (8, "TRABSCOR"),
    (9, "RAVLT.immediate"),
    (10, "RAVLT.learning"),
    (11, "RAVLT.forgetting"),
    (12, "RAVLT.perc.forgetting"),
    (34, "AGE"),
    (35, "PTEDUCAT"),
    (42, "APOE4_0"),
    (43, "APOE4_1"),
    (44, "APOE4_2"),
    (45, "PTGENDER_Male"),
    (46, "PTGENDER_Female"),
    (47, "marital_status_Divorced"),
    (48, "marital_status_Married"),
    (49, "marital_status_Never married"),
    (50, "marital_status_Widowed"),
    (51, "residence_private"),
    (52, "residence_retirement_community"),
    (53, "residence_assisted_living"),
    (54, "residence_skilled_nursing"),
    (55, "residence_other_unknown"),
    (56, "psychiatric_history"),
    (57, "neurologic_history_other_than_ad"),
    (58, "cardiovascular_history"),
    (59, "endocrine_metabolic_history"),
    (60, "alcohol_abuse_history"),
    (62, "smoking_history"),
    (64, "gds_total"),
    (65, "npiq_total"),
    (66, "npiq_depression_binary"),
    (71, "hypertension_history"),
    (72, "stroke_history"),
)

CLINICAL_FEATURE_PROFILES: Mapping[str, tuple[tuple[int, str], ...]] = {
    DEFAULT_CLINICAL_FEATURE_PROFILE: STANDARD_CLINICAL_FEATURES,
}


def available_profiles() -> tuple[str, ...]:
    return tuple(CLINICAL_FEATURE_PROFILES)


def profile_feature_names(profile: str) -> list[str]:
    try:
        entries = CLINICAL_FEATURE_PROFILES[profile]
    except KeyError as exc:
        raise ValueError(
            f"Unknown clinical feature profile {profile!r}; "
            f"available={available_profiles()}"
        ) from exc
    return [name for _, name in entries]


def profile_feature_indices(
    profile: str,
    base_dim: int,
    base_feature_names: Optional[Sequence[str]] = None,
) -> list[int]:
                                                                         
    try:
        entries = CLINICAL_FEATURE_PROFILES[profile]
    except KeyError as exc:
        raise ValueError(
            f"Unknown clinical feature profile {profile!r}; "
            f"available={available_profiles()}"
        ) from exc

    indices = [int(index) for index, _ in entries]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(f"Clinical feature profile {profile!r} is empty or duplicated")
    if min(indices) < 0 or max(indices) >= int(base_dim):
        raise ValueError(
            f"Clinical feature profile {profile!r} requires raw index "
            f"{max(indices)}, but base_dim={base_dim}"
        )

    names_are_generic = bool(base_feature_names) and all(
        str(name) == f"clinical_{index}"
        for index, name in enumerate(base_feature_names)
    )
    if base_feature_names and not names_are_generic:
        mismatches = []
        for index, expected_name in entries:
            if index >= len(base_feature_names):
                mismatches.append((index, expected_name, "<missing>"))
                continue
            actual_name = str(base_feature_names[index])
            if actual_name != expected_name:
                mismatches.append((index, expected_name, actual_name))
        if mismatches:
            preview = ", ".join(
                f"{index}:{expected!r}!={actual!r}"
                for index, expected, actual in mismatches[:8]
            )
            raise ValueError(
                f"Raw clinical schema does not match profile {profile!r}: {preview}"
            )
    return indices


def feature_indices_from_config(config: Mapping, base_dim: int) -> Optional[list[int]]:
                                                                                  
    stored = config.get("clinical_feature_indices")
    if stored is not None:
        indices = [int(index) for index in stored]
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("Checkpoint clinical_feature_indices is empty or duplicated")
        if min(indices) < 0 or max(indices) >= int(base_dim):
            raise ValueError(
                "Checkpoint clinical_feature_indices is incompatible with "
                f"base_dim={base_dim}"
            )
        return indices

    profile = config.get("clinical_feature_profile")
    if profile and profile != "all":
        return profile_feature_indices(str(profile), base_dim)
    return None
