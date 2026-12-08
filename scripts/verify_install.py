                      
                                                              

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from revisit_ad.feature_profiles import (
    DEFAULT_CLINICAL_FEATURE_PROFILE,
    profile_feature_indices,
    profile_feature_names,
)
from revisit_ad import ReVisitAD

def main() -> None:
    package = ROOT / "src" / "revisit_ad"
    config = json.loads((package / "model.json").read_text(encoding="utf-8"))
    names = profile_feature_names(DEFAULT_CLINICAL_FEATURE_PROFILE)
    indices = profile_feature_indices(DEFAULT_CLINICAL_FEATURE_PROFILE, base_dim=79)
    assert len(names) == len(indices) == 37
    assert config["clinical_feature_profile"] == DEFAULT_CLINICAL_FEATURE_PROFILE
    assert config["max_visits"] == 10

    with (package / "clinical_features.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["index"]) for row in rows] == indices
    assert [row["feature"] for row in rows] == names

    model = ReVisitAD(
        d_mri_latent=512,
        d_clinical_latent=128,
        d_roi_latent=64,
        d_clinical=37,
        d_roi=20,
        d_hidden_ode=256,
        n_layers_ode=3,
        d_hidden_risk=128,
        d_hidden_tau=64,
        time_bins=[12, 24, 36, 48, 60],
        use_film=True,
        film_hidden=64,
        clinical_self_mask_prob=0.2,
        use_tau_uncertainty=True,
        use_mmse_head=True,
        mmse_feature_index=1,
        use_history_transformer=True,
        history_transformer_dim=384,
        history_transformer_heads=6,
        history_transformer_layers=1,
        history_transformer_dropout=0.15,
        use_gated_history_ode_hazard=True,
        history_ode_gate_init=-2.5,
        use_last_clinical_context=True,
        use_patient_adaptive_ode_gate=True,
        adaptive_ode_gate_hidden=16,
        adaptive_ode_gate_min=0.02,
        adaptive_ode_gate_max=0.18,
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())

    print("CHECK PASSED")
    print(f"PyTorch: {torch.__version__}")
    print(f"Clinical profile: {DEFAULT_CLINICAL_FEATURE_PROFILE} ({len(names)} features)")
    print("Maximum visible visits: 10")
    print(f"Model parameters: {parameters:,}")


if __name__ == "__main__":
    main()
