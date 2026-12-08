import json
import unittest
from pathlib import Path

from revisit_ad import ReVisitAD
from revisit_ad.training import PRIMARY_TRAINING_DEFAULTS


ROOT = Path(__file__).resolve().parents[1]


class PrimaryModelTest(unittest.TestCase):
    def test_primary_training_defaults_are_embedded(self):
        defaults = PRIMARY_TRAINING_DEFAULTS
        self.assertEqual(defaults["data_path"], "./data/adni_dataset.pkl")
        self.assertEqual(defaults["max_visits"], 10)
        self.assertEqual(defaults["landmark_mode"], "rolling")
        self.assertEqual(defaults["history_transformer_dim"], 384)
        self.assertEqual(defaults["lr_stage1"], 1e-4)
        self.assertEqual(defaults["lr_stage2"], 5e-5)
        self.assertEqual(defaults["lr_stage3"], 1e-3)
        self.assertTrue(defaults["use_history_transformer"])
        self.assertTrue(defaults["use_gated_history_ode_hazard"])
        self.assertTrue(defaults["use_patient_adaptive_ode_gate"])

    def test_primary_configuration_builds(self):
        config_path = ROOT / "src" / "revisit_ad" / "model.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["d_clinical_selected"], 37)
        self.assertEqual(config["max_visits"], 10)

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
        self.assertEqual(parameters, 22_579_873)


if __name__ == "__main__":
    unittest.main()
