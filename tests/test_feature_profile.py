import csv
import unittest
from pathlib import Path

from revisit_ad.feature_profiles import (
    DEFAULT_CLINICAL_FEATURE_PROFILE,
    profile_feature_indices,
    profile_feature_names,
)


ROOT = Path(__file__).resolve().parents[1]


class FeatureProfileTest(unittest.TestCase):
    def test_profile_has_exactly_37_unique_channels(self):
        names = profile_feature_names(DEFAULT_CLINICAL_FEATURE_PROFILE)
        indices = profile_feature_indices(DEFAULT_CLINICAL_FEATURE_PROFILE, 79)
        self.assertEqual(len(names), 37)
        self.assertEqual(len(indices), 37)
        self.assertEqual(len(set(names)), 37)
        self.assertEqual(len(set(indices)), 37)

    def test_machine_readable_mapping_matches_code(self):
        path = ROOT / "src" / "revisit_ad" / "clinical_features.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(
            [row["feature"] for row in rows],
            profile_feature_names(DEFAULT_CLINICAL_FEATURE_PROFILE),
        )
        self.assertEqual(
            [int(row["index"]) for row in rows],
            profile_feature_indices(DEFAULT_CLINICAL_FEATURE_PROFILE, 79),
        )


if __name__ == "__main__":
    unittest.main()
