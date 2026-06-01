import unittest

import pandas as pd

from src.modeling import (
    LEAKAGE_COLUMNS,
    get_feature_columns,
    group_train_valid_test_split,
    prepare_target_frame,
)


class ModelingUtilitiesTests(unittest.TestCase):
    def _sample_frame(self) -> pd.DataFrame:
        rows = []
        for song_idx in range(20):
            polyu_id = f"{song_idx}.1"
            for note_idx in range(5):
                rows.append(
                    {
                        "polyu_id": polyu_id,
                        "line_id": note_idx // 2 + 1,
                        "lyric_id": note_idx + 1,
                        "gongche_id": 1,
                        "lyric": "春",
                        "lyric_modern_tone": note_idx % 4 + 1,
                        "lyric_is_entering": note_idx == 0,
                        "gongche": "上",
                        "gongche_pitch": float(note_idx),
                        "duration": 0.25,
                        "prev_pitch": None if note_idx == 0 else float(note_idx - 1),
                        "prev_interval": None if note_idx < 2 else 1.0,
                        "prev_duration": None if note_idx == 0 else 0.25,
                        "target_interval": None if note_idx == 0 else 1.0,
                        "target_duration": 0.25,
                        "qupai": "煞尾" if song_idx % 2 == 0 else "尾聲",
                        "qupai_clean": "煞尾" if song_idx % 2 == 0 else "尾聲",
                        "line_min_lyric_id": 1,
                        "line_max_lyric_id": 5,
                    }
                )
        return pd.DataFrame(rows)

    def test_feature_columns_exclude_leakage_and_metadata(self):
        df = self._sample_frame()

        features = get_feature_columns(df)

        for column in [
            "gongche",
            "gongche_pitch",
            "duration",
            "target_interval",
            "target_duration",
            "qupai_clean",
            "line_min_lyric_id",
            "line_max_lyric_id",
        ]:
            self.assertNotIn(column, features)
        self.assertIn("lyric", features)
        self.assertIn("prev_pitch", features)

    def test_leakage_columns_include_current_note_answers(self):
        self.assertIn("gongche", LEAKAGE_COLUMNS)
        self.assertIn("gongche_pitch", LEAKAGE_COLUMNS)
        self.assertIn("duration", LEAKAGE_COLUMNS)
        self.assertIn("target_interval", LEAKAGE_COLUMNS)
        self.assertIn("target_duration", LEAKAGE_COLUMNS)

    def test_prepare_target_frame_drops_missing_interval_only(self):
        df = self._sample_frame()

        interval_df = prepare_target_frame(df, "target_interval")
        duration_df = prepare_target_frame(df, "target_duration")

        self.assertEqual(len(interval_df), 80)
        self.assertFalse(interval_df["target_interval"].isna().any())
        self.assertEqual(len(duration_df), len(df))

    def test_group_split_has_disjoint_groups_and_expected_ratios(self):
        df = prepare_target_frame(self._sample_frame(), "target_interval")

        train, valid, test = group_train_valid_test_split(df, random_state=7)

        train_groups = set(train["polyu_id"])
        valid_groups = set(valid["polyu_id"])
        test_groups = set(test["polyu_id"])
        self.assertFalse(train_groups & valid_groups)
        self.assertFalse(train_groups & test_groups)
        self.assertFalse(valid_groups & test_groups)

        total_groups = df["polyu_id"].nunique()
        self.assertAlmostEqual(len(train_groups) / total_groups, 0.70, delta=0.20)
        self.assertAlmostEqual(len(valid_groups) / total_groups, 0.15, delta=0.15)
        self.assertAlmostEqual(len(test_groups) / total_groups, 0.15, delta=0.15)


if __name__ == "__main__":
    unittest.main()
