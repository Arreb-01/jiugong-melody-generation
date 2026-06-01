import unittest

import pandas as pd

from src.features import build_note_samples, select_top_qupai_subset


class FeatureEngineeringTests(unittest.TestCase):
    def test_build_note_samples_adds_context_and_targets(self):
        notes = pd.DataFrame(
            [
                {
                    "polyu_id": "1.1",
                    "line_id": 1,
                    "lyric_id": 2,
                    "lyric": "好",
                    "lyric_modern_tone": 3,
                    "lyric_is_entering": False,
                    "gongche_id": 1,
                    "gongche_pitch": 7.0,
                    "duration": 0.5,
                    "beat_id": 1,
                },
                {
                    "polyu_id": "1.1",
                    "line_id": 1,
                    "lyric_id": 1,
                    "lyric": "春",
                    "lyric_modern_tone": 1,
                    "lyric_is_entering": False,
                    "gongche_id": 1,
                    "gongche_pitch": 5.0,
                    "duration": 0.25,
                    "beat_id": 1,
                },
                {
                    "polyu_id": "1.1",
                    "line_id": 1,
                    "lyric_id": 3,
                    "lyric": "日",
                    "lyric_modern_tone": 4,
                    "lyric_is_entering": True,
                    "gongche_id": 1,
                    "gongche_pitch": 6.0,
                    "duration": 0.25,
                    "beat_id": 2,
                },
            ]
        )
        songs = pd.DataFrame(
            [
                {
                    "polyu_id": "1.1",
                    "qupai_brackets_removed": "煞尾",
                    "volume_region": "北詞",
                    "volume_mode": "仙呂宮",
                    "source": "測試",
                }
            ]
        )

        result = build_note_samples(notes, songs)

        self.assertEqual(result["lyric"].tolist(), ["春", "好", "日"])
        self.assertTrue(pd.isna(result.loc[0, "prev_pitch"]))
        self.assertEqual(result.loc[1, "prev_pitch"], 5.0)
        self.assertEqual(result.loc[2, "prev_interval"], 2.0)
        self.assertEqual(result.loc[1, "target_interval"], 2.0)
        self.assertEqual(result.loc[2, "target_interval"], -1.0)
        self.assertEqual(result.loc[0, "position_in_line"], 0)
        self.assertAlmostEqual(result.loc[1, "position_ratio"], 0.5)
        self.assertTrue(result.loc[0, "is_line_start"])
        self.assertTrue(result.loc[2, "is_line_end"])
        self.assertEqual(result.loc[1, "target_duration"], 0.5)
        self.assertEqual(result.loc[0, "qupai"], "煞尾")

    def test_select_top_qupai_subset_keeps_minimum_song_count(self):
        songs = pd.DataFrame(
            {
                "polyu_id": ["1", "2", "3", "4", "5", "6"],
                "qupai_brackets_removed": ["A", "A", "A", "B", "B", "C"],
            }
        )
        notes = pd.DataFrame({"polyu_id": ["1", "2", "3", "4", "5", "6"]})

        selected_notes, selected_songs, selected_qupai = select_top_qupai_subset(
            notes, songs, top_n=2, min_songs=2
        )

        self.assertEqual(selected_qupai, ["A", "B"])
        self.assertEqual(selected_songs["polyu_id"].tolist(), ["1", "2", "3", "4", "5"])
        self.assertEqual(selected_notes["polyu_id"].tolist(), ["1", "2", "3", "4", "5"])


if __name__ == "__main__":
    unittest.main()
