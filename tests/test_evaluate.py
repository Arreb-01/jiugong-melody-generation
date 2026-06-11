import csv
import tempfile
import unittest
from pathlib import Path

from src.evaluate import (
    compute_distribution_metrics,
    generated_note_rows,
    jensen_shannon_divergence,
    pitch_tolerance_accuracy,
    smoothness_metrics,
)


class EvaluationTests(unittest.TestCase):
    def test_jensen_shannon_divergence_is_zero_for_matching_distributions(self):
        result = jensen_shannon_divergence([0.0, 2.0, 2.0], [0.0, 2.0, 2.0], [0.0, 2.0, 4.0])

        self.assertAlmostEqual(result, 0.0)

    def test_pitch_tolerance_accuracy_counts_values_near_reference_set(self):
        result = pitch_tolerance_accuracy([0.0, 2.0, 5.0], [0.0, 3.0, 9.0], tolerance=1.0)

        self.assertAlmostEqual(result, 2 / 3)

    def test_smoothness_metrics_reports_large_leap_rate_and_pitch_range(self):
        rows = [
            {"pitch": 0.0, "interval": 0.0, "duration": 0.25},
            {"pitch": 2.0, "interval": 2.0, "duration": 0.25},
            {"pitch": 7.0, "interval": 5.0, "duration": 0.5},
        ]

        result = smoothness_metrics(rows, large_leap_threshold=4.0)

        self.assertAlmostEqual(result["avg_abs_interval"], 7 / 3)
        self.assertAlmostEqual(result["large_leap_rate"], 1 / 3)
        self.assertAlmostEqual(result["pitch_range"], 7.0)

    def test_generated_note_rows_skips_rests_and_converts_numbers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample_model.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["lyric", "is_rest", "pitch", "interval", "duration", "qupai", "strategy"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "lyric": "春",
                        "is_rest": "False",
                        "pitch": "2.0",
                        "interval": "0.0",
                        "duration": "0.25",
                        "qupai": "煞尾",
                        "strategy": "model:lightgbm",
                    }
                )
                writer.writerow(
                    {
                        "lyric": "。",
                        "is_rest": "True",
                        "pitch": "",
                        "interval": "",
                        "duration": "0.5",
                        "qupai": "煞尾",
                        "strategy": "model:lightgbm",
                    }
                )

            rows = generated_note_rows(path)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["pitch"], 2.0)
        self.assertEqual(rows[0]["strategy"], "model:lightgbm")

    def test_compute_distribution_metrics_rejects_empty_generated_notes(self):
        with self.assertRaises(ValueError):
            compute_distribution_metrics(
                real_rows=[{"gongche_pitch": 0.0, "target_interval": 0.0, "target_duration": 0.25}],
                generated_rows=[],
            )


if __name__ == "__main__":
    unittest.main()
