import unittest

import pandas as pd

from src.train_baseline import build_model_specs, build_preprocessor, evaluate_predictions
from src.evaluate_models import metric_rows
from src.train_lightgbm import build_lightgbm_classifier


class TrainingScriptTests(unittest.TestCase):
    def test_baseline_model_specs_include_dummy_and_logreg(self):
        specs = build_model_specs(random_state=42)

        self.assertEqual([name for name, _ in specs], ["dummy", "logreg"])

    def test_preprocessor_handles_numeric_and_categorical_features(self):
        df = pd.DataFrame(
            {
                "lyric": ["春", None, "日"],
                "prev_pitch": [1.0, None, 3.0],
                "is_line_start": [True, False, False],
            }
        )

        preprocessor = build_preprocessor(df, ["lyric", "prev_pitch", "is_line_start"])
        transformed = preprocessor.fit_transform(df)

        self.assertEqual(transformed.shape[0], 3)

    def test_evaluate_predictions_reports_required_metrics(self):
        metrics = evaluate_predictions(
            y_true=pd.Series([1, 1, 2, 2]),
            y_pred=pd.Series([1, 2, 2, 2]),
            frame=pd.DataFrame({"polyu_id": ["a", "a", "b", "b"]}),
        )

        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("weighted_f1", metrics)
        self.assertEqual(metrics["row_count"], 4)
        self.assertEqual(metrics["song_count"], 2)

    def test_lightgbm_builder_uses_requested_random_state(self):
        model = build_lightgbm_classifier(random_state=7, num_classes=3)

        self.assertEqual(model.random_state, 7)
        self.assertEqual(model.objective, "multiclass")

    def test_metric_rows_flattens_nested_metric_payload(self):
        payload = {
            "targets": {
                "target_interval": {
                    "models": {
                        "dummy": {
                            "valid": {
                                "accuracy": 0.5,
                                "macro_f1": 0.2,
                                "weighted_f1": 0.4,
                                "row_count": 10,
                                "song_count": 2,
                            }
                        }
                    }
                }
            }
        }

        rows = metric_rows("baseline_metrics.json", payload)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["target"], "target_interval")
        self.assertEqual(rows[0]["model"], "dummy")
        self.assertEqual(rows[0]["split"], "valid")


if __name__ == "__main__":
    unittest.main()
