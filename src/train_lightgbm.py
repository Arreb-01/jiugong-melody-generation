from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
from lightgbm import LGBMClassifier
import pandas as pd
from sklearn.pipeline import Pipeline

from src.modeling import (
    LEAKAGE_COLUMNS,
    get_feature_columns,
    group_train_valid_test_split,
    load_note_samples,
    prepare_target_frame,
)
from src.train_baseline import TARGET_COLUMNS, build_preprocessor, evaluate_predictions
from src.train_baseline import _target_labels


def build_lightgbm_classifier(random_state: int, num_classes: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="multiclass",
        num_class=num_classes,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=random_state,
        class_weight="balanced",
        verbosity=-1,
    )


def train_lightgbm_models(
    input_path: str | Path,
    output_dir: str | Path,
    random_state: int = 42,
) -> dict[str, Any]:
    df = load_note_samples(input_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    run_metrics: dict[str, Any] = {
        "input_path": str(input_path),
        "random_state": random_state,
        "leakage_exclusions": sorted(LEAKAGE_COLUMNS),
        "targets": {},
    }
    for target_column in TARGET_COLUMNS:
        run_metrics["targets"][target_column] = _train_target(
            df=df,
            target_column=target_column,
            output_dir=output_path,
            random_state=random_state,
        )

    metrics_path = output_path / "lightgbm_metrics.json"
    metrics_path.write_text(json.dumps(run_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_metrics


def _train_target(
    df: pd.DataFrame,
    target_column: str,
    output_dir: Path,
    random_state: int,
) -> dict[str, Any]:
    target_df = prepare_target_frame(df, target_column)
    train, valid, test = group_train_valid_test_split(target_df, random_state=random_state)
    feature_columns = get_feature_columns(target_df)
    model = build_lightgbm_classifier(
        random_state=random_state,
        num_classes=int(train[target_column].nunique()),
    )
    y_train = _target_labels(train[target_column])
    y_valid = _target_labels(valid[target_column])
    y_test = _target_labels(test[target_column])
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(train, feature_columns)),
            ("model", model),
        ]
    )
    pipeline.fit(train[feature_columns], y_train)

    target_metrics = {
        "feature_columns": feature_columns,
        "splits": {
            "train": _split_summary(train),
            "valid": _split_summary(valid),
            "test": _split_summary(test),
        },
        "models": {
            "lightgbm": {
                "train": evaluate_predictions(
                    y_train,
                    pipeline.predict(train[feature_columns]),
                    train,
                ),
                "valid": evaluate_predictions(
                    y_valid,
                    pipeline.predict(valid[feature_columns]),
                    valid,
                ),
                "test": evaluate_predictions(
                    y_test,
                    pipeline.predict(test[feature_columns]),
                    test,
                ),
            }
        },
    }
    joblib.dump(pipeline, output_dir / f"{target_column}_lightgbm.joblib")
    return target_metrics


def _split_summary(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "row_count": int(len(frame)),
        "song_count": int(frame["polyu_id"].nunique()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM models for melody prediction.")
    parser.add_argument("--input", default="outputs/processed/note_samples.csv")
    parser.add_argument("--output-dir", default="outputs/models")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_lightgbm_models(args.input, args.output_dir, args.random_state)


if __name__ == "__main__":
    main()
