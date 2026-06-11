from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.modeling import (
    LEAKAGE_COLUMNS,
    get_feature_columns,
    group_train_valid_test_split,
    load_note_samples,
    prepare_target_frame,
)


TARGET_COLUMNS = ["target_interval", "target_duration"]


def build_preprocessor(df: pd.DataFrame, feature_columns: list[str]) -> ColumnTransformer:
    numeric_columns = [
        column
        for column in feature_columns
        if is_numeric_dtype(df[column]) and not is_bool_dtype(df[column])
    ]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                        ),
                    ]
                ),
                categorical_columns,
            ),
        ],
        sparse_threshold=0.3,
    )


def build_model_specs(random_state: int) -> list[tuple[str, Any]]:
    return [
        ("dummy", DummyClassifier(strategy="most_frequent")),
        (
            "logreg",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
    ]


def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series, frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "row_count": int(len(frame)),
        "song_count": int(frame["polyu_id"].nunique()),
        "top_classes": _top_classes(y_true),
    }


def train_baselines(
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

    metrics_path = output_path / "baseline_metrics.json"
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
    target_metrics: dict[str, Any] = {
        "feature_columns": feature_columns,
        "splits": {
            "train": _split_summary(train),
            "valid": _split_summary(valid),
            "test": _split_summary(test),
        },
        "models": {},
    }

    for model_name, estimator in build_model_specs(random_state):
        y_train = _target_labels(train[target_column])
        y_valid = _target_labels(valid[target_column])
        y_test = _target_labels(test[target_column])
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(train, feature_columns)),
                ("model", estimator),
            ]
        )
        pipeline.fit(train[feature_columns], y_train)
        model_metrics = {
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
        target_metrics["models"][model_name] = model_metrics

        if model_name == "logreg":
            joblib.dump(pipeline, output_dir / f"{target_column}_logreg.joblib")

    return target_metrics


def _split_summary(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "row_count": int(len(frame)),
        "song_count": int(frame["polyu_id"].nunique()),
    }


def _top_classes(y_true: pd.Series, limit: int = 10) -> list[dict[str, Any]]:
    counts = y_true.value_counts(dropna=False).head(limit)
    return [{"class": _json_value(index), "count": int(value)} for index, value in counts.items()]


def _target_labels(values: pd.Series) -> pd.Series:
    return values.map(lambda value: str(_json_value(value)))


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sklearn baseline models for melody prediction.")
    parser.add_argument("--input", default="outputs/processed/note_samples.csv")
    parser.add_argument("--output-dir", default="outputs/models")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_baselines(args.input, args.output_dir, args.random_state)


if __name__ == "__main__":
    main()
