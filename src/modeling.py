from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


DEFAULT_SAMPLE_PATH = Path("outputs/processed/note_samples.csv")

LEAKAGE_COLUMNS = {
    "gongche",
    "gongche_pitch",
    "duration",
    "target_interval",
    "target_duration",
}

DEFAULT_DROP_COLUMNS = {
    "polyu_id",
    "qupai_clean",
    "line_min_lyric_id",
    "line_max_lyric_id",
}


def load_note_samples(path: str | Path = DEFAULT_SAMPLE_PATH) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"polyu_id": "string"})


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = LEAKAGE_COLUMNS | DEFAULT_DROP_COLUMNS
    return [column for column in df.columns if column not in excluded]


def prepare_target_frame(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    if target_column not in df.columns:
        raise KeyError(f"Missing target column: {target_column}")
    result = df[df[target_column].notna()].copy()
    return result.reset_index(drop=True)


def group_train_valid_test_split(
    df: pd.DataFrame,
    group_column: str = "polyu_id",
    train_size: float = 0.70,
    valid_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if group_column not in df.columns:
        raise KeyError(f"Missing group column: {group_column}")
    total = train_size + valid_size + test_size
    if abs(total - 1.0) > 1e-9:
        raise ValueError("train_size, valid_size, and test_size must sum to 1.0")
    if df[group_column].nunique() < 3:
        raise ValueError("At least three groups are required for train/valid/test split")

    first_split = GroupShuffleSplit(
        n_splits=1,
        train_size=train_size,
        random_state=random_state,
    )
    train_idx, temp_idx = next(first_split.split(df, groups=df[group_column]))
    train = df.iloc[train_idx].copy()
    temp = df.iloc[temp_idx].copy()

    valid_fraction_of_temp = valid_size / (valid_size + test_size)
    second_split = GroupShuffleSplit(
        n_splits=1,
        train_size=valid_fraction_of_temp,
        random_state=random_state,
    )
    valid_idx, test_idx = next(second_split.split(temp, groups=temp[group_column]))
    valid = temp.iloc[valid_idx].copy()
    test = temp.iloc[test_idx].copy()

    _assert_disjoint_groups(train, valid, test, group_column)
    return (
        train.reset_index(drop=True),
        valid.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def _assert_disjoint_groups(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    group_column: str,
) -> None:
    train_groups = set(train[group_column].dropna().astype(str))
    valid_groups = set(valid[group_column].dropna().astype(str))
    test_groups = set(test[group_column].dropna().astype(str))
    if train_groups & valid_groups:
        raise ValueError("Train and valid groups overlap")
    if train_groups & test_groups:
        raise ValueError("Train and test groups overlap")
    if valid_groups & test_groups:
        raise ValueError("Valid and test groups overlap")
