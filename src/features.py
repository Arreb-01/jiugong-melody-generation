from __future__ import annotations

from pathlib import Path

import pandas as pd


SONG_ID_COLUMNS = ["polyu_id"]
NOTE_SORT_COLUMNS = ["polyu_id", "line_id", "lyric_id", "gongche_id"]


def read_csv_utf8(path: str | Path, *, id_columns: list[str] | None = None) -> pd.DataFrame:
    dtype = {column: "string" for column in id_columns or []}
    return pd.read_csv(path, encoding="utf-8", dtype=dtype)


def select_top_qupai_subset(
    notes: pd.DataFrame,
    songs: pd.DataFrame,
    *,
    top_n: int = 10,
    min_songs: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    counts = songs["qupai_brackets_removed"].value_counts(dropna=False)
    selected_qupai = counts[counts >= min_songs].head(top_n).index.tolist()
    selected_songs = songs[songs["qupai_brackets_removed"].isin(selected_qupai)].copy()
    selected_ids = set(selected_songs["polyu_id"].astype(str))
    selected_notes = notes[notes["polyu_id"].astype(str).isin(selected_ids)].copy()
    return selected_notes, selected_songs, [str(item) for item in selected_qupai]


def build_note_samples(
    notes: pd.DataFrame,
    songs: pd.DataFrame,
    beats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    notes = notes.copy()
    songs = songs.copy()

    for frame in (notes, songs):
        frame["polyu_id"] = frame["polyu_id"].astype(str)

    numeric_columns = [
        "line_id",
        "lyric_id",
        "gongche_id",
        "gongche_pitch",
        "duration",
        "beat_id",
        "lyric_modern_tone",
    ]
    for column in numeric_columns:
        if column in notes.columns:
            notes[column] = pd.to_numeric(notes[column], errors="coerce")

    samples = notes.sort_values(NOTE_SORT_COLUMNS).reset_index(drop=True)
    song_columns = [
        column
        for column in [
            "polyu_id",
            "qupai",
            "qupai_brackets_removed",
            "source",
            "volume_region",
            "volume_mode",
        ]
        if column in songs.columns
    ]
    samples = samples.merge(
        songs[song_columns],
        on="polyu_id",
        how="left",
    )
    if "qupai_brackets_removed" in samples.columns:
        samples = samples.rename(columns={"qupai_brackets_removed": "qupai_clean"})
        if "qupai" in samples.columns:
            samples["qupai"] = samples["qupai_clean"].fillna(samples["qupai"])
        else:
            samples["qupai"] = samples["qupai_clean"]

    if beats is not None:
        samples = _merge_beat_features(samples, beats)

    group_key = "polyu_id"
    samples["prev_pitch"] = samples.groupby(group_key)["gongche_pitch"].shift(1)
    samples["prev_duration"] = samples.groupby(group_key)["duration"].shift(1)
    samples["target_interval"] = samples["gongche_pitch"] - samples["prev_pitch"]
    samples["prev_interval"] = samples.groupby(group_key)["target_interval"].shift(1)
    samples["target_duration"] = samples["duration"]

    line_group = ["polyu_id", "line_id"]
    samples["line_min_lyric_id"] = samples.groupby(line_group)["lyric_id"].transform("min")
    samples["line_max_lyric_id"] = samples.groupby(line_group)["lyric_id"].transform("max")
    samples["line_length"] = samples["line_max_lyric_id"] - samples["line_min_lyric_id"] + 1
    samples["position_in_line"] = samples["lyric_id"] - samples["line_min_lyric_id"]
    denominator = (samples["line_length"] - 1).replace(0, pd.NA)
    samples["position_ratio"] = (samples["position_in_line"] / denominator).fillna(0.0)
    samples["is_line_start"] = samples["lyric_id"].eq(samples["line_min_lyric_id"])
    samples["is_line_end"] = samples["lyric_id"].eq(samples["line_max_lyric_id"])

    samples["lyric_is_entering"] = samples["lyric_is_entering"].astype(bool)

    ordered_columns = [
        "polyu_id",
        "line_id",
        "lyric_id",
        "gongche_id",
        "lyric",
        "lyric_modern_tone",
        "lyric_is_entering",
        "gongche",
        "gongche_pitch",
        "duration",
        "beat_id",
        "qupai",
        "volume_region",
        "volume_mode",
        "source",
        "prev_pitch",
        "prev_interval",
        "prev_duration",
        "position_in_line",
        "position_ratio",
        "line_length",
        "is_line_start",
        "is_line_end",
        "target_interval",
        "target_duration",
    ]
    beat_columns = [
        "beat_note_count",
        "is_rubato",
        "beat_tone_yiyang",
        "beat_type",
        "beat_label",
    ]
    existing_columns = [column for column in ordered_columns + beat_columns if column in samples.columns]
    remaining_columns = [column for column in samples.columns if column not in existing_columns]
    return samples[existing_columns + remaining_columns]


def _merge_beat_features(samples: pd.DataFrame, beats: pd.DataFrame) -> pd.DataFrame:
    beats = beats.copy()
    beats["polyu_id"] = beats["polyu_id"].astype(str)
    for column in ["beat_id", "note_count", "tone_yiyang"]:
        if column in beats.columns:
            beats[column] = pd.to_numeric(beats[column], errors="coerce")

    beat_features = beats.rename(
        columns={
            "note_count": "beat_note_count",
            "tone_yiyang": "beat_tone_yiyang",
            "type": "beat_type",
            "label": "beat_label",
        }
    )[
        [
            "polyu_id",
            "beat_id",
            "beat_note_count",
            "is_rubato",
            "beat_tone_yiyang",
            "beat_type",
            "beat_label",
        ]
    ]
    return samples.merge(beat_features, on=["polyu_id", "beat_id"], how="left")
