from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd

from src.features import build_note_samples, read_csv_utf8, select_top_qupai_subset


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "JiuGongDataSet"
OUTPUT_DIR = ROOT / "outputs"
PROCESSED_DIR = OUTPUT_DIR / "processed"
FIGURES_DIR = OUTPUT_DIR / "figures"


def load_raw_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    songs = read_csv_utf8(data_dir / "FINAL_SONGS.csv", id_columns=["polyu_id"])
    notes = read_csv_utf8(data_dir / "FINAL_NOTES.csv", id_columns=["polyu_id"])
    beats = read_csv_utf8(data_dir / "FINAL_BEATS.csv", id_columns=["polyu_id"])
    return songs, notes, beats


def build_dataset_summary(
    songs: pd.DataFrame,
    notes: pd.DataFrame,
    beats: pd.DataFrame,
    selected_qupai: list[str],
    selected_songs: pd.DataFrame,
    selected_notes: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        ("songs_rows", len(songs)),
        ("notes_rows", len(notes)),
        ("beats_rows", len(beats)),
        ("unique_songs", songs["polyu_id"].nunique()),
        ("unique_qupai", songs["qupai_brackets_removed"].nunique()),
        ("unique_volume_mode", songs["volume_mode"].nunique()),
        ("selected_qupai_count", len(selected_qupai)),
        ("selected_songs_rows", len(selected_songs)),
        ("selected_notes_rows", len(selected_notes)),
        ("missing_note_pitch", notes["gongche_pitch"].isna().sum()),
        ("missing_note_duration", notes["duration"].isna().sum()),
        ("missing_note_lyric", notes["lyric"].isna().sum()),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def write_statistics_tables(
    songs: pd.DataFrame,
    notes: pd.DataFrame,
    selected_qupai: list[str],
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    songs["qupai_brackets_removed"].value_counts().rename_axis("qupai").reset_index(
        name="song_count"
    ).to_csv(processed_dir / "top_qupai.csv", index=False, encoding="utf-8-sig")

    songs["volume_region"].value_counts(dropna=False).rename_axis("volume_region").reset_index(
        name="song_count"
    ).to_csv(processed_dir / "volume_region_counts.csv", index=False, encoding="utf-8-sig")

    notes["lyric_modern_tone"].value_counts(dropna=False).sort_index().rename_axis(
        "lyric_modern_tone"
    ).reset_index(name="note_count").to_csv(
        processed_dir / "tone_counts.csv", index=False, encoding="utf-8-sig"
    )

    pd.DataFrame({"selected_qupai": selected_qupai}).to_csv(
        processed_dir / "selected_qupai.csv", index=False, encoding="utf-8-sig"
    )


def write_figures(
    songs: pd.DataFrame,
    notes: pd.DataFrame,
    samples: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    _write_bar_svg(
        songs["qupai_brackets_removed"].value_counts().head(15),
        "Top 15 Qupai by Song Count",
        "Qupai",
        "Song Count",
        figures_dir / "top_qupai.svg",
        rotate=45,
    )
    _write_bar_svg(
        songs["volume_region"].value_counts(),
        "Volume Region Distribution",
        "Region",
        "Song Count",
        figures_dir / "volume_region_distribution.svg",
    )
    _write_bar_svg(
        notes["lyric_modern_tone"].value_counts().sort_index(),
        "Modern Tone Distribution",
        "Tone",
        "Note Count",
        figures_dir / "tone_distribution.svg",
    )

    _write_histogram_svg(
        samples["gongche_pitch"].dropna(),
        "Gongche Pitch Distribution in Selected Subset",
        "Gongche Pitch",
        "Note Count",
        figures_dir / "pitch_distribution.svg",
        bins=22,
    )

    duration_counts = samples["duration"].value_counts().sort_index()
    _write_bar_svg(
        duration_counts.head(12),
        "Duration Distribution in Selected Subset",
        "Duration",
        "Note Count",
        figures_dir / "duration_distribution.svg",
        rotate=45,
    )


def _write_bar_svg(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    *,
    rotate: int = 0,
) -> None:
    width, height = 900, 520
    margin_left, margin_right, margin_top, margin_bottom = 90, 35, 65, 130
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    labels = [str(item) for item in series.index]
    values = [float(value) for value in series.values]
    max_value = max(values) if values else 1.0
    bar_gap = 8
    bar_width = max(8, (plot_width - bar_gap * max(len(values) - 1, 0)) / max(len(values), 1))

    elements = _svg_header(width, height, title, xlabel, ylabel, margin_left, margin_top, plot_height)
    for index, (label, value) in enumerate(zip(labels, values)):
        bar_height = 0 if max_value == 0 else (value / max_value) * plot_height
        x = margin_left + index * (bar_width + bar_gap)
        y = margin_top + plot_height - bar_height
        elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="#3A6EA5"/>'
        )
        text_x = x + bar_width / 2
        label_text = html.escape(label)
        if rotate:
            elements.append(
                f'<text x="{text_x:.1f}" y="{height - 105}" font-size="13" text-anchor="end" '
                f'transform="rotate(-45 {text_x:.1f} {height - 105})">{label_text}</text>'
            )
        else:
            elements.append(
                f'<text x="{text_x:.1f}" y="{height - 95}" font-size="14" text-anchor="middle">{label_text}</text>'
            )
    elements.extend(_svg_footer())
    output_path.write_text("\n".join(elements), encoding="utf-8")


def _write_histogram_svg(
    values: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    *,
    bins: int,
) -> None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        _write_bar_svg(pd.Series(dtype=float), title, xlabel, ylabel, output_path)
        return
    min_value = float(numeric.min())
    max_value = float(numeric.max())
    if min_value == max_value:
        counts = pd.Series({str(min_value): len(numeric)})
    else:
        cut = pd.cut(numeric, bins=bins)
        counts = cut.value_counts().sort_index()
        counts.index = [f"{interval.left:.1f}~{interval.right:.1f}" for interval in counts.index]
    _write_bar_svg(counts, title, xlabel, ylabel, output_path, rotate=45)


def _svg_header(
    width: int,
    height: int,
    title: str,
    xlabel: str,
    ylabel: str,
    margin_left: int,
    margin_top: int,
    plot_height: int,
) -> list[str]:
    axis_bottom = margin_top + plot_height
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="34" font-size="22" text-anchor="middle" font-family="Arial, Microsoft YaHei, SimHei">{html.escape(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{axis_bottom}" stroke="#333" stroke-width="1"/>',
        f'<line x1="{margin_left}" y1="{axis_bottom}" x2="{width - 35}" y2="{axis_bottom}" stroke="#333" stroke-width="1"/>',
        f'<text x="{width / 2}" y="{height - 20}" font-size="15" text-anchor="middle" font-family="Arial, Microsoft YaHei, SimHei">{html.escape(xlabel)}</text>',
        f'<text x="20" y="{margin_top + plot_height / 2}" font-size="15" text-anchor="middle" transform="rotate(-90 20 {margin_top + plot_height / 2})" font-family="Arial, Microsoft YaHei, SimHei">{html.escape(ylabel)}</text>',
    ]


def _svg_footer() -> list[str]:
    return ["</svg>"]


def save_samples(samples: pd.DataFrame, processed_dir: Path = PROCESSED_DIR) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = processed_dir / "note_samples.parquet"
    csv_path = processed_dir / "note_samples.csv"
    try:
        samples.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception:
        samples.to_csv(csv_path, index=False, encoding="utf-8-sig")
        return csv_path


def write_handoff(
    summary: pd.DataFrame,
    selected_qupai: list[str],
    sample_path: Path,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    summary_markdown = _summary_to_markdown(summary)
    content = [
        "# 组员 A 交接说明",
        "",
        "## 已完成",
        "- 读取 `FINAL_SONGS.csv`, `FINAL_NOTES.csv`, `FINAL_BEATS.csv`。",
        "- 按高频曲牌筛选实验子集。",
        "- 构建音符级训练样本，包含歌词、曲牌、宫调、南北词、前序旋律上下文、句内位置和目标变量。",
        "- 输出数据统计表和基础可视化图。",
        "",
        "## 给组员 B 的入口",
        f"- 训练样本：`{sample_path.as_posix()}`",
        "- 目标列：`target_interval`, `target_duration`。",
        "- 推荐先训练音程分类模型，再训练时值分类/回归模型。",
        "- 划分训练/验证/测试集时应按 `polyu_id` 分组，避免同一曲目的音符同时出现在训练集和测试集。",
        "",
        "## 当前实验子集曲牌",
        ", ".join(selected_qupai),
        "",
        "## 数据摘要",
        summary_markdown,
        "",
    ]
    (processed_dir / "a_handoff.md").write_text("\n".join(content), encoding="utf-8")


def _summary_to_markdown(summary: pd.DataFrame) -> str:
    lines = ["| metric | value |", "| --- | --- |"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.metric} | {row.value} |")
    return "\n".join(lines)


def run(top_n: int = 10, min_songs: int = 20) -> None:
    songs, notes, beats = load_raw_data()
    selected_notes, selected_songs, selected_qupai = select_top_qupai_subset(
        notes, songs, top_n=top_n, min_songs=min_songs
    )
    samples = build_note_samples(selected_notes, selected_songs, beats)
    summary = build_dataset_summary(
        songs, notes, beats, selected_qupai, selected_songs, selected_notes
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(PROCESSED_DIR / "dataset_summary.csv", index=False, encoding="utf-8-sig")
    write_statistics_tables(songs, notes, selected_qupai)
    sample_path = save_samples(samples)
    write_figures(songs, notes, samples)
    write_handoff(summary, selected_qupai, sample_path)

    metadata = {
        "top_n": top_n,
        "min_songs": min_songs,
        "selected_qupai": selected_qupai,
        "sample_path": str(sample_path),
        "sample_rows": int(len(samples)),
        "sample_columns": list(samples.columns),
    }
    (PROCESSED_DIR / "a_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Jiugong dataset features for model training.")
    parser.add_argument("--top-n", type=int, default=10, help="Number of high-frequency qupai to keep.")
    parser.add_argument(
        "--min-songs",
        type=int,
        default=20,
        help="Minimum song count required for a qupai to be selected.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(top_n=args.top_n, min_songs=args.min_songs)
