from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SAMPLE_PATH = Path("outputs/processed/note_samples.csv")
DEFAULT_GENERATED_DIR = Path("outputs/generated/eval_samples")
DEFAULT_OUTPUT_PATH = Path("outputs/evaluation_metrics.csv")
DEFAULT_FIGURE_PATH = Path("outputs/figures/evaluation_comparison.png")

METRIC_ORDER = [
    "pitch_exact_accuracy",
    "pitch_tolerance_1",
    "pitch_tolerance_2",
    "pitch_js_divergence",
    "interval_js_divergence",
    "duration_js_divergence",
    "style_similarity",
    "avg_abs_interval",
    "large_leap_rate",
    "pitch_range",
    "note_count",
]


def jensen_shannon_divergence(
    real_values: Iterable[float],
    generated_values: Iterable[float],
    bins: Iterable[float] | None = None,
) -> float:
    real = [float(value) for value in real_values]
    generated = [float(value) for value in generated_values]
    labels = list(bins) if bins is not None else sorted(set(real) | set(generated))
    if not labels:
        raise ValueError("At least one value is required to compute JS divergence")

    p = _probabilities(real, labels)
    q = _probabilities(generated, labels)
    midpoint = [(left + right) / 2.0 for left, right in zip(p, q)]
    return 0.5 * _kl_divergence(p, midpoint) + 0.5 * _kl_divergence(q, midpoint)


def pitch_tolerance_accuracy(
    reference_pitches: Iterable[float],
    generated_pitches: Iterable[float],
    *,
    tolerance: float,
) -> float:
    reference = [float(value) for value in reference_pitches]
    generated = [float(value) for value in generated_pitches]
    if not generated:
        raise ValueError("Generated pitch list is empty")
    if not reference:
        return 0.0
    correct = 0
    for pitch in generated:
        if min(abs(pitch - reference_pitch) for reference_pitch in reference) <= tolerance:
            correct += 1
    return correct / len(generated)


def smoothness_metrics(
    generated_rows: list[dict[str, Any]],
    *,
    large_leap_threshold: float = 4.0,
) -> dict[str, float]:
    intervals = [_as_float(row.get("interval")) for row in generated_rows]
    intervals = [value for value in intervals if value is not None]
    pitches = [_as_float(row.get("pitch")) for row in generated_rows]
    pitches = [value for value in pitches if value is not None]
    if not intervals:
        raise ValueError("Generated interval list is empty")
    if not pitches:
        raise ValueError("Generated pitch list is empty")
    return {
        "avg_abs_interval": sum(abs(value) for value in intervals) / len(intervals),
        "large_leap_rate": sum(1 for value in intervals if abs(value) > large_leap_threshold) / len(intervals),
        "pitch_range": max(pitches) - min(pitches),
    }


def generated_note_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if _is_truthy(row.get("is_rest")):
                continue
            pitch = _as_float(row.get("pitch"))
            if pitch is None:
                continue
            rows.append(
                {
                    **row,
                    "pitch": pitch,
                    "interval": _as_float(row.get("interval")),
                    "duration": _as_float(row.get("duration")),
                    "qupai": row.get("qupai") or "",
                    "strategy": row.get("strategy") or _strategy_from_path(path),
                }
            )
    return rows


def compute_distribution_metrics(
    real_rows: list[dict[str, Any]],
    generated_rows: list[dict[str, Any]],
) -> dict[str, float]:
    if not generated_rows:
        raise ValueError("Generated notes are empty")
    if not real_rows:
        raise ValueError("Reference notes are empty")

    real_pitches = _numeric_values(real_rows, "gongche_pitch")
    real_intervals = _numeric_values(real_rows, "target_interval")
    real_durations = _numeric_values(real_rows, "target_duration", fallback_key="duration")
    generated_pitches = _numeric_values(generated_rows, "pitch")
    generated_intervals = _numeric_values(generated_rows, "interval")
    generated_durations = _numeric_values(generated_rows, "duration")

    pitch_js = jensen_shannon_divergence(real_pitches, generated_pitches)
    interval_js = jensen_shannon_divergence(real_intervals, generated_intervals)
    duration_js = jensen_shannon_divergence(real_durations, generated_durations)
    smoothness = smoothness_metrics(generated_rows)
    style_similarity = 1.0 - min(1.0, (pitch_js + interval_js + duration_js) / 3.0)

    return {
        "pitch_exact_accuracy": pitch_tolerance_accuracy(real_pitches, generated_pitches, tolerance=0.0),
        "pitch_tolerance_1": pitch_tolerance_accuracy(real_pitches, generated_pitches, tolerance=1.0),
        "pitch_tolerance_2": pitch_tolerance_accuracy(real_pitches, generated_pitches, tolerance=2.0),
        "pitch_js_divergence": pitch_js,
        "interval_js_divergence": interval_js,
        "duration_js_divergence": duration_js,
        "style_similarity": style_similarity,
        **smoothness,
        "note_count": float(len(generated_rows)),
    }


def load_reference_rows(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    by_qupai: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            qupai = row.get("qupai") or row.get("qupai_clean") or ""
            by_qupai[qupai].append(row)
            by_qupai[""].append(row)
    return dict(by_qupai)


def evaluate_generated_directory(
    *,
    samples_path: str | Path,
    generated_dir: str | Path,
) -> list[dict[str, Any]]:
    reference_by_qupai = load_reference_rows(samples_path)
    csv_paths = sorted(Path(generated_dir).glob("**/*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No generated CSV files found under {generated_dir}")

    rows: list[dict[str, Any]] = []
    for csv_path in csv_paths:
        generated_rows = generated_note_rows(csv_path)
        if not generated_rows:
            continue
        qupai = str(generated_rows[0].get("qupai") or "")
        strategy = str(generated_rows[0].get("strategy") or _strategy_from_path(csv_path))
        reference_rows = reference_by_qupai.get(qupai) or reference_by_qupai.get("", [])
        metrics = compute_distribution_metrics(reference_rows, generated_rows)
        for metric_name in METRIC_ORDER:
            rows.append(
                {
                    "sample_id": _sample_id_from_path(csv_path),
                    "strategy": strategy,
                    "qupai": qupai,
                    "metric": metric_name,
                    "value": metrics[metric_name],
                    "note_count": int(metrics["note_count"]),
                    "source_csv": str(csv_path),
                }
            )
    if not rows:
        raise ValueError(f"No usable generated note rows found under {generated_dir}")
    return rows


def write_metric_rows(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "strategy", "qupai", "metric", "value", "note_count", "source_csv"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_evaluation_figure(rows: list[dict[str, Any]], output_path: str | Path) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    summary = _average_metrics_by_strategy(rows)
    if not summary:
        return None

    strategies = sorted(summary)
    metrics = ["style_similarity", "pitch_js_divergence", "interval_js_divergence", "duration_js_divergence"]
    x_positions = list(range(len(metrics)))
    width = 0.35 if len(strategies) > 1 else 0.5

    fig, ax = plt.subplots(figsize=(9, 5))
    for index, strategy in enumerate(strategies):
        offset = (index - (len(strategies) - 1) / 2) * width
        values = [summary[strategy].get(metric, 0.0) for metric in metrics]
        ax.bar([x + offset for x in x_positions], values, width=width, label=strategy)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(["Style sim.", "Pitch JS", "Interval JS", "Duration JS"])
    ax.set_ylabel("Average score")
    ax.set_title("Objective style evaluation by generation strategy")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _average_metrics_by_strategy(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        metric = str(row["metric"])
        if metric == "note_count":
            continue
        buckets[str(row["strategy"])][metric].append(float(row["value"]))
    return {
        strategy: {metric: sum(values) / len(values) for metric, values in metrics.items()}
        for strategy, metrics in buckets.items()
    }


def _probabilities(values: list[float], labels: list[float]) -> list[float]:
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return [0.0 for _ in labels]
    return [counts.get(label, 0) / total for label in labels]


def _kl_divergence(left: list[float], right: list[float]) -> float:
    total = 0.0
    for left_value, right_value in zip(left, right):
        if left_value == 0:
            continue
        if right_value == 0:
            continue
        total += left_value * math.log2(left_value / right_value)
    return total


def _numeric_values(
    rows: list[dict[str, Any]],
    key: str,
    *,
    fallback_key: str | None = None,
) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _as_float(row.get(key))
        if value is None and fallback_key is not None:
            value = _as_float(row.get(fallback_key))
        if value is not None:
            values.append(value)
    if not values:
        raise ValueError(f"No numeric values found for {key}")
    return values


def _sample_id_from_path(path: str | Path) -> str:
    stem = Path(path).stem
    for suffix in ["_stats", "_model", "_auto", "_lightgbm"]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _strategy_from_path(path: str | Path) -> str:
    stem = Path(path).stem.lower()
    if "model" in stem or "lightgbm" in stem:
        return "model:lightgbm"
    if "stats" in stem or "baseline" in stem:
        return "conditional_stats"
    return "unknown"


def _as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "是"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated Jiugong-style melodies.")
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLE_PATH), help="Prepared note sample CSV.")
    parser.add_argument("--generated-dir", default=str(DEFAULT_GENERATED_DIR), help="Directory containing generated CSVs.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Metric CSV output path.")
    parser.add_argument("--figure-output", default=str(DEFAULT_FIGURE_PATH), help="Optional comparison figure output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = evaluate_generated_directory(samples_path=args.samples, generated_dir=args.generated_dir)
    output_path = write_metric_rows(rows, args.output)
    figure_path = write_evaluation_figure(rows, args.figure_output)
    print(f"Wrote {len(rows)} metric rows to {output_path}")
    if figure_path is not None:
        print(f"Wrote comparison figure to {figure_path}")
    else:
        print("matplotlib is not available; skipped comparison figure")


if __name__ == "__main__":
    main()
