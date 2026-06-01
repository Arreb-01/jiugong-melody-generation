from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DISPLAY_COLUMNS = [
    "suite",
    "target",
    "model",
    "split",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "row_count",
    "song_count",
]


def metric_rows(source_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    suite = Path(source_name).stem.replace("_metrics", "")
    for target, target_payload in payload.get("targets", {}).items():
        for model_name, split_payload in target_payload.get("models", {}).items():
            for split_name, metrics in split_payload.items():
                rows.append(
                    {
                        "suite": suite,
                        "target": target,
                        "model": model_name,
                        "split": split_name,
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "weighted_f1": metrics["weighted_f1"],
                        "row_count": metrics["row_count"],
                        "song_count": metrics["song_count"],
                    }
                )
    return rows


def load_metric_rows(paths: list[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        metric_path = Path(path)
        payload = json.loads(metric_path.read_text(encoding="utf-8"))
        rows.extend(metric_rows(metric_path.name, payload))
    return rows


def best_validation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_rows = [row for row in rows if row["split"] == "valid"]
    best_by_target: dict[str, dict[str, Any]] = {}
    for row in valid_rows:
        target = row["target"]
        current = best_by_target.get(target)
        if current is None or row["macro_f1"] > current["macro_f1"]:
            best_by_target[target] = row
    return [best_by_target[target] for target in sorted(best_by_target)]


def format_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No metrics found."
    formatted_rows = [_format_row(row) for row in rows]
    widths = {
        column: max(len(column), *(len(row[column]) for row in formatted_rows))
        for column in DISPLAY_COLUMNS
    }
    header = " | ".join(column.ljust(widths[column]) for column in DISPLAY_COLUMNS)
    separator = "-+-".join("-" * widths[column] for column in DISPLAY_COLUMNS)
    body = [
        " | ".join(row[column].ljust(widths[column]) for column in DISPLAY_COLUMNS)
        for row in formatted_rows
    ]
    return "\n".join([header, separator, *body])


def _format_row(row: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for column in DISPLAY_COLUMNS:
        value = row[column]
        if isinstance(value, float):
            result[column] = f"{value:.4f}"
        else:
            result[column] = str(value)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize member B model metrics.")
    parser.add_argument("--metrics", nargs="+", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_metric_rows(args.metrics)
    print(format_table(rows))
    print()
    print("Best validation macro_f1 by target:")
    print(format_table(best_validation_rows(rows)))


if __name__ == "__main__":
    main()
