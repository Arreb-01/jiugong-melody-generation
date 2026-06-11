from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.export_midi import (
    MelodyEvent,
    pitch_to_midi,
    write_melody_csv,
    write_midi,
    write_musicxml,
    write_wav_preview,
)


DEFAULT_SAMPLE_PATH = Path("outputs/processed/note_samples.csv")
DEFAULT_MODEL_DIR = Path("outputs/models")
DEFAULT_OUTPUT_PATH = Path("outputs/generated/demo.mid")
DEFAULT_FEATURE_COLUMNS = [
    "line_id",
    "lyric_id",
    "gongche_id",
    "lyric",
    "lyric_modern_tone",
    "lyric_is_entering",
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
    "beat_note_count",
    "is_rubato",
    "beat_tone_yiyang",
    "beat_type",
    "beat_label",
    "lyric_guangyun_tone",
    "multi_rhythm_num",
    "multi_rhythm_id",
    "rhythm",
]

PUNCTUATION_RESTS = {
    "，": 0.25,
    ",": 0.25,
    "、": 0.1875,
    "；": 0.375,
    ";": 0.375,
    "：": 0.25,
    ":": 0.25,
    "。": 0.5,
    ".": 0.5,
    "！": 0.5,
    "!": 0.5,
    "？": 0.5,
    "?": 0.5,
}


@dataclass(frozen=True)
class LyricNote:
    lyric: str
    line_id: int
    lyric_id: int
    position_in_line: int
    line_length: int
    punctuation_after: str | None = None

    @property
    def position_ratio(self) -> float:
        if self.line_length <= 1:
            return 0.0
        return self.position_in_line / (self.line_length - 1)

    @property
    def is_line_start(self) -> bool:
        return self.position_in_line == 0

    @property
    def is_line_end(self) -> bool:
        return self.position_in_line == self.line_length - 1


@dataclass(frozen=True)
class GeneratedMelody:
    rows: list[dict[str, Any]]
    events: list[MelodyEvent]
    strategy: str
    warnings: list[str]


class MelodyStats:
    def __init__(self) -> None:
        self.intervals: defaultdict[tuple[str, str], Counter[float]] = defaultdict(Counter)
        self.durations: defaultdict[tuple[str, str], Counter[float]] = defaultdict(Counter)
        self.start_pitches: defaultdict[tuple[str, str], Counter[float]] = defaultdict(Counter)
        self.ending_pitches: defaultdict[tuple[str, str], Counter[float]] = defaultdict(Counter)
        self.all_pitches: list[float] = []
        self.allowed_pitches: list[float] = []
        self.lyric_tones: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.lyric_entering: defaultdict[str, Counter[bool]] = defaultdict(Counter)
        self.lyric_guangyun: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.qupai_modes: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.qupai_regions: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.qupai_sources: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.context_defaults: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.pitch_low = -5.0
        self.pitch_high = 9.0

    @classmethod
    def from_csv(cls, path: str | Path) -> "MelodyStats":
        stats = cls()
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                stats.add_row(row)
        stats.allowed_pitches = sorted(set(stats.all_pitches))
        if stats.all_pitches:
            stats.pitch_low = _quantile(stats.all_pitches, 0.05)
            stats.pitch_high = _quantile(stats.all_pitches, 0.95)
        return stats

    def add_row(self, row: dict[str, str]) -> None:
        qupai = row.get("qupai") or row.get("qupai_clean") or ""
        mode = row.get("volume_mode") or ""
        region = row.get("volume_region") or ""
        source = row.get("source") or ""
        keys = self._condition_keys(qupai, mode, region)

        pitch = _as_float(row.get("gongche_pitch"))
        interval = _as_float(row.get("target_interval"))
        duration = _as_float(row.get("target_duration")) or _as_float(row.get("duration"))

        if pitch is not None:
            self.all_pitches.append(pitch)
            if _is_truthy(row.get("is_line_end")):
                for key in keys:
                    self.ending_pitches[key][pitch] += 1
            if interval is None:
                for key in keys:
                    self.start_pitches[key][pitch] += 1
        if interval is not None:
            for key in keys:
                self.intervals[key][interval] += 1
        if duration is not None:
            for key in keys:
                self.durations[key][duration] += 1

        lyric = row.get("lyric") or ""
        if lyric:
            tone = row.get("lyric_modern_tone") or "0"
            self.lyric_tones[lyric][tone] += 1
            self.lyric_entering[lyric][_is_truthy(row.get("lyric_is_entering"))] += 1
            guangyun = row.get("lyric_guangyun_tone") or ""
            if guangyun:
                self.lyric_guangyun[lyric][guangyun] += 1

        if qupai:
            if mode:
                self.qupai_modes[qupai][mode] += 1
            if region:
                self.qupai_regions[qupai][region] += 1
            if source:
                self.qupai_sources[qupai][source] += 1

        for column in [
            "beat_id",
            "beat_note_count",
            "is_rubato",
            "beat_tone_yiyang",
            "beat_type",
            "beat_label",
            "multi_rhythm_num",
            "multi_rhythm_id",
            "rhythm",
        ]:
            value = row.get(column)
            if value not in (None, ""):
                self.context_defaults[(qupai, column)][value] += 1
                self.context_defaults[("", column)][value] += 1

    def default_mode(self, qupai: str | None) -> str:
        if qupai and self.qupai_modes.get(qupai):
            return _counter_mode(self.qupai_modes[qupai])
        return ""

    def default_region(self, qupai: str | None) -> str:
        if qupai and self.qupai_regions.get(qupai):
            return _counter_mode(self.qupai_regions[qupai])
        return ""

    def default_source(self, qupai: str | None) -> str:
        if qupai and self.qupai_sources.get(qupai):
            return _counter_mode(self.qupai_sources[qupai])
        return ""

    def lyric_metadata(self, lyric: str) -> dict[str, Any]:
        return {
            "lyric_modern_tone": _counter_mode(self.lyric_tones.get(lyric), "0"),
            "lyric_is_entering": _counter_mode(self.lyric_entering.get(lyric), False),
            "lyric_guangyun_tone": _counter_mode(self.lyric_guangyun.get(lyric), ""),
        }

    def context_default(self, qupai: str, column: str, fallback: Any = "") -> Any:
        counter = self.context_defaults.get((qupai, column))
        if counter:
            return _counter_mode(counter, fallback)
        counter = self.context_defaults.get(("", column))
        if counter:
            return _counter_mode(counter, fallback)
        return fallback

    def sample_start_pitch(
        self,
        rng: random.Random,
        qupai: str,
        mode: str,
        region: str,
    ) -> float:
        return self._sample(self.start_pitches, rng, qupai, mode, region, default=2.0)

    def sample_interval(
        self,
        rng: random.Random,
        qupai: str,
        mode: str,
        region: str,
    ) -> float:
        return self._sample(self.intervals, rng, qupai, mode, region, default=0.0)

    def sample_duration(
        self,
        rng: random.Random,
        qupai: str,
        mode: str,
        region: str,
    ) -> float:
        return self._sample(self.durations, rng, qupai, mode, region, default=0.25)

    def preferred_ending_pitch(
        self,
        qupai: str,
        mode: str,
        region: str,
    ) -> float | None:
        counter = self._counter_for(self.ending_pitches, qupai, mode, region)
        if not counter:
            return None
        return float(_counter_mode(counter))

    def clamp_pitch(self, pitch: float) -> float:
        pitch = min(self.pitch_high, max(self.pitch_low, pitch))
        if not self.allowed_pitches:
            return pitch
        allowed = [value for value in self.allowed_pitches if self.pitch_low <= value <= self.pitch_high]
        if not allowed:
            allowed = self.allowed_pitches
        return min(allowed, key=lambda value: abs(value - pitch))

    def nearest_pitch(self, pitch: float, *, low: float | None = None, high: float | None = None) -> float:
        if not self.allowed_pitches:
            return pitch
        allowed = self.allowed_pitches
        if low is not None:
            allowed = [value for value in allowed if value >= low]
        if high is not None:
            allowed = [value for value in allowed if value <= high]
        allowed = [value for value in allowed if self.pitch_low <= value <= self.pitch_high]
        if not allowed:
            if low is not None:
                pitch = max(low, pitch)
            if high is not None:
                pitch = min(high, pitch)
            return pitch
        return min(allowed, key=lambda value: abs(value - pitch))

    def _sample(
        self,
        counters: dict[tuple[str, str], Counter[float]],
        rng: random.Random,
        qupai: str,
        mode: str,
        region: str,
        *,
        default: float,
    ) -> float:
        counter = self._counter_for(counters, qupai, mode, region)
        if not counter:
            return default
        return float(_weighted_choice(counter, rng))

    def _counter_for(
        self,
        counters: dict[tuple[str, str], Counter[float]],
        qupai: str,
        mode: str,
        region: str,
    ) -> Counter[float] | None:
        for key in self._condition_keys(qupai, mode, region):
            counter = counters.get(key)
            if counter:
                return counter
        return None

    @staticmethod
    def _condition_keys(qupai: str, mode: str, region: str) -> list[tuple[str, str]]:
        keys: list[tuple[str, str]] = []
        if qupai:
            keys.append(("qupai", qupai))
        if mode:
            keys.append(("volume_mode", mode))
        if region:
            keys.append(("volume_region", region))
        keys.append(("global", "*"))
        return keys


class OptionalModelPredictor:
    def __init__(self, model_dir: str | Path, feature_columns: list[str]) -> None:
        self.model_dir = Path(model_dir)
        self.feature_columns = feature_columns
        self.pandas: Any | None = None
        self.interval_model: Any | None = None
        self.duration_model: Any | None = None
        self.name = ""
        self.warning = ""

    @classmethod
    def load(cls, model_dir: str | Path, feature_columns: list[str]) -> "OptionalModelPredictor":
        predictor = cls(model_dir, feature_columns)
        try:
            import pandas as pd  # type: ignore
            import joblib  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on local environment
            predictor.warning = f"model dependencies unavailable ({exc}); using statistical fallback"
            return predictor

        predictor.pandas = pd
        for name in ["lightgbm", "logreg"]:
            interval_path = predictor.model_dir / f"target_interval_{name}.joblib"
            duration_path = predictor.model_dir / f"target_duration_{name}.joblib"
            if not interval_path.exists() or not duration_path.exists():
                continue
            try:
                predictor.interval_model = joblib.load(interval_path)
                predictor.duration_model = joblib.load(duration_path)
                predictor.name = name
                return predictor
            except Exception as exc:  # pragma: no cover - depends on local environment
                predictor.warning = f"could not load {name} models ({exc}); trying fallback"
        if not predictor.warning:
            predictor.warning = f"no usable models found in {predictor.model_dir}; using statistical fallback"
        return predictor

    @property
    def available(self) -> bool:
        return self.pandas is not None and self.interval_model is not None and self.duration_model is not None

    def predict_interval(self, feature_row: dict[str, Any]) -> float:
        return self._predict_float(self.interval_model, feature_row)

    def predict_duration(self, feature_row: dict[str, Any]) -> float:
        return self._predict_float(self.duration_model, feature_row)

    def _predict_float(self, model: Any, feature_row: dict[str, Any]) -> float:
        if self.pandas is None or model is None:
            raise RuntimeError("model predictor is not available")
        frame = self.pandas.DataFrame([feature_row])
        frame = frame.reindex(columns=self.feature_columns)
        value = model.predict(frame)[0]
        return float(value)


def generate_melody(
    lyrics: str,
    *,
    qupai: str,
    volume_mode: str | None = None,
    volume_region: str | None = None,
    sample_path: str | Path = DEFAULT_SAMPLE_PATH,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    strategy: str = "auto",
    seed: int = 42,
    max_leap: float = 7.0,
) -> GeneratedMelody:
    stats = MelodyStats.from_csv(sample_path)
    rng = random.Random(seed)
    notes = parse_lyrics(lyrics)
    if not notes:
        raise ValueError("lyrics must contain at least one non-punctuation character")

    volume_mode = volume_mode or stats.default_mode(qupai)
    volume_region = volume_region or stats.default_region(qupai)
    source = stats.default_source(qupai)
    feature_columns = _load_feature_columns(model_dir)
    predictor = OptionalModelPredictor.load(model_dir, feature_columns) if strategy in {"auto", "model"} else None
    warnings: list[str] = []
    if predictor and predictor.warning:
        warnings.append(predictor.warning)
    if strategy == "model" and (predictor is None or not predictor.available):
        reason = predictor.warning if predictor else "model strategy disabled"
        raise RuntimeError(f"model strategy requested but unavailable: {reason}")
    use_model = bool(predictor and predictor.available)
    actual_strategy = f"model:{predictor.name}" if use_model and predictor else "conditional_stats"

    rows: list[dict[str, Any]] = []
    events: list[MelodyEvent] = []
    prev_pitch = stats.sample_start_pitch(rng, qupai, volume_mode, volume_region)
    prev_interval = 0.0
    prev_duration = stats.sample_duration(rng, qupai, volume_mode, volume_region)
    start_quarter = 0.0

    for event_id, note in enumerate(notes, start=1):
        feature_row = _feature_row(
            stats,
            note,
            qupai=qupai,
            volume_mode=volume_mode,
            volume_region=volume_region,
            source=source,
            prev_pitch=prev_pitch,
            prev_interval=prev_interval,
            prev_duration=prev_duration,
        )
        if event_id == 1:
            interval = 0.0
            pitch = stats.clamp_pitch(prev_pitch)
            duration = (
                predictor.predict_duration(feature_row)
                if use_model and predictor
                else stats.sample_duration(rng, qupai, volume_mode, volume_region)
            )
        else:
            interval = (
                predictor.predict_interval(feature_row)
                if use_model and predictor
                else stats.sample_interval(rng, qupai, volume_mode, volume_region)
            )
            duration = (
                predictor.predict_duration(feature_row)
                if use_model and predictor
                else stats.sample_duration(rng, qupai, volume_mode, volume_region)
            )
            pitch = prev_pitch + interval

        pitch = _postprocess_pitch(
            stats,
            pitch,
            prev_pitch,
            note,
            qupai=qupai,
            volume_mode=volume_mode,
            volume_region=volume_region,
            max_leap=max_leap,
        )
        interval = pitch - prev_pitch if event_id != 1 else 0.0
        duration = _postprocess_duration(duration, note)
        midi_note = pitch_to_midi(pitch)
        row = {
            "event_id": len(rows) + 1,
            "lyric": note.lyric,
            "is_rest": False,
            "line_id": note.line_id,
            "lyric_id": note.lyric_id,
            "pitch": pitch,
            "midi_note": midi_note,
            "interval": interval,
            "duration": duration,
            "start_quarter": start_quarter,
            "end_quarter": start_quarter + duration * 4,
            "qupai": qupai,
            "volume_mode": volume_mode,
            "volume_region": volume_region,
            "strategy": actual_strategy,
        }
        rows.append(row)
        events.append(MelodyEvent(note.lyric, pitch, duration, midi_note=midi_note))
        start_quarter += duration * 4

        if note.punctuation_after:
            rest_duration = PUNCTUATION_RESTS.get(note.punctuation_after, 0.25)
            rest_row = {
                "event_id": len(rows) + 1,
                "lyric": note.punctuation_after,
                "is_rest": True,
                "line_id": note.line_id,
                "lyric_id": note.lyric_id,
                "pitch": "",
                "midi_note": "",
                "interval": "",
                "duration": rest_duration,
                "start_quarter": start_quarter,
                "end_quarter": start_quarter + rest_duration * 4,
                "qupai": qupai,
                "volume_mode": volume_mode,
                "volume_region": volume_region,
                "strategy": actual_strategy,
            }
            rows.append(rest_row)
            events.append(MelodyEvent(note.punctuation_after, None, rest_duration, is_rest=True))
            start_quarter += rest_duration * 4

        prev_pitch = pitch
        prev_interval = interval
        prev_duration = duration

    return GeneratedMelody(rows=rows, events=events, strategy=actual_strategy, warnings=warnings)


def parse_lyrics(lyrics: str) -> list[LyricNote]:
    segments: list[tuple[list[str], str | None]] = []
    current: list[str] = []
    pending_punctuation: str | None = None
    for char in lyrics:
        if char.isspace():
            if current:
                segments.append((current, pending_punctuation))
                current = []
                pending_punctuation = None
            continue
        if char in PUNCTUATION_RESTS:
            if current:
                segments.append((current, char))
                current = []
            pending_punctuation = char
            continue
        current.append(char)
        pending_punctuation = None
    if current:
        segments.append((current, pending_punctuation))

    notes: list[LyricNote] = []
    lyric_id = 1
    for line_id, (chars, punctuation) in enumerate(segments, start=1):
        line_length = len(chars)
        for position, char in enumerate(chars):
            notes.append(
                LyricNote(
                    lyric=char,
                    line_id=line_id,
                    lyric_id=lyric_id,
                    position_in_line=position,
                    line_length=line_length,
                    punctuation_after=punctuation if position == line_length - 1 else None,
                )
            )
            lyric_id += 1
    return notes


def write_generation_outputs(
    melody: GeneratedMelody,
    *,
    midi_output: str | Path,
    csv_output: str | Path | None = None,
    musicxml_output: str | Path | None = None,
    audio_output: str | Path | None = None,
    bpm: int = 72,
) -> dict[str, str]:
    outputs = {"midi": str(write_midi(melody.events, midi_output, bpm=bpm))}
    if csv_output:
        outputs["csv"] = str(write_melody_csv(melody.rows, csv_output))
    if musicxml_output:
        outputs["musicxml"] = str(write_musicxml(melody.events, musicxml_output, bpm=bpm))
    if audio_output:
        outputs["audio"] = str(write_wav_preview(melody.events, audio_output, bpm=bpm))
    return outputs


def _feature_row(
    stats: MelodyStats,
    note: LyricNote,
    *,
    qupai: str,
    volume_mode: str,
    volume_region: str,
    source: str,
    prev_pitch: float,
    prev_interval: float,
    prev_duration: float,
) -> dict[str, Any]:
    lyric_meta = stats.lyric_metadata(note.lyric)
    return {
        "line_id": note.line_id,
        "lyric_id": note.lyric_id,
        "gongche_id": 1,
        "lyric": note.lyric,
        "lyric_modern_tone": lyric_meta["lyric_modern_tone"],
        "lyric_is_entering": lyric_meta["lyric_is_entering"],
        "beat_id": stats.context_default(qupai, "beat_id", 1),
        "qupai": qupai,
        "volume_region": volume_region,
        "volume_mode": volume_mode,
        "source": source,
        "prev_pitch": prev_pitch,
        "prev_interval": prev_interval,
        "prev_duration": prev_duration,
        "position_in_line": note.position_in_line,
        "position_ratio": note.position_ratio,
        "line_length": note.line_length,
        "is_line_start": note.is_line_start,
        "is_line_end": note.is_line_end,
        "beat_note_count": stats.context_default(qupai, "beat_note_count", 1),
        "is_rubato": _is_truthy(stats.context_default(qupai, "is_rubato", False)),
        "beat_tone_yiyang": stats.context_default(qupai, "beat_tone_yiyang", 0.0),
        "beat_type": stats.context_default(qupai, "beat_type", ""),
        "beat_label": stats.context_default(qupai, "beat_label", ""),
        "lyric_guangyun_tone": lyric_meta["lyric_guangyun_tone"],
        "multi_rhythm_num": stats.context_default(qupai, "multi_rhythm_num", 0),
        "multi_rhythm_id": stats.context_default(qupai, "multi_rhythm_id", 0),
        "rhythm": stats.context_default(qupai, "rhythm", ""),
    }


def _postprocess_pitch(
    stats: MelodyStats,
    pitch: float,
    prev_pitch: float,
    note: LyricNote,
    *,
    qupai: str,
    volume_mode: str,
    volume_region: str,
    max_leap: float,
) -> float:
    low = max(stats.pitch_low, prev_pitch - max_leap)
    high = min(stats.pitch_high, prev_pitch + max_leap)
    if pitch < low or pitch > high:
        pitch = min(high, max(low, pitch))
    pitch = stats.nearest_pitch(pitch, low=low, high=high)
    if note.is_line_end:
        ending_pitch = stats.preferred_ending_pitch(qupai, volume_mode, volume_region)
        if ending_pitch is not None:
            pitch = stats.nearest_pitch(ending_pitch, low=low, high=high)
    return pitch


def _postprocess_duration(duration: float, note: LyricNote) -> float:
    duration = max(0.0625, min(1.0, float(duration)))
    if note.is_line_end:
        duration = max(duration, 0.25)
    return duration


def _load_feature_columns(model_dir: str | Path) -> list[str]:
    metrics_path = Path(model_dir) / "lightgbm_metrics.json"
    if not metrics_path.exists():
        return DEFAULT_FEATURE_COLUMNS
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        return list(payload["targets"]["target_interval"]["feature_columns"])
    except Exception:
        return DEFAULT_FEATURE_COLUMNS


def _weighted_choice(counter: Counter[Any], rng: random.Random) -> Any:
    total = sum(counter.values())
    threshold = rng.uniform(0, total)
    cumulative = 0.0
    for value, count in counter.items():
        cumulative += count
        if cumulative >= threshold:
            return value
    return next(iter(counter))


def _counter_mode(counter: Counter[Any] | None, default: Any = None) -> Any:
    if not counter:
        return default
    return counter.most_common(1)[0][0]


def _quantile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute quantile of an empty sequence")
    index = int(round((len(ordered) - 1) * q))
    return float(ordered[index])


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
    parser = argparse.ArgumentParser(description="Generate a Jiugong-style melody from Chinese lyrics.")
    parser.add_argument("--lyrics", required=True, help="Chinese lyrics to generate from.")
    parser.add_argument("--qupai", default="煞尾", help="Qupai condition.")
    parser.add_argument("--mode", "--volume-mode", dest="volume_mode", default=None, help="Gongdiao/mode condition.")
    parser.add_argument("--region", "--volume-region", dest="volume_region", default=None, help="南詞/北詞 condition.")
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLE_PATH), help="Prepared note sample CSV.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Directory containing B model artifacts.")
    parser.add_argument(
        "--strategy",
        choices=["auto", "model", "stats"],
        default="auto",
        help="Generation strategy. auto tries model first and falls back to statistics.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bpm", type=int, default=72)
    parser.add_argument("--max-leap", type=float, default=7.0)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="MIDI output path.")
    parser.add_argument("--csv-output", default="outputs/generated/demo_melody.csv")
    parser.add_argument("--musicxml-output", default=None)
    parser.add_argument("--audio-output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    melody = generate_melody(
        args.lyrics,
        qupai=args.qupai,
        volume_mode=args.volume_mode,
        volume_region=args.volume_region,
        sample_path=args.samples,
        model_dir=args.model_dir,
        strategy=args.strategy,
        seed=args.seed,
        max_leap=args.max_leap,
    )
    outputs = write_generation_outputs(
        melody,
        midi_output=args.output,
        csv_output=args.csv_output,
        musicxml_output=args.musicxml_output,
        audio_output=args.audio_output,
        bpm=args.bpm,
    )
    print(json.dumps({"strategy": melody.strategy, "outputs": outputs, "warnings": melody.warnings}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
