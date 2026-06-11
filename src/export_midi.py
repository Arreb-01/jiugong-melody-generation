from __future__ import annotations

import csv
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape


DEFAULT_TICKS_PER_QUARTER = 480
DEFAULT_BASE_MIDI_NOTE = 60


@dataclass(frozen=True)
class MelodyEvent:
    lyric: str
    pitch: float | None
    duration: float
    is_rest: bool = False
    midi_note: int | None = None


def pitch_to_midi(pitch: float, base_midi_note: int = DEFAULT_BASE_MIDI_NOTE) -> int:
    midi_note = int(round(base_midi_note + pitch))
    return min(127, max(0, midi_note))


def duration_to_ticks(
    duration: float,
    ticks_per_quarter: int = DEFAULT_TICKS_PER_QUARTER,
) -> int:
    quarter_notes = max(float(duration), 1 / 128) * 4
    return max(1, int(round(quarter_notes * ticks_per_quarter)))


def write_midi(
    events: Iterable[MelodyEvent],
    output_path: str | Path,
    *,
    bpm: int = 72,
    base_midi_note: int = DEFAULT_BASE_MIDI_NOTE,
    ticks_per_quarter: int = DEFAULT_TICKS_PER_QUARTER,
    program: int = 0,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    track = bytearray()
    tempo = int(round(60_000_000 / bpm))
    track.extend(_event(0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")))
    track.extend(_event(0, b"\xff\x58\x04\x04\x02\x18\x08"))
    track.extend(_event(0, bytes([0xC0, min(127, max(0, program))])))

    pending_delta = 0
    for event in events:
        ticks = duration_to_ticks(event.duration, ticks_per_quarter)
        if event.is_rest or event.pitch is None:
            pending_delta += ticks
            continue

        midi_note = event.midi_note
        if midi_note is None:
            midi_note = pitch_to_midi(event.pitch, base_midi_note)
        track.extend(_event(pending_delta, bytes([0x90, midi_note, 88])))
        track.extend(_event(ticks, bytes([0x80, midi_note, 0])))
        pending_delta = 0

    track.extend(_event(pending_delta, b"\xff\x2f\x00"))

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_quarter)
    chunk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    path.write_bytes(header + chunk)
    return path


def write_musicxml(
    events: Iterable[MelodyEvent],
    output_path: str | Path,
    *,
    title: str = "Generated Jiugong Melody",
    bpm: int = 72,
    base_midi_note: int = DEFAULT_BASE_MIDI_NOTE,
    divisions: int = DEFAULT_TICKS_PER_QUARTER,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    capacity = divisions * 4
    measures: list[list[str]] = []
    current: list[str] = []
    current_ticks = 0

    for event in events:
        ticks = duration_to_ticks(event.duration, divisions)
        if current and current_ticks + ticks > capacity:
            measures.append(current)
            current = []
            current_ticks = 0
        current.append(_musicxml_note(event, ticks, base_midi_note, divisions))
        current_ticks += ticks
    if current:
        measures.append(current)

    body: list[str] = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="3.1">',
        f"  <work><work-title>{escape(title)}</work-title></work>",
        "  <part-list>",
        '    <score-part id="P1"><part-name>Melody</part-name></score-part>',
        "  </part-list>",
        '  <part id="P1">',
    ]
    for index, notes in enumerate(measures, start=1):
        body.append(f'    <measure number="{index}">')
        if index == 1:
            body.extend(
                [
                    "      <attributes>",
                    f"        <divisions>{divisions}</divisions>",
                    "        <key><fifths>0</fifths></key>",
                    "        <time><beats>4</beats><beat-type>4</beat-type></time>",
                    "        <clef><sign>G</sign><line>2</line></clef>",
                    "      </attributes>",
                    f'      <direction placement="above"><direction-type><metronome>'
                    f"<beat-unit>quarter</beat-unit><per-minute>{bpm}</per-minute>"
                    f"</metronome></direction-type><sound tempo=\"{bpm}\"/></direction>",
                ]
            )
        body.extend(notes)
        body.append("    </measure>")
    body.extend(["  </part>", "</score-partwise>", ""])
    path.write_text("\n".join(body), encoding="utf-8")
    return path


def write_wav_preview(
    events: Iterable[MelodyEvent],
    output_path: str | Path,
    *,
    bpm: int = 72,
    base_midi_note: int = DEFAULT_BASE_MIDI_NOTE,
    sample_rate: int = 44_100,
    gain: float = 0.22,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = bytearray()
    seconds_per_quarter = 60.0 / bpm

    for event in events:
        seconds = max(float(event.duration), 1 / 128) * 4 * seconds_per_quarter
        frame_count = max(1, int(round(seconds * sample_rate)))
        if event.is_rest or event.pitch is None:
            samples.extend(b"\x00\x00" * frame_count)
            continue
        midi_note = event.midi_note
        if midi_note is None:
            midi_note = pitch_to_midi(event.pitch, base_midi_note)
        frequency = 440.0 * (2 ** ((midi_note - 69) / 12))
        for index in range(frame_count):
            envelope = _envelope(index, frame_count)
            value = math.sin(2 * math.pi * frequency * (index / sample_rate))
            samples.extend(struct.pack("<h", int(32767 * gain * envelope * value)))

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(samples))
    return path


def write_melody_csv(rows: Iterable[dict[str, object]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fieldnames = [
        "event_id",
        "lyric",
        "is_rest",
        "line_id",
        "lyric_id",
        "pitch",
        "midi_note",
        "interval",
        "duration",
        "start_quarter",
        "end_quarter",
        "qupai",
        "volume_mode",
        "volume_region",
        "strategy",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _event(delta: int, payload: bytes) -> bytes:
    return _var_len(delta) + payload


def _var_len(value: int) -> bytes:
    value = max(0, int(value))
    buffer = [value & 0x7F]
    value >>= 7
    while value:
        buffer.insert(0, (value & 0x7F) | 0x80)
        value >>= 7
    return bytes(buffer)


def _musicxml_note(
    event: MelodyEvent,
    ticks: int,
    base_midi_note: int,
    divisions: int,
) -> str:
    note_type, dots = _musicxml_type_and_dots(ticks, divisions)
    lines = ["      <note>"]
    if event.is_rest or event.pitch is None:
        lines.append("        <rest/>")
    else:
        midi_note = event.midi_note
        if midi_note is None:
            midi_note = pitch_to_midi(event.pitch, base_midi_note)
        step, alter, octave = _midi_to_pitch(midi_note)
        lines.extend(
            [
                "        <pitch>",
                f"          <step>{step}</step>",
            ]
        )
        if alter:
            lines.append(f"          <alter>{alter}</alter>")
        lines.extend([f"          <octave>{octave}</octave>", "        </pitch>"])
    lines.append(f"        <duration>{ticks}</duration>")
    lines.append("        <voice>1</voice>")
    lines.append(f"        <type>{note_type}</type>")
    lines.extend(["        <dot/>" for _ in range(dots)])
    if event.lyric and not event.is_rest:
        lines.extend(
            [
                "        <lyric>",
                "          <syllabic>single</syllabic>",
                f"          <text>{escape(event.lyric)}</text>",
                "        </lyric>",
            ]
        )
    lines.append("      </note>")
    return "\n".join(lines)


def _midi_to_pitch(midi_note: int) -> tuple[str, int, int]:
    names = [
        ("C", 0),
        ("C", 1),
        ("D", 0),
        ("D", 1),
        ("E", 0),
        ("F", 0),
        ("F", 1),
        ("G", 0),
        ("G", 1),
        ("A", 0),
        ("A", 1),
        ("B", 0),
    ]
    step, alter = names[midi_note % 12]
    octave = midi_note // 12 - 1
    return step, alter, octave


def _musicxml_type_and_dots(ticks: int, divisions: int) -> tuple[str, int]:
    candidates: list[tuple[int, str, int]] = []
    for name, base in [
        ("whole", divisions * 4),
        ("half", divisions * 2),
        ("quarter", divisions),
        ("eighth", divisions // 2),
        ("16th", divisions // 4),
        ("32nd", divisions // 8),
        ("64th", divisions // 16),
    ]:
        if base <= 0:
            continue
        total = base
        candidates.append((total, name, 0))
        total += base // 2
        candidates.append((total, name, 1))
        total += base // 4
        candidates.append((total, name, 2))
    exact = [candidate for candidate in candidates if candidate[0] == ticks]
    if exact:
        _, name, dots = exact[0]
        return name, dots
    _, name, dots = min(candidates, key=lambda item: abs(item[0] - ticks))
    return name, dots


def _envelope(index: int, frame_count: int) -> float:
    attack = max(1, int(frame_count * 0.03))
    release = max(1, int(frame_count * 0.08))
    if index < attack:
        return index / attack
    remaining = frame_count - index - 1
    if remaining < release:
        return max(0.0, remaining / release)
    return 1.0
