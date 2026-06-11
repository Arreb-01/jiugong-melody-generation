import csv
import tempfile
import unittest
from pathlib import Path

from src.export_midi import MelodyEvent, duration_to_ticks, write_midi, write_musicxml, write_wav_preview
from src.generate import generate_melody, parse_lyrics, write_generation_outputs


class GenerationTests(unittest.TestCase):
    def test_parse_lyrics_keeps_line_positions_and_punctuation_pauses(self):
        notes = parse_lyrics("春风，江南岸。")

        self.assertEqual([note.lyric for note in notes], ["春", "风", "江", "南", "岸"])
        self.assertEqual(notes[0].line_id, 1)
        self.assertEqual(notes[2].line_id, 2)
        self.assertTrue(notes[0].is_line_start)
        self.assertTrue(notes[1].is_line_end)
        self.assertEqual(notes[1].punctuation_after, "，")
        self.assertEqual(notes[-1].punctuation_after, "。")

    def test_generate_melody_applies_stats_fallback_and_postprocessing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_path = Path(tmpdir) / "samples.csv"
            _write_sample_csv(sample_path)

            melody = generate_melody(
                "春风，江南岸。",
                qupai="煞尾",
                volume_mode="仙呂調套曲",
                volume_region="北詞",
                sample_path=sample_path,
                model_dir=Path(tmpdir) / "models",
                strategy="stats",
                seed=1,
                max_leap=2.0,
            )

            note_rows = [row for row in melody.rows if not row["is_rest"]]
            rest_rows = [row for row in melody.rows if row["is_rest"]]
            self.assertEqual(len(note_rows), 5)
            self.assertEqual(len(rest_rows), 2)
            self.assertEqual(melody.strategy, "conditional_stats")
            self.assertTrue(all(-2.0 <= row["pitch"] <= 2.0 for row in note_rows))
            self.assertTrue(all(abs(row["interval"]) <= 2.0 for row in note_rows[1:]))
            self.assertGreaterEqual(note_rows[1]["duration"], 0.25)
            self.assertEqual(rest_rows[0]["lyric"], "，")

    def test_write_generation_outputs_creates_midi_musicxml_and_audio(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            events = [
                MelodyEvent("春", 0.0, 0.25),
                MelodyEvent("，", None, 0.125, is_rest=True),
                MelodyEvent("风", 2.0, 0.25),
            ]
            midi_path = write_midi(events, output_dir / "demo.mid")
            xml_path = write_musicxml(events, output_dir / "demo.musicxml")
            wav_path = write_wav_preview([MelodyEvent("春", 0.0, 0.01)], output_dir / "demo.wav")

            self.assertEqual(midi_path.read_bytes()[:4], b"MThd")
            self.assertIn("<score-partwise", xml_path.read_text(encoding="utf-8"))
            self.assertIn("<text>春</text>", xml_path.read_text(encoding="utf-8"))
            self.assertEqual(wav_path.read_bytes()[:4], b"RIFF")

    def test_write_generation_outputs_creates_csv_and_midi(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_path = Path(tmpdir) / "samples.csv"
            _write_sample_csv(sample_path)
            melody = generate_melody(
                "春风",
                qupai="煞尾",
                volume_mode="仙呂調套曲",
                volume_region="北詞",
                sample_path=sample_path,
                model_dir=Path(tmpdir) / "models",
                strategy="stats",
            )

            outputs = write_generation_outputs(
                melody,
                midi_output=Path(tmpdir) / "demo.mid",
                csv_output=Path(tmpdir) / "demo.csv",
                musicxml_output=Path(tmpdir) / "demo.musicxml",
            )

            self.assertEqual(Path(outputs["midi"]).read_bytes()[:4], b"MThd")
            self.assertIn("春", Path(outputs["csv"]).read_text(encoding="utf-8-sig"))
            self.assertIn("<score-partwise", Path(outputs["musicxml"]).read_text(encoding="utf-8"))

    def test_duration_to_ticks_treats_quarter_duration_as_quarter_note(self):
        self.assertEqual(duration_to_ticks(0.25, 480), 480)


def _write_sample_csv(path: Path) -> None:
    rows = [
        {
            "qupai": "煞尾",
            "volume_mode": "仙呂調套曲",
            "volume_region": "北詞",
            "source": "測試",
            "lyric": "春",
            "gongche_pitch": "0.0",
            "target_interval": "",
            "target_duration": "0.25",
            "duration": "0.25",
            "is_line_end": "False",
            "lyric_modern_tone": "1",
            "lyric_is_entering": "False",
            "lyric_guangyun_tone": "平",
        },
        {
            "qupai": "煞尾",
            "volume_mode": "仙呂調套曲",
            "volume_region": "北詞",
            "source": "測試",
            "lyric": "风",
            "gongche_pitch": "2.0",
            "target_interval": "2.0",
            "target_duration": "0.25",
            "duration": "0.25",
            "is_line_end": "True",
            "lyric_modern_tone": "1",
            "lyric_is_entering": "False",
            "lyric_guangyun_tone": "平",
        },
        {
            "qupai": "煞尾",
            "volume_mode": "仙呂調套曲",
            "volume_region": "北詞",
            "source": "測試",
            "lyric": "江",
            "gongche_pitch": "0.0",
            "target_interval": "",
            "target_duration": "0.25",
            "duration": "0.25",
            "is_line_end": "False",
            "lyric_modern_tone": "1",
            "lyric_is_entering": "False",
            "lyric_guangyun_tone": "平",
        },
        {
            "qupai": "煞尾",
            "volume_mode": "仙呂調套曲",
            "volume_region": "北詞",
            "source": "測試",
            "lyric": "南",
            "gongche_pitch": "-2.0",
            "target_interval": "-2.0",
            "target_duration": "0.125",
            "duration": "0.125",
            "is_line_end": "False",
            "lyric_modern_tone": "2",
            "lyric_is_entering": "False",
            "lyric_guangyun_tone": "平",
        },
        {
            "qupai": "煞尾",
            "volume_mode": "仙呂調套曲",
            "volume_region": "北詞",
            "source": "測試",
            "lyric": "岸",
            "gongche_pitch": "0.0",
            "target_interval": "2.0",
            "target_duration": "0.5",
            "duration": "0.5",
            "is_line_end": "True",
            "lyric_modern_tone": "4",
            "lyric_is_entering": "False",
            "lyric_guangyun_tone": "去",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
