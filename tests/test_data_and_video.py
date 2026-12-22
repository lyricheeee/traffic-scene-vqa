"""Offline checks for the real dataset format and video frame pipeline."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from traffic_vqa.dataset import inspect_dataset, iter_records
from traffic_vqa.model import build_prompt, parse_choice
from traffic_vqa.video import extract_frames, sample_times


class AnnotationTests(unittest.TestCase):
    def test_official_array_schema_and_answer_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            annotation = base / "r2.jsonl"
            header = ["record_id", "vid_id", "vid_filename", "perspective",
                      "q_body", "q_type", "option0", "option1", "option2",
                      "option3", "answer"]
            row = [7, 3, "example.mp4", 1, "What is ahead?", "U",
                   "Car", "Person", "Road", "", 1]
            annotation.write_text("\n".join(json.dumps(x) for x in (header, row)) + "\n")
            records = list(iter_records(annotation))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].options[records[0].answer], "Person")
            self.assertEqual(inspect_dataset(annotation, base)["questions_with_video"], 0)
            (base / "example.mp4").touch()
            self.assertEqual(inspect_dataset(annotation, base)["questions_with_video"], 1)

    def test_reject_empty_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            row = [7, 3, "example.mp4", 1, "Question?", "U", "Car", "", "", "", 1]
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "答案索引"):
                list(iter_records(path))


class InferenceContractTests(unittest.TestCase):
    def test_choice_parser_rejects_empty_option(self):
        self.assertEqual(parse_choice("<choice>1</choice>", ["A", "B", "", ""]), 1)
        self.assertIsNone(parse_choice("<choice>2</choice>", ["A", "B", "", ""]))
        self.assertIsNone(parse_choice("unknown", ["A", "B", "", ""]))
        self.assertEqual(parse_choice("1. Right\n可见依据", ["A", "B", "", ""]), 1)
        self.assertEqual(parse_choice("选项 0：A", ["A", "B", "", ""]), 0)
        self.assertIsNone(parse_choice("1. Right", ["A", "", "", ""]))

    def test_prompt_does_not_contain_gold(self):
        prompt = build_prompt("What happened?", ("Left", "Right", "", ""))
        self.assertIn("0. Left", prompt)
        self.assertIn("1. Right", prompt)
        self.assertNotIn("2. ", prompt)

    def test_frame_sampling_changes_temporal_coverage(self):
        uniform = sample_times(10.0, 4, "uniform")
        early = sample_times(10.0, 4, "early")
        self.assertEqual(len(uniform), 4)
        self.assertTrue(all(a < b for a, b in zip(early, uniform)))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "需要 ffmpeg")
    def test_extracts_real_frames_from_small_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            video = base / "video.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=4:d=2",
                "-c:v", "mpeg4", str(video),
            ], check=True, capture_output=True)
            frames = extract_frames(video, base / "frames", 3, "uniform")
            self.assertEqual(len(frames), 3)
            self.assertTrue(all(frame.path.stat().st_size > 0 for frame in frames))


if __name__ == "__main__":
    unittest.main()
