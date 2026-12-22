"""Offline checks for fixed selection and summary statistics (v0.2)."""

import json
import tempfile
import unittest
from pathlib import Path

from traffic_vqa.dataset import QARecord
from traffic_vqa.evaluation import summarize
from traffic_vqa.selection import (
    build_selection_payload,
    load_record_ids,
    stratified_selection,
)


def make_record(record_id, q_type, filename, answer=0):
    return QARecord(
        record_id=record_id, vid_id=record_id, filename=filename, perspective=1,
        question="What happens?", q_type=q_type,
        options=("A", "B", "", ""), answer=answer,
    )


class SelectionTests(unittest.TestCase):
    def test_stratified_selection_balances_types_with_distinct_videos(self):
        records = []
        for i, q_type in enumerate("UUAAFFRRCCII"):
            records.append(make_record(i + 1, q_type, f"{q_type.lower()}{i}.mp4"))
        chosen = stratified_selection(records, per_type=2)
        self.assertEqual(len(chosen), 12)
        self.assertEqual([r.q_type for r in chosen].count("U"), 2)
        self.assertEqual(len({r.q_type for r in chosen}), 6)
        self.assertEqual(len({r.filename for r in chosen}), 12)
        # 同一题型按标注顺序取最先出现的记录
        self.assertEqual([r.record_id for r in chosen if r.q_type == "U"],
                         [1, 2])

    def test_stratified_selection_skips_repeated_video(self):
        records = [
            make_record(1, "U", "shared.mp4"),
            make_record(2, "U", "shared.mp4"),
            make_record(3, "U", "other.mp4"),
            make_record(4, "A", "third.mp4"),
        ]
        chosen = stratified_selection(records, per_type=1, q_types=("U", "A"))
        self.assertEqual([r.record_id for r in chosen], [1, 4])
        chosen = stratified_selection(records[:3], per_type=2, q_types=("U",))
        self.assertEqual([r.record_id for r in chosen], [1, 3])

    def test_stratified_selection_rejects_insufficient_type(self):
        records = [make_record(1, "U", "a.mp4")]
        with self.assertRaisesRegex(ValueError, "不足"):
            stratified_selection(records, per_type=2, q_types=("U",))

    def test_selection_payload_round_trip(self):
        records = [make_record(1, "U", "a.mp4"), make_record(2, "A", "b.mp4")]
        payload = build_selection_payload(records, per_type=1, annotation_name="R2_test.jsonl")
        self.assertEqual(payload["record_ids"], [1, 2])
        self.assertEqual(payload["records"][0]["vid_filename"], "a.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selection.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(load_record_ids(path), [1, 2])
            path.write_text(json.dumps([5, 6]), encoding="utf-8")
            self.assertEqual(load_record_ids(path), [5, 6])
            path.write_text(json.dumps([5, 5]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重复"):
                load_record_ids(path)


class SummaryTests(unittest.TestCase):
    def test_summary_counts_failed_and_parse_failed(self):
        results = [
            {"record_id": 1, "q_type": "U", "gold_index": 0, "predicted_index": 0,
             "error": None, "elapsed_seconds": 2.0},
            {"record_id": 2, "q_type": "A", "gold_index": 0, "predicted_index": 1,
             "error": None, "elapsed_seconds": 4.0},
            {"record_id": 3, "q_type": "F", "gold_index": 1, "predicted_index": None,
             "error": None, "elapsed_seconds": 3.0},
            {"record_id": 4, "q_type": "C", "gold_index": 0, "predicted_index": None,
             "error": "FileNotFoundError: x.mp4", "elapsed_seconds": 0.5},
        ]
        summary = summarize(results, {"model": "dummy"})
        self.assertEqual(summary["selected"], 4)
        self.assertEqual(summary["processed"], 3)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["parse_failed"], 1)
        self.assertAlmostEqual(summary["accuracy_processed"], 1 / 3)
        self.assertAlmostEqual(summary["accuracy_all_selected"], 1 / 4)
        self.assertEqual(summary["by_q_type"]["U"]["correct"], 1)
        self.assertEqual(summary["by_q_type"]["A"]["accuracy"], 0.0)
        self.assertEqual(summary["by_q_type"]["F"]["parse_failed"], 1)
        self.assertEqual(summary["by_q_type"]["C"]["selected"], 1)
        self.assertEqual(summary["by_q_type"]["C"]["n"], 0)
        self.assertIsNone(summary["by_q_type"]["C"]["accuracy"])
        self.assertAlmostEqual(summary["elapsed_seconds"]["mean_per_processed"], 3.0)
        self.assertEqual(summary["model"], "dummy")


if __name__ == "__main__":
    unittest.main()
