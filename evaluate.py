"""Evaluate a fixed SUTD-TrafficQA subset, writing real predictions incrementally."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from traffic_vqa.dataset import Q_TYPES, iter_records
from traffic_vqa.model import DEFAULT_MODEL, QwenVideoQA, parse_choice
from traffic_vqa.video import extract_frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--strategy", choices=["uniform", "early"], default="uniform")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=Path("outputs/uniform"))
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error("--max-samples 必须大于 0")
    rows = [record for record in iter_records(args.annotations)
            if (args.videos / record.filename).is_file()][:args.max_samples]
    if not rows:
        parser.error("没有匹配的视频。先运行 prepare.py，检查文件名和路径。")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(json.dumps(
        {"record_ids": [r.record_id for r in rows], "model": args.model_id,
         "frames": args.frames, "strategy": args.strategy}, indent=2
    ), encoding="utf-8")

    model = QwenVideoQA(args.model_id)
    correct = Counter()
    total = Counter()
    errors = 0
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for record in rows:
            result = {"record_id": record.record_id, "filename": record.filename,
                      "q_type": record.q_type, "gold_index": record.answer,
                      "predicted_index": None, "raw_response": "", "error": None}
            try:
                with tempfile.TemporaryDirectory(prefix="trafficqa_frames_") as tmp:
                    frames = extract_frames(args.videos / record.filename, Path(tmp),
                                            args.frames, args.strategy)
                    result["timestamps"] = [round(frame.timestamp, 3) for frame in frames]
                    result["raw_response"] = model.answer(frames, record.question, record.options)
                prediction = parse_choice(result["raw_response"], record.options)
                result["predicted_index"] = prediction
                total[record.q_type] += 1
                correct[record.q_type] += prediction == record.answer
            except Exception as exc:
                errors += 1
                result["error"] = f"{type(exc).__name__}: {exc}"
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(f"record {record.record_id}: {result['predicted_index']} / {record.answer}")

    evaluated = sum(total.values())
    summary = {
        "model": args.model_id, "strategy": args.strategy, "frames": args.frames,
        "selected": len(rows), "processed": evaluated, "failed": errors,
        "accuracy_processed": sum(correct.values()) / evaluated if evaluated else None,
        "accuracy_all_selected": sum(correct.values()) / len(rows),
        "by_q_type": {name: {"label": Q_TYPES[name], "n": total[name],
                             "correct": correct[name],
                             "accuracy": correct[name] / total[name] if total[name] else None}
                      for name in Q_TYPES},
        "note": "空输出或无法解析的模型回答计为答错；处理失败另计 failed。",
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
