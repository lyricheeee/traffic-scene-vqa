"""Evaluate a fixed SUTD-TrafficQA selection, writing real predictions incrementally."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from traffic_vqa.dataset import QARecord, iter_records
from traffic_vqa.evaluation import collect_environment, summarize
from traffic_vqa.model import DEFAULT_MODEL, QwenVideoQA, parse_choice
from traffic_vqa.selection import load_record_ids
from traffic_vqa.video import extract_frames


def choose_rows(args: argparse.Namespace) -> list[QARecord]:
    records = list(iter_records(args.annotations))
    if args.selection_file:
        by_id = {record.record_id: record for record in records}
        ids = load_record_ids(args.selection_file)
        missing = [record_id for record_id in ids if record_id not in by_id]
        if missing:
            raise SystemExit(f"选样清单中的 record_id 不在标注中: {missing[:10]}")
        return [by_id[record_id] for record_id in ids]
    return [record for record in records
            if (args.videos / record.filename).is_file()][:args.max_samples]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, default=None,
                        help="固定选样 JSON（record_ids）；提供后忽略 --max-samples")
    parser.add_argument("--max-samples", type=int, default=30,
                        help="未提供 --selection-file 时取前 N 条匹配视频的记录")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--strategy", choices=["uniform", "early"], default="uniform")
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="用 bitsandbytes NF4 4-bit 加载（显存约 8GB 时使用）")
    parser.add_argument("--save-frames", action="store_true",
                        help="把送入模型的抽帧保存到 <out>/frames/<record_id>/ 便于案例核查")
    parser.add_argument("--out", type=Path, default=Path("outputs/uniform"))
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error("--max-samples 必须大于 0")
    rows = choose_rows(args)
    if not rows:
        parser.error("没有匹配的视频。先运行 prepare.py，检查文件名和路径。")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(json.dumps(
        {"record_ids": [record.record_id for record in rows],
         "selection_file": str(args.selection_file) if args.selection_file else None,
         "model": args.model_id, "frames": args.frames, "strategy": args.strategy,
         "max_pixels": args.max_pixels, "max_width": args.max_width},
        ensure_ascii=False, indent=2
    ), encoding="utf-8")

    load_start = time.perf_counter()
    model = QwenVideoQA(args.model_id, max_pixels=args.max_pixels,
                        load_in_4bit=args.load_in_4bit)
    model_load_seconds = round(time.perf_counter() - load_start, 3)

    results: list[dict] = []
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for record in rows:
            result = {"record_id": record.record_id, "filename": record.filename,
                      "q_type": record.q_type, "gold_index": record.answer,
                      "predicted_index": None, "parse_ok": False,
                      "raw_response": "", "timestamps": [],
                      "elapsed_seconds": None, "error": None}
            started = time.perf_counter()
            try:
                video = args.videos / record.filename
                if not video.is_file():
                    raise FileNotFoundError(f"视频文件不存在: {record.filename}")
                with tempfile.TemporaryDirectory(prefix="trafficqa_frames_") as tmp:
                    frames = extract_frames(video, Path(tmp), args.frames,
                                            args.strategy, max_width=args.max_width)
                    result["timestamps"] = [round(frame.timestamp, 3) for frame in frames]
                    if args.save_frames:
                        frame_dir = args.out / "frames" / str(record.record_id)
                        frame_dir.mkdir(parents=True, exist_ok=True)
                        for frame in frames:
                            shutil.copy2(frame.path, frame_dir / frame.path.name)
                    result["raw_response"] = model.answer(
                        frames, record.question, record.options
                    )
                prediction = parse_choice(result["raw_response"], record.options)
                result["predicted_index"] = prediction
                result["parse_ok"] = prediction is not None
            except Exception as exc:  # noqa: BLE001 - recorded per record
                result["error"] = f"{type(exc).__name__}: {exc}"
            result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            results.append(result)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(f"record {record.record_id}: {result['predicted_index']} / "
                  f"{record.answer} ({result['elapsed_seconds']}s)"
                  + (f" ERROR {result['error']}" if result["error"] else ""))

    peak_vram_mb = None
    try:
        import torch

        if torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except Exception:  # noqa: BLE001 - optional reporting only
        pass
    meta = {
        "version": "v0.2",
        "model": args.model_id,
        "strategy": args.strategy,
        "frames": args.frames,
        "max_pixels": args.max_pixels,
        "max_width": args.max_width,
        "load_in_4bit": args.load_in_4bit,
        "selection_file": str(args.selection_file) if args.selection_file else None,
        "model_load_seconds": model_load_seconds,
        "peak_vram_allocated_mb": peak_vram_mb,
        "environment": collect_environment(),
    }
    summary = summarize(results, meta)
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
