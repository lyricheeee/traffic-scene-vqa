"""Read the official SUTD-TrafficQA R2 JSONL annotation format."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


Q_TYPES = {
    "U": "基础理解",
    "A": "事件归因",
    "F": "事件预测",
    "R": "逆向推理",
    "C": "反事实推理",
    "I": "事故反思",
}


@dataclass(frozen=True)
class QARecord:
    record_id: int
    vid_id: int
    filename: str
    perspective: int
    question: str
    q_type: str
    options: tuple[str, str, str, str]
    answer: int

    def __post_init__(self) -> None:
        if self.q_type not in Q_TYPES:
            raise ValueError(f"未知题型: {self.q_type}")
        if not 0 <= self.answer < 4 or not self.options[self.answer].strip():
            raise ValueError("答案索引越界或指向空选项")
        if not self.question.strip():
            raise ValueError("问题为空")
        if Path(self.filename).name != self.filename or not self.filename.lower().endswith(".mp4"):
            raise ValueError("视频文件名无效")


def iter_records(path: Path) -> Iterator[QARecord]:
    """Yield records; the first JSON array may be the official column header."""
    with Path(path).open(encoding="utf-8") as handle:
        first_nonempty = True
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                values = json.loads(line)
                if first_nonempty and isinstance(values, list) and values[:3] == [
                    "record_id", "vid_id", "vid_filename"
                ]:
                    first_nonempty = False
                    continue
                first_nonempty = False
                if not isinstance(values, list) or len(values) != 11:
                    raise ValueError("预期包含 11 列的 JSON 数组")
                yield QARecord(
                    record_id=int(values[0]),
                    vid_id=int(values[1]),
                    filename=str(values[2]),
                    perspective=int(values[3]),
                    question=str(values[4]),
                    q_type=str(values[5]),
                    options=tuple(str(x) for x in values[6:10]),
                    answer=int(values[10]),
                )
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc


def inspect_dataset(annotation: Path, video_dir: Path) -> dict:
    counts: Counter[str] = Counter()
    total = matched = 0
    missing = set()
    for record in iter_records(annotation):
        total += 1
        counts[record.q_type] += 1
        if (video_dir / record.filename).is_file():
            matched += 1
        else:
            missing.add(record.filename)
    return {
        "annotation_file": str(annotation),
        "video_dir": str(video_dir),
        "questions": total,
        "questions_with_video": matched,
        "distinct_missing_videos": len(missing),
        "by_q_type": dict(sorted(counts.items())),
    }
