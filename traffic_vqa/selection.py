"""Deterministic, fixed sample selection shared by every ablation run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from .dataset import Q_TYPES, QARecord


SELECTION_RULE = (
    "按标注文件顺序遍历记录，对六类题型依次各选前 per_type 条，"
    "并要求同一批样本内视频文件名互不重复；选择只依赖标注顺序，"
    "不依赖本地已下载哪些视频。"
)


def stratified_selection(records: Iterable[QARecord], per_type: int,
                         q_types: Sequence[str] = tuple(Q_TYPES)) -> list[QARecord]:
    """Pick the first ``per_type`` records of each q_type in annotation order.

    All records in one selection use distinct video files.  Raises ValueError
    when any requested q_type has fewer eligible records than ``per_type``.
    """
    if per_type < 1:
        raise ValueError("per_type 必须大于 0")
    records = list(records)
    unknown = [name for name in q_types if name not in Q_TYPES]
    if unknown:
        raise ValueError(f"未知题型: {unknown}")
    chosen: list[QARecord] = []
    used_videos: set[str] = set()
    for q_type in q_types:
        picked = 0
        for record in records:
            if record.q_type != q_type or record.filename in used_videos:
                continue
            chosen.append(record)
            used_videos.add(record.filename)
            picked += 1
            if picked == per_type:
                break
        if picked < per_type:
            raise ValueError(f"题型 {q_type} 可用记录不足: {picked}/{per_type}")
    return chosen


def build_selection_payload(rows: Sequence[QARecord], per_type: int,
                            annotation_name: str) -> dict:
    """Serializable selection file: record_ids plus readable metadata."""
    return {
        "name": f"stratified_{len(rows)}",
        "source": annotation_name,
        "rule": SELECTION_RULE,
        "per_type": per_type,
        "q_types": list(Q_TYPES),
        "record_ids": [row.record_id for row in rows],
        "records": [
            {"record_id": row.record_id, "q_type": row.q_type,
             "vid_filename": row.filename}
            for row in rows
        ],
    }


def load_record_ids(path: Path) -> list[int]:
    """Load record ids from a selection JSON (``{"record_ids": [...]}`` or a list)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("record_ids")
    if not isinstance(data, list) or not all(isinstance(x, int) for x in data):
        raise ValueError(f"选样清单格式无效: {path}")
    if len(set(data)) != len(data):
        raise ValueError(f"选样清单包含重复 record_id: {path}")
    return data
