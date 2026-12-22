"""Pure summarization helpers for evaluation outputs (offline-testable)."""

from __future__ import annotations

import platform
import subprocess
from collections import Counter
from typing import Sequence

from .dataset import Q_TYPES


def summarize(results: Sequence[dict], meta: dict) -> dict:
    """Build the summary dict from per-record result rows.

    ``results`` rows use the schema written to ``predictions.jsonl``:
    ``record_id``, ``q_type``, ``gold_index``, ``predicted_index``, ``error``,
    ``elapsed_seconds``.  Accuracy follows v0.1: an empty or unparsable
    response counts as a wrong answer for a processed record, while a
    processing failure is counted separately (``failed``) and only enters
    ``accuracy_all_selected``.
    """
    selected = len(results)
    processed = [row for row in results if not row.get("error")]
    failed = selected - len(processed)
    correct = sum(1 for row in processed
                  if row.get("predicted_index") == row.get("gold_index"))
    parse_failed = sum(1 for row in processed
                       if row.get("predicted_index") is None)
    selected_by_type = Counter(row["q_type"] for row in results)
    processed_by_type = Counter(row["q_type"] for row in processed)
    correct_by_type = Counter(
        row["q_type"] for row in processed
        if row.get("predicted_index") == row.get("gold_index")
    )
    parse_failed_by_type = Counter(
        row["q_type"] for row in processed if row.get("predicted_index") is None
    )
    times = [float(row["elapsed_seconds"]) for row in processed
             if row.get("elapsed_seconds") is not None]
    summary = {
        "selected": selected,
        "processed": len(processed),
        "failed": failed,
        "correct": correct,
        "parse_failed": parse_failed,
        "accuracy_processed": correct / len(processed) if processed else None,
        "accuracy_all_selected": correct / selected if selected else None,
        "by_q_type": {
            name: {
                "label": Q_TYPES[name],
                "selected": selected_by_type.get(name, 0),
                "n": processed_by_type.get(name, 0),
                "correct": correct_by_type.get(name, 0),
                "parse_failed": parse_failed_by_type.get(name, 0),
                "accuracy": (correct_by_type.get(name, 0) / processed_by_type[name]
                             if processed_by_type.get(name) else None),
            }
            for name in Q_TYPES
        },
        "elapsed_seconds": {
            "total_processed": round(sum(times), 3) if times else None,
            "mean_per_processed": round(sum(times) / len(times), 3) if times else None,
        },
        "note": "空输出或无法解析的模型回答计为答错（计入 parse_failed）；处理失败另计 failed，仅进入 accuracy_all_selected 分母。",
    }
    summary.update(meta)
    return summary


def collect_environment() -> dict:
    """Best-effort versions of the runtime used for a run."""
    env: dict[str, str | None] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    for module_name in ("torch", "transformers", "qwen_vl_utils"):
        try:
            module = __import__(module_name)
            env[module_name] = getattr(module, "__version__", "installed")
        except Exception:  # noqa: BLE001 - optional reporting only
            env[module_name] = None
    try:
        import torch

        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True,
                                text=True, timeout=10)
        env["ffmpeg"] = result.stdout.splitlines()[0] if result.stdout else None
    except Exception:  # noqa: BLE001
        env["ffmpeg"] = None
    return env
