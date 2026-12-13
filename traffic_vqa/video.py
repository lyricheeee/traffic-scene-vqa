"""Sample video frames with ffprobe/ffmpeg without changing source videos."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Frame:
    timestamp: float
    path: Path


def video_duration(video: Path) -> float:
    command = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(video),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    duration = float(json.loads(result.stdout)["format"]["duration"])
    if duration <= 0:
        raise ValueError(f"视频时长无效: {video}")
    return duration


def sample_times(duration: float, count: int, strategy: str) -> list[float]:
    if count < 1 or count > 32 or duration <= 0:
        raise ValueError("帧数应为 1–32，时长须为正数")
    if strategy not in {"uniform", "early"}:
        raise ValueError("抽帧策略仅支持 uniform 或 early")
    fractions = [(i + 0.5) / count for i in range(count)]
    if strategy == "early":
        fractions = [x * x for x in fractions]
    last_safe_time = max(0.0, duration - 0.01)
    return [min(last_safe_time, max(0.0, duration * x)) for x in fractions]


def extract_frames(video: Path, output_dir: Path, count: int, strategy: str,
                   max_width: int = 960) -> list[Frame]:
    if max_width < 128:
        raise ValueError("max_width 至少为 128")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamps = sample_times(video_duration(video), count, strategy)
    frames = []
    for i, timestamp in enumerate(timestamps):
        path = output_dir / f"frame_{i:02d}.jpg"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{timestamp:.3f}", "-i", str(video),
            "-frames:v", "1", "-vf", f"scale='min({max_width},iw)':-2",
            str(path),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"抽帧失败: {video} @ {timestamp:.2f}s")
        frames.append(Frame(timestamp=timestamp, path=path))
    return frames
