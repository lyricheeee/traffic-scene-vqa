"""Fetch the selected videos from the official SUTD-TrafficQA raw_videos.zip.

The official archive (Google Drive folder on the project download page, ~12.8 GB)
stores each clip as ``compressed_videos/<vid_filename>``.  This optional helper
reads the zip directory with HTTP Range requests and downloads only the videos
needed by a selection JSON, so a fixed subset does not require the full 12.8 GB.

Usage (from the project root):

    pip install remotezip
    python tools/fetch_from_official_zip.py --annotations data/R2_test.jsonl \\
        --selection-file samples/v02_stratified30.json --out data/videos

The Google Drive link may need a network path that can reach drive.google.com.
Dataset use is restricted to non-commercial scientific research; do not
redistribute the downloaded videos.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from traffic_vqa.dataset import iter_records  # noqa: E402
from traffic_vqa.selection import load_record_ids  # noqa: E402

# File id of raw_videos.zip in the official download folder
# https://drive.google.com/drive/folders/1SQg8RCF7WoTuzp2j9SnHftX0OeI6gU8v
DEFAULT_ZIP_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1deF6GpPyUu7myDsSIdkwVMp4_lNKFwJM&export=download&confirm=t"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/videos"))
    parser.add_argument("--zip-url", default=DEFAULT_ZIP_URL)
    args = parser.parse_args()

    from remotezip import RemoteZip

    by_id = {record.record_id: record for record in iter_records(args.annotations)}
    ids = load_record_ids(args.selection_file)
    filenames = list(dict.fromkeys(by_id[record_id].filename for record_id in ids))
    args.out.mkdir(parents=True, exist_ok=True)

    archive = None
    for filename in filenames:
        destination = args.out / filename
        if destination.is_file() and destination.stat().st_size > 0:
            print(f"skip existing: {filename}")
            continue
        for attempt in range(5):
            try:
                if archive is None:
                    archive = RemoteZip(args.zip_url, support_suffix_range=True, timeout=120)
                data = archive.read("compressed_videos/" + filename)
                destination.write_bytes(data)
                print(f"ok {filename} ({len(data)} bytes)", flush=True)
                break
            except Exception as exc:  # noqa: BLE001 - network errors are retried
                print(f"retry {filename} attempt {attempt}: {type(exc).__name__}",
                      flush=True)
                archive = None
                time.sleep(3)
        else:
            raise SystemExit(f"下载失败: {filename}")
    if archive is not None:
        archive.close()


if __name__ == "__main__":
    main()
