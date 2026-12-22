"""Create a fixed, stratified evaluation selection file from an annotation JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from traffic_vqa.dataset import iter_records
from traffic_vqa.selection import build_selection_payload, stratified_selection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--per-type", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = stratified_selection(iter_records(args.annotations), args.per_type)
    payload = build_selection_payload(rows, args.per_type, args.annotations.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"已写入 {args.out}: {len(rows)} 条记录，{len({r.filename for r in rows})} 个视频")
    for row in rows:
        print(f"{row.record_id}\t{row.q_type}\t{row.filename}")


if __name__ == "__main__":
    main()
