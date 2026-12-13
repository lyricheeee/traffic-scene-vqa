"""Check the dataset and record how many questions have matching videos."""

import argparse
import json
from pathlib import Path

from traffic_vqa.dataset import inspect_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/preflight.json"))
    args = parser.parse_args()
    result = inspect_dataset(args.annotations, args.videos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
