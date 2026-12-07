#!/usr/bin/env python3
"""Combine independent timing runs without discarding their raw observations."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runs = [json.loads(path.read_text()) for path in args.inputs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": runs}, indent=2, allow_nan=False) + "\n")
    print(f"wrote {len(runs)} runs to {args.output}")


if __name__ == "__main__":
    main()

