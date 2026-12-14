#!/usr/bin/env python3
"""Create an experiment without modifying the submitted model configuration."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--hidden", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if not 1 <= args.hidden <= 256:
    raise ValueError("hidden must be between 1 and 256")
config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
config["neural"]["hidden"] = args.hidden
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(args.output)
