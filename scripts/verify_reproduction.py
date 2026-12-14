#!/usr/bin/env python3
"""Retrain in a temporary directory and compare to the actual saved predictions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--reference", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    (ROOT / "local").mkdir(exist_ok=True)
    tmp = ROOT / "local" / f"sku_reproduction_{uuid.uuid4().hex}"
    tmp.mkdir()
    dest = Path(tmp)
    subprocess.run([sys.executable, str(ROOT / "run.py"), "all", "--data-dir", str(args.data_dir.resolve()),
                    "--config", str(args.config.resolve()), "--artifacts", str(dest / "artifacts"),
                    "--output", str(dest / "submission.csv"), "--report", str(dest / "REPORT.md")], check=True)
    import numpy as np
    import pandas as pd
    original = pd.read_csv(args.reference)
    repeated = pd.read_csv(dest / "submission.csv")
    if not original.id.equals(repeated.id):
        raise AssertionError("Reproduced ids/order differ")
    diff = np.abs(original.prediction.to_numpy() - repeated.prediction.to_numpy())
    # Bound is relative to prediction magnitudes, not hidden Kaggle labels.
    tolerance = 1e-8 * max(1.0, float(np.abs(original.prediction).max()))
    if diff.max() > tolerance:
        raise AssertionError(f"Predictions differ: max_abs={diff.max()}, tolerance={tolerance}")
    same_bytes = args.reference.read_bytes() == (dest / "submission.csv").read_bytes()
    a = json.loads((args.artifacts / "selected.json").read_text(encoding="utf-8"))
    b = json.loads((dest / "artifacts" / "selected.json").read_text(encoding="utf-8"))
    if a["candidate"] != b["candidate"]:
        raise AssertionError("Model selection changed")
    print(f"OK: max_abs_difference={diff.max():.12g}; byte_identical={same_bytes}; candidate={a['candidate']}")
    print("This checks prediction reproducibility; hidden Kaggle WAPE cannot be measured without labels.")


if __name__ == "__main__":
    main()
