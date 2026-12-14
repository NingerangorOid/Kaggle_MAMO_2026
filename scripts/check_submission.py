#!/usr/bin/env python3
"""Validate shape, order, uniqueness and numeric output; no hidden labels needed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def check(submission, reference, expected_rows=4968):
    result = pd.read_csv(submission, dtype={"id": str})
    template = pd.read_csv(reference, dtype={"id": str})
    assert list(result.columns) == ["id", "prediction"], "Expected exactly id,prediction"
    assert len(result) == expected_rows, f"Expected {expected_rows} rows"
    assert result.id.notna().all() and not result.id.duplicated().any(), "Missing or duplicate ids"
    assert result.id.tolist() == template.id.tolist(), "Id values/order differ from reference"
    values = pd.to_numeric(result.prediction, errors="raise").to_numpy()
    assert np.isfinite(values).all(), "NaN or infinite predictions"
    print(f"OK: {len(result)} rows, exact ids/order, finite predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("data/sample_submission.csv"))
    args = parser.parse_args()
    check(args.submission, args.reference)
