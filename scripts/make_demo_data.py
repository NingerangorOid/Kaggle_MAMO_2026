#!/usr/bin/env python3
"""Generate explicitly synthetic data OUTSIDE data/. Never submit to Kaggle."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_demo(output, skus=1656):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    months = pd.period_range("2019-01", periods=38, freq="M")
    scales = np.exp(rng.normal(2, 1.8, skus))
    phase = rng.uniform(0, 2 * np.pi, skus)
    rows = []
    for i in range(skus):
        for t, month in enumerate(months[:35]):
            level = scales[i] * (1 + 0.01 * t) * (1 + 0.25 * np.sin(2 * np.pi * month.month / 12 + phase[i]))
            value = max(0, round(level + rng.normal(0, scales[i] * 0.2)))
            if rng.random() < 0.18:
                value = 0
            if rng.random() < 0.01:
                value = -round(scales[i] * 0.1)
            if i < 3:
                value = 0
            rows.append({"sku_id": i, "month": str(month), "sales": value, "unit": f"unit_{i % 14}"})
    pd.DataFrame(rows).to_csv(output / "train.csv", index=False)
    ids = [f"{i}_{month}" for i in range(skus) for month in months[35:]]
    pd.DataFrame({"id": ids}).to_csv(output / "test.csv", index=False)
    pd.DataFrame({"id": ids, "prediction": 0}).to_csv(output / "sample_submission.csv", index=False)
    (output / "SYNTHETIC_ONLY.txt").write_text("SYNTHETIC TEST DATA. NOT THE COMPETITION DATA. NEVER SUBMIT THESE PREDICTIONS.\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("local/demo_data"))
    args = parser.parse_args()
    make_demo(args.output)
    print(f"Synthetic data saved to {args.output}; NOT competition data.")
