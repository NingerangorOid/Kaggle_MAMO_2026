#!/usr/bin/env python3
"""Cross-check local metrics against the unchanged organizer's evaluate_sku.py."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sku_forecast.data import read_panel, sha256
from sku_forecast.metrics import evaluate, mase_per_sku
from sku_forecast.pipeline import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    panel = read_panel(args.data_dir, config)
    origin = config["holdout_origin"]
    spec = importlib.util.spec_from_file_location("official_evaluator", ROOT / "tools" / "evaluate_sku.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    history, actuals = official.split_history(pd.read_csv(args.data_dir / "train.csv"), str(panel.months[origin - 1]))
    submission = pd.read_csv(args.artifacts / "validation_submission.csv")
    evaluation = official.build_evaluation(actuals, submission)
    official_wape = official.compute_wape(evaluation.actual.to_numpy(), evaluation.prediction.to_numpy())
    official_mase = official.compute_mase_per_sku(history, evaluation)
    ids = [f"{sku}_{month}" for sku in panel.skus for month in panel.months[origin:origin + 3]]
    pred = submission.set_index("id").loc[ids].prediction.to_numpy().reshape(-1, 3)
    local_mase = mase_per_sku(panel.values[:, :origin], panel.values[:, origin:origin + 3], pred, 12)
    local = evaluate(panel.values[:, :origin], panel.values[:, origin:origin + 3], pred, 12)
    local_series = pd.Series(local_mase, index=[int(s) for s in panel.skus]).dropna()
    np.testing.assert_allclose(local_series.loc[official_mase.index], official_mase, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(local["wape"], official_wape, atol=1e-12, rtol=1e-12)
    result = {"matched": True, "cutoff": str(panel.months[origin - 1]), "wape": official_wape,
              "mase_median": float(official_mase.median()),
              "mase_lt1_share": float((official_mase < 1).mean()), "mase_valid_skus": len(official_mase),
              "evaluator_sha256": sha256(ROOT / "tools" / "evaluate_sku.py")}
    write_json(args.artifacts / "official_metrics_check.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
