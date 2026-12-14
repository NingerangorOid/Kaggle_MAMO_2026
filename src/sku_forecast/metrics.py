"""Transparent local WAPE and MASE; official evaluator takes precedence."""

import numpy as np


def wape(actual, prediction):
    denom = np.abs(actual).sum()
    error = np.abs(np.asarray(actual) - prediction).sum()
    if denom == 0:
        raise ValueError("WAPE is undefined when actual absolute volume is zero.")
    return float(error / denom)


def mase_per_sku(history, actual, prediction, seasonality=12):
    """Scale comes ONLY from training. A constant series has undefined MASE."""
    if history.shape[1] <= seasonality:
        raise ValueError("MASE requires more training observations than seasonality.")
    scale = np.abs(history[:, seasonality:] - history[:, :-seasonality]).mean(axis=1)
    mae = np.abs(np.asarray(actual) - prediction).mean(axis=1)
    scores = np.full(len(scale), np.nan)
    valid = scale > 0
    scores[valid] = mae[valid] / scale[valid]
    return scores


def evaluate(history, actual, prediction, seasonality=12):
    scores = mase_per_sku(history, actual, prediction, seasonality)
    valid = np.isfinite(scores)
    return {"wape": wape(actual, prediction),
            "mase_median": float(np.median(scores[valid])) if valid.any() else None,
            "mase_lt1_share": float((scores[valid] < 1).mean()) if valid.any() else None,
            "mase_valid_skus": int(valid.sum()), "mase_undefined_skus": int((~valid).sum()),
            "mase_seasonality": seasonality}
