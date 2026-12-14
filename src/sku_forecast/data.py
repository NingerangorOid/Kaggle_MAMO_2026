"""Strict input validation: unknown/missing observations are never silently zeros."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import re

import numpy as np
import pandas as pd


@dataclass
class Panel:
    values: np.ndarray  # SKU x month
    skus: list[str]
    months: pd.PeriodIndex
    test: pd.DataFrame
    units: np.ndarray
    manifest: dict


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _column(frame, explicit, candidates, label, optional=False):
    if explicit:
        if explicit not in frame:
            raise ValueError(f"Configured {label} column {explicit!r} is absent.")
        return explicit
    lookup = {str(c).strip().lower(): c for c in frame.columns}
    found = [lookup[c] for c in candidates if c in lookup]
    if found:
        return found[0]
    if optional:
        return None
    raise ValueError(f"Cannot detect {label}: columns={list(frame.columns)}. Set columns in config.json.")


def split_ids(ids):
    parsed = ids.astype(str).str.extract(r"^(.*)_(\d{4}-\d{2})$")
    if parsed.isna().any().any():
        raise ValueError("id must end with _YYYY-MM, for example 0_2021-12.")
    return parsed[0].astype(str), pd.PeriodIndex(parsed[1], freq="M")


def read_panel(data_dir, config):
    data_dir = Path(data_dir)
    required = [data_dir / "train.csv", data_dir / "test.csv"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required company data not found: {path.resolve()}")
    train, test = [pd.read_csv(p, dtype=str, encoding="utf-8-sig") for p in required]
    cols = config.get("columns", {})
    sku_col = _column(train, cols.get("sku"),
                      ["sku_id", "sku", "item_id", "product_id", "номенклатура"], "sku", True)
    month_col = _column(train, cols.get("month"),
                        ["month", "date", "year_month", "period", "месяц"], "month", True)
    wide_columns = sorted(c for c in train if re.fullmatch(r"\d{4}-\d{2}", c))
    target_col = None
    if sku_col is not None and wide_columns:
        if train[sku_col].duplicated().any():
            raise ValueError("Duplicate SKU rows in wide training table.")
        melted = train.melt(id_vars=sku_col, value_vars=wide_columns, var_name="month", value_name="sales")
        sku = melted[sku_col].astype(str)
        months = pd.PeriodIndex(melted["month"], freq="M")
        target_values = pd.to_numeric(melted["sales"], errors="raise").to_numpy()
    elif sku_col is not None and month_col is not None:
        sku = train[sku_col].astype(str)
        months = pd.PeriodIndex(pd.to_datetime(train[month_col].astype(str)), freq="M")
    elif "id" in train:
        sku, months = split_ids(train["id"])
    else:
        raise ValueError("Need separate SKU/month columns or composite id. Configure config.json.")
    if not wide_columns:
        target_col = _column(train, cols.get("target"),
                             ["sales", "quantity", "target", "qty", "sales_qty", "y", "count", "продажи"], "target")
        target_values = pd.to_numeric(train[target_col], errors="raise").to_numpy()
    unit_col = _column(train, cols.get("unit"),
                       ["unit", "uom", "unit_id", "unit_name", "measure_unit", "единица"], "unit", True)
    tidy = pd.DataFrame({"sku": sku.to_numpy(), "month": months,
                         "sales": target_values})
    if tidy[["sku", "month", "sales"]].isna().any().any() or not np.isfinite(tidy.sales).all():
        raise ValueError("Training data has missing/nonfinite keys or sales.")
    if tidy.duplicated(["sku", "month"]).any():
        raise ValueError("Duplicate SKU/month rows; confirm source semantics before aggregation.")
    wide = tidy.pivot(index="sku", columns="month", values="sales")
    ordered_skus = sorted(wide.index, key=lambda s: (0, int(s)) if re.fullmatch(r"\d+", s) else (1, s))
    all_months = pd.period_range(tidy.month.min(), tidy.month.max(), freq="M")
    wide = wide.reindex(index=ordered_skus, columns=all_months)
    if wide.isna().any().any():
        raise ValueError("Panel has missing SKU/month observations. Missing is not equivalent to zero.")
    if "id" not in test:
        raise ValueError("test.csv must contain id.")
    test = test.copy()
    test["id"] = test["id"].astype(str)
    test["sku"], test_months = split_ids(test["id"])
    test["month"] = test_months
    if test.id.duplicated().any() or test.duplicated(["sku", "month"]).any():
        raise ValueError("Duplicate test ids or SKU/month keys.")
    horizon = config["horizon"]
    future = pd.period_range(all_months[-1] + 1, periods=horizon, freq="M")
    expected = {(s, m) for s in ordered_skus for m in future}
    if set(zip(test.sku, test.month)) != expected:
        raise ValueError("Test must contain exactly every training SKU in the next three months.")
    for key, actual in [("expected_skus", len(ordered_skus)), ("expected_months", len(all_months)),
                        ("expected_submission_rows", len(test))]:
        if config.get(key) is not None and config[key] != actual:
            raise ValueError(f"{key}: configured {config[key]}, observed {actual}.")
    sample_path = data_dir / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path, dtype={"id": str})
        if list(sample.columns) != ["id", "prediction"] or sample.id.duplicated().any():
            raise ValueError("Invalid sample submission columns/ids.")
        if set(sample.id) != set(test.id):
            raise ValueError("Test and sample submission id sets differ.")
        test = test.set_index("id").loc[sample.id].reset_index()
    units = np.zeros(len(ordered_skus), dtype=np.int64)
    if unit_col:
        unit_skus = train[sku_col].astype(str).to_numpy() if sku_col else sku.to_numpy()
        unit_frame = pd.DataFrame({"sku": unit_skus, "unit": train[unit_col].astype(str)})
        if unit_frame.groupby("sku").unit.nunique().max() > 1:
            raise ValueError("A SKU changes measurement units over time.")
        unit_map = unit_frame.groupby("sku").unit.first().reindex(ordered_skus)
        units = pd.factorize(unit_map, sort=True)[0]
    values = wide.to_numpy(dtype=np.float64)
    manifest = {
        "files_sha256": {p.name: sha256(p) for p in [*required, sample_path] if p.exists()},
        "columns": {"sku": sku_col, "month": month_col, "target": target_col, "unit": unit_col},
        "n_skus": len(ordered_skus), "n_months": len(all_months), "n_train_rows": len(train),
        "n_observations": len(tidy), "train_format": "wide" if wide_columns else "long",
        "n_test_rows": len(test), "start": str(all_months[0]), "end": str(all_months[-1]),
        "future_months": [str(m) for m in future], "zero_fraction": float((values == 0).mean()),
        "negative_fraction": float((values < 0).mean()),
        "all_zero_skus": int(np.all(values == 0, axis=1).sum()),
        "n_units": int(len(set(units))),
        "top10_absolute_volume_share": float(np.sort(np.abs(values).sum(axis=1))[-10:].sum() / np.abs(values).sum()),
    }
    evaluator = data_dir / "evaluate_sku.py"
    if evaluator.exists():
        manifest["official_evaluator_sha256"] = sha256(evaluator)
    return Panel(values, ordered_skus, all_months, test, units, manifest)


def write_submission(panel, predictions, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    predictions = np.asarray(predictions)
    if predictions.shape != (len(panel.skus), 3) or not np.isfinite(predictions).all():
        raise ValueError("Prediction matrix must be finite with shape (n_skus, 3).")
    lookup = {(s, panel.months[-1] + h + 1): predictions[i, h]
              for i, s in enumerate(panel.skus) for h in range(3)}
    result = pd.DataFrame({"id": panel.test.id,
                           "prediction": [lookup[(s, m)] for s, m in zip(panel.test.sku, panel.test.month)]})
    # Do not clip returns or round quantities. CSV order follows sample/test exactly.
    result.to_csv(path, index=False, float_format="%.10f", lineterminator="\n")
    return result
