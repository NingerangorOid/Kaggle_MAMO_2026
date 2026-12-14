#!/usr/bin/env python3
"""Run from repository root: python run.py all."""

# итак, признаков много, 5 групп
# 1. лаги: срезы за текущий месяц t, или за t-1, t-2, t-3, t-6, t-11 (чтобы весь первый год охватить), t-12
#
# 2. скользящие статистики (за последние 3, 6, 12 месяцев): среднее, медиана, станд откл, мин+макс,
# доля ненулевых продаж для текущего товара за месяц в исходных данных
# (правило постобработки прогноза, как фильтр при расчёте метрики MASE)
#
# 3. тренды:
# отношения и разности окон (срезов за 3/6/12 месяцев)
# это всё в features.py
#
# 4. Календарные и сезонные признаки (Cyclical Encoding)
# Чтобы модель знала, на какие именно месяцы года строится прогноз (t+1, t+2, t+3),
# номер каждого месяца кодируется через синус и косинус, таким образом переводим календарь в окружность
# чтобы рядом январь и декабрь поставить
#
# 5. Категориальные и масштабные признаки товара
# OHE (One-Hot Encoding) создает 14 бинарных столбцов, указывающих, в чём измеряется товар (штуки, килограммы и т. д.).
# точнее, переводит штуки в некий численный коэффициент
#
# Доля товара в общем объёме
# в данном случае абсолютный годовой масштаб товара вместо SKU Share, могли бы его взять но данные слишком неоднородные,
# 14 единиц измерения разных, нельзя поделить штуки на литры

# Set before NumPy import, not after loading a BLAS library.
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sku_forecast.data import read_panel
from sku_forecast.pipeline import generate_report, predict_saved, train_final, validation, write_json


def main():
    parser = argparse.ArgumentParser(description="CPU SKU forecasting. Inputs stay in data/.")
    parser.add_argument("command", choices=["inspect", "validate", "train", "predict", "all"])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "REPORT.md")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["horizon"] != 3 or config["seasonality"] != 12 or config["min_history"] < 12:
        raise ValueError("This implementation requires horizon=3, seasonality=12 and min_history>=12.")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    started = time.perf_counter()
    panel = read_panel(args.data_dir, config)
    if args.command == "inspect":
        print(json.dumps(panel.manifest, ensure_ascii=False, indent=2))
        return
    args.artifacts.mkdir(parents=True, exist_ok=True)
    write_json(args.artifacts / "data_audit.json", panel.manifest)
    if args.command in {"validate", "all"}:
        metrics, selected = validation(panel, config, args.artifacts)
        generate_report(panel, metrics, selected, args.report)
    if args.command in {"train", "all"}:
        train_final(panel, config, args.artifacts, args.output)
    if args.command == "predict":
        predict_saved(panel, config, args.artifacts, args.output)
    print(f"Elapsed {time.perf_counter()-started:.2f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
