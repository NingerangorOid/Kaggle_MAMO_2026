"""Rolling validation, frozen model selection, full-history training and inference."""

from pathlib import Path
import json
import platform
import random
import time

import numpy as np
import pandas as pd

from .data import read_panel, sha256, write_submission
from .features import make_features, statistical_forecasts, training_examples
from .metrics import evaluate, mase_per_sku
from .neural import ResidualMLP


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train_network(panel, cutoff, config):
    x, y, scale = training_examples(panel.values, panel.months, cutoff, config, panel.units)
    return ResidualMLP(config["neural"], config["seed"]).fit(x, y, scale)


def neural_forecast(panel, cutoff, network, config):
    x, scale, base = make_features(panel.values[:, :cutoff], (panel.months[cutoff - 1] + 1).month,
                                   config["horizon"], panel.units, len(set(panel.units)))
    pred = (base + scale * network.predict(x)).reshape(config["horizon"], -1).T
    # A completely inactive SKU has no evidence supporting nonzero demand.
    pred[np.all(panel.values[:, :cutoff] == 0, axis=1)] = 0
    return pred


def candidate_predictions(panel, cutoff, network, config):
    base = statistical_forecasts(panel.values[:, :cutoff], config["horizon"])
    nn = neural_forecast(panel, cutoff, network, config)
    result = {**base, "neural": nn}
    for name, pred in base.items():
        for weight in config["blend_weights"]:
            if 0 < weight < 1:
                result[f"blend:{name}:{weight:g}"] = (1 - weight) * pred + weight * nn
    return result


def validation(panel, config, artifact_dir):
    started = time.perf_counter()
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    origins = config["validation_origins"]
    holdout = config["holdout_origin"]
    horizon = config["horizon"]
    if sorted(set(origins)) != origins or not origins or max(origins) + horizon > holdout:
        raise ValueError("Tuning origins must be sorted, distinct and end before the holdout.")
    if holdout + horizon != panel.values.shape[1]:
        raise ValueError("Holdout must be the final horizon months in train.csv.")
    records, tuning_absolute_errors, tuning_denominator = [], {}, 0.0
    frozen_choice = None
    holdout_predictions = None
    for origin in [*origins, holdout]:
        if origin < config["min_history"] + horizon:
            raise ValueError("Validation origin is too early to train a neural network.")
        fold_start = time.perf_counter()
        is_holdout = origin == holdout
        print(f"Validation origin={origin}, target={panel.months[origin]}..{panel.months[origin+horizon-1]}", flush=True)
        network = train_network(panel, origin, config)
        predictions = candidate_predictions(panel, origin, network, config)
        history, actual = panel.values[:, :origin], panel.values[:, origin:origin + horizon]
        if is_holdout:
            # Choice was frozen using tuning folds ONLY, before evaluating holdout labels.
            frozen_choice = min(tuning_absolute_errors, key=lambda k: (tuning_absolute_errors[k], k))
            holdout_predictions = predictions[frozen_choice]
        else:
            tuning_denominator += float(np.abs(actual).sum())
        for name, prediction in predictions.items():
            score = evaluate(history, actual, prediction, config["mase_seasonality"])
            m1 = evaluate(history, actual, prediction, 1)
            records.append({"split": "holdout" if is_holdout else "tuning", "origin": origin,
                            "target_start": str(panel.months[origin]),
                            "target_end": str(panel.months[origin + horizon - 1]),
                            "model": name, **score, "mase1_median": m1["mase_median"],
                            "mase1_lt1_share": m1["mase_lt1_share"]})
            if not is_holdout:
                tuning_absolute_errors[name] = tuning_absolute_errors.get(name, 0) + float(np.abs(actual - prediction).sum())
        print(f"  Completed in {time.perf_counter()-fold_start:.1f}s; neural loss={network.losses[-1]:.6f}", flush=True)
    metrics = pd.DataFrame(records)
    metrics.to_csv(artifact_dir / "validation_metrics.csv", index=False, float_format="%.10f")
    ranked = [{"model": name, "pooled_wape": err / tuning_denominator}
              for name, err in sorted(tuning_absolute_errors.items(), key=lambda p: (p[1], p[0]))]
    write_json(artifact_dir / "tuning_ranking.json", ranked)
    selected = {"candidate": frozen_choice, "config": config, "data_manifest": panel.manifest,
                "selection": "minimum pooled tuning WAPE; final 3 months excluded from selection",
                "validation_seconds": round(time.perf_counter() - started, 3)}
    write_json(artifact_dir / "selected.json", selected)
    validation_rows = [{"id": f"{sku}_{panel.months[holdout + h]}",
                        "prediction": holdout_predictions[i, h]}
                       for i, sku in enumerate(panel.skus) for h in range(horizon)]
    pd.DataFrame(validation_rows).to_csv(artifact_dir / "validation_submission.csv", index=False,
                                       float_format="%.10f", lineterminator="\n")
    holdout_rows = metrics[(metrics.split == "holdout") & (metrics.model == frozen_choice)]
    print(f"Selected: {frozen_choice}; holdout WAPE={holdout_rows.wape.iloc[0]:.6f}", flush=True)
    return metrics, selected


def train_final(panel, config, artifact_dir, submission_path):
    started = time.perf_counter()
    artifact_dir = Path(artifact_dir)
    choice_path = artifact_dir / "selected.json"
    if not choice_path.exists():
        raise FileNotFoundError("Run validation first so that model selection is reproducible.")
    selected = json.loads(choice_path.read_text(encoding="utf-8"))
    if selected["config"] != config or selected["data_manifest"]["files_sha256"] != panel.manifest["files_sha256"]:
        raise ValueError("Config/input data changed since validation; repeat validation.")
    print("Training final neural model on all available history", flush=True)
    network = train_network(panel, panel.values.shape[1], config)
    network.save(artifact_dir / "neural_model.npz")
    predictions = candidate_predictions(panel, panel.values.shape[1], network, config)[selected["candidate"]]
    Path(submission_path).parent.mkdir(parents=True, exist_ok=True)
    write_submission(panel, predictions, submission_path)
    write_json(artifact_dir / "training_history.json", {"weighted_mae_with_l2": network.losses})
    write_json(artifact_dir / "run_manifest.json", {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "seed": config["seed"], "candidate": selected["candidate"], "data": panel.manifest,
        "config_sha256": __import__("hashlib").sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "submission_sha256": sha256(submission_path),
        "train_and_predict_seconds": round(time.perf_counter() - started, 3),
        "kaggle_submission": "not submitted by this program", "kaggle_score": None})
    print(f"Saved {len(panel.test)} predictions to {submission_path}", flush=True)
    return predictions


def predict_saved(panel, config, artifact_dir, submission_path):
    artifact_dir = Path(artifact_dir)
    selected = json.loads((artifact_dir / "selected.json").read_text(encoding="utf-8"))
    if selected["config"] != config or selected["data_manifest"]["files_sha256"] != panel.manifest["files_sha256"]:
        raise ValueError("Saved model does not match this config/input fingerprint.")
    network = ResidualMLP.load(artifact_dir / "neural_model.npz", config["neural"])
    predictions = candidate_predictions(panel, len(panel.months), network, config)[selected["candidate"]]
    write_submission(panel, predictions, submission_path)


def generate_report(panel, metrics, selected, path):
    selected_name = selected["candidate"]
    summary = []
    holdout = metrics[metrics.split == "holdout"].set_index("model")
    tuning_denominator = sum(float(np.abs(panel.values[:, o:o+3]).sum()) for o in selected["config"]["validation_origins"])
    for name in ["seasonal12", "mean12", "last", "neural", selected_name]:
        tuning = metrics[(metrics.split == "tuning") & (metrics.model == name)]
        pooled = sum(float(r.wape) * float(np.abs(panel.values[:, int(r.origin):int(r.origin)+3]).sum())
                     for _, r in tuning.iterrows()) / tuning_denominator
        row = holdout.loc[name]
        summary.append(f"| {name} | {pooled:.6f} | {row.wape:.6f} | {row.mase_median:.4f} | {row.mase_lt1_share:.2%} |")
    names = list(dict.fromkeys(["seasonal12", "mean12", "last", "neural", selected_name]))
    lines = ["# Отчёт о прогнозировании продаж SKU", "",
             "Результаты ниже вычислены локально по данным из data/. Это не оценка Kaggle.", "",
             "## Данные", "",
             f"{len(panel.skus)} SKU, {len(panel.months)} месяцев: {panel.months[0]} — {panel.months[-1]}.",
             f"Доля нулей {panel.manifest['zero_fraction']:.2%}; отрицательных значений {panel.manifest['negative_fraction']:.2%}; "
             f"рядов целиком из нулей {panel.manifest['all_zero_skus']}.",
             f"Число обнаруженных единиц измерения: {panel.manifest['n_units']}. "
             "Если единица не указана в CSV, физические единицы не восстанавливаются из id.", "",
             "## Валидация", "",
             f"Горизонт 3 месяца; точки настройки {selected['config']['validation_origins']}; "
             f"последний контрольный срез {selected['config']['holdout_origin']}.",
             "Все лаги, нормализация и целевые окна обучения заканчиваются до точки прогноза. "
             "Модель выбирается по pooled WAPE на ранних срезах; последний срез не участвует в выборе.", "",
             "## Модели и результаты", "",
             "Нейросеть: общий MLP с одним скрытым ReLU-слоем, прямой прогноз каждого из трёх горизонтов, "
             "обучение Adam по взвешенной MAE. Прогнозируется поправка к устойчивому статистическому прогнозу. "
             "Вес масштаба возвращает абсолютную ошибку к исходным единицам продаж.", "",
             f"Выбранный кандидат: `{selected_name}`. При ухудшении от нейросети процедура может выбрать статистическую модель.", "",
             "### Сводное сравнение", "",
             "Pooled WAPE — сумма абсолютных ошибок всех ранних окон, делённая на сумму модулей факта этих окон. "
             "Это не арифметическое среднее четырёх WAPE. MASE в сводной таблице относится к контрольному окну.", "",
             "| Модель | Pooled WAPE настройки | Контрольный WAPE | Медиана MASE контроля | Доля MASE < 1 контроля |",
             "|---|---:|---:|---:|---:|", *summary, "",
             "### Результаты каждого среза", "",
             "| Срез | Модель | WAPE | Медиана MASE | Доля MASE < 1 | Неопределённых MASE |",
             "|---|---|---:|---:|---:|---:|"]
    for _, row in metrics[metrics.model.isin(names)].iterrows():
        med = "н/д" if pd.isna(row.mase_median) else f"{row.mase_median:.4f}"
        share = "н/д" if pd.isna(row.mase_lt1_share) else f"{row.mase_lt1_share:.2%}"
        lines.append(f"| {row.target_start} — {row.target_end} ({row.split}) | {row.model} | {row.wape:.6f} | {med} | {share} | {row.mase_undefined_skus} |")
    score = holdout.loc[selected_name, "wape"]
    beats = all(score < holdout.loc[name, "wape"] for name in ["seasonal12", "mean12", "last"])
    lines += ["", "## Метрики и ограничения", "",
              "WAPE = sum(abs(y - prediction)) / sum(abs(y)). В отчёте это доля, а не проценты. "
              "При разных единицах сумма следует конкурсной метрике и не означает физический общий объём.",
              f"MASE использует сезонность {selected['config']['mase_seasonality']}; знаменатель — средняя "
              "абсолютная разность только на обучающем отрезке. Для постоянных рядов MASE неопределена: "
              "они исключены из медианы и доли с явным указанием количества. "
              "В validation_metrics.csv дополнительно рассчитан вариант MASE с лагом 1. "
              "Официальный evaluate_sku.py использует лаг 12 и исключает нулевые масштабы; "
              "проверка совпадения: `python scripts/verify_official_metrics.py`.", "",
              f"На последнем локальном срезе выбранная модель {'лучше' if beats else 'не лучше'} всех трёх baseline одновременно. "
              "Этот вывод не гарантирует результат Public или Private.",
              "Отдельная нейросеть на контрольном окне может быть лучше выбранной смеси, "
              "но после просмотра контроля выбор не меняется. Победа на каждом раннем срезе отдельно не требуется "
              "и не наблюдается: ранние зимние и летние периоды существенно отличаются.",
              "Взвешивание, архитектура и сетка смешивания зафиксированы в config.json. "
              "Сравнение нескольких кандидатов на малом числе срезов имеет риск переобучения выбора модели.", "",
              "## Воспроизведение", "",
              "См. INSTRUCTIONS.md. Полная команда: `python run.py all`. "
              "Контрольные суммы входов и посылки: artifacts/run_manifest.json. "
              "Повторное обучение проверяет verify_reproduction.py.", "",
              "## Kaggle и авторство", "",
              "Посылка автоматически не отправляется. Public/Private WAPE и место в рейтинге неизвестны. "
              "После отправки внесите реальную оценку и ссылку на посылку в KAGGLE_RESULT.md.",
              "ФИО участников и фактический вклад заполняются в AUTHORS.md. Использование генеративного помощника: "
              "подготовка кода, документации и проверок; понимание и защита решения — ответственность участников.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
