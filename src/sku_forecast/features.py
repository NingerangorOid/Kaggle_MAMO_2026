"""Build features at a forecast origin using strictly the history to its left."""

import numpy as np


def statistical_forecasts(history, horizon=3):

    n = len(history)
    # Вспомогательная функция: дублирует вектор длиной n_sku на horizon столбцов вперёд
    repeat = lambda v: np.repeat(v[:, None], horizon, axis=1)

    # 1. Три обязательных бейзлайна
    out = {
        "last": repeat(history[:, -1]),                         # Как в последнем месяце
        "mean12": repeat(history[:, -12:].mean(axis=1)),        # Среднее за последние 12 месяцев
        "seasonal12": history[:, -12:-12 + horizon].copy(),     # Ровно 12 месяцев назад (прошлая весна, прошлый сезон)
    }

    # 2. Скользящие медианы
    for window in (3, 6, 12):
        out[f"median{window}"] = repeat(np.median(history[:, -window:], axis=1))
    # и средние за окна (3, 6, 12 месяцев)
    for window in (3, 6):
        out[f"mean{window}"] = repeat(history[:, -window:].mean(axis=1))

    # 3. Оценка тренда год к году: сравниваем последние 3 месяца с 3 месяцами ровно год назад
    recent = history[:, -3:].mean(axis=1)
    previous = history[:, -15:-12].mean(axis=1) if history.shape[1] >= 15 else history[:, -12:].mean(axis=1)

    # Затухающий аддитивный тренд ограничиваем дельту по модулю среднего объема продаж recent
    # и берём с весом 0.5, чтобы тренд затухал со временем, задно
    # фильтруем разовые скачки, чтобы прогноз не улетел в бесконечность
    delta = np.clip(recent - previous, -np.abs(recent), np.abs(recent))
    out["seasonal_damped"] = out["seasonal12"] + 0.5 * delta[:, None]

    # Финальный самый устойчивый бейзлайн: сглаживает сезонность за счёт устойчивой 6-месячной медианы
    out["robust_blend"] = 0.15 * out["median6"] + 0.85 * out["seasonal_damped"]
    return out




def make_features(history, origin_month, horizon=3, units=None, n_units=1):

    n = len(history)

    # Индивидуальный масштаб каждого SKU за 12 мес. (защищён от деления на ноль порогом 1.0)
    scale = np.maximum(np.abs(history[:, -12:]).mean(axis=1), 1.0)

    # 1. Лаговые признаки: 12 последних месяцев (t-11 ... t)
    lag = history[:, -12:] / scale[:, None]
    parts = [lag]

    # 2. Скользящие оконные статистики (среднее, медиана, стандартное отклонение) за 3, 6 и 12 мес.
    for window in (3, 6, 12):
        recent = history[:, -window:] / scale[:, None]
        parts += [
            recent.mean(axis=1, keepdims=True),
            np.median(recent, axis=1)[:, None],
            recent.std(axis=1, keepdims=True),
        ]

    # 3. Разреженность (доля нулей для SKU), частота возвратов (доля товаров с отрицательными продажами)
    # и кол-во продаж (оборот) товара
    # через логарифм считаем абсолютный годовой масштаб товара
    parts += [
        (history[:, -12:] == 0).mean(axis=1)[:, None],
        (history[:, -12:] < 0).mean(axis=1)[:, None],
        np.log1p(scale)[:, None] / 10,
    ]

    # 4. One-Hot Encoding чтобы 14 единиц измерения в числа
    if units is not None and n_units > 1:
        parts.append(np.eye(n_units)[units])

    # Базовая матрица признаков, общая для всех 3 шагов прогноза
    base_x = np.concatenate(parts, axis=1)

    # Считаем статистические бейзлайны (включая seasonal12 и robust_blend)
    baselines = statistical_forecasts(history, horizon)

    xs, scales, bases = [], [], []
    # 5. Добавляем специфичные признаки для каждого шага прогноза h (0, 1, 2)
    for h in range(horizon):
        month = (origin_month + h - 1) % 12 + 1
        seasonal = baselines["seasonal12"][:, h] / scale
        angle = 2 * np.pi * month / 12

        # Сезонный лаг, робастный бейзлайн, sin/cos целевого месяца и нормированный номер шага
        extra = np.column_stack([
            seasonal,
            baselines["robust_blend"][:, h] / scale,
            np.full(n, np.sin(angle)),
            np.full(n, np.cos(angle)),
            np.full(n, (h + 1) / horizon),
        ])
        xs.append(np.concatenate([base_x, extra], axis=1))
        scales.append(scale)
        bases.append(baselines["robust_blend"][:, h])

    # Склеиваем в порядке horizon-major (все SKU на h=1, потом h=2, потом h=3) и обрезаем выбросы
    return np.clip(np.concatenate(xs), -10, 10), np.concatenate(scales), np.concatenate(bases)
    #всего 43 нейрона входного слоя

def training_examples(values, months, cutoff, config, units):

    xs, ys, scales = [], [], []
    horizon = config["horizon"]

    # Скользим точкой отсечки origin по истории: слева минимум `min_history` месяцев,
    # справа оставляем запас ровно в `horizon` (3) месяца для формирования ответа `target`
    for origin in range(config["min_history"], cutoff - horizon + 1):
        # Строим признаки строго по данным слева от отсечки: values[:, :origin]
        x, scale, base = make_features(
            values[:, :origin], months[origin].month, horizon, units, len(set(units))
        )

        # Берём реальные продажи на 3 месяца вперёд (n_sku, 3) и разворачиваем в 1D-вектор
        # в порядке horizon-major (сначала все товары для h=1, затем для h=2, затем для h=3)
        target = values[:, origin:origin + horizon].T.reshape(-1)

        xs.append(x)
        # Целевая переменная: нормированная ошибка опорного прогноза `robust_blend`
        ys.append((target - base) / scale)
        scales.append(scale)

    if not xs:
        raise ValueError("Not enough history for neural training windows.")

    # Склеиваем примеры со всех скользящих окон в единые массивы для обучения нейросети
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(scales)

