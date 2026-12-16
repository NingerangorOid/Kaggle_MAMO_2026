"""A small real neural network: one ReLU hidden layer, MAE and Adam in NumPy.

No GPU or opaque serialized Python objects. See DEFENSE.md for derivation.
"""

import numpy as np


class ResidualMLP:
    def __init__(self, config, seed=2026):
        self.config = dict(config)
        self.seed = seed

    #Расчёт ошибки и градиентов
    def _loss_gradients(self, x, y, weights):
        # w - weights, b - bias (смещение) 1 и 2 - первый и второй слой
        w1, b1, w2, b2 = self.params

        #  — прямой проход через скрытый слой: умножает входные признаки x на веса w1,
        #  прибавляет смещение b1 и обнуляет всё, что меньше нуля (ReLU).
        hidden = np.maximum(x @ w1 + b1, 0)

        # прямой проход через выходной слой: сводит 128 нейронов в одно итоговое число (прогноз поправки)
        prediction = hidden @ w2 + b2

        #считает разницу между прогнозом сети и реальной поправкой y (переводит матрицу N×1 в одномерный массив N).
        error = prediction[:, 0] - y

        # считает взвешенную среднюю абсолютную ошибку (Weighted MAE).
        loss = np.mean(weights * np.abs(error))

        #производная модуля ошибки |error|: равна +1 (с учётом веса), если сеть завысила прогноз, и -1, если занизила.
        grad = (weights * np.sign(error) / len(x))[:, None]

        #обратное распространение (backprop) для выходного слоя: считает
        # градиенты для w2 и b2 (сразу добавляя производную L2-штрафа l2 * w2).
        grad_w2 = hidden.T @ grad + self.config["l2"] * w2
        grad_b2 = grad.sum(axis=0)

        #передаёт ошибку назад на скрытый слой. Умножение на (hidden > 0) — это производная ReLU:
        # через нейроны, которые выдали 0, градиент не идёт.
        grad_hidden = (grad @ w2.T) * (hidden > 0)

        # градиенты для входных весов и смещений
        grad_w1 = x.T @ grad_hidden + self.config["l2"] * w1
        grad_b1 = grad_hidden.sum(axis=0)

        #  L2
        penalty = 0.5 * self.config["l2"] * ((w1 * w1).sum() + (w2 * w2).sum())

        # общая функция потерь + список из 4 градиентов.
        return float(loss + penalty), [grad_w1, grad_b1, grad_w2, grad_b2]

    # Обучение нейросети.
    # Считает и запоминает center и std для Z-нормализации входа
    def fit(self, x, y, scales):
        rng = np.random.default_rng(self.seed)

        #• вычисляет среднее и стандартное отклонение ( Hе меньше 0.1, чтобы не поделить на
        # ноль для константных признаков) по каждому столбцу x, а затем приводит все признаки к единому масштабу
        # (x - center) / std.
        self.center = x.mean(axis=0)
        self.std = np.maximum(x.std(axis=0), 0.1)
        x = (x - self.center) / self.std

        # рассчитывает веса важности примеров: так как y был поделён на scale, умножение на weights
        # возвращает ошибку при обучении обратно к реальным штукам/килограммам продаж
        weights = scales / scales.mean()

        #• задаёт размер скрытого слоя и инициализирует веса:
        # w1 заполняется случайными числами с дисперсией 2 / кол-во_входов (He-инициализация, для ReLU);
        # w2 заполняется мелкими случайными числами (0.01), чтобы в начале обучения поправки сети были близки к нулю;
        # b1 и b2 инициализируются нулями.
        hidden = self.config["hidden"]

        self.params = [rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden)),
                       np.zeros(hidden), rng.normal(0, 0.01, (hidden, 1)), np.zeros(1)]



        # создаёт нулевые буферы first (первый момент — инерция градиента) и second
        # (второй момент — накопленный квадрат градиента) для оптимизатора Adam, счётчик шагов step и список
        # истории ошибок self.losses.
        first = [np.zeros_like(p) for p in self.params]
        second = [np.zeros_like(p) for p in self.params]
        step = 0
        self.losses = []

        # цикл по эпохам
        for epoch in range(self.config["epochs"]):
            order = rng.permutation(len(x))
            epoch_loss = 0.0
            for start in range(0, len(x), self.config["batch_size"]):
                idx = order[start:start + self.config["batch_size"]]
                loss, grads = self._loss_gradients(x[idx], y[idx], weights[idx])
                epoch_loss += loss * len(idx)
                step += 1

                # линейное затухание скорости обучения
                lr = self.config["learning_rate"] * (0.5 + 0.5 * (1 - epoch / self.config["epochs"]))

                for j, (p, g) in enumerate(zip(self.params, grads)):

                    # gradient clipping: обрезает слишком резкие градиенты диапазоном [-10, 10]
                    np.clip(g, -10, 10, out=g)

                    # оптимизатор Adam: обновляет скользящее среднее градиента (first), скользящее среднее квадрата
                    # градиента (second), делает поправку на начальные шаги и обновляет сами веса
                    first[j] = 0.9 * first[j] + 0.1 * g
                    second[j] = 0.999 * second[j] + 0.001 * g * g
                    p -= lr * (first[j] / (1 - 0.9 ** step)) / (np.sqrt(second[j] / (1 - 0.999 ** step)) + 1e-8)
            self.losses.append(epoch_loss / len(x))
        return self

    # предсказание поправки r
    def predict(self, x):
        w1, b1, w2, b2 = self.params
        x = (x - self.center) / self.std
        value = (np.maximum(x @ w1 + b1, 0) @ w2 + b2)[:, 0]
        return np.clip(value, -self.config["residual_clip"], self.config["residual_clip"])


    # сохраняет параметры нормализации (center, std) и 4 массива весов (p0..p3) в сжатый файл .npz
    # без использования небезопасного pickle (allow_pickle=False)
    def save(self, path):
        np.savez_compressed(path, center=self.center, std=self.std,
                            **{f"p{i}": p for i, p in enumerate(self.params)})


    #загружает параметры обученной модели, чтобы не переобучаться
    @classmethod
    def load(cls, path, config):
        obj = cls(config)
        with np.load(path, allow_pickle=False) as data:
            obj.center, obj.std = data["center"], data["std"]
            obj.params = [data[f"p{i}"] for i in range(4)]
        return obj
