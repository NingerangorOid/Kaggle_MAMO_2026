"""A small real neural network: one ReLU hidden layer, MAE and Adam in NumPy.

No GPU or opaque serialized Python objects. See DEFENSE.md for derivation.
"""

import numpy as np


class ResidualMLP:
    def __init__(self, config, seed=2026):
        self.config = dict(config)
        self.seed = seed

    def _loss_gradients(self, x, y, weights):
        w1, b1, w2, b2 = self.params
        hidden = np.maximum(x @ w1 + b1, 0)
        prediction = hidden @ w2 + b2
        error = prediction[:, 0] - y
        loss = np.mean(weights * np.abs(error))
        grad = (weights * np.sign(error) / len(x))[:, None]
        grad_w2 = hidden.T @ grad + self.config["l2"] * w2
        grad_b2 = grad.sum(axis=0)
        grad_hidden = (grad @ w2.T) * (hidden > 0)
        grad_w1 = x.T @ grad_hidden + self.config["l2"] * w1
        grad_b1 = grad_hidden.sum(axis=0)
        penalty = 0.5 * self.config["l2"] * ((w1 * w1).sum() + (w2 * w2).sum())
        return float(loss + penalty), [grad_w1, grad_b1, grad_w2, grad_b2]

    def fit(self, x, y, scales):
        rng = np.random.default_rng(self.seed)
        self.center = x.mean(axis=0)
        self.std = np.maximum(x.std(axis=0), 0.1)
        x = (x - self.center) / self.std
        # scale * |normalized error| = absolute error in original sales units.
        weights = scales / scales.mean()
        hidden = self.config["hidden"]
        self.params = [rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden)),
                       np.zeros(hidden), rng.normal(0, 0.01, (hidden, 1)), np.zeros(1)]
        first = [np.zeros_like(p) for p in self.params]
        second = [np.zeros_like(p) for p in self.params]
        step = 0
        self.losses = []
        for epoch in range(self.config["epochs"]):
            order = rng.permutation(len(x))
            epoch_loss = 0.0
            for start in range(0, len(x), self.config["batch_size"]):
                idx = order[start:start + self.config["batch_size"]]
                loss, grads = self._loss_gradients(x[idx], y[idx], weights[idx])
                epoch_loss += loss * len(idx)
                step += 1
                lr = self.config["learning_rate"] * (0.5 + 0.5 * (1 - epoch / self.config["epochs"]))
                for j, (p, g) in enumerate(zip(self.params, grads)):
                    # Numerical protection; the loss itself still uses original-unit weights.
                    np.clip(g, -10, 10, out=g)
                    first[j] = 0.9 * first[j] + 0.1 * g
                    second[j] = 0.999 * second[j] + 0.001 * g * g
                    p -= lr * (first[j] / (1 - 0.9 ** step)) / (np.sqrt(second[j] / (1 - 0.999 ** step)) + 1e-8)
            self.losses.append(epoch_loss / len(x))
        return self

    def predict(self, x):
        w1, b1, w2, b2 = self.params
        x = (x - self.center) / self.std
        value = (np.maximum(x @ w1 + b1, 0) @ w2 + b2)[:, 0]
        return np.clip(value, -self.config["residual_clip"], self.config["residual_clip"])

    def save(self, path):
        np.savez_compressed(path, center=self.center, std=self.std,
                            **{f"p{i}": p for i, p in enumerate(self.params)})

    @classmethod
    def load(cls, path, config):
        obj = cls(config)
        with np.load(path, allow_pickle=False) as data:
            obj.center, obj.std = data["center"], data["std"]
            obj.params = [data[f"p{i}"] for i in range(4)]
        return obj
