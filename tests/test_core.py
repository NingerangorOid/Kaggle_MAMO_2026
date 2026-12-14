"""Meaningful checks for metrics, leakage, gradients and data contracts."""
from pathlib import Path
import sys
import uuid
import unittest
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from sku_forecast.metrics import wape, mase_per_sku
from sku_forecast.features import training_examples, statistical_forecasts
from sku_forecast.neural import ResidualMLP
from sku_forecast.data import read_panel, write_submission
from make_demo_data import make_demo


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        (ROOT / "local").mkdir(exist_ok=True)

    def test_metric_with_returns(self):
        self.assertAlmostEqual(wape(np.array([-2., 0, 8]), np.array([0., 1, 7])), 0.4)
        history = np.array([[1., 2, 3, 4], [0., 0, 0, 0]])
        scores = mase_per_sku(history, np.array([[5., 6], [0., 0]]), np.array([[4., 4], [0., 0]]), 1)
        self.assertAlmostEqual(scores[0], 1.5)
        self.assertTrue(np.isnan(scores[1]))

    def test_no_future_leakage(self):
        values = np.arange(2 * 35, dtype=float).reshape(2, 35)
        months = pd.period_range("2019-01", periods=35, freq="M")
        before = training_examples(values, months, 23, self.config, np.zeros(2, dtype=int))
        values[:, 23:] = 1e12
        after = training_examples(values, months, 23, self.config, np.zeros(2, dtype=int))
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)

    def test_seasonal_alignment(self):
        y = np.arange(35, dtype=float)[None, :]
        np.testing.assert_array_equal(statistical_forecasts(y)["seasonal12"], [[23, 24, 25]])

    def test_neural_gradient_and_learning(self):
        cfg = {**self.config["neural"], "hidden": 4, "epochs": 100, "batch_size": 100}
        rng = np.random.default_rng(1)
        x = rng.normal(size=(40, 3))
        y = 0.3 * x[:, 0] - 0.2 * x[:, 1]
        model = ResidualMLP(cfg).fit(x, y, np.ones(40))
        self.assertLess(model.losses[-1], model.losses[0])
        z = (x - model.center) / model.std
        loss, grads = model._loss_gradients(z, y, np.ones(40))
        for layer, index in [(0, (0, 0)), (1, (0,)), (2, (0, 0)), (3, (0,))]:
            param = model.params[layer]
            original = param[index]
            eps = 1e-6
            param[index] = original + eps
            plus = model._loss_gradients(z, y, np.ones(40))[0]
            param[index] = original - eps
            minus = model._loss_gradients(z, y, np.ones(40))[0]
            param[index] = original
            self.assertAlmostEqual((plus - minus) / (2 * eps), grads[layer][index], places=6)
        tmp = ROOT / "local" / f"test_model_{uuid.uuid4().hex}"
        tmp.mkdir()
        model.save(tmp / "model.npz")
        restored = ResidualMLP.load(tmp / "model.npz", cfg)
        np.testing.assert_array_equal(model.predict(x), restored.predict(x))

    def test_input_contract_and_order(self):
        path = make_demo(ROOT / "local" / f"test_data_{uuid.uuid4().hex}", 8)
        config = {**self.config, "expected_skus": 8, "expected_submission_rows": 24}
        panel = read_panel(path, config)
        self.assertEqual(panel.values.shape, (8, 35))
        # The competition uses wide input, whereas the demo starts in long format.
        long_frame = pd.read_csv(path / "train.csv")
        wide_frame = long_frame.pivot(index=["sku_id", "unit"], columns="month", values="sales").reset_index()
        wide_frame.to_csv(path / "train.csv", index=False)
        wide_panel = read_panel(path, config)
        np.testing.assert_array_equal(panel.values, wide_panel.values)
        long_frame.to_csv(path / "train.csv", index=False)
        pred = np.arange(24).reshape(8, 3).astype(float)
        result = write_submission(panel, pred, path / "out.csv")
        self.assertEqual(result.prediction.tolist(), list(range(24)))
        train = pd.read_csv(path / "train.csv")
        train.iloc[1:].to_csv(path / "train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "missing SKU/month"):
            read_panel(path, config)


if __name__ == "__main__":
    unittest.main()
