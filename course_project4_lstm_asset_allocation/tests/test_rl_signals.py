import unittest
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.features import ASSETS, FeatureScaler, compute_raw_features
from src.rl.signals import (
    SIGNAL_DIM,
    SpecialistSignals,
    _fit_irx_fallback,
    _normalize_market_frame,
    _released_data_identity,
    _sha256_file,
    _train_neural_specialist,
    _year_indices,
)


class _OffsetNet(nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.offset = float(offset)

    def forward(self, values):
        return values[:, -1, 0] + self.offset


class _TinyRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, values):
        return self.linear(values.mean(dim=(1, 2)).unsqueeze(1)).squeeze(1)


class _OffsetEstimator:
    def __init__(self, offset):
        self.offset = float(offset)

    def predict(self, values):
        return values[:, 0] + self.offset


class _TabularStub:
    def __init__(self, offset):
        self.estimator = _OffsetEstimator(offset)
        self.subspace_indices = list(range(88))


def _market(rows=253, first_date="2024-01-03", all_irx_missing=True):
    dates = pd.bdate_range(first_date, periods=rows)
    t = np.arange(rows, dtype=float)
    data = {"Date": dates}
    for idx, asset in enumerate(ASSETS):
        data[asset] = 50.0 + idx * 5.0 + 0.03 * t + 0.4 * np.sin(t / (9.0 + idx))
    data["VIX"] = 18.0 + 2.0 * np.sin(t / 13.0)
    data["IRX"] = np.full(rows, np.nan) if all_irx_missing else 2.0 + 0.01 * np.sin(t / 11.0)
    return pd.DataFrame(data)


def _stub_predictor(irx_fallback=2.25):
    history = _market(rows=252)
    names = list(compute_raw_features(history, irx_fallback).columns)
    scaler = FeatureScaler()
    scaler.feature_names = names
    scaler.means = [0.0] * len(names)
    scaler.scales = [1.0] * len(names)

    predictor = object.__new__(SpecialistSignals)
    predictor.device = torch.device("cpu")
    predictor.irx_fallback = irx_fallback
    predictor.scaler = scaler
    predictor.input_dim = 88
    predictor.seq_len = 60
    predictor.neural_specialists = {asset: _OffsetNet(i) for i, asset in enumerate(ASSETS)}
    predictor.tabular_specialists = {asset: _TabularStub(i) for i, asset in enumerate(ASSETS)}
    predictor.neural_calibration = {asset: {"slope": 1.0, "intercept": 0.0} for asset in ASSETS}
    predictor.tabular_calibration = {asset: {"slope": 1.0, "intercept": 0.0} for asset in ASSETS}
    predictor.gatekeeper = None
    predictor.gate_calibration = {"kind": "constant", "constant": 0.25}
    return predictor


class SpecialistSignalsTests(unittest.TestCase):
    def test_observation_matches_batched_252_row_window_and_is_finite(self):
        frame = _market()
        frame.loc[0, "IRX"] = 4.75
        predictor = _stub_predictor()

        single = predictor.observation(frame.iloc[-252:])
        batch = predictor.observations(frame, [250, 251, 252])

        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(single.shape, (SIGNAL_DIM,))
        self.assertTrue(np.isfinite(single).all())
        self.assertTrue(np.isnan(batch[0]).all())
        self.assertTrue(np.isfinite(batch[1:]).all())
        np.testing.assert_allclose(single, batch[2], rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(float(single[7]), 0.25, places=6)
        self.assertAlmostEqual(float(single[32]), 2.25, places=6)
        self.assertAlmostEqual(float(batch[1, 32]), 4.75, places=6)

    def test_fit_data_cutoff_is_strict_while_inference_accepts_future_dates(self):
        frame = _market(rows=252)

        with self.assertRaisesRegex(ValueError, "public cutoff"):
            _normalize_market_frame(frame, enforce_public_cutoff=True)
        self.assertEqual(_normalize_market_frame(frame)["date"].max(), frame["Date"].max())

    def test_released_hash_uses_manifest_sha256_mapping(self):
        released = Path(__file__).resolve().parents[1] / "data" / "market_data.csv"
        actual = _sha256_file(released)

        self.assertEqual(_released_data_identity(released, actual), (True, actual))

    def test_neural_training_logs_calibration_losses_and_resumes_best_checkpoint(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(4, 60, 88)).astype(np.float32)
        y = np.array([-0.02, -0.01, 0.01, 0.02], dtype=np.float32)
        X_val = rng.normal(size=(3, 60, 88)).astype(np.float32)
        y_val = np.array([-0.015, 0.0, 0.015], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history_path = root / "training_history" / "SPY.json"
            checkpoint_path = root / ".training" / "SPY.checkpoint.pt"
            trained = _train_neural_specialist(
                _TinyRegressor(), X, y, X_val, y_val, torch.device("cpu"), 2,
                checkpoint_path, history_path, "SPY", 41, None, None,
            )
            first_state = {key: value.detach().clone() for key, value in trained.state_dict().items()}

            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history["epochs"]), 2)
            self.assertTrue(all("train_loss" in row and "val_loss" in row for row in history["epochs"]))
            resumed = _train_neural_specialist(
                _TinyRegressor(), X, y, X_val, y_val, torch.device("cpu"), 2,
                checkpoint_path, history_path, "SPY", 41, None, None,
            )
            for key, value in resumed.state_dict().items():
                torch.testing.assert_close(value, first_state[key])

    def test_prefix_irx_fallback_and_year_label_purge_are_causal(self):
        dates = pd.bdate_range("2019-01-02", periods=50)
        frame = pd.DataFrame({"date": dates, "IRX": [2.0] * 35 + [9.0] * 15})

        self.assertEqual(_fit_irx_fallback(frame, 2019), 2.0)
        purged = _year_indices(frame.assign(date=pd.bdate_range("2020-01-02", periods=50)), 2020)
        self.assertEqual(len(purged), 29)
        self.assertEqual(int(purged[-1]), 28)


if __name__ == "__main__":
    unittest.main()
