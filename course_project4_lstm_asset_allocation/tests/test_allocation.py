"""Unit tests for portfolio allocation algorithms and constraint enforcement."""
import math
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.allocation import (
    ASSETS,
    PORTFOLIO_KEYS,
    clean_and_normalize_weights,
    LSTMAllocationStrategy,
    AdaptiveDualMomentumStrategy,
)

ROOT = Path(__file__).resolve().parents[1]

class TestAllocation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = pd.read_csv(ROOT / "data" / "market_data.csv")
        cls.history_252 = df.iloc[-252:].copy().reset_index(drop=True)

    def _assert_valid_weights(self, weights: dict):
        self.assertEqual(set(weights.keys()), set(PORTFOLIO_KEYS))
        for k, v in weights.items():
            self.assertTrue(math.isfinite(v), f"Weight {k} is not finite: {v}")
            self.assertGreaterEqual(v, 0.0, f"Weight {k} is negative: {v}")
            self.assertLessEqual(v, 1.0, f"Weight {k} exceeds 1.0: {v}")
        total = math.fsum(weights.values())
        self.assertAlmostEqual(total, 1.0, delta=1e-6, msg=f"Weights sum to {total}, not 1.0 within 1e-6")

    def test_clean_and_normalize_weights(self):
        """Test normalization and edge cases."""
        # Simple valid dict
        w = {k: 0.125 for k in PORTFOLIO_KEYS}
        normed = clean_and_normalize_weights(w)
        self._assert_valid_weights(normed)

        # Unnormalized weights
        w = {k: 2.5 for k in PORTFOLIO_KEYS}
        normed = clean_and_normalize_weights(w)
        self._assert_valid_weights(normed)

        # All zeros -> should fallback to 100% cash
        w = {k: 0.0 for k in PORTFOLIO_KEYS}
        normed = clean_and_normalize_weights(w)
        self._assert_valid_weights(normed)
        self.assertEqual(normed["CASH"], 1.0)

    def test_lstm_allocation_bull_market(self):
        """Test allocation when all equity returns are strongly positive."""
        strategy = LSTMAllocationStrategy()
        # High returns for QQQ and SPY, low for bonds
        preds = np.array([0.08, 0.06, 0.05, 0.01, -0.02, 0.03, 0.005])
        weights = strategy.allocate(preds, self.history_252)
        self._assert_valid_weights(weights)
        self.assertGreater(weights["QQQ"], 0.10)
        self.assertGreater(weights["SPY"], 0.10)

    def test_lstm_allocation_bear_market(self):
        """Test allocation when all assets are predicted negative (cash preservation)."""
        strategy = LSTMAllocationStrategy()
        preds = np.array([-0.05, -0.04, -0.08, -0.02, -0.06, -0.01, -0.005])
        weights = strategy.allocate(preds, self.history_252)
        self._assert_valid_weights(weights)
        # Should be predominantly in defensive assets (CASH + SHY)
        self.assertGreaterEqual(weights["CASH"] + weights["SHY"], 0.90)

    def test_adaptive_dual_momentum_allocation(self):
        """Test non-neural strategy allocation."""
        alt_strategy = AdaptiveDualMomentumStrategy()
        weights = alt_strategy.allocate(self.history_252)
        self._assert_valid_weights(weights)

if __name__ == "__main__":
    unittest.main()
