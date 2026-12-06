"""Unit and contract tests for Stage 8 Walk-Forward Quant V8 (`src/quant_v8.py`)."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.allocation import PORTFOLIO_KEYS
from src.quant_v8 import (
    ARTIFACTS_V8_DIR,
    compute_rate_invariant_features,
    load_quant_v8_engine,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_2025 = ROOT / "data" / "market_data_2005_2025.csv"


class TestQuantV8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(DATA_2025)
        cls.df["date"] = cls.df["Date"]
        cls.engine = load_quant_v8_engine(ARTIFACTS_V8_DIR)

    def test_milestones_loaded_and_causal_selection(self):
        self.assertEqual(sorted(self.engine.milestones.keys()), [2017, 2020, 2023])
        m_2019 = self.engine.select_milestone_for_date("2019-06-15")
        self.assertEqual(m_2019.cutoff_year, 2017)
        m_2022 = self.engine.select_milestone_for_date("2022-06-15")
        self.assertEqual(m_2022.cutoff_year, 2020)
        m_2025 = self.engine.select_milestone_for_date("2025-06-15")
        self.assertEqual(m_2025.cutoff_year, 2023)

    def test_rate_invariant_features_causal_invariance(self):
        slice_a = self.df.iloc[1000:1252].copy().reset_index(drop=True)
        slice_b = self.df.iloc[900:1252].copy().reset_index(drop=True)
        feat_a = compute_rate_invariant_features(slice_a).iloc[-1].to_numpy(dtype=float)
        feat_b = compute_rate_invariant_features(slice_b).iloc[-1].to_numpy(dtype=float)
        np.testing.assert_allclose(feat_a, feat_b, rtol=1e-6, atol=1e-6)

    def test_stateless_252_row_allocation_contract_and_non_zero_ml_impact(self):
        slice_2025 = self.df.iloc[-252:].copy().reset_index(drop=True)
        w_full = self.engine.allocate_from_history(slice_2025, zero_ml=False)
        w_zero = self.engine.allocate_from_history(slice_2025, zero_ml=True)

        self.assertEqual(set(w_full.keys()), set(PORTFOLIO_KEYS))
        self.assertAlmostEqual(sum(w_full.values()), 1.0, places=6)
        for v in w_full.values():
            self.assertTrue(0.0 <= v <= 1.0)

        l1_diff = sum(abs(w_full[k] - w_zero[k]) for k in PORTFOLIO_KEYS)
        self.assertGreater(l1_diff, 0.01)


if __name__ == "__main__":
    unittest.main()
