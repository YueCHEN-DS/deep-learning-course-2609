"""Unit tests for feature engineering causality, invariance, and edge cases."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.features import (
    ASSETS,
    compute_raw_features,
    FeatureScaler,
    extract_api_sequence,
    TRAIN_IRX_MEDIAN_FALLBACK,
)

ROOT = Path(__file__).resolve().parents[1]

class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_df = pd.read_csv(ROOT / "data" / "market_data.csv")
        date_col = "Date" if "Date" in cls.raw_df.columns else "date"
        cls.raw_df["date"] = pd.to_datetime(cls.raw_df[date_col])
        cls.raw_df = cls.raw_df.sort_values("date").reset_index(drop=True)
        
        # Fit a scaler on first 1000 rows
        raw_feat = compute_raw_features(cls.raw_df.iloc[:1000])
        cls.scaler = FeatureScaler().fit(raw_feat.iloc[60:])

        # Load 252 sample request
        req_path = ROOT / "examples" / "sample_request_252.json"
        cls.sample_req = json.loads(req_path.read_text(encoding="utf-8"))

    def test_sample_request_extraction(self):
        """Verify that extracting the 60-day sequence from sample_request_252 has no NaNs and expected shape."""
        tensor = extract_api_sequence(self.sample_req["history"], self.scaler, seq_len=60)
        self.assertEqual(tensor.shape, (1, 60, len(self.scaler.feature_names)))
        self.assertFalse(np.isnan(tensor).any(), "Extracted tensor contains NaNs!")

    def test_slice_invariance(self):
        """Verify that running feature extraction on the 252-row slice matches full history."""
        # Take the last 252 rows from market_data.csv
        slice_252 = self.raw_df.iloc[-252:].copy()
        
        # Compute on slice
        feat_slice = compute_raw_features(slice_252)
        
        # Compute on full history
        feat_full = compute_raw_features(self.raw_df)
        
        # Compare the final row features between full and slice
        row_slice = feat_slice.iloc[-1].values
        row_full = feat_full.iloc[-1].values
        
        # Due to floating point math on rolling windows <= 60, they should match within 1e-4
        np.testing.assert_allclose(
            row_slice,
            row_full,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Features computed on 252-day window do not match features computed on full history!"
        )

    def test_causal_irx_null_handling(self):
        """Verify that leading nulls in IRX are filled with training median without future leakage."""
        df_null = self.raw_df.iloc[-252:].copy().reset_index(drop=True)
        # Introduce null in first 3 rows
        df_null.loc[:2, "IRX"] = None
        
        feat = compute_raw_features(df_null, train_irx_median=1.05)
        # Check first 3 rows of IRX_level
        self.assertEqual(feat.loc[0, "IRX_level"], 1.05)
        self.assertEqual(feat.loc[1, "IRX_level"], 1.05)
        self.assertEqual(feat.loc[2, "IRX_level"], 1.05)
        self.assertFalse(feat["IRX_level"].isnull().any())

if __name__ == "__main__":
    unittest.main()
