"""Causal Feature Engineering Pipeline for Multi-Asset Return Forecasting.

All rolling calculations use lookbacks <= 63 trading days.
Works identically on full historical dataframes and rolling 252-row API requests.
Computes 88 stationary features per timestep with zero future leakage.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ASSETS = ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY"]
INDICATORS = ["VIX", "IRX"]
MAX_LOOKBACK = 63

# Default fallback training median for IRX (computed from 2005-2017 training set)
TRAIN_IRX_MEDIAN_FALLBACK = 1.05

def compute_raw_features(df: pd.DataFrame, train_irx_median: float = TRAIN_IRX_MEDIAN_FALLBACK) -> pd.DataFrame:
    """Compute 88 stationary causal technical and macro indicators from price history.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: QQQ, SPY, IWM, IEF, TLT, GLD, SHY, VIX, IRX.
        Sorted chronologically. Length must be >= 64.
    train_irx_median : float
        Fallback value if the first row of IRX is null.
        
    Returns
    -------
    pd.DataFrame
        Feature dataframe with 88 stationary indicators.
    """
    feat = pd.DataFrame(index=df.index)
    
    # 1. Causal IRX imputation: ffill within window, fallback to train median
    irx_clean = df["IRX"].copy()
    if irx_clean.isnull().any():
        if pd.isnull(irx_clean.iloc[0]):
            irx_clean.iloc[0] = train_irx_median
        irx_clean = irx_clean.ffill()

    # 2. Asset-specific features (10 features per asset = 70 total)
    for asset in ASSETS:
        p = df[asset].astype(float)
        ret1 = np.log(p / p.shift(1))
        
        feat[f"{asset}_ret1"] = ret1
        feat[f"{asset}_ret5"] = np.log(p / p.shift(5))
        feat[f"{asset}_ret21"] = np.log(p / p.shift(21))
        feat[f"{asset}_ret63"] = np.log(p / p.shift(63))
        
        # Realized volatilities (annualized)
        feat[f"{asset}_vol21"] = ret1.rolling(21).std() * np.sqrt(252)
        feat[f"{asset}_vol60"] = ret1.rolling(60).std() * np.sqrt(252)
        
        # Moving average trend and ratios
        sma20 = p.rolling(20).mean()
        sma60 = p.rolling(60).mean()
        feat[f"{asset}_sma20_ratio"] = (p / sma20) - 1.0
        feat[f"{asset}_sma60_ratio"] = (p / sma60) - 1.0
        feat[f"{asset}_sma20_60_ratio"] = (sma20 / sma60) - 1.0
        
        # Distance from 60-day rolling peak
        max60 = p.rolling(60).max()
        feat[f"{asset}_dist_max60"] = (p - max60) / max60

    # 3. Cross-asset relative strength ratios & spreads (8 features)
    pairs = [("QQQ", "SPY"), ("SPY", "TLT"), ("GLD", "SPY"), ("IWM", "SPY")]
    for a1, a2 in pairs:
        ratio = df[a1].astype(float) / df[a2].astype(float)
        sma_ratio60 = ratio.rolling(60).mean()
        feat[f"ratio_{a1}_{a2}"] = (ratio / sma_ratio60) - 1.0
        feat[f"spread_ret21_{a1}_{a2}"] = feat[f"{a1}_ret21"] - feat[f"{a2}_ret21"]

    # 4. Macro Context & Policy Features (10 features)
    vix = df["VIX"].astype(float)
    feat["VIX_level"] = vix
    feat["VIX_change21"] = vix - vix.shift(21)
    vix_sma60 = vix.rolling(60).mean()
    vix_std60 = vix.rolling(60).std().replace(0, 1e-4)
    vix_ratio_sma60 = (vix / vix_sma60) - 1.0
    # A contract-valid all-zero VIX span has a zero rolling mean. Its relative
    # level is neutral, rather than undefined (0 / 0 -> NaN).
    feat["VIX_ratio_sma60"] = vix_ratio_sma60.mask(vix_sma60 == 0, 0.0)
    feat["VIX_zscore_60"] = (vix - vix_sma60) / vix_std60
    feat["VIX_gt_25"] = (vix > 25.0).astype(float)

    feat["IRX_level"] = irx_clean
    feat["IRX_change21"] = irx_clean - irx_clean.shift(21)
    feat["IRX_change60"] = irx_clean - irx_clean.shift(60)
    feat["IRX_accel21"] = feat["IRX_change21"] - (irx_clean.shift(21) - irx_clean.shift(42))
    feat["IRX_gt_4"] = (irx_clean > 4.0).astype(float)

    return feat

class FeatureScaler:
    """Lightweight feature scaler that saves and loads as pure JSON."""
    
    def __init__(self):
        self.feature_names = []
        self.means = []
        self.scales = []
        
    def fit(self, df_features: pd.DataFrame):
        self.feature_names = list(df_features.columns)
        self.means = df_features.mean().values.tolist()
        # Prevent division by zero with small eps
        stds = df_features.std().replace(0, 1e-6).values.tolist()
        self.scales = stds
        return self

    def transform(self, df_features: pd.DataFrame) -> np.ndarray:
        arr = df_features[self.feature_names].values.astype(np.float32)
        means = np.array(self.means, dtype=np.float32)
        scales = np.array(self.scales, dtype=np.float32)
        # Clip extreme outliers to prevent gradient explosions
        normed = (arr - means) / scales
        return np.clip(normed, -10.0, 10.0)

    def save(self, json_path: Path):
        data = {
            "feature_names": self.feature_names,
            "means": self.means,
            "scales": self.scales,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, json_path: Path):
        scaler = cls()
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        scaler.feature_names = data["feature_names"]
        scaler.means = data["means"]
        scaler.scales = data["scales"]
        return scaler

def extract_api_sequence(history: list[dict], scaler: FeatureScaler, seq_len: int = 60) -> np.ndarray:
    """Extract and scale the latest sequence for live API inference.
    
    Parameters
    ----------
    history : list[dict]
        Exactly 252 chronological dicts.
    scaler : FeatureScaler
        Fitted scaler.
    seq_len : int
        Sequence length for LSTM (default 60).
        
    Returns
    -------
    np.ndarray
        Array of shape (1, seq_len, num_features).
    """
    df = pd.DataFrame(history)
    feat = compute_raw_features(df)
    
    # The last seq_len rows are fully observed and non-NaN because 252 - seq_len >= MAX_LOOKBACK
    seq_feat = feat.iloc[-seq_len:]
    if seq_feat.isnull().any().any():
        raise ValueError("Unexpected NaN encountered in feature sequence!")
        
    scaled_arr = scaler.transform(seq_feat) # Shape (seq_len, num_features)
    return np.expand_dims(scaled_arr, axis=0) # Shape (1, seq_len, num_features)
