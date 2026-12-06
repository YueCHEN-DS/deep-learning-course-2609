"""Dataset preparation, chronological splitting, and 21-day label purging.

Adheres strictly to zero-leakage rules:
- Default course split (market_data.csv):
  - Train: 2005-01-03 to 2017-12-29
  - Val: 2018-01-02 to 2020-12-31
  - Test: 2021-01-04 to 2023-12-29
- Extended 2025 split (market_data_2005_2025.csv via prepare_splits_2025):
  - Walk-Forward Mode: Train 2005-2019, Val 2020-2022, Test 2023-2025
  - High-Rate Mode: Train 2005-2021, Val 2022-2023, Test 2024-2025
  - Production 2026+ Mode: Train 2005-2022 (includes 2022 rate-hike bear market), Val 2023-2025
- Purges final 21 days of labels at split boundaries.
"""
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.features import ASSETS, MAX_LOOKBACK, compute_raw_features, FeatureScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "market_data.csv"
DATA_PATH_2025 = ROOT / "data" / "market_data_2005_2025.csv"


def compute_targets(df: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Compute future 21-day percentage return targets for the 7 investable assets,
    plus a true forward-looking systemic crash/risk-off target for Model 8 Gatekeeper.
    
    Target at date t is P[t+21] / P[t] - 1.0.
    Crash target is 1 if both SPY forward 21d return < -0.035 and QQQ forward 21d return < -0.045, else 0.
    """
    targets = pd.DataFrame(index=df.index)
    for asset in ASSETS:
        p = df[asset].astype(float)
        targets[f"{asset}_target"] = (p.shift(-horizon) / p) - 1.0
        
    spy_fwd = targets["SPY_target"]
    qqq_fwd = targets["QQQ_target"]
    targets["crash_target"] = ((spy_fwd < -0.035) & (qqq_fwd < -0.045)).astype(int)
    return targets


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for multi-asset sequence modeling and risk gating."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, dates: list, y_crash: np.ndarray = None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.dates = dates
        self.y_crash = torch.tensor(y_crash, dtype=torch.float32) if y_crash is not None else None
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def prepare_splits(
    data_path: Path = DATA_PATH,
    seq_len: int = 60,
    horizon: int = 21,
    batch_size: int = 64,
    train_end_year: int = 2017,
    val_end_year: int = 2020,
) -> Dict[str, Any]:
    """Load data, compute features and purged targets, fit scaler on Train, and return DataLoaders.
    
    Parameters
    ----------
    data_path : Path
        Path to market_data.csv (or market_data_2005_2025.csv).
    seq_len : int
        LSTM sequence lookback length (default 60).
    horizon : int
        Prediction horizon in trading days (default 21).
    batch_size : int
        Batch size for training.
    train_end_year : int
        Last calendar year included in training split (default 2017).
    val_end_year : int
        Last calendar year included in validation split (default 2020).
        
    Returns
    -------
    dict containing:
        'train_loader', 'val_loader', 'test_loader',
        'train_dataset', 'val_dataset', 'test_dataset',
        'scaler', 'feature_names', 'df_raw'
    """
    df = pd.read_csv(data_path)
    date_col = "Date" if "Date" in df.columns else "date"
    df["date"] = pd.to_datetime(df[date_col])
    df = df.sort_values("date").reset_index(drop=True)

    # 1. Split indices by calendar year
    train_mask = df["date"].dt.year <= train_end_year
    val_mask = (df["date"].dt.year > train_end_year) & (df["date"].dt.year <= val_end_year)
    test_mask = df["date"].dt.year > val_end_year

    train_indices = df[train_mask].index.tolist()
    val_indices = df[val_mask].index.tolist()
    test_indices = df[test_mask].index.tolist()

    # Compute training IRX median for causal imputation fallback
    train_irx_median = float(df.loc[train_mask, "IRX"].dropna().median())
    
    # 2. Compute full causal features and targets
    df_features = compute_raw_features(df, train_irx_median=train_irx_median)
    df_targets = compute_targets(df, horizon=horizon)
    target_cols = [f"{a}_target" for a in ASSETS]

    # 3. Fit scaler ONLY on valid training features (after MAX_LOOKBACK)
    train_valid_features = df_features.loc[train_indices].iloc[MAX_LOOKBACK:]
    scaler = FeatureScaler().fit(train_valid_features)
    
    # Transform all features
    scaled_features = scaler.transform(df_features)

    # 4. Construct sequence samples with purging
    def build_samples_for_split(indices, is_train_or_val=True):
        X_list, y_list, y_crash_list, dates_list = [], [], [], []
        if not indices:
            return (
                np.zeros((0, seq_len, scaled_features.shape[1]), dtype=np.float32),
                np.zeros((0, len(ASSETS)), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                [],
            )
        # Exclude the last horizon elements if is_train_or_val to purge overlapping labels
        usable_indices = indices[:-horizon] if is_train_or_val else indices
        
        for idx in usable_indices:
            # Need seq_len consecutive days ending at idx
            start_idx = idx - seq_len + 1
            if start_idx < 0:
                continue
            # Check if features are valid (i.e., start_idx >= MAX_LOOKBACK so all seq_len rows are valid)
            if start_idx < MAX_LOOKBACK:
                continue
                
            y_val = df_targets.loc[idx, target_cols].values.astype(np.float32)
            if np.isnan(y_val).any():
                continue
                
            y_crash = float(df_targets.loc[idx, "crash_target"])
            x_seq = scaled_features[start_idx : idx + 1] # shape (seq_len, num_features)
            X_list.append(x_seq)
            y_list.append(y_val)
            y_crash_list.append(y_crash)
            dates_list.append(df.loc[idx, "date"].strftime("%Y-%m-%d"))
            
        return (
            np.array(X_list, dtype=np.float32),
            np.array(y_list, dtype=np.float32),
            np.array(y_crash_list, dtype=np.float32),
            dates_list,
        )

    X_train, y_train, y_crash_train, dates_train = build_samples_for_split(train_indices, is_train_or_val=True)
    X_val, y_val, y_crash_val, dates_val = build_samples_for_split(val_indices, is_train_or_val=True)
    X_test, y_test, y_crash_test, dates_test = build_samples_for_split(test_indices, is_train_or_val=False)

    print(f"Sample counts: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    print(f"Feature dimensions: {X_train.shape[2]} features over {seq_len} timesteps")

    train_dataset = TimeSeriesDataset(X_train, y_train, dates_train, y_crash=y_crash_train)
    val_dataset = TimeSeriesDataset(X_val, y_val, dates_val, y_crash=y_crash_val)
    test_dataset = TimeSeriesDataset(X_test, y_test, dates_test, y_crash=y_crash_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "scaler": scaler,
        "feature_names": scaler.feature_names,
        "df_raw": df,
        "train_irx_median": train_irx_median,
        "y_crash_train": y_crash_train,
        "y_crash_val": y_crash_val,
        "y_crash_test": y_crash_test,
    }


def prepare_splits_2025(
    data_path: Path = DATA_PATH_2025,
    seq_len: int = 60,
    horizon: int = 21,
    batch_size: int = 64,
    mode: str = "walk_forward",
) -> Dict[str, Any]:
    """Prepare purged sequence splits on the extended 2005-2025 dataset.

    Modes:
    - 'walk_forward' (default): Train=2005-2019, Val=2020-2022, Test=2023-2025
    - 'expanded_high_rate': Train=2005-2021, Val=2022-2023, Test=2024-2025
    - 'production_2026': Train=2005-2022 (includes 2022 rate-hike bear market), Val=2023-2024, Test=2025
    """
    if mode == "expanded_high_rate":
        return prepare_splits(
            data_path=data_path,
            seq_len=seq_len,
            horizon=horizon,
            batch_size=batch_size,
            train_end_year=2021,
            val_end_year=2023,
        )
    if mode == "production_2026":
        return prepare_splits(
            data_path=data_path,
            seq_len=seq_len,
            horizon=horizon,
            batch_size=batch_size,
            train_end_year=2022,
            val_end_year=2024,
        )
    return prepare_splits(
        data_path=data_path,
        seq_len=seq_len,
        horizon=horizon,
        batch_size=batch_size,
        train_end_year=2019,
        val_end_year=2022,
    )


if __name__ == "__main__":
    splits = prepare_splits()
    print("Dataset split preparation successful!")
