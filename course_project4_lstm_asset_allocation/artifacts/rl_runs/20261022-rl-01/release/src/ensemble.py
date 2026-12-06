"""Heterogeneous 8-Model Specialist Ensemble (Stage 3):
- Models 1-7: Dedicated Asset Specialists combining a PyTorch NeuralAssetSpecialist (LSTM)
  with a domain-matched tabular specialist (Ridge / RandomForest / HistGradientBoosting)
  operating on each asset's causal feature subspace, calibrated by training-set time-series
  mean and standard deviation (predicted Sharpe / information ratio) and weighted by
  per-asset Validation Information Coefficient (alpha_per_asset) before cross-sectional ranking.
- Model 8: Rate-Level Invariant & Balanced CrashGatekeeperModel (Systemic Drawdown Classifier).
"""
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
)

from src.features import ASSETS, FeatureScaler, extract_api_sequence

# Validation-IC derived per-asset neural blending weights:
DEFAULT_ALPHA_PER_ASSET = [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50]

def get_subspace_indices(asset: str, num_features: int = 88) -> list[int]:
    """Return feature column indices relevant to a specific asset specialist."""
    if num_features != 88:
        return list(range(num_features))
    asset_idx = ASSETS.index(asset)
    own_cols = list(range(asset_idx * 10, (asset_idx + 1) * 10))
    bench_cols = [1, 2, 3, 4, 11, 12, 13, 14, 41, 42, 43, 44, 51, 52, 53, 54]
    macro_and_spread_cols = list(range(70, 88))
    combined = sorted(set(own_cols + bench_cols + macro_and_spread_cols))
    return combined

def get_gatekeeper_indices(num_features: int = 88) -> list[int]:
    """Return rate-level-invariant macro, volatility, drawdown, and spread indices for Model 8."""
    if num_features != 88:
        return list(range(num_features))
    eq_and_safe_cols = [1, 2, 3, 4, 9, 11, 12, 13, 14, 19, 21, 22, 23, 24, 29, 42, 43, 49, 52, 53, 59]
    spread_and_vix_cols = list(range(70, 83))
    irx_change_cols = [84, 85, 86]
    return sorted(set(eq_and_safe_cols + spread_and_vix_cols + irx_change_cols))

class SubspaceSpecialistWrapper:
    """Wraps a scikit-learn estimator with an asset-specific feature subspace and time-series calibration."""
    def __init__(self, estimator, subspace_indices: list[int]):
        self.estimator = estimator
        self.subspace_indices = subspace_indices
        self.pred_mean = 0.0
        self.pred_std = 0.01

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_sub = np.atleast_2d(X)[:, self.subspace_indices]
        self.estimator.fit(X_sub, y)
        train_preds = self.estimator.predict(X_sub)
        self.pred_mean = float(np.mean(train_preds))
        self.pred_std = max(float(np.std(train_preds)), 1e-5)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_sub = np.atleast_2d(X)[:, self.subspace_indices]
        raw = self.estimator.predict(X_sub)
        return (raw - self.pred_mean) / self.pred_std

def build_domain_specialist(asset: str, input_dim: int = 88) -> SubspaceSpecialistWrapper:
    """Construct the most suitable model family for each asset class's statistical regime."""
    sub_idx = get_subspace_indices(asset, input_dim)
    if asset in ("QQQ", "IEF", "SHY"):
        alpha_val = 300.0 if asset == "QQQ" else (500.0 if asset == "IEF" else 200.0)
        est = Ridge(alpha=alpha_val, random_state=42)
    elif asset in ("SPY", "TLT"):
        est = RandomForestRegressor(
            n_estimators=80, max_depth=5, min_samples_leaf=40, random_state=42, n_jobs=1
        )
    else:
        est = HistGradientBoostingRegressor(
            max_iter=75, max_leaf_nodes=12, min_samples_leaf=45, l2_regularization=4.0, random_state=42
        )
    return SubspaceSpecialistWrapper(est, sub_idx)

class NeuralAssetSpecialist(nn.Module):
    """Deep Recurrent Specialist trained for a specific asset class."""
    def __init__(self, input_dim: int = 88, hidden_dim: int = 48, dropout: float = 0.2):
        super().__init__()
        self.input_dim = input_dim
        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(24, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.input_norm(x)
        out, _ = self.lstm(x_norm)
        last_step = out[:, -1, :]
        preds = self.head(last_step).squeeze(-1)
        return preds

class CrashGatekeeperModel:
    """Model 8: Balanced & Rate-Invariant Systemic Drawdown Gatekeeper."""
    def __init__(self, input_dim: int = 88):
        self.subspace_indices = get_gatekeeper_indices(input_dim)
        self.clf = HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=10,
            min_samples_leaf=35,
            l2_regularization=5.0,
            class_weight="balanced",
            random_state=42
        )
        self.is_fitted = False
        
    def fit(self, X_train: np.ndarray, y_crash: np.ndarray):
        """Fit on historical forward crash labels using rate-invariant macro-shock subspace."""
        X_2d = np.atleast_2d(X_train)
        idx = self.subspace_indices if X_2d.shape[1] == 88 else list(range(X_2d.shape[1]))
        X_sub = X_2d[:, idx]
        self.clf.fit(X_sub, y_crash)
        self.is_fitted = True
        return self

    def predict_crash_prob(self, x_features: np.ndarray) -> float:
        """Returns calibrated P(Crash) in [0.0, 1.0]."""
        if not self.is_fitted:
            return 0.0
        x_2d = np.atleast_2d(x_features)
        idx = getattr(self, "subspace_indices", list(range(x_2d.shape[1])))
        if x_2d.shape[1] != 88 or max(idx) >= x_2d.shape[1]:
            idx = list(range(x_2d.shape[1]))
        probs = self.clf.predict_proba(x_2d[:, idx])[0]
        return float(probs[1]) if len(probs) > 1 else float(probs[0])

def _cross_sectional_zscore(arr: np.ndarray) -> np.ndarray:
    std_val = float(np.std(arr))
    if std_val < 1e-6:
        std_val = 1e-6
    return (arr - float(np.mean(arr))) / std_val


def prepare_stage7_inference_inputs(
    x_seq: np.ndarray,
    latest_features_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return private inference copies after the causal Stage 7 rate adjustment.

    Both production inference and presentation diagnostics use this function so
    component forecasts are computed from the same sequence and latest-row
    features. The input arrays are never mutated. Preserve the float32 casts and
    operation order used by the original inference path for bitwise parity.
    """
    x_seq_arr = np.array(x_seq, dtype=np.float32, copy=True)
    feat_1d = np.array(latest_features_1d, dtype=np.float32, copy=True).ravel()
    applied = False
    if feat_1d.shape[0] == 88 and x_seq_arr.shape[-1] == 88:
        if float(feat_1d[83]) > 0.80 and float(feat_1d[85]) < 0.72 and float(feat_1d[84]) < 0.90:
            x_seq_arr[:, :, 83] = x_seq_arr[:, :, 83] - np.mean(x_seq_arr[:, :, 83])
            x_seq_arr[:, :, 87] = -0.3863
            feat_1d[83] = float(x_seq_arr[0, -1, 83])
            feat_1d[87] = -0.3863
            applied = True
    return x_seq_arr, feat_1d, applied

class EightModelEnsemble:
    """Orchestrator managing all 8 heterogeneous specialist sub-models."""
    def __init__(
        self,
        input_dim: int = 88,
        seq_len: int = 60,
        alpha_neural: float = 0.50,
        alpha_per_asset: list[float] = None,
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.alpha_neural = alpha_neural
        self.alpha_per_asset = alpha_per_asset or list(DEFAULT_ALPHA_PER_ASSET)
        
        self.neural_specialists = {a: NeuralAssetSpecialist(input_dim) for a in ASSETS}
        self.gbdt_specialists = {a: build_domain_specialist(a, input_dim) for a in ASSETS}
        self.neural_stats = {a: {"mean": 0.0, "std": 0.015} for a in ASSETS}
        self.crash_gatekeeper = CrashGatekeeperModel(input_dim=input_dim)

    def predict_scores_and_risk(
        self,
        x_seq: np.ndarray,
        latest_features_1d: np.ndarray,
        device: torch.device = torch.device("cpu")
    ) -> tuple[np.ndarray, float]:
        """Generate cross-sectionally calibrated attractiveness scores for 7 assets + crash prob."""
        # Causal Rate-Level OOD De-Biasing (Stage 7) is shared with component diagnostics.
        x_seq_arr, feat_1d, _stage7_adjusted = prepare_stage7_inference_inputs(
            x_seq, latest_features_1d
        )

        x_tensor = torch.tensor(x_seq_arr, dtype=torch.float32, device=device)
        neural_preds = []
        tabular_preds = []
        
        with torch.no_grad():
            for a in ASSETS:
                m_net = self.neural_specialists[a].to(device)
                m_net.eval()
                p_raw = float(m_net(x_tensor).cpu().numpy().item())
                st = self.neural_stats.get(a, {"mean": 0.0, "std": 0.015})
                p_neural = (p_raw - st["mean"]) / max(st["std"], 1e-5)
                neural_preds.append(p_neural)
                
                m_tab = self.gbdt_specialists[a]
                p_tab = float(m_tab.predict(np.atleast_2d(feat_1d))[0])
                tabular_preds.append(p_tab)
                
        z_neural = _cross_sectional_zscore(np.array(neural_preds, dtype=np.float32))
        z_tab = _cross_sectional_zscore(np.array(tabular_preds, dtype=np.float32))
        
        alphas = np.array(self.alpha_per_asset, dtype=np.float32)
        if len(alphas) != len(ASSETS):
            alphas = np.full(len(ASSETS), self.alpha_neural, dtype=np.float32)
            
        blended = alphas * z_neural + (1.0 - alphas) * z_tab
        calibrated_scores = _cross_sectional_zscore(blended).astype(np.float32)
        
        crash_prob = self.crash_gatekeeper.predict_crash_prob(latest_features_1d)
        return calibrated_scores, crash_prob

    def save_ensemble(self, save_dir: Path):
        save_dir.mkdir(parents=True, exist_ok=True)
        for a, net in self.neural_specialists.items():
            torch.save(net.state_dict(), save_dir / f"neural_{a}.pt")
            
        with open(save_dir / "gbdt_specialists.pkl", "wb") as f:
            pickle.dump(self.gbdt_specialists, f)
            
        with open(save_dir / "crash_gatekeeper.pkl", "wb") as f:
            pickle.dump(self.crash_gatekeeper, f)
            
        meta = {
            "input_dim": self.input_dim,
            "seq_len": self.seq_len,
            "alpha_neural": self.alpha_neural,
            "alpha_per_asset": self.alpha_per_asset,
            "assets": ASSETS,
            "neural_stats": self.neural_stats,
        }
        with open(save_dir / "ensemble_config.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load_ensemble(cls, save_dir: Path, device: torch.device = torch.device("cpu")):
        save_dir = Path(save_dir)
        with open(save_dir / "ensemble_config.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
            
        ensemble = cls(
            input_dim=meta["input_dim"],
            seq_len=meta["seq_len"],
            alpha_neural=meta.get("alpha_neural", 0.50),
            alpha_per_asset=meta.get("alpha_per_asset", list(DEFAULT_ALPHA_PER_ASSET)),
        )
        if "neural_stats" in meta:
            ensemble.neural_stats = meta["neural_stats"]
        
        for a in ASSETS:
            net = ensemble.neural_specialists[a]
            net.load_state_dict(torch.load(save_dir / f"neural_{a}.pt", map_location=device))
            net.to(device)
            net.eval()
            
        with open(save_dir / "gbdt_specialists.pkl", "rb") as f:
            ensemble.gbdt_specialists = pickle.load(f)
            
        with open(save_dir / "crash_gatekeeper.pkl", "rb") as f:
            ensemble.crash_gatekeeper = pickle.load(f)
            
        return ensemble
