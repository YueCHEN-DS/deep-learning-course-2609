"""Causal inputs and constrained actions for the improved RL allocator.

This module is deliberately separate from the version-1 RL API and checkpoint
format.  It consumes the existing 35 SpecialistSignals values plus 20 causal
market features, and returns allocations in the existing eight-asset order.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features import ASSETS
from src.rl.common import ASSET_ORDER


BASE_OBS_DIM = 35
ACTION_DIM = 8
FEATURE_DIM = 55
HYBRID_INPUT_DIM = FEATURE_DIM + ACTION_DIM
SUPPORTED_INPUT_DIMS = (FEATURE_DIM, HYBRID_INPUT_DIM)
HISTORY_LEN = 252
_EPS = 1e-12
IRX_MISSING_FALLBACK = 0.0

# SpecialistSignals output order: seven calibrated specialist scores, crash
# probability, then 21 asset return/volatility fields and six market fields.
BASE_FEATURE_NAMES = tuple(
    [f"specialist_score_{asset}" for asset in ASSETS]
    + ["crash_probability"]
    + [f"market_ret21_{asset}" for asset in ASSETS]
    + [f"market_ret63_{asset}" for asset in ASSETS]
    + [f"market_vol21_{asset}" for asset in ASSETS]
    + ["VIX_level", "VIX_change21", "VIX_zscore_60", "IRX_level", "IRX_change21", "IRX_change60"]
)

# Feature order is part of the improved checkpoint contract.
MARKET_FEATURE_NAMES = tuple(
    [f"{asset}_drawdown63" for asset in ASSETS]
    + [f"{asset}_drawdown252" for asset in ASSETS]
    + ["QQQ_sma20_ratio", "GLD_sma200_ratio"]
    + ["equity_corr63_mean", "SPY_treasury_corr63_mean", "SPY_GLD_corr63", "IRX_change126"]
)
FEATURE_NAMES = BASE_FEATURE_NAMES + MARKET_FEATURE_NAMES
ANCHOR_FEATURE_NAMES = tuple(f"anchor_{asset}" for asset in ASSET_ORDER)
if len(BASE_FEATURE_NAMES) != BASE_OBS_DIM or len(MARKET_FEATURE_NAMES) != 20 or len(FEATURE_NAMES) != FEATURE_DIM:
    raise RuntimeError("improved RL feature contract has an invalid dimension")


def _market_frame(
    history: pd.DataFrame | Sequence[Mapping[str, Any]],
    irx_fallback: float = IRX_MISSING_FALLBACK,
) -> pd.DataFrame:
    """Validate and return only the trailing causal 252-row market window."""
    frame = history.copy() if isinstance(history, pd.DataFrame) else pd.DataFrame(history)
    missing = [column for column in [*ASSETS, "IRX"] if column not in frame.columns]
    if missing:
        raise ValueError(f"market history is missing required columns: {', '.join(missing)}")
    if len(frame) < HISTORY_LEN:
        raise ValueError(f"market history must contain at least {HISTORY_LEN} rows")
    frame = frame.tail(HISTORY_LEN).copy()
    for column in ASSETS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        values = frame[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"{column} prices must be finite and positive")
    fallback = float(irx_fallback)
    if not np.isfinite(fallback):
        raise ValueError("irx_fallback must be finite")
    frame["IRX"] = pd.to_numeric(frame["IRX"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    frame["IRX"] = frame["IRX"].ffill()
    # Leading gaps and all-null histories use a fixed fallback.  Do not
    # backfill from the first observed yield, which would leak future rows.
    frame["IRX"] = frame["IRX"].fillna(fallback)
    return frame


def _safe_corr(left: np.ndarray, right: np.ndarray) -> float:
    """Pearson correlation of finite paired values; use zero when undefined."""
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 2:
        return 0.0
    a, b = left[valid], right[valid]
    if np.std(a) <= _EPS or np.std(b) <= _EPS:
        return 0.0
    value = float(np.corrcoef(a, b)[0, 1])
    return value if np.isfinite(value) else 0.0


def causal_market_features(history: pd.DataFrame | Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Compute 20 causal market features using no rows beyond the latest close.

    Correlations use the trailing 63 simple daily returns.  Equity correlation
    is the unweighted mean of QQQ-SPY, QQQ-IWM, and SPY-IWM pair correlations;
    the Treasury series is the equal-weight mean of IEF, TLT, and SHY returns.
    IRX change is the absolute yield change over 126 rows, matching the existing
    absolute-change convention for IRX_change21 and IRX_change60.
    """
    frame = _market_frame(history)
    prices = {asset: frame[asset].to_numpy(dtype=np.float64) for asset in ASSETS}
    features: list[float] = []

    for window in (63, 252):
        for asset in ASSETS:
            trailing = prices[asset][-window:]
            features.append(float(trailing[-1] / np.max(trailing) - 1.0))

    features.extend((
        float(prices["QQQ"][-1] / np.mean(prices["QQQ"][-20:]) - 1.0),
        float(prices["GLD"][-1] / np.mean(prices["GLD"][-200:]) - 1.0),
    ))

    returns = {
        asset: pd.Series(prices[asset]).pct_change().to_numpy(dtype=np.float64)[-63:]
        for asset in ASSETS
    }
    equity_corr = np.mean((
        _safe_corr(returns["QQQ"], returns["SPY"]),
        _safe_corr(returns["QQQ"], returns["IWM"]),
        _safe_corr(returns["SPY"], returns["IWM"]),
    ))
    treasury_returns = np.mean(np.vstack([returns[name] for name in ("IEF", "TLT", "SHY")]), axis=0)
    features.extend((
        float(equity_corr),
        _safe_corr(returns["SPY"], treasury_returns),
        _safe_corr(returns["SPY"], returns["GLD"]),
    ))

    irx = frame["IRX"].to_numpy(dtype=np.float64)
    features.append(float(irx[-1] - irx[-127]))
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (20,) or not np.isfinite(result).all():
        raise RuntimeError("causal market features are not a finite 20-element vector")
    return result


def augment_observation(
    history: pd.DataFrame | Sequence[Mapping[str, Any]],
    base_observation: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Append causal market features to one existing 35-value observation."""
    base = np.asarray(base_observation, dtype=np.float32)
    if base.shape != (BASE_OBS_DIM,) or not np.isfinite(base).all():
        raise ValueError("base_observation must contain 35 finite SpecialistSignals values")
    result = np.concatenate((base, causal_market_features(history))).astype(np.float32, copy=False)
    if result.shape != (FEATURE_DIM,):
        raise RuntimeError("augmented observation has an unexpected dimension")
    return result


def actor_input(
    observation: Sequence[float] | np.ndarray,
    anchor: Sequence[float] | Mapping[str, float] | None = None,
    input_dim: int = FEATURE_DIM,
) -> np.ndarray:
    """Build a pure-RL 55-vector or hybrid 63-vector with its zero-cash anchor."""
    values = np.asarray(observation, dtype=np.float32)
    if values.shape != (FEATURE_DIM,) or not np.isfinite(values).all():
        raise ValueError("observation must contain 55 finite values")
    if input_dim == FEATURE_DIM:
        return values
    if input_dim != HYBRID_INPUT_DIM:
        raise ValueError("actor input_dim must be 55 (pure RL) or 63 (hybrid)")
    if anchor is None:
        raise ValueError("the 63-input hybrid actor requires an allocation anchor")
    normalized_anchor = _normalize_zero_cash_anchor(anchor)
    eight_weights = np.concatenate((normalized_anchor, [0.0])).astype(np.float32)
    return np.concatenate((values, eight_weights)).astype(np.float32, copy=False)


def input_feature_names(input_dim: int = FEATURE_DIM) -> tuple[str, ...]:
    """Return the exact observation field names recorded in actor metadata."""
    if input_dim == FEATURE_DIM:
        return FEATURE_NAMES
    if input_dim == HYBRID_INPUT_DIM:
        return FEATURE_NAMES + ANCHOR_FEATURE_NAMES
    raise ValueError("actor input_dim must be 55 (pure RL) or 63 (hybrid)")


def _asset_vector(value: Sequence[float] | Mapping[str, float], name: str) -> np.ndarray:
    if isinstance(value, Mapping):
        try:
            raw = [value[asset] for asset in ASSETS]
        except KeyError as exc:
            raise ValueError(f"{name} mapping must contain every asset in canonical order") from exc
    else:
        raw = value
    vector = np.asarray(raw, dtype=np.float64)
    if vector.shape not in ((7,), (ACTION_DIM,)) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain seven noncash weights or eight weights including cash")
    if np.any(vector < -1e-10):
        raise ValueError(f"{name} must be nonnegative")
    return vector


def _normalize_zero_cash_anchor(anchor: Sequence[float] | Mapping[str, float]) -> np.ndarray:
    values = _asset_vector(anchor, "anchor")[:7].copy()
    total = float(values.sum())
    if total <= _EPS:
        raise ValueError("anchor must have positive noncash exposure")
    return values / total


def zero_cash_anchor(
    stage7_weights: Sequence[float] | Mapping[str, float],
    history: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Return a seven-asset, zero-cash anchor from Stage7 or causal momentum.

    Stage7's seven noncash weights are renormalized to one, even when its
    original allocation held cash.  If those weights are all zero, use
    ``score_i = max(0, 0.5 * return_21_i + 0.5 * return_63_i) / max(vol_63_i,
    1e-6)`` where returns are simple price returns and volatility is the sample
    standard deviation of the trailing 63 log daily returns.  Normalize scores;
    if every momentum score is zero, use normalized inverse 63-day volatility:
    ``1 / max(vol_63_i, 1e-6)``.  This fallback always invests fully in the
    seven ETFs.  IRX missing values use the fixed causal fallback 0.0.
    """
    values = _asset_vector(stage7_weights, "stage7_weights")
    noncash = values[:7]
    total = float(noncash.sum())
    if total > _EPS:
        return (noncash / total).astype(np.float64)

    frame = _market_frame(history)
    scores = []
    for asset in ASSETS:
        prices = frame[asset].to_numpy(dtype=np.float64)
        ret21 = prices[-1] / prices[-22] - 1.0
        ret63 = prices[-1] / prices[-64] - 1.0
        log_returns = np.diff(np.log(prices))[-63:]
        vol63 = float(np.std(log_returns, ddof=1)) if len(log_returns) > 1 else 0.0
        momentum = max(0.0, 0.5 * ret21 + 0.5 * ret63)
        scores.append(momentum / max(vol63, 1e-6))
    scores_array = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores_array).all() or float(scores_array.sum()) <= _EPS:
        inverse_volatility = np.asarray(
            [1.0 / max(float(np.std(np.diff(np.log(frame[asset].to_numpy(dtype=np.float64))[-63:]), ddof=1)), 1e-6)
             for asset in ASSETS],
            dtype=np.float64,
        )
        return inverse_volatility / inverse_volatility.sum()
    return scores_array / scores_array.sum()


def _validate_cash_cap(cash_cap: float) -> float:
    value = float(cash_cap)
    if not np.isfinite(value) or min(abs(value), abs(value - 0.10)) > 1e-12:
        raise ValueError("cash_cap must be explicitly 0 or 0.10")
    return 0.0 if abs(value) <= 1e-12 else 0.10


def _project_bounded_simplex(proposal: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Euclidean projection onto a box-constrained unit simplex by bisection."""
    if np.any(lower > upper + 1e-12) or lower.sum() > 1.0 + 1e-10 or upper.sum() < 1.0 - 1e-10:
        raise ValueError("allocation bounds do not intersect the unit simplex")
    left = float(np.min(proposal - upper) - 1.0)
    right = float(np.max(proposal - lower) + 1.0)
    for _ in range(56):
        midpoint = (left + right) / 2.0
        candidate = np.clip(proposal - midpoint, lower, upper)
        error = float(candidate.sum()) - 1.0
        if abs(error) <= 1e-12:
            left = right = midpoint
            break
        if error > 0.0:
            left = midpoint
        else:
            right = midpoint
    result = np.clip(proposal - (left + right) / 2.0, lower, upper)
    # Bisection leaves only floating-point residue. Correct it on coordinates
    # with available headroom, preserving every individual bound.
    residue = 1.0 - float(result.sum())
    if abs(residue) > 1e-12:
        headroom = (upper - result) if residue > 0 else (result - lower)
        for index in np.argsort(-headroom):
            adjustment = np.sign(residue) * min(abs(residue), float(headroom[index]))
            result[index] += adjustment
            residue -= adjustment
            if abs(residue) <= 1e-12:
                break
    if abs(float(result.sum()) - 1.0) > 1e-8:
        raise RuntimeError("bounded simplex projection failed to normalize the allocation")
    return result


def bounded_residual_allocation(
    anchor: Sequence[float] | Mapping[str, float],
    action: Sequence[float] | np.ndarray,
    delta: float = 0.10,
    cash_cap: float = 0.10,
    action_is_squashed: bool = False,
) -> np.ndarray:
    """Apply an eight-component tanh residual and project around a zero-cash anchor.

    Each component can move by at most ``delta`` from the anchor, with weights
    constrained to [0, 1] and cash additionally capped by ``cash_cap``.  The
    anchor is feasible and an exactly zero action returns it exactly, including
    zero cash.
    """
    base = _normalize_zero_cash_anchor(anchor)
    action_values = np.asarray(action, dtype=np.float64)
    if action_values.shape != (ACTION_DIM,) or not np.isfinite(action_values).all():
        raise ValueError("action must contain eight finite values")
    if action_is_squashed:
        if np.any(action_values < -1.0 - 1e-7) or np.any(action_values > 1.0 + 1e-7):
            raise ValueError("squashed action values must lie in [-1, 1]")
        residual_action = np.clip(action_values, -1.0, 1.0)
    else:
        residual_action = np.tanh(action_values)
    delta_value = float(delta)
    if not np.isfinite(delta_value) or not 0.0 <= delta_value <= 1.0:
        raise ValueError("delta must be finite and between zero and one")
    cap = _validate_cash_cap(cash_cap)
    if not np.any(residual_action):
        return np.concatenate((base, [0.0]))

    anchor8 = np.concatenate((base, [0.0]))
    proposal = anchor8 + delta_value * residual_action
    lower = np.maximum(0.0, anchor8 - delta_value)
    upper = np.minimum(1.0, anchor8 + delta_value)
    upper[-1] = min(upper[-1], cap)
    result = _project_bounded_simplex(proposal, lower, upper)
    return result


def direct_softmax_allocation(
    action: Sequence[float] | np.ndarray,
    cash_cap: float = 0.10,
    action_is_squashed: bool = False,
) -> np.ndarray:
    """Map eight actions to logits at scale 8, then enforce a cash cap.

    Unbounded raw actions are tanh-squashed once.  Already-squashed PPO actions
    are validated and used directly, so this helper agrees with deterministic
    export and does not apply a second squash.
    """
    values = np.asarray(action, dtype=np.float64)
    if values.shape != (ACTION_DIM,) or not np.isfinite(values).all():
        raise ValueError("action must contain eight finite values")
    if action_is_squashed:
        if np.any(values < -1.0 - 1e-7) or np.any(values > 1.0 + 1e-7):
            raise ValueError("squashed action values must lie in [-1, 1]")
        bounded = np.clip(values, -1.0, 1.0)
    else:
        bounded = np.tanh(values)
    cap = _validate_cash_cap(cash_cap)
    logits = 8.0 * bounded
    shifted = logits - float(np.max(logits))
    probabilities = np.exp(np.clip(shifted, -745.0, 0.0))
    probabilities /= float(probabilities.sum())
    cash = min(float(probabilities[-1]), cap)
    noncash = probabilities[:7]
    if float(noncash.sum()) <= _EPS:
        stable = logits[:7] - float(np.max(logits[:7]))
        noncash = np.exp(np.clip(stable, -745.0, 0.0))
    noncash = noncash / float(noncash.sum()) * (1.0 - cash)
    return np.concatenate((noncash, [cash]))


class ImprovedActor(nn.Module):
    """55-input pure-RL or 63-input hybrid MLP with an eight-value raw head."""

    def __init__(self, input_dim: int = FEATURE_DIM, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        if input_dim not in SUPPORTED_INPUT_DIMS or action_dim != ACTION_DIM:
            raise ValueError("ImprovedActor requires 55 or 63 inputs and eight actions")
        self.input_dim = int(input_dim)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, ACTION_DIM),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != self.input_dim:
            raise ValueError(f"ImprovedActor expects observations with {self.input_dim} features")
        return self.network(observation)

    def deterministic_allocation(
        self,
        observation: Sequence[float] | np.ndarray | torch.Tensor,
        anchor: Sequence[float] | Mapping[str, float],
        delta: float = 0.10,
        cash_cap: float = 0.10,
    ) -> np.ndarray:
        """Return deterministic weights using tanh residuals and bounded projection."""
        values = actor_input(observation, anchor=anchor, input_dim=self.input_dim)
        values = torch.as_tensor(values, dtype=torch.float32)
        self.eval()
        with torch.inference_mode():
            action = self(values).cpu().numpy()
        return bounded_residual_allocation(anchor, action, delta=delta, cash_cap=cash_cap)


def _normalizer_vector(
    value: Sequence[float] | np.ndarray | None, default: float, name: str, input_dim: int
) -> list[float]:
    vector = np.full(input_dim, default, dtype=np.float64) if value is None else np.asarray(value, dtype=np.float64)
    if vector.shape != (input_dim,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {input_dim} finite values")
    if name == "obs_scale" and np.any(vector <= 0):
        raise ValueError("obs_scale values must be positive")
    return vector.tolist()


def build_improved_metadata(
    *,
    cash_cap: float,
    component_delta: float,
    action_mode: str = "bounded_residual",
    anchor_identity: str | Mapping[str, Any],
    anchor_file_identities: Mapping[str, str],
    input_dim: int = FEATURE_DIM,
    file_identities: Mapping[str, str] | None = None,
    obs_mean: Sequence[float] | np.ndarray | None = None,
    obs_scale: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Build versioned metadata for a 55-input improved actor release."""
    cap = _validate_cash_cap(cash_cap)
    delta = float(component_delta)
    if not np.isfinite(delta) or not 0.0 <= delta <= 1.0:
        raise ValueError("component_delta must be finite and between zero and one")
    if not isinstance(anchor_file_identities, Mapping):
        raise ValueError("anchor_file_identities must be a path-to-identity mapping")
    if file_identities is not None and not isinstance(file_identities, Mapping):
        raise ValueError("file_identities must be a path-to-identity mapping")
    if input_dim not in SUPPORTED_INPUT_DIMS:
        raise ValueError("input_dim must be 55 (pure RL) or 63 (hybrid)")
    if action_mode not in ("bounded_residual", "direct_softmax"):
        raise ValueError("action_mode must be bounded_residual or direct_softmax")
    identity = anchor_identity if isinstance(anchor_identity, str) else dict(anchor_identity)
    return {
        "schema_version": 1,
        "model_kind": "improved_actor",
        "input_dim": input_dim,
        "feature_names": list(input_feature_names(input_dim)),
        "uses_anchor_input": input_dim == HYBRID_INPUT_DIM,
        "action_dim": ACTION_DIM,
        "asset_order": list(ASSET_ORDER),
        "net_arch": [64, 64],
        "activation": "tanh",
        "action_mode": action_mode,
        "action_transform": (
            "tanh_residual_then_bounded_simplex_projection"
            if action_mode == "bounded_residual"
            else "tanh_raw_action_times_8_as_logits_then_cash_capped_softmax"
        ),
        "component_delta": delta,
        "component_bound": [-delta, delta],
        "cash_cap": cap,
        "anchor_method": "stage7_noncash_renormalized;all_cash_fallback_positive_momentum_over_inverse_volatility",
        "irx_missing_fallback": IRX_MISSING_FALLBACK,
        "anchor_identity": identity,
        "anchor_file_identities": dict(anchor_file_identities),
        "file_identities": dict(file_identities or {}),
        "fallback_formula": {
            "momentum": "max(0, 0.5*simple_return_21 + 0.5*simple_return_63)",
            "inverse_volatility": "divide by max(sample_std(log_daily_returns_63), 1e-6)",
            "normalization": "scores_to_sum_one;all_nonpositive_uses_inverse_volatility",
            "all_momentum_nonpositive": "normalize(1 / max(sample_std(log_daily_returns_63), 1e-6))",
            "irx_missing": f"forward_fill_then_fixed_{IRX_MISSING_FALLBACK}_without_backfill",
        },
        "obs_mean": _normalizer_vector(obs_mean, 0.0, "obs_mean", input_dim),
        "obs_scale": _normalizer_vector(obs_scale, 1.0, "obs_scale", input_dim),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".improved-policy-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def export_improved_actor(
    model: ImprovedActor,
    directory: str | Path,
    *,
    cash_cap: float,
    component_delta: float,
    action_mode: str = "bounded_residual",
    anchor_identity: str | Mapping[str, Any],
    anchor_file_identities: Mapping[str, str],
    input_dim: int = FEATURE_DIM,
    file_identities: Mapping[str, str] | None = None,
    obs_mean: Sequence[float] | np.ndarray | None = None,
    obs_scale: Sequence[float] | np.ndarray | None = None,
) -> Path:
    """Write an isolated improved actor and metadata bundle when explicitly called."""
    directory = Path(directory)
    if model.input_dim != input_dim:
        raise ValueError("model input dimension does not match exported metadata")
    metadata = build_improved_metadata(
        cash_cap=cash_cap,
        component_delta=component_delta,
        action_mode=action_mode,
        anchor_identity=anchor_identity,
        anchor_file_identities=anchor_file_identities,
        input_dim=input_dim,
        file_identities=file_identities,
        obs_mean=obs_mean,
        obs_scale=obs_scale,
    )
    directory.mkdir(parents=True, exist_ok=True)
    actor_path = directory / "improved_actor.pt"
    metadata_path = directory / "improved_policy.json"
    fd, temporary_name = tempfile.mkstemp(prefix="improved-actor-", suffix=".pt.tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, actor_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    metadata["actor_sha256"] = _sha256_file(actor_path)
    _atomic_json(metadata_path, metadata)
    return directory


class FrozenImprovedActor:
    """Loaded, immutable-by-convention inference wrapper for an improved actor."""

    def __init__(self, directory: str | Path, metadata: Mapping[str, Any]) -> None:
        self.directory = Path(directory)
        self.metadata = dict(metadata)
        self.mean = np.asarray(metadata["obs_mean"], dtype=np.float32)
        self.scale = np.asarray(metadata["obs_scale"], dtype=np.float32)
        self.input_dim = int(metadata["input_dim"])
        self.actor = ImprovedActor(input_dim=self.input_dim)
        try:
            state = torch.load(self.directory / "improved_actor.pt", map_location="cpu", weights_only=True)
        except TypeError:  # PyTorch versions before the weights_only argument.
            state = torch.load(self.directory / "improved_actor.pt", map_location="cpu")
        self.actor.load_state_dict(state, strict=True)
        self.actor.eval()

    def raw_action(
        self,
        observation: Sequence[float] | np.ndarray,
        anchor: Sequence[float] | Mapping[str, float] | None = None,
    ) -> np.ndarray:
        values = actor_input(observation, anchor=anchor, input_dim=self.input_dim)
        normalized = np.clip((values - self.mean) / self.scale, -10.0, 10.0)
        with torch.inference_mode():
            action = self.actor(torch.from_numpy(normalized)).cpu().numpy()
        return action.astype(np.float64, copy=False)

    def allocate(
        self,
        observation: Sequence[float] | np.ndarray,
        anchor: Sequence[float] | Mapping[str, float] | None = None,
    ) -> np.ndarray:
        action = self.raw_action(observation, anchor=anchor)
        if self.metadata["action_mode"] == "direct_softmax":
            return direct_softmax_allocation(action, cash_cap=float(self.metadata["cash_cap"]))
        if anchor is None:
            raise ValueError("bounded-residual inference requires its allocation anchor")
        return bounded_residual_allocation(anchor, action,
                                           delta=float(self.metadata["component_delta"]),
                                           cash_cap=float(self.metadata["cash_cap"]))


def load_frozen_improved_actor(
    directory: str | Path,
    expected_metadata: Mapping[str, Any] | None = None,
) -> FrozenImprovedActor:
    """Load an improved actor after checking its dimensions, feature schema, and hash."""
    directory = Path(directory)
    metadata_path = directory / "improved_policy.json"
    actor_path = directory / "improved_actor.pt"
    if not metadata_path.is_file() or not actor_path.is_file():
        raise FileNotFoundError("improved actor bundle requires improved_actor.pt and improved_policy.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata.get("schema_version") != 1
            or metadata.get("model_kind") != "improved_actor"
            or metadata.get("input_dim") not in SUPPORTED_INPUT_DIMS
            or metadata.get("feature_names") != list(input_feature_names(metadata.get("input_dim")))
            or metadata.get("action_dim") != ACTION_DIM
            or metadata.get("asset_order") != list(ASSET_ORDER)
            or metadata.get("net_arch") != [64, 64]
            or metadata.get("irx_missing_fallback") != IRX_MISSING_FALLBACK):
        raise ValueError("incompatible improved actor metadata")
    if metadata.get("action_mode") not in ("bounded_residual", "direct_softmax"):
        raise ValueError("incompatible improved actor action mode")
    input_dim = int(metadata["input_dim"])
    mean = np.asarray(metadata.get("obs_mean"), dtype=np.float32)
    scale = np.asarray(metadata.get("obs_scale"), dtype=np.float32)
    if (mean.shape != (input_dim,) or scale.shape != (input_dim,)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("invalid improved actor observation normalizer")
    _validate_cash_cap(metadata.get("cash_cap"))
    delta = float(metadata.get("component_delta", np.nan))
    if not np.isfinite(delta) or not 0.0 <= delta <= 1.0:
        raise ValueError("invalid improved actor component bound")
    if not isinstance(metadata.get("anchor_identity"), (str, dict)) or not isinstance(metadata.get("anchor_file_identities"), dict):
        raise ValueError("improved actor anchor identity is missing")
    expected_hash = metadata.get("actor_sha256")
    if expected_hash is not None and expected_hash != _sha256_file(actor_path):
        raise ValueError("improved actor checksum does not match metadata")
    if expected_metadata is not None:
        for key, expected_value in expected_metadata.items():
            if metadata.get(key) != expected_value:
                raise ValueError(f"improved actor metadata mismatch for {key}")
    return FrozenImprovedActor(directory, metadata)

