"""Frozen residual-activation metadata and training-window VIX gate."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


ALWAYS = "always"
VIX_UPPER_TRAINING_QUANTILE = "vix_upper_training_quantile"
TRAINING_QUANTILE = 0.90
FIT_START = "2008-01-02"
FIT_END = "2017-12-29"
_GATE_FIELDS = {
    "kind", "quantile", "threshold", "fit_start", "fit_end", "source_sha256", "rows",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_vix_upper_training_quantile(
    market_csv: str | Path,
    parent_policy_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit the fixed 90th-percentile VIX trigger on the declared train dates.

    The input file must match the SHA-256 already recorded by the parent actor
    under ``file_identities.market_csv``. Dates outside the fixed inclusive
    training interval are never included in the quantile.
    """
    if not isinstance(parent_policy_metadata, Mapping):
        raise ValueError("parent policy metadata must be a mapping")
    file_identities = parent_policy_metadata.get("file_identities")
    expected_sha = file_identities.get("market_csv") if isinstance(file_identities, Mapping) else None
    if (not isinstance(expected_sha, str) or len(expected_sha) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha)):
        raise ValueError("parent policy metadata must record file_identities.market_csv SHA-256")

    csv_path = Path(market_csv).expanduser().resolve()
    actual_sha = sha256_file(csv_path)
    if actual_sha != expected_sha:
        raise ValueError("released market CSV SHA-256 does not match parent policy metadata")
    frame = pd.read_csv(csv_path, usecols=["Date", "VIX"])
    dates = pd.to_datetime(frame["Date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("released market CSV contains invalid dates")
    vix = pd.to_numeric(frame["VIX"], errors="coerce").to_numpy(dtype=np.float64)
    start = pd.Timestamp(FIT_START)
    end = pd.Timestamp(FIT_END)
    train_mask = ((dates >= start) & (dates <= end)).to_numpy()
    training_vix = vix[train_mask]
    if training_vix.size == 0:
        raise ValueError("released market CSV has no rows in the fixed VIX training interval")
    if not np.isfinite(training_vix).all():
        raise ValueError("VIX must be finite for every row in the fixed training interval")
    if np.any(training_vix < 0.0):
        raise ValueError("VIX values in the fixed training interval must be nonnegative")

    # Hash again after reading so the recorded identity cannot race a file edit.
    if sha256_file(csv_path) != actual_sha:
        raise ValueError("released market CSV changed while fitting the VIX threshold")
    threshold = float(np.quantile(training_vix, TRAINING_QUANTILE, method="linear"))
    return {
        "kind": VIX_UPPER_TRAINING_QUANTILE,
        "quantile": TRAINING_QUANTILE,
        "threshold": threshold,
        "fit_start": FIT_START,
        "fit_end": FIT_END,
        "source_sha256": actual_sha,
        "rows": int(training_vix.size),
    }


def validate_residual_activation(
    value: Any,
    *,
    parent_policy_metadata: Mapping[str, Any],
    input_dim: int,
    anchor_transform: str,
    action_mode: str,
) -> dict[str, Any]:
    """Validate frozen gate metadata, defaulting absent metadata to always-on."""
    if value is None:
        return {"kind": ALWAYS}
    if not isinstance(value, Mapping):
        raise ValueError("residual_activation metadata must be an object")
    config = dict(value)
    kind = config.get("kind")
    if kind == ALWAYS:
        if set(config) != {"kind"}:
            raise ValueError("always residual_activation metadata must contain only kind")
        return config
    if kind != VIX_UPPER_TRAINING_QUANTILE:
        raise ValueError(f"unsupported residual_activation kind: {kind!r}")
    if set(config) != _GATE_FIELDS:
        raise ValueError("vix_upper_training_quantile metadata has missing or unknown fields")
    if input_dim != 63 or anchor_transform != "cash_to_shy_v1" or action_mode != "bounded_residual":
        raise ValueError("VIX residual gate requires a cash_to_shy_v1 63-input bounded-residual actor")
    quantile = config.get("quantile")
    threshold = config.get("threshold")
    rows = config.get("rows")
    if (isinstance(quantile, bool) or not isinstance(quantile, (int, float))
            or not math.isclose(float(quantile), TRAINING_QUANTILE, rel_tol=0.0, abs_tol=0.0)):
        raise ValueError("VIX residual gate quantile must be exactly 0.90")
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold)) or float(threshold) < 0.0):
        raise ValueError("VIX residual gate threshold must be finite and nonnegative")
    if config.get("fit_start") != FIT_START or config.get("fit_end") != FIT_END:
        raise ValueError("VIX residual gate must use the fixed training date interval")
    if (not isinstance(rows, int) or isinstance(rows, bool) or rows < 1):
        raise ValueError("VIX residual gate rows must be a positive integer")
    source_sha = config.get("source_sha256")
    if (not isinstance(source_sha, str) or len(source_sha) != 64
            or any(character not in "0123456789abcdef" for character in source_sha)):
        raise ValueError("VIX residual gate source_sha256 must be a lowercase SHA-256")
    file_identities = parent_policy_metadata.get("file_identities")
    recorded_sha = file_identities.get("market_csv") if isinstance(file_identities, Mapping) else None
    if recorded_sha != source_sha:
        raise ValueError("VIX residual gate source SHA differs from the parent market_csv identity")
    return config


def residual_is_active(config: Mapping[str, Any], latest_vix: Any) -> bool:
    """Return whether to run PPO at the latest row; invalid gated VIX fails closed."""
    if config.get("kind") == ALWAYS:
        return True
    if config.get("kind") != VIX_UPPER_TRAINING_QUANTILE:
        raise ValueError("residual_activation config was not validated")
    if isinstance(latest_vix, (bool, np.bool_)):
        raise ValueError("latest VIX must be finite and nonnegative to evaluate the residual gate")
    try:
        vix = float(latest_vix)
    except (TypeError, ValueError) as exc:
        raise ValueError("latest VIX must be finite to evaluate the residual gate") from exc
    if not math.isfinite(vix) or vix < 0.0:
        raise ValueError("latest VIX must be finite and nonnegative to evaluate the residual gate")
    return vix >= float(config["threshold"])
