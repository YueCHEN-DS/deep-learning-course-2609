"""Research-only correction for single-class crash-gate calibration.

Version-1 artifacts and inference remain unchanged. A calibration period with
no positive crash labels cannot calibrate a classifier. For such a bundle this
adapter retains its fitted classifier's raw probability instead of replacing
every future prediction with the calibration period's constant event rate.
These fallback probabilities are explicitly uncalibrated.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import re
import time

import numpy as np
import pandas as pd

from src.features import FeatureScaler, compute_raw_features
from src.rl.signals import (
    PUBLIC_CUTOFF,
    SpecialistSignals,
    _gate_raw_probabilities,
    _normalize_market_frame,
)

GATE_PROTOCOL = "raw_fitted_probability_when_calibration_is_single_class_v1"


def needs_raw_fallback(calibration: dict, gatekeeper) -> bool:
    return (
        calibration.get("kind") == "constant"
        and gatekeeper is not None
        and bool(getattr(gatekeeper, "is_fitted", False))
    )


def corrected_gate_probabilities(gatekeeper, latest_scaled, calibration: dict, previous):
    """Preserve valid Platt outputs and unavailable classifiers exactly."""
    old = np.asarray(previous, dtype=np.float32)
    if not needs_raw_fallback(calibration, gatekeeper):
        return old.copy()
    raw = np.asarray(_gate_raw_probabilities(gatekeeper, latest_scaled), dtype=np.float32)
    if raw.shape != old.shape or not np.isfinite(raw).all():
        raise ValueError("fitted gate returned invalid probability values")
    if np.any(raw < 0) or np.any(raw > 1):
        raise ValueError("fitted gate probabilities must be between zero and one")
    return raw


class ImprovedSpecialistSignals(SpecialistSignals):
    """Same 35 fields as v1; only degenerate fitted-gate calibration changes."""

    def _observations_from_contexts(self, sequences, latest_raw, raw_rows):
        result = super()._observations_from_contexts(sequences, latest_raw, raw_rows)
        if len(result) and needs_raw_fallback(self.gate_calibration, self.gatekeeper):
            raw_latest = pd.DataFrame(
                np.asarray(sequences)[:, -1, :], columns=self.scaler.feature_names
            )
            latest_scaled = self.scaler.transform(raw_latest)
            result[:, 7] = corrected_gate_probabilities(
                self.gatekeeper, latest_scaled, self.gate_calibration, result[:, 7]
            )
        return result


def _verified_config(directory: Path) -> dict:
    path = directory / "bundle_config.json"
    content = path.read_bytes()
    marker = json.loads((directory / "bundle_complete.json").read_text())
    if hashlib.sha256(content).hexdigest() != marker.get("config_sha256"):
        raise ValueError(f"specialist completion identity mismatch: {directory}")
    return json.loads(content)


def refresh_degenerate_gate_cache(
    frame: pd.DataFrame,
    observations: np.ndarray,
    signals_root: str | Path,
    final_bundle: str | Path,
    deadline: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Copy a trusted OOF cache, correcting each bundle's assigned dates only.

    No fitting, cache writes, changes to original observations, or post-cutoff
    observations are permitted. Full-frame features are causal; only endpoint
    features are needed to reevaluate the classifier.
    """
    data = _normalize_market_frame(frame, enforce_public_cutoff=True)
    original = np.asarray(observations, dtype=np.float32)
    if original.shape != (len(data), 35):
        raise ValueError("signal cache must have shape (market rows, 35)")
    result = original.copy()
    years = data["date"].dt.year.to_numpy()
    root = Path(signals_root)
    bundles = []
    for directory in sorted(root.glob("fold_*")):
        match = re.match(r"fold_(\d{4})_(\d{4})_", directory.name)
        if directory.is_dir() and match:
            bundles.append((directory, int(match[1]), int(match[2])))
    final = Path(final_bundle)
    final_config = _verified_config(final)
    bundles.append((final, int(final_config["calibration_year"]) + 1, PUBLIC_CUTOFF.year))
    seen = np.zeros(len(data), dtype=bool)
    records = []
    for directory, start_year, end_year in bundles:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("signal correction reached the run deadline")
        indices = np.flatnonzero((years >= start_year) & (years <= end_year))
        indices = indices[np.isfinite(original[indices]).all(axis=1)]
        if not len(indices):
            continue
        if seen[indices].any():
            raise ValueError("source signal bundles assign overlapping cache rows")
        config = _verified_config(directory)
        if int(config["fit_end_year"]) >= start_year or int(config["calibration_year"]) >= start_year:
            raise ValueError("signal bundle was not frozen before its assigned prediction block")
        seen[indices] = True
        calibration = config["gate_calibration"]
        before = result[indices, 7].copy()
        gate_path = directory / "crash_gatekeeper.pkl"
        gate = None
        if gate_path.is_file():
            with gate_path.open("rb") as stream:
                gate = pickle.load(stream)
        changed_protocol = needs_raw_fallback(calibration, gate)
        if changed_protocol:
            scaler = FeatureScaler.load(directory / "scaler.json")
            raw = compute_raw_features(data, train_irx_median=float(config["irx_fallback"]))
            latest = scaler.transform(raw.iloc[indices])
            result[indices, 7] = corrected_gate_probabilities(gate, latest, calibration, before)
        after = result[indices, 7]
        records.append({
            "bundle": str(directory), "fit_end_year": int(config["fit_end_year"]),
            "calibration_year": int(config["calibration_year"]),
            "prediction_years": [start_year, end_year], "rows": len(indices),
            "config_sha256": hashlib.sha256((directory / "bundle_config.json").read_bytes()).hexdigest(),
            "gate_sha256": hashlib.sha256(gate_path.read_bytes()).hexdigest() if gate_path.is_file() else None,
            "original_calibration": calibration, "raw_uncalibrated_fallback": changed_protocol,
            "changed_rows": int(np.count_nonzero(before != after)),
            "before_range": [float(before.min()), float(before.max())],
            "after_range": [float(after.min()), float(after.max())],
            "after_std": float(after.std()),
        })
    required = np.isfinite(original).all(axis=1)
    if not np.all(seen[required]):
        raise ValueError("some finite cached observations lack a verified signal-bundle mapping")
    return result, {
        "protocol": GATE_PROTOCOL,
        "scope": "research copy; v1 models, calibration configs and caches unchanged",
        "probability_note": "Raw fallback probabilities have no separate calibration.",
        "bundles": records,
        "total_changed_rows": int(np.count_nonzero(original[required, 7] != result[required, 7])),
    }
