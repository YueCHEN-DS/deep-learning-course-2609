"""Isolated, non-publishing PPO research trainer for improved RL allocations.

The existing 35-wide API and version-1 RL checkpoints are not modified.  This
CLI reads a completed SpecialistSignals cache, verifies it against the exact
market CSV bytes and dates, augments observations causally, and writes all
research output beneath a caller-selected fresh run directory.

Gymnasium and Stable-Baselines3 are imported only when ``train_run`` executes,
so importing this module remains safe in the lightweight Mac/API environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features import ASSETS
from src.rl.common import ASSET_ORDER
from src.rl.improvement import (
    ACTION_DIM,
    FEATURE_DIM,
    HYBRID_INPUT_DIM,
    ImprovedActor,
    actor_input,
    bounded_residual_allocation,
    build_improved_metadata,
    direct_softmax_allocation,
    export_improved_actor,
    input_feature_names,
    load_frozen_improved_actor,
    zero_cash_anchor,
)


HARD_MAX_HOURS = 12.0
DEFAULT_OPTIMIZER_HOURS = 10.5
FINALIZATION_RESERVE_SECONDS = 10 * 60
PILOT_STEPS = 100_000
CHUNK_STEPS = 100_000
MAX_STEPS = 1_000_000
MIN_CONTINUATION_STEPS = 300_000
NO_IMPROVEMENT_PATIENCE = 3
N_ENVS = 8
N_STEPS = 128
ROLLOUT_QUANTUM = N_ENVS * N_STEPS
PILOT_TARGET_STEPS = math.ceil(PILOT_STEPS / ROLLOUT_QUANTUM) * ROLLOUT_QUANTUM
MAX_TRAIN_STEPS = (MAX_STEPS // ROLLOUT_QUANTUM) * ROLLOUT_QUANTUM
SEEDS = (17, 42, 123)
LEARNING_RATES = (1e-4, 3e-4)
HYBRID_DELTAS = (0.10, 0.25)
RUN_SCHEMA_VERSION = 1


class TrainingDeadline(RuntimeError):
    """Raised when preparation reaches the hard run deadline."""


class RunClock:
    """Persistent optimizer and hard deadlines that include data preparation."""

    def __init__(self, started_wall: float | None = None, max_hours: float = 12.0,
                 optimizer_hours: float = DEFAULT_OPTIMIZER_HOURS) -> None:
        self.started_wall = time.time() if started_wall is None else float(started_wall)
        self.started_monotonic = time.monotonic() - max(0.0, time.time() - self.started_wall)
        self.optimizer_deadline_wall = self.started_wall + float(optimizer_hours) * 3600.0
        self.hard_deadline_wall = self.started_wall + float(max_hours) * 3600.0
        self.optimizer_deadline = self.started_monotonic + float(optimizer_hours) * 3600.0
        self.hard_deadline = self.started_monotonic + float(max_hours) * 3600.0

    @classmethod
    def from_status(cls, status: Mapping[str, Any]) -> "RunClock":
        started = _parse_utc_epoch(status.get("started_at"))
        optimizer = _parse_utc_epoch(status.get("optimizer_deadline_at"))
        hard = _parse_utc_epoch(status.get("hard_deadline_at"))
        if started is None or optimizer is None or hard is None:
            raise ValueError("resume status has no valid persistent deadlines")
        now_wall = time.time()
        now_mono = time.monotonic()
        clock = object.__new__(cls)
        clock.started_wall = started
        clock.started_monotonic = now_mono - max(0.0, now_wall - started)
        clock.optimizer_deadline_wall = optimizer
        clock.hard_deadline_wall = hard
        clock.optimizer_deadline = now_mono + (optimizer - now_wall)
        clock.hard_deadline = now_mono + (hard - now_wall)
        return clock

    def hard_remaining(self) -> float:
        return self.hard_deadline - time.monotonic()

    def optimizer_remaining(self) -> float:
        return self.optimizer_deadline - time.monotonic()

    def require_hard_time(self, stage: str) -> None:
        if self.hard_remaining() <= 0:
            raise TrainingDeadline(f"hard 12-hour deadline reached during {stage}")

    def require_finalization_reserve(self, stage: str) -> None:
        remaining = self.hard_remaining()
        if remaining < FINALIZATION_RESERVE_SECONDS:
            raise TrainingDeadline(
                f"less than {FINALIZATION_RESERVE_SECONDS} seconds remain for {stage}; "
                "the trainer preserves its finalization reserve"
            )

    def may_optimize(self) -> bool:
        return self.optimizer_remaining() > 0 and self.hard_remaining() > 0

    def as_status(self) -> dict[str, str]:
        return {
            "started_at": _utc(self.started_wall),
            "optimizer_deadline_at": _utc(self.optimizer_deadline_wall),
            "hard_deadline_at": _utc(self.hard_deadline_wall),
        }


def _utc(timestamp: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_utc_epoch(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    from datetime import datetime
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _safe_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _sha_json(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _research_code_identities() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    relative_paths = (
        "src/rl/improvement_train.py",
        "src/rl/improvement.py",
        "src/rl/improvement_signals.py",
        "src/rl/train.py",
        "src/rl/environment.py",
        "src/allocation.py",
        "src/features.py",
    )
    return {name: _sha256_file(root / name) for name in relative_paths}


def _validate_cash_cap(value: float) -> float:
    cap = float(value)
    if not np.isfinite(cap) or min(abs(cap), abs(cap - 0.10)) > 1e-12:
        raise ValueError("--cash-cap must be explicitly 0 or 0.10")
    return 0.0 if abs(cap) <= 1e-12 else 0.10


def _split_indices(metadata: Mapping[str, Any], row_count: int) -> dict[str, int]:
    result = {}
    for split in ("train", "val", "test"):
        for edge in ("start", "end"):
            key = f"{split}_{edge}_idx"
            if key not in metadata:
                raise ValueError(f"training cache metadata is missing {key}")
            result[key] = int(metadata[key])
        start, end = result[f"{split}_start_idx"], result[f"{split}_end_idx"]
        if start < 0 or end < start or end >= row_count:
            raise ValueError(f"invalid cached {split} interval [{start}, {end}]")
    if result["train_end_idx"] >= result["val_start_idx"] or result["val_end_idx"] >= result["test_start_idx"]:
        raise ValueError("cached train, validation, and test intervals overlap or are out of order")
    return result


def _load_cache_candidate(metadata_path: Path, data_sha256: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    cache_path = metadata_path.with_suffix(".npz")
    if not cache_path.is_file():
        return None
    try:
        metadata = _safe_json(metadata_path)
        config = metadata.get("config")
        result_meta = metadata.get("result_meta")
        if metadata.get("status") != "complete" or not isinstance(config, dict) or not isinstance(result_meta, dict):
            return None
        if config.get("data_sha256") != data_sha256 or result_meta.get("source_sha256") != data_sha256:
            return None
        if int(config.get("history_len", 0)) != 252:
            return None
        expected_cache_key = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        if metadata_path.stem != f"training_data_{expected_cache_key}":
            return None
        with np.load(cache_path, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in ("observations", "prices", "dates")}
        identity = {
            "metadata_path": str(metadata_path.resolve()),
            "npz_path": str(cache_path.resolve()),
            "metadata_sha256": _sha256_file(metadata_path),
            "npz_sha256": _sha256_file(cache_path),
            "cache_key": expected_cache_key,
            "cache_config_sha256": _sha_json(config),
            "signal_bundle": str(result_meta.get("signals_dir", "")),
        }
        result = {**arrays, **result_meta}
        return result, identity
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def load_reusable_signal_data(
    source_run: str | Path,
    data_path: str | Path,
    clock: RunClock,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Read one complete old-run cache and verify its exact source CSV identity."""
    source = Path(source_run).expanduser().resolve()
    csv_path = Path(data_path).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"source run does not exist: {source}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"market CSV does not exist: {csv_path}")
    clock.require_hard_time("source/cache preflight")
    data_sha = _sha256_file(csv_path)
    signals_dir = source / "signals" if (source / "signals").is_dir() else source
    metadata_paths = sorted(signals_dir.glob("training_data_*.json"))
    if not metadata_paths:
        raise FileNotFoundError(f"no training_data_*.json found under {signals_dir}")
    candidates = []
    for path in metadata_paths:
        item = _load_cache_candidate(path, data_sha)
        if item is not None:
            candidates.append(item)
    if not candidates:
        raise ValueError("no complete source-run cache matches the exact market CSV SHA-256")
    # Prefer the most fully trained signal cache, breaking ties by its stable
    # cache key rather than filesystem modification time.
    candidates.sort(key=lambda item: (int(item[0].get("epochs", item[0].get("config", {}).get("epochs", 0))), item[1]["cache_key"]))
    cached, cache_identity = candidates[-1]
    obs35 = np.asarray(cached["observations"], dtype=np.float32)
    prices = np.asarray(cached["prices"], dtype=np.float32)
    dates = np.asarray(cached["dates"]).astype("U10")
    if obs35.ndim != 2 or obs35.shape[1] != 35:
        raise ValueError("cached SpecialistSignals observations must have shape (N, 35)")
    if prices.shape != (len(obs35), 7) or dates.shape != (len(obs35),):
        raise ValueError("cached prices and dates do not align with the 35-wide observations")

    frame = pd.read_csv(csv_path)
    date_col = "Date" if "Date" in frame.columns else "date" if "date" in frame.columns else None
    if date_col is None:
        raise ValueError("market CSV requires a Date or date column")
    frame[date_col] = pd.to_datetime(frame[date_col], errors="raise").dt.normalize()
    frame = frame.sort_values(date_col).reset_index(drop=True)
    if frame[date_col].isna().any() or frame[date_col].duplicated().any():
        raise ValueError("market CSV dates must be present and unique")
    if len(frame) != len(obs35):
        raise ValueError("market CSV row count does not match cached observations")
    cached_dates = pd.to_datetime(pd.Series(dates), errors="raise").dt.normalize()
    if not np.array_equal(frame[date_col].to_numpy(), cached_dates.to_numpy()):
        raise ValueError("market CSV dates do not align exactly with cached observations")
    missing = [name for name in [*ASSETS, "VIX", "IRX"] if name not in frame.columns]
    if missing:
        raise ValueError(f"market CSV is missing required columns: {', '.join(missing)}")
    csv_prices = frame[ASSETS].to_numpy(dtype=np.float32)
    if not np.array_equal(csv_prices, prices):
        raise ValueError("market CSV ETF prices do not match the cached price matrix")

    split = _split_indices(cached, len(obs35))
    years = frame[date_col].dt.year.to_numpy()
    expected_ranges = {"train": (2008, 2017), "val": (2018, 2020), "test": (2021, 2023)}
    for name, (first, last) in expected_ranges.items():
        start, end = split[f"{name}_start_idx"], split[f"{name}_end_idx"]
        if years[start] != first or years[end] != last or np.any((years[start:end + 1] < first) | (years[start:end + 1] > last)):
            raise ValueError(f"cached {name} indices do not cover the expected {first}–{last} years")
        if not np.isfinite(obs35[start:end + 1]).all():
            raise ValueError(f"cached {name} SpecialistSignals contain non-finite values")
    prepared = {
        "observations35": obs35,
        "prices": prices,
        "dates": dates,
        "frame": frame,
        "date_col": date_col,
        **split,
        "signals_dir": cached.get("signals_dir"),
    }
    identity = {
        "source_run": str(source),
        "market_csv": str(csv_path),
        "market_data_sha256": data_sha,
        "cache": cache_identity,
        "anchor_rule_engine": None,
    }
    return prepared, identity, frame


def _stage7_anchor_artifact_identities() -> dict[str, str]:
    """Hash only frozen artifacts used to form the val/test Stage7 benchmark."""
    project_root = Path(__file__).resolve().parents[2]
    artifacts = project_root / "artifacts"
    identities: dict[str, str] = {}
    rule_path = artifacts / "tuned_rule_engine.json"
    if rule_path.is_file():
        identities["artifacts/tuned_rule_engine.json"] = _sha256_file(rule_path)
    scaler = artifacts / "scaler_params.json"
    if scaler.is_file():
        identities["artifacts/scaler_params.json"] = _sha256_file(scaler)
    ensemble_dir = artifacts / "ensemble"
    if ensemble_dir.is_dir():
        for path in sorted(item for item in ensemble_dir.rglob("*") if item.is_file()):
            identities[str(path.relative_to(project_root))] = _sha256_file(path)
    return identities


def _past_only_train_anchor(history: pd.DataFrame) -> np.ndarray:
    """Apply the predeclared causal momentum/inverse-vol teacher to 252 rows.

    The all-zero eight-weight sentinel deliberately invokes zero_cash_anchor's
    fixed price-only fallback. No SpecialistSignals, Stage7 model, rule config,
    crash gate, or later-period branch determines a 2008–2017 training target.
    """
    if len(history) != 252 or any(asset not in history.columns for asset in ASSETS):
        raise ValueError("train anchor requires exactly 252 rows of ETF history")
    return zero_cash_anchor(np.zeros(ACTION_DIM, dtype=np.float64), history)


def build_raw_and_cash_constrained_anchors(
    prepared: Mapping[str, Any],
    data_path: str | Path,
    clock: RunClock,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, dict[int, np.ndarray]]]:
    """Use past-only price anchors in train and frozen Stage7 only in val/test."""
    from src.rl.train import _build_baseline_weights, _weight_vector

    base_obs = np.asarray(prepared["observations35"], dtype=np.float32)
    frame = prepared["frame"]
    row_count = len(base_obs)
    data_for_stage7 = {
        "observations": base_obs,
        "prices": prepared["prices"],
        "dates": prepared["dates"],
        "signals_dir": prepared.get("signals_dir"),
        **{key: prepared[key] for key in (
            "train_start_idx", "train_end_idx", "val_start_idx", "val_end_idx", "test_start_idx", "test_end_idx"
        )},
    }
    stage7, stage7_records = _build_baseline_weights(data_for_stage7, data_path)
    if stage7_records.get("frozen_ensemble", {}).get("status") != "available":
        raise RuntimeError("frozen Stage7 validation/test anchors are unavailable; refusing to substitute another policy")
    required_eval_indices = set(range(prepared["val_start_idx"], prepared["val_end_idx"] + 1)) | set(
        range(prepared["test_start_idx"], prepared["test_end_idx"] + 1)
    )
    missing = required_eval_indices.difference(stage7.get("frozen_ensemble", {}))
    if missing:
        raise ValueError(f"frozen Stage7 is missing {len(missing)} validation/test anchor rows")

    anchor_artifact_identities = _stage7_anchor_artifact_identities()
    raw = np.zeros((row_count, ACTION_DIM), dtype=np.float64)
    train_start, train_end = prepared["train_start_idx"], prepared["train_end_idx"]
    for index in range(train_start, train_end + 1):
        if index % 256 == 0:
            clock.require_hard_time("cross-fitted training-anchor construction")
        history = frame.iloc[index - 251:index + 1]
        if len(history) != 252:
            raise ValueError(f"training anchor at index {index} lacks exactly 252 causal rows")
        raw[index] = 0.0  # zero_cash_anchor's fixed past-only teacher sentinel
    for index in sorted(required_eval_indices):
        raw[index] = np.asarray(stage7["frozen_ensemble"][index], dtype=np.float64)

    anchors = np.zeros((row_count, ACTION_DIM), dtype=np.float64)
    support_indices = list(range(train_start, train_end + 1)) + sorted(required_eval_indices)
    for count, index in enumerate(support_indices):
        if count % 256 == 0:
            clock.require_hard_time("cash-constrained anchor construction")
        history = frame.iloc[index - 251:index + 1]
        if index <= train_end:
            anchor7 = _past_only_train_anchor(history)
        else:
            anchor7 = zero_cash_anchor(raw[index], history)
        anchors[index, :7] = anchor7
        anchors[index, 7] = 0.0

    identity = {
        "policy": "predeclared causal price-only research teacher for train; actual frozen Stage7 for val/test",
        "training_anchor_source": "zero_cash_anchor(np.zeros(8), exact trailing 252 market rows); no SpecialistSignals scores, crash gate, tuned rule engine, Stage7 inference, or calendar rules",
        "training_anchor_formula": {
            "momentum_score": "max(0, 0.5 * return_21_i + 0.5 * return_63_i) / max(sample_std(last_63_log_returns_i), 1e-6)",
            "normalization": "normalize positive momentum scores; if all are zero, normalize 1 / max(sample_std(last_63_log_returns_i), 1e-6); cash=0",
            "provenance": "new predeclared causal research teacher; not claimed historically frozen",
        },
        "validation_test_anchor_source": "frozen Stage7 ensemble predictions from src.rl.train._build_baseline_weights",
        "training_deployment_anchor_shift": "training uses past-only momentum/inverse-vol anchors; validation/test hybrid inputs and anchor benchmarks use actual frozen Stage7 noncash allocations",
        "anchor_artifacts": anchor_artifact_identities,
        "stage7_artifacts_used_for_training": False,
        "tuned_rule_engine_used_for_training": False,
        "stage7_evaluation_records": stage7_records,
        "stage7_raw_weight_rows": len(required_eval_indices),
    }
    return raw, anchors, identity, stage7


def augment_market_observations(
    prepared: Mapping[str, Any], clock: RunClock,
) -> np.ndarray:
    """Expand cached 35-wide signals with causal features, without writing a cache."""
    from src.rl.improvement import augment_observation

    base = np.asarray(prepared["observations35"], dtype=np.float32)
    frame = prepared["frame"]
    expanded = np.full((len(base), FEATURE_DIM), np.nan, dtype=np.float32)
    finite_rows = np.flatnonzero(np.isfinite(base).all(axis=1))
    for count, index in enumerate(finite_rows):
        if count % 256 == 0:
            clock.require_hard_time("causal observation augmentation")
        history = frame.iloc[index - 251:index + 1]
        if len(history) == 252:
            expanded[index] = augment_observation(history, base[index])
    for name in ("train", "val", "test"):
        start, end = prepared[f"{name}_start_idx"], prepared[f"{name}_end_idx"]
        if not np.isfinite(expanded[start:end + 1]).all():
            raise ValueError(f"augmented {name} observations are incomplete or non-finite")
    return expanded


def fit_train_normalizer(
    observations55: np.ndarray,
    anchors8: np.ndarray,
    train_start: int,
    train_end: int,
    input_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit train-only mean/std for pure-55 or hybrid-63 actor inputs."""
    if input_dim not in (FEATURE_DIM, HYBRID_INPUT_DIM):
        raise ValueError("input_dim must be 55 or 63")
    values = np.empty((train_end - train_start + 1, input_dim), dtype=np.float32)
    for offset, index in enumerate(range(train_start, train_end + 1)):
        values[offset] = actor_input(observations55[index], anchors8[index], input_dim)
    if not np.isfinite(values).all():
        raise ValueError("training actor inputs contain non-finite values")
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    unclipped = (values - mean) / scale
    clip_fraction = float(np.mean(np.abs(unclipped) > 10.0))
    normalized = np.zeros((len(observations55), input_dim), dtype=np.float32)
    for index in range(len(observations55)):
        if np.isfinite(observations55[index]).all():
            try:
                vector = actor_input(observations55[index], anchors8[index], input_dim)
            except ValueError:
                continue
            z = (vector - mean) / scale
            normalized[index, :input_dim] = np.clip(z, -10.0, 10.0)
    return mean, scale, normalized, clip_fraction


def _weight_metrics(weights: np.ndarray) -> dict[str, float]:
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (ACTION_DIM,) or not np.isfinite(values).all():
        raise ValueError("expected eight finite portfolio weights")
    positive = values[values > 0]
    entropy = -float(np.sum(positive * np.log(positive)))
    return {
        "cash_weight": float(values[-1]),
        "equity_weight": float(values[:3].sum()),
        "bond_weight": float(values[3:5].sum() + values[6]),
        "gold_weight": float(values[5]),
        "entropy": entropy,
        "normalized_entropy": entropy / math.log(ACTION_DIM),
        "hhi": float(np.dot(values, values)),
        "effective_holdings": float(1.0 / np.dot(values, values)) if np.dot(values, values) > 0 else 0.0,
    }


def _validate_data_and_identity(prepared: dict[str, Any], identity: dict[str, Any]) -> str:
    return _sha_json({
        "data_sha256": identity["market_data_sha256"],
        "cache": identity["cache"],
        "gate_adapter": identity.get("gate_adapter"),
        "gate_correction_sha256": _sha_json(identity["gate_correction"]) if identity.get("gate_correction") else None,
        "research_code": identity.get("research_code"),
        "train_split": [prepared["train_start_idx"], prepared["train_end_idx"]],
        "val_split": [prepared["val_start_idx"], prepared["val_end_idx"]],
        "test_split": [prepared["test_start_idx"], prepared["test_end_idx"]],
    })


def _candidate_configs() -> list[dict[str, Any]]:
    configs = []
    for delta in HYBRID_DELTAS:
        for learning_rate in LEARNING_RATES:
            configs.append({
                "architecture": "hybrid",
                "input_dim": HYBRID_INPUT_DIM,
                "action_mode": "bounded_residual",
                "component_delta": delta,
                "learning_rate": learning_rate,
                "ent_coef": 0.0,
            })
    for learning_rate in LEARNING_RATES:
        configs.append({
            "architecture": "pure",
            "input_dim": FEATURE_DIM,
            "action_mode": "direct_softmax",
            "component_delta": 0.0,
            "learning_rate": learning_rate,
            "ent_coef": 0.0,
        })
    for config in configs:
        config["config_id"] = (
            f"{config['architecture']}-d{config['component_delta']:.2f}-lr{config['learning_rate']:.0e}"
        )
    return configs


def _normalize_vector(observation: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    value = (np.asarray(observation, dtype=np.float32) - mean) / scale
    return np.clip(value, -10.0, 10.0).astype(np.float32, copy=False)


def _market_relative(prices: np.ndarray, weights: np.ndarray, execution: int, end: int) -> float:
    values = np.asarray(prices, dtype=np.float64)
    allocation = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 7 or not 0 <= execution <= end < len(values):
        raise ValueError("market-relative interval must select valid dates from a seven-asset price matrix")
    if allocation.shape != (ACTION_DIM,) or not np.isfinite(allocation).all():
        raise ValueError("market-relative allocation must contain eight finite weights")
    relative = values[int(end)] / values[int(execution)]
    return float(relative @ allocation[:7] + allocation[7])


def _split_decision_indices(start: int, end: int) -> np.ndarray:
    # Union of the 21 offset schedules; this is also every valid decision date.
    return np.arange(int(start), int(end), dtype=np.int64)


def _make_env_class(gym: Any, spaces: Any) -> Any:
    """Create the Gym Env class lazily to keep module import SB3-free."""
    class ResidualPortfolioEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self, prices: np.ndarray, observations: np.ndarray, anchors: np.ndarray,
                     train_start: int, train_end: int, mean: np.ndarray, scale: np.ndarray,
                     input_dim: int, action_mode: str, delta: float, cash_cap: float,
                     phase: int = 0) -> None:
            super().__init__()
            self.prices = np.asarray(prices, dtype=np.float64)
            self.observations = np.asarray(observations, dtype=np.float32)
            self.anchors = np.asarray(anchors, dtype=np.float64)
            self.start_idx, self.end_idx = int(train_start), int(train_end)
            self.mean, self.scale = np.asarray(mean, np.float32), np.asarray(scale, np.float32)
            self.input_dim = int(input_dim)
            self.action_mode = action_mode
            self.delta, self.cash_cap = float(delta), float(cash_cap)
            self.phase = int(phase)
            self.observation_space = spaces.Box(-10.0, 10.0, shape=(self.input_dim,), dtype=np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)

        def _observation(self) -> np.ndarray:
            vector = actor_input(
                self.observations[self.decision], self.anchors[self.decision], self.input_dim
            )
            return _normalize_vector(vector, self.mean, self.scale)

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
            super().reset(seed=seed)
            self.decision = self.start_idx + self.phase
            if self.decision + 22 > self.end_idx:
                raise ValueError("no complete 21-day next-close interval at this train phase")
            return self._observation(), {}

        def step(self, action: np.ndarray):
            index = self.decision
            weights = (
                bounded_residual_allocation(
                    self.anchors[index], action, self.delta, self.cash_cap, action_is_squashed=True
                )
                if self.action_mode == "bounded_residual"
                else direct_softmax_allocation(action, self.cash_cap, action_is_squashed=True)
            )
            anchor = self.anchors[index]
            execution, end = index + 1, index + 22
            policy_log_wealth = math.log(_market_relative(self.prices, weights, execution, end))
            anchor_log_wealth = math.log(_market_relative(self.prices, anchor, execution, end))
            reward = 100.0 * (policy_log_wealth - anchor_log_wealth)
            if not np.isfinite(reward):
                raise FloatingPointError("non-finite residual reward")
            self.decision += 21
            terminated = self.decision + 22 > self.end_idx
            observation = self._observation() if not terminated else np.zeros(self.input_dim, dtype=np.float32)
            info = {
                "index": index,
                "policy_log_wealth": policy_log_wealth,
                "anchor_log_wealth": anchor_log_wealth,
                "reward": reward,
                "weights": weights.tolist(),
            }
            return observation, float(reward), bool(terminated), False, info

    return ResidualPortfolioEnv


def _make_vector_env(
    prepared: Mapping[str, Any], observations55: np.ndarray, anchors: np.ndarray,
    mean: np.ndarray, scale: np.ndarray, config: Mapping[str, Any], cash_cap: float, seed: int,
) -> Any:
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv

    EnvClass = _make_env_class(gym, gym.spaces)
    start, end = int(prepared["train_start_idx"]), int(prepared["train_end_idx"])

    class CyclePhaseWrapper(gym.Wrapper):
        def __init__(self, env: Any, initial_phase: int) -> None:
            super().__init__(env)
            self.next_phase = int(initial_phase)

        def reset(self, **kwargs: Any):
            self.env.unwrapped.phase = self.next_phase
            self.next_phase = (self.next_phase + N_ENVS) % 21
            return self.env.reset(**kwargs)

    def factory(rank: int) -> Callable[[], Any]:
        def make() -> Any:
            env = EnvClass(
                prepared["prices"], observations55, anchors, start, end, mean, scale,
                int(config["input_dim"]), str(config["action_mode"]),
                float(config["component_delta"]), cash_cap, phase=rank,
            )
            return CyclePhaseWrapper(env, rank)
        return make

    env = DummyVecEnv([factory(rank) for rank in range(N_ENVS)])
    env.seed(seed)
    return env


def _squashed_policy_class() -> Any:
    """Make ActorCriticPolicy use the squashed Gaussian's corrected log density."""
    from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
    from stable_baselines3.common.policies import ActorCriticPolicy

    class SquashedActorCriticPolicy(ActorCriticPolicy):
        def _build(self, lr_schedule: Callable[[float], float]) -> None:
            self.action_dist = SquashedDiagGaussianDistribution(int(np.prod(self.action_space.shape)))
            super()._build(lr_schedule)

    SquashedActorCriticPolicy.__name__ = "SquashedActorCriticPolicy"
    return SquashedActorCriticPolicy


def _sb3_training_dependencies() -> tuple[Any, Any, Any]:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.utils import set_random_seed
    except ImportError as error:
        raise RuntimeError("training requires Gymnasium and Stable-Baselines3 in the selected WSL environment") from error
    return PPO, BaseCallback, set_random_seed


def _save_sb3_model(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="improved-ppo-save-") as temporary:
        staged = Path(temporary) / "model.zip"
        model.save(str(staged))
        temporary_target = path.with_name(path.name + ".tmp")
        shutil.copyfile(staged, temporary_target)
        with temporary_target.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_target, path)


def _load_sb3_model(model_path: Path, env: Any, policy_class: Any, device: str) -> Any:
    from stable_baselines3 import PPO
    return PPO.load(str(model_path), env=env, device=device,
                    custom_objects={"policy_class": policy_class})


def _run_name(config: Mapping[str, Any], seed: int) -> str:
    return f"{config['config_id']}-seed{seed}"


def _new_run_state(config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    return {
        "config_id": config["config_id"], "seed": int(seed), "phase": "pilot",
        "num_timesteps": 0, "pilot_complete": False, "continuation_complete": False,
        "best_val_score": None, "best_val_metrics": None, "best_qualified_score": None,
        "best_qualified_metrics": None, "no_improvement_checks": 0, "evaluations": [],
        "stop_reason": None,
    }


def _trace_policy(
    model: Any, observations55: np.ndarray, anchors: np.ndarray, mean: np.ndarray, scale: np.ndarray,
    dates: np.ndarray, indices: np.ndarray, config: Mapping[str, Any], cash_cap: float,
) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    input_dim = int(config["input_dim"])
    actor_inputs = np.stack([
        actor_input(observations55[index], anchors[index], input_dim) for index in indices
    ]).astype(np.float32)
    normalized = np.clip((actor_inputs - mean) / scale, -10.0, 10.0).astype(np.float32)
    tensor = torch.as_tensor(normalized, dtype=torch.float32, device=model.device)
    policy = model.policy
    with torch.inference_mode():
        features = policy.extract_features(tensor)
        latent_pi = policy.mlp_extractor.forward_actor(features)
        raw_mean = policy.action_net(latent_pi)
        squashed = torch.tanh(raw_mean)
        distribution = policy.get_distribution(tensor)
        entropy = distribution.entropy()
        if entropy is None:
            gaussian_entropy = (policy.log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum()
            entropy_values = np.full(len(indices), float(gaussian_entropy.detach().cpu()), dtype=np.float32)
        else:
            entropy_values = entropy.detach().cpu().numpy().reshape(-1).astype(np.float32)
    means = raw_mean.detach().cpu().numpy().astype(np.float32)
    actions = squashed.detach().cpu().numpy().astype(np.float32)
    weights_by_index: dict[int, np.ndarray] = {}
    # Preserve the allocation helper's float64 values in saved traces. Casting
    # a capped 0.10 cash weight to float32 rounds it slightly above the strict
    # release/evaluation cash gate.
    weights = np.empty((len(indices), ACTION_DIM), dtype=np.float64)
    for row, index in enumerate(indices):
        allocation = (
            bounded_residual_allocation(
                anchors[index], actions[row], float(config["component_delta"]), cash_cap,
                action_is_squashed=True,
            )
            if config["action_mode"] == "bounded_residual"
            else direct_softmax_allocation(actions[row], cash_cap, action_is_squashed=True)
        )
        weights[row] = allocation
        weights_by_index[int(index)] = allocation
    details = {
        "dates": np.asarray(dates[indices]).astype("U10"),
        "indices": indices.astype(np.int64),
        "raw_mean": means,
        "squashed_action": actions,
        "weights": weights,
        "policy_entropy": entropy_values,
        "policy_entropy_estimator": np.asarray(
            "gaussian_entropy_before_tanh" if entropy is None else "distribution_entropy"
        ),
    }
    return weights_by_index, details


def _ppo_metrics(model: Any) -> dict[str, float | None]:
    values = getattr(getattr(model, "logger", None), "name_to_value", {}) or {}
    result = {}
    for source, target in (
        ("train/approx_kl", "approx_kl"),
        ("train/clip_fraction", "clip_fraction"),
        ("train/explained_variance", "explained_variance"),
        ("train/entropy_loss", "entropy_loss"),
    ):
        raw = values.get(source)
        try:
            number = float(raw) if raw is not None else None
        except (ValueError, TypeError):
            number = None
        result[target] = number if number is not None and np.isfinite(number) else None
    return result


def _evaluate_split(
    model: Any, prepared: Mapping[str, Any], observations55: np.ndarray, anchors: np.ndarray,
    mean: np.ndarray, scale: np.ndarray, config: Mapping[str, Any], cash_cap: float, split: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from src.rl.environment import evaluate_weights

    start, end = int(prepared[f"{split}_start_idx"]), int(prepared[f"{split}_end_idx"])
    indices = _split_decision_indices(start, end)
    weights_by_index, trace = _trace_policy(
        model, observations55, anchors, mean, scale, prepared["dates"], indices, config, cash_cap
    )
    metrics = evaluate_weights(weights_by_index, prepared["prices"], start, end)
    _compact_phase_metrics(metrics)
    metrics.update({
        "split": split,
        "action_mode": config["action_mode"],
        "cash_cap": cash_cap,
        "mean_cash": float(np.mean(trace["weights"][:, -1])),
        "max_cash": float(np.max(trace["weights"][:, -1])),
        "mean_equity": float(np.mean(trace["weights"][:, :3].sum(axis=1))),
        "mean_bond": float(np.mean(trace["weights"][:, [3, 4, 6]].sum(axis=1))),
        "mean_gold": float(np.mean(trace["weights"][:, 5])),
        "mean_normalized_entropy": float(np.mean([
            _weight_metrics(row)["normalized_entropy"] for row in trace["weights"]
        ])),
        "mean_hhi": float(np.mean(np.sum(trace["weights"] ** 2, axis=1))),
    })
    return metrics, trace


def _compact_phase_metrics(metrics: dict[str, Any]) -> None:
    """Keep every offset's summary while dropping its large daily NAV vector."""
    phases = metrics.get("phases")
    if isinstance(phases, list):
        metrics["phases"] = [
            {key: value for key, value in phase.items() if key != "daily_values"}
            for phase in phases
        ]


def _compare_promotable(metrics: Mapping[str, Any], raw_stage7: Mapping[str, Any]) -> list[str]:
    reasons = []
    if float(metrics["mean_log_wealth"]) <= float(raw_stage7["mean_log_wealth"]):
        reasons.append("validation_geometric_return_not_above_raw_stage7")
    if float(metrics["max_drawdown"]) > 0.25:
        reasons.append("validation_worst_offset_drawdown_exceeds_25_percent")
    return reasons


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def _metric_record(
    model: Any, metrics: Mapping[str, Any], trace_path: str, num_timesteps: int,
    ppo_metrics: Mapping[str, Any], normalizer_clip_fraction: float,
) -> dict[str, Any]:
    return {
        "num_timesteps": int(num_timesteps),
        "validation": dict(metrics),
        "trace_file": trace_path,
        "ppo": dict(ppo_metrics),
        "policy_log_std": model.policy.log_std.detach().cpu().numpy().astype(float).tolist(),
        "normalizer_clip_fraction_train": float(normalizer_clip_fraction),
    }


def _improvement_policy_kwargs(torch_module: Any) -> dict[str, Any]:
    return {
        "net_arch": {"pi": [64, 64], "vf": [64, 64]},
        "activation_fn": torch_module.nn.Tanh,
        # SquashedDiagGaussianDistribution performs tanh and applies its
        # change-of-variables Jacobian itself. ActorCriticPolicy only permits
        # squash_output=True with gSDE, and its default Box clipping is a no-op
        # for actions this distribution already bounds to [-1, 1].
        "squash_output": False,
    }


def _make_ppo(
    config: Mapping[str, Any], env: Any, seed: int, device: str, policy_class: Any,
) -> Any:
    PPO, _, _ = _sb3_training_dependencies()
    return PPO(
        policy_class,
        env,
        learning_rate=float(config["learning_rate"]),
        n_steps=N_STEPS,
        batch_size=64,
        n_epochs=5,
        gamma=1.0,
        gae_lambda=0.95,
        clip_range=0.10,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=int(seed),
        device=device,
        verbose=0,
        policy_kwargs=_improvement_policy_kwargs(torch),
    )


def _training_callback_class(BaseCallback: Any) -> Any:
    class DeadlineCheckpointCallback(BaseCallback):
        def __init__(self, clock: RunClock, checkpoint: Callable[[Any], None], interval_seconds: float = 900.0):
            super().__init__(verbose=0)
            self.clock = clock
            self.checkpoint = checkpoint
            self.interval_seconds = float(interval_seconds)
            self.last_checkpoint = time.monotonic()

        def _on_step(self) -> bool:
            return self.clock.may_optimize()

        def _on_rollout_end(self) -> None:
            now = time.monotonic()
            if now - self.last_checkpoint >= self.interval_seconds:
                self.checkpoint(self.model)
                self.last_checkpoint = now

    return DeadlineCheckpointCallback


def _candidate_paths(run_dir: Path, config: Mapping[str, Any], seed: int) -> dict[str, Path]:
    root = run_dir / "candidates" / _run_name(config, seed)
    return {
        "root": root,
        "state": root / "run_state.json",
        "last": root / "last.zip",
        "best": root / "best_val.zip",
        "best_qualified": root / "best_qualified_val.zip",
        "traces": root / "traces",
        "metrics": root / "evaluation_history.json",
    }


def _write_candidate_state(paths: Mapping[str, Path], state: Mapping[str, Any]) -> None:
    _atomic_json(paths["state"], state)
    _atomic_json(paths["metrics"], {"evaluations": state.get("evaluations", [])})


def _safe_load_candidate_state(path: Path, config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    if not path.is_file():
        return _new_run_state(config, seed)
    state = _safe_json(path)
    if state.get("config_id") != config["config_id"] or int(state.get("seed", -1)) != int(seed):
        raise ValueError(f"candidate checkpoint state identity mismatch: {path}")
    return state


def _trace_path(paths: Mapping[str, Path], split: str, num_timesteps: int) -> Path:
    return paths["traces"] / f"{split}_{int(num_timesteps):09d}.npz"


def _best_checkpoint_for_run(paths: Mapping[str, Path], state: Mapping[str, Any]) -> Path | None:
    qualified = state.get("best_qualified_metrics")
    if qualified is not None and paths["best_qualified"].is_file():
        return paths["best_qualified"]
    if state.get("best_val_metrics") is not None and paths["best"].is_file():
        return paths["best"]
    return None


def _candidate_rejection_reasons(state: Mapping[str, Any], raw_stage7_val: Mapping[str, Any]) -> list[str]:
    metrics = state.get("best_qualified_metrics") or state.get("best_val_metrics")
    if not isinstance(metrics, Mapping):
        return ["no_validation_checkpoint_completed"]
    return _compare_promotable(metrics, raw_stage7_val)


def _seed_one(
    config: Mapping[str, Any], seed: int, run_dir: Path, prepared: Mapping[str, Any],
    observations55: np.ndarray, anchors: np.ndarray, mean: np.ndarray, scale: np.ndarray,
    raw_stage7_val: Mapping[str, Any], normalizer_clip_fraction: float,
    cash_cap: float, clock: RunClock, policy_class: Any, device: str,
    continuation: bool = False,
) -> dict[str, Any]:
    """Run/resume one seed in rollout-aligned 100k chunks with validation selection."""
    paths = _candidate_paths(run_dir, config, seed)
    paths["root"].mkdir(parents=True, exist_ok=True)
    state = _safe_load_candidate_state(paths["state"], config, seed)
    env = _make_vector_env(prepared, observations55, anchors, mean, scale, config, cash_cap, seed)
    model = None
    if paths["last"].is_file():
        model = _load_sb3_model(paths["last"], env, policy_class, device)
    else:
        if continuation:
            env.close()
            raise ValueError(f"cannot continue without a completed pilot checkpoint for {_run_name(config, seed)}")
        _, _, set_random_seed = _sb3_training_dependencies()
        set_random_seed(seed)
        model = _make_ppo(config, env, seed, device, policy_class)

    Callback = _training_callback_class(_sb3_training_dependencies()[1])

    def checkpoint(active_model: Any) -> None:
        _save_sb3_model(active_model, paths["last"])
        state["num_timesteps"] = int(active_model.num_timesteps)
        state["last_checkpoint_at"] = _utc(time.time())
        _write_candidate_state(paths, state)

    if continuation:
        if not state.get("pilot_complete"):
            env.close()
            raise ValueError(f"continuation requested before pilot completion for {_run_name(config, seed)}")
        if state.get("continuation_complete"):
            env.close()
            return state
        if state.get("phase") != "continuation":
            state["phase"] = "continuation"
            state["continuation_started_at_steps"] = int(model.num_timesteps)
            state["no_improvement_checks"] = 0
            state["continuation_complete"] = False
            _write_candidate_state(paths, state)
    else:
        if state.get("pilot_complete"):
            env.close()
            return state
        state["phase"] = "pilot"

    target = MAX_TRAIN_STEPS if continuation else PILOT_TARGET_STEPS
    while model.num_timesteps < target and clock.may_optimize():
        prior_timesteps = int(model.num_timesteps)
        chunk = (CHUNK_STEPS // ROLLOUT_QUANTUM) * ROLLOUT_QUANTUM
        request = min(chunk, target - prior_timesteps)
        callback = Callback(clock, checkpoint)
        model.learn(total_timesteps=int(request), reset_num_timesteps=False, callback=callback, progress_bar=False)
        checkpoint(model)
        now_steps = int(model.num_timesteps)
        if now_steps <= prior_timesteps:
            state["stop_reason"] = "deadline_before_next_rollout"
            break
        if clock.hard_remaining() <= 60:
            state["stop_reason"] = "hard_deadline_near"
        if not clock.may_optimize():
            state["stop_reason"] = "optimizer_deadline_reached"
            break

        metrics, trace = _evaluate_split(
            model, prepared, observations55, anchors, mean, scale, config, cash_cap, "val"
        )
        trace_file = _trace_path(paths, "val", now_steps)
        _atomic_npz(trace_file, **trace)
        ppo_values = _ppo_metrics(model)
        record = _metric_record(
            model, metrics, str(trace_file.relative_to(run_dir)), now_steps,
            ppo_values, normalizer_clip_fraction,
        )
        record["continuation"] = bool(continuation)
        state.setdefault("evaluations", []).append(record)
        score = float(metrics["mean_log_wealth"])
        best = state.get("best_val_score")
        improved = best is None or score > float(best) + 1e-12
        if improved:
            state["best_val_score"] = score
            state["best_val_metrics"] = metrics
            _save_sb3_model(model, paths["best"])
            state["no_improvement_checks"] = 0
        else:
            state["no_improvement_checks"] = int(state.get("no_improvement_checks", 0)) + 1
        if score > float(raw_stage7_val["mean_log_wealth"]) and float(metrics["max_drawdown"]) <= 0.25:
            qualified_score = state.get("best_qualified_score")
            if qualified_score is None or score > float(qualified_score) + 1e-12:
                state["best_qualified_score"] = score
                state["best_qualified_metrics"] = metrics
                _save_sb3_model(model, paths["best_qualified"])
        state["num_timesteps"] = now_steps
        if not continuation and now_steps >= PILOT_STEPS:
            state["pilot_complete"] = True
            state["phase"] = "pilot_complete"
        if continuation and now_steps >= MAX_TRAIN_STEPS:
            state["continuation_complete"] = True
            state["phase"] = "complete"
            state["stop_reason"] = "max_steps"
        continuation_steps = now_steps - int(state.get("continuation_started_at_steps", PILOT_STEPS))
        if continuation and continuation_steps >= MIN_CONTINUATION_STEPS and int(state["no_improvement_checks"]) >= NO_IMPROVEMENT_PATIENCE:
            state["continuation_complete"] = True
            state["phase"] = "complete"
            state["stop_reason"] = "three_validation_checks_without_improvement_after_300k"
        _write_candidate_state(paths, state)
        if state.get("continuation_complete") or (not continuation and state.get("pilot_complete")):
            break
        if now_steps >= target:
            break
    else:
        if not clock.may_optimize():
            state["stop_reason"] = state.get("stop_reason") or "optimizer_deadline_reached"
    if not continuation and model.num_timesteps >= PILOT_STEPS:
        state["pilot_complete"] = True
        state["phase"] = "pilot_complete"
    if continuation and model.num_timesteps >= MAX_TRAIN_STEPS:
        state["continuation_complete"] = True
        state["phase"] = "complete"
        state["stop_reason"] = "max_steps"
    state["num_timesteps"] = int(model.num_timesteps)
    state["rejection_reasons"] = _candidate_rejection_reasons(state, raw_stage7_val)
    checkpoint(model)
    env.close()
    return state


def _config_median_score(config: Mapping[str, Any], states: Sequence[Mapping[str, Any]]) -> float:
    scores = [float(state["best_val_score"]) for state in states
              if state.get("config_id") == config["config_id"] and state.get("best_val_score") is not None]
    return float(np.median(scores)) if scores else float("-inf")


def _copy_best_actor(
    checkpoint: Path,
    destination: Path,
    config: Mapping[str, Any],
    seed: int,
    prepared: Mapping[str, Any],
    anchors: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    anchor_identity: Mapping[str, Any],
    identity: Mapping[str, Any],
    device: str,
    cash_cap: float,
) -> dict[str, Any]:
    """Export the actor and its normalizer; upstream signals/models remain external."""
    from src.rl.improvement import export_improved_actor

    policy_class = _squashed_policy_class()
    model = _load_sb3_model(checkpoint, env=None, policy_class=policy_class, device=device)
    target = ImprovedActor(input_dim=int(config["input_dim"]))
    actor_net = model.policy.mlp_extractor.policy_net
    source_state = {
        "network.0.weight": actor_net[0].weight.detach().cpu(),
        "network.0.bias": actor_net[0].bias.detach().cpu(),
        "network.2.weight": actor_net[2].weight.detach().cpu(),
        "network.2.bias": actor_net[2].bias.detach().cpu(),
        "network.4.weight": model.policy.action_net.weight.detach().cpu(),
        "network.4.bias": model.policy.action_net.bias.detach().cpu(),
    }
    target.load_state_dict(source_state, strict=True)
    target.eval()
    # Check raw mean and tanh action parity on a deterministic validation point.
    val_index = int(prepared["val_start_idx"])
    obs = actor_input(prepared["observations55"][val_index], anchors[val_index], int(config["input_dim"]))
    normalized = _normalize_vector(obs, mean, scale)
    with torch.inference_mode():
        target_raw = target(torch.as_tensor(normalized)).numpy()
        policy_obs = torch.as_tensor(normalized[None, :], device=model.device)
        features = model.policy.extract_features(policy_obs)
        latent = model.policy.mlp_extractor.forward_actor(features)
        sb3_raw = model.policy.action_net(latent)[0].cpu().numpy()
    sb3_action, _ = model.predict(normalized, deterministic=True)
    sb3_action = np.asarray(sb3_action, dtype=np.float32).reshape(ACTION_DIM)
    expected_sb3_action = np.tanh(sb3_raw).astype(np.float32)
    if not np.allclose(sb3_action, expected_sb3_action, rtol=1e-5, atol=1e-6):
        raise RuntimeError("SB3 deterministic predict action does not match its squashed actor mean")
    if not np.allclose(target_raw, sb3_raw, rtol=1e-5, atol=1e-6):
        raise RuntimeError("exported actor mean does not match the selected SB3 policy")

    dest = destination / "research_checkpoint"
    dest.mkdir(parents=True, exist_ok=True)
    model_copy = dest / "full_sb3_resume.zip"
    shutil.copyfile(checkpoint, model_copy)
    config_path = dest / "training_config.json"
    _atomic_json(config_path, {
        "config": dict(config),
        "seed": int(seed),
        "cash_cap": cash_cap,
        "ppo": {
            "gamma": 1.0, "gae_lambda": 0.95, "clip_range": 0.10,
            "n_steps": N_STEPS, "n_envs": N_ENVS, "batch_size": 64,
            "n_epochs": 5, "ent_coef": 0.0,
        },
    })
    files = {
        "market_csv": identity["market_data_sha256"],
        "cache_npz": identity["cache"]["npz_sha256"],
        "cache_metadata": identity["cache"]["metadata_sha256"],
        "full_sb3_resume.zip": _sha256_file(model_copy),
        "training_config.json": _sha256_file(config_path),
    }
    files.update(identity.get("research_code", {}))
    files[identity["gate_adapter"]["path"]] = identity["gate_adapter"]["sha256"]
    for bundle in identity.get("gate_correction", {}).get("bundles", []):
        bundle_path = str(bundle["bundle"])
        files[f"{bundle_path}/bundle_config.json"] = str(bundle["config_sha256"])
        if bundle.get("gate_sha256"):
            files[f"{bundle_path}/crash_gatekeeper.pkl"] = str(bundle["gate_sha256"])
    anchor_file_identities = dict(anchor_identity.get("anchor_artifacts", {}))
    export_improved_actor(
        target,
        dest,
        cash_cap=cash_cap,
        component_delta=float(config["component_delta"]),
        input_dim=int(config["input_dim"]),
        action_mode=str(config["action_mode"]),
        anchor_identity={
            "source": anchor_identity["policy"],
            "train_source": anchor_identity["training_anchor_source"],
            "val_test_source": anchor_identity["validation_test_anchor_source"],
            "action_mode": config["action_mode"],
        },
        anchor_file_identities=anchor_file_identities,
        file_identities=files,
        obs_mean=mean,
        obs_scale=scale,
    )
    metadata_path = dest / "improved_policy.json"
    metadata = _safe_json(metadata_path)
    # Load through the released inference wrapper and verify action parity.
    frozen = load_frozen_improved_actor(dest, expected_metadata={"action_mode": config["action_mode"]})
    frozen_anchor = anchors[val_index] if config["input_dim"] == HYBRID_INPUT_DIM else None
    frozen_action = frozen.raw_action(prepared["observations55"][val_index], frozen_anchor)
    expected_action = sb3_action
    if not np.allclose(np.tanh(frozen_action), expected_action, rtol=1e-5, atol=1e-6):
        raise RuntimeError("frozen export deterministic action does not match the SB3 mean policy")
    if config["action_mode"] == "bounded_residual":
        expected_weights = bounded_residual_allocation(
            anchors[val_index], expected_action, float(config["component_delta"]), cash_cap,
            action_is_squashed=True,
        )
    else:
        expected_weights = direct_softmax_allocation(expected_action, cash_cap, action_is_squashed=True)
    frozen_weights = frozen.allocate(prepared["observations55"][val_index], frozen_anchor)
    if not np.allclose(frozen_weights, expected_weights, rtol=1e-6, atol=1e-7):
        raise RuntimeError("frozen export allocation does not match deterministic SB3 mean-action allocation")
    return {
        "directory": str(dest),
        "scope": "actor_and_normalizer_only; SpecialistSignals and frozen Stage7 dependencies are external",
        "checkpoint_sha256": _sha256_file(model_copy),
        "actor_sha256": metadata.get("actor_sha256"),
        "policy_metadata_sha256": _sha256_file(metadata_path),
        "sb3_predict_to_export_action_parity_checked": True,
        "deterministic_parity_checked": True,
    }


def _run_smoke(
    run_dir: Path,
    prepared: Mapping[str, Any],
    observations55: np.ndarray,
    anchors: np.ndarray,
    normalizers: Mapping[int, tuple[np.ndarray, np.ndarray]],
    anchor_identity: Mapping[str, Any],
    identity: Mapping[str, Any],
    cash_cap: float,
    policy_device: str,
    clock: RunClock,
) -> dict[str, Any]:
    """Train one real-SB3 rollout and verify its exported deterministic policy."""
    clock.require_finalization_reserve("the SB3 smoke rollout and export parity check")
    config = next(
        item for item in _candidate_configs()
        if item["architecture"] == "hybrid"
        and float(item["component_delta"]) == 0.10
        and float(item["learning_rate"]) == 1e-4
    )
    mean, scale = normalizers[int(config["input_dim"])]
    policy_class = _squashed_policy_class()
    env = _make_vector_env(
        prepared, observations55, anchors, mean, scale, config, cash_cap, seed=17
    )
    model = _make_ppo(config, env, seed=17, device=policy_device, policy_class=policy_class)
    try:
        # One vectorized PPO rollout (8 envs × 128 decisions) verifies that the
        # real Gym/SB3 integration learns, predicts bounded actions, and exports.
        model.learn(total_timesteps=ROLLOUT_QUANTUM, progress_bar=False)
        smoke_dir = run_dir / "smoke"
        checkpoint = smoke_dir / "smoke_sb3.zip"
        _save_sb3_model(model, checkpoint)
    finally:
        env.close()
    clock.require_finalization_reserve("smoke checkpoint export and parity verification")
    exported = _copy_best_actor(
        checkpoint,
        run_dir / "smoke" / "export",
        config,
        17,
        prepared,
        anchors,
        mean,
        scale,
        anchor_identity,
        identity,
        policy_device,
        cash_cap,
    )
    return {
        "state": "smoke_passed",
        "research_only": True,
        "published": False,
        "config": config,
        "seed": 17,
        "timesteps": int(model.num_timesteps),
        "rollout_quantum": ROLLOUT_QUANTUM,
        "export": exported,
    }


def _ensure_run_directory(
    run_dir: Path,
    resume: bool,
    cash_cap: float,
    source_run: Path,
    data_path: Path,
    clock: RunClock,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if run_dir.exists() and not run_dir.is_dir():
        raise NotADirectoryError(f"run-dir is not a directory: {run_dir}")
    existing = list(run_dir.iterdir()) if run_dir.is_dir() else []
    manifest_path = run_dir / "research_manifest.json"
    status_path = run_dir / "status.json"
    if existing and not resume:
        raise FileExistsError("run-dir is not fresh; pass --resume only for a recognized improvement-trainer run")
    if resume:
        if not manifest_path.is_file() or not status_path.is_file():
            raise ValueError("--resume requires research_manifest.json and status.json from this trainer")
        manifest = _safe_json(manifest_path)
        status = _safe_json(status_path)
        if manifest.get("schema_version") != RUN_SCHEMA_VERSION or manifest.get("trainer") != "improvement_train_v1":
            raise ValueError("run-dir is not a recognized improvement-trainer run")
        if abs(float(manifest.get("cash_cap", -1)) - cash_cap) > 1e-12:
            raise ValueError("resume cash cap differs from the original run")
        if Path(manifest.get("source_run", "")).resolve() != source_run.resolve():
            raise ValueError("resume source-run differs from the original run")
        if Path(manifest.get("data_path", "")).resolve() != data_path.resolve():
            raise ValueError("resume data path differs from the original run")
        restored = RunClock.from_status(status)
        clock.started_wall = restored.started_wall
        clock.started_monotonic = restored.started_monotonic
        clock.optimizer_deadline_wall = restored.optimizer_deadline_wall
        clock.hard_deadline_wall = restored.hard_deadline_wall
        clock.optimizer_deadline = restored.optimizer_deadline
        clock.hard_deadline = restored.hard_deadline
        return manifest, status
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": RUN_SCHEMA_VERSION,
        "trainer": "improvement_train_v1",
        "run_id": f"improvement-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}",
        "source_run": str(source_run.resolve()),
        "data_path": str(data_path.resolve()),
        "cash_cap": cash_cap,
        "optimizer_budget_hours": (clock.optimizer_deadline_wall - clock.started_wall) / 3600.0,
        "hard_budget_hours": (clock.hard_deadline_wall - clock.started_wall) / 3600.0,
        "configs": _candidate_configs(),
        "seeds": list(SEEDS),
        "research_only": True,
        "published": False,
    }
    status = {
        **clock.as_status(),
        "state": "preparing",
        "completed_pilots": [],
        "selected_top_configs": [],
        "final_candidate": None,
        "training_started": False,
    }
    _atomic_json(manifest_path, manifest)
    _atomic_json(status_path, status)
    return manifest, status


def _fit_policy_run(
    args: argparse.Namespace,
    clock: RunClock,
    run_dir: Path,
    manifest: dict[str, Any],
    status: dict[str, Any],
) -> dict[str, Any]:
    prepared, identity, frame = load_reusable_signal_data(args.source_run, args.data, clock)
    from src.rl.improvement_signals import refresh_degenerate_gate_cache

    signals_root = Path(args.source_run).expanduser().resolve()
    signals_root = signals_root / "signals" if (signals_root / "signals").is_dir() else signals_root
    final_bundle = prepared.get("signals_dir")
    if not final_bundle:
        raise ValueError("source cache metadata is missing its frozen final SpecialistSignals bundle path")
    base_observations35 = prepared["observations35"]
    gate_fixed, gate_report = refresh_degenerate_gate_cache(
        frame,
        base_observations35,
        signals_root=signals_root,
        final_bundle=final_bundle,
        deadline=clock.optimizer_deadline,
    )
    finite_gate = np.isfinite(base_observations35).all(axis=1)
    gate_report["base_cache_diagnostics"] = {
        "finite_rows": int(finite_gate.sum()),
        "zero_probability_fraction": float(np.mean(base_observations35[finite_gate, 7] == 0.0)),
        "probability_min": float(np.min(base_observations35[finite_gate, 7])),
        "probability_max": float(np.max(base_observations35[finite_gate, 7])),
        "probability_std": float(np.std(base_observations35[finite_gate, 7])),
    }
    gate_report["corrected_cache_diagnostics"] = {
        "finite_rows": int(finite_gate.sum()),
        "zero_probability_fraction": float(np.mean(gate_fixed[finite_gate, 7] == 0.0)),
        "probability_min": float(np.min(gate_fixed[finite_gate, 7])),
        "probability_max": float(np.max(gate_fixed[finite_gate, 7])),
        "probability_std": float(np.std(gate_fixed[finite_gate, 7])),
    }
    prepared["observations35"] = gate_fixed
    prepared["gate_correction"] = gate_report
    adapter_path = Path(__file__).with_name("improvement_signals.py")
    identity["gate_adapter"] = {
        "path": str(adapter_path.resolve()),
        "sha256": _sha256_file(adapter_path),
        "protocol": gate_report["protocol"],
    }
    identity["gate_correction"] = gate_report
    identity["research_code"] = _research_code_identities()
    _atomic_json(run_dir / "gate_diagnostics.json", gate_report)
    identity_sha = _validate_data_and_identity(prepared, identity)
    if args.resume:
        prior_identity = manifest.get("raw_input_identity")
        current_raw_identity = {
            "source_run": identity["source_run"],
            "market_csv": identity["market_csv"],
            "market_data_sha256": identity["market_data_sha256"],
            "cache": identity["cache"],
            "gate_adapter": identity["gate_adapter"],
            "gate_correction_sha256": _sha_json(gate_report),
            "research_code": identity["research_code"],
        }
        if prior_identity != current_raw_identity:
            raise ValueError("resume input cache/data/gate-correction identities changed")
        if manifest.get("input_identity_sha256") != identity_sha:
            raise ValueError("resume input identity digest changed")
    else:
        manifest["raw_input_identity"] = {
            "source_run": identity["source_run"],
            "market_csv": identity["market_csv"],
            "market_data_sha256": identity["market_data_sha256"],
            "cache": identity["cache"],
            "gate_adapter": identity["gate_adapter"],
            "gate_correction_sha256": _sha_json(gate_report),
            "research_code": identity["research_code"],
        }
        manifest["input_identity"] = identity
        manifest["input_identity_sha256"] = identity_sha
        _atomic_json(run_dir / "research_manifest.json", manifest)
    clock.require_hard_time("market cache validation")

    observations55 = augment_market_observations(prepared, clock)
    # Export and parity helpers consume the prepared feature matrix by name.
    prepared["observations55"] = observations55
    raw_anchors, anchors, anchor_identity, stage7 = build_raw_and_cash_constrained_anchors(prepared, args.data, clock)
    identity["anchor_files"] = anchor_identity["anchor_artifacts"]
    manifest["input_identity"] = identity
    manifest["input_identity_sha256"] = _validate_data_and_identity(prepared, identity)
    manifest["anchor_identity"] = anchor_identity
    _atomic_json(run_dir / "research_manifest.json", manifest)

    # Actual Stage7 baselines are frozen API-compatible outputs on val/test.
    from src.rl.environment import evaluate_weights

    val_start, val_end = prepared["val_start_idx"], prepared["val_end_idx"]
    val_idx = _split_decision_indices(val_start, val_end)
    raw_val = {int(index): stage7["frozen_ensemble"][int(index)] for index in val_idx}
    zero_val = {int(index): anchors[int(index)] for index in val_idx}
    clock.require_finalization_reserve("validation baseline evaluation")
    raw_stage7_val = evaluate_weights(raw_val, prepared["prices"], val_start, val_end)
    zero_cash_val = evaluate_weights(zero_val, prepared["prices"], val_start, val_end)
    baseline_metrics = {
        "raw_stage7_val": raw_stage7_val,
        "zero_cash_stage7_anchor_val": zero_cash_val,
        "baseline_source": anchor_identity,
    }
    _compact_phase_metrics(baseline_metrics["raw_stage7_val"])
    _compact_phase_metrics(baseline_metrics["zero_cash_stage7_anchor_val"])
    _atomic_json(run_dir / "baselines.json", baseline_metrics)

    configs = _candidate_configs()
    train_start, train_end = prepared["train_start_idx"], prepared["train_end_idx"]
    # Statistics fit only on 2008–2017 OOF actor inputs.  Hybrid anchor features
    # are included in the same normalizer and are zero-cash by construction.
    hybrid_mean, hybrid_scale, _, hybrid_clip = fit_train_normalizer(
        observations55, anchors, train_start, train_end, HYBRID_INPUT_DIM
    )
    pure_mean, pure_scale, _, pure_clip = fit_train_normalizer(
        observations55, anchors, train_start, train_end, FEATURE_DIM
    )
    normalizers = {
        HYBRID_INPUT_DIM: (hybrid_mean, hybrid_scale),
        FEATURE_DIM: (pure_mean, pure_scale),
    }
    normalizer_clip = {"hybrid": hybrid_clip, "pure": pure_clip}
    _atomic_json(run_dir / "normalizer_clip.json", {
        "train_only": True,
        "clip_limit": 10.0,
        "clip_fraction_by_architecture": normalizer_clip,
        "obs_mean": {str(key): value[0].astype(float).tolist() for key, value in normalizers.items()},
        "obs_scale": {str(key): value[1].astype(float).tolist() for key, value in normalizers.items()},
    })
    _atomic_npz(run_dir / "prepared_observations.npz", observations55=observations55,
                anchor_source_weights=raw_anchors, zero_cash_anchors=anchors)

    # Persist the phase-independent action data and all date alignments without
    # storing copies of specialist checkpoints or writing into source_run.
    _atomic_json(run_dir / "data_identity.json", {
        "market_data_sha256": identity["market_data_sha256"],
        "source_cache": identity["cache"],
        "date_count": len(prepared["dates"]),
        "train_dates": [str(prepared["dates"][train_start]), str(prepared["dates"][train_end])],
        "val_dates": [str(prepared["dates"][val_start]), str(prepared["dates"][val_end])],
        "test_dates": [str(prepared["dates"][prepared["test_start_idx"]]), str(prepared["dates"][prepared["test_end_idx"]])],
        "feature_names_55": list(input_feature_names(FEATURE_DIM)),
        "feature_names_63": list(input_feature_names(HYBRID_INPUT_DIM)),
        "anchor_identity": anchor_identity,
        "gate_correction": gate_report,
    })
    if args.prepare_only:
        result = {
            "state": "prepared_only",
            "research_only": True,
            "published": False,
            "training_started": False,
            "prepared_observations": "prepared_observations.npz",
            "baseline_metrics": "baselines.json",
            "anchor_identity": anchor_identity,
        }
        _atomic_json(run_dir / "result.json", result)
        status.update({"state": "prepared_only", "training_started": False})
        _atomic_json(run_dir / "status.json", {**status, **clock.as_status()})
        return result
    if args.smoke:
        smoke_result = _run_smoke(
            run_dir, prepared, observations55, anchors, normalizers,
            anchor_identity, identity, args.cash_cap, args.policy_device, clock,
        )
        _atomic_json(run_dir / "result.json", smoke_result)
        status.update({"state": smoke_result["state"], "training_started": True,
                       "published": False, "smoke_export": smoke_result["export"]})
        _atomic_json(run_dir / "status.json", {**status, **clock.as_status()})
        return smoke_result

    clock.require_finalization_reserve("PPO search after preparation")
    status.update({"state": "piloting", "training_started": True, "input_identity_sha256": manifest["input_identity_sha256"]})
    _atomic_json(run_dir / "status.json", status)

    policy_class = _squashed_policy_class()
    state_by_run: dict[str, dict[str, Any]] = {}
    pilot_complete = True
    for config in configs:
        mean, scale = normalizers[int(config["input_dim"])]
        clip_fraction = normalizer_clip[config["architecture"]]
        for seed in SEEDS:
            clock.require_hard_time("pilot configuration dispatch")
            key = _run_name(config, seed)
            state = _seed_one(
                config, seed, run_dir, prepared, observations55, anchors, mean, scale,
                raw_stage7_val, clip_fraction, args.cash_cap, clock, policy_class,
                args.policy_device, continuation=False,
            )
            state_by_run[key] = state
            if not state.get("pilot_complete"):
                pilot_complete = False
            completed = list(status.get("completed_pilots", []))
            if state.get("pilot_complete") and key not in completed:
                completed.append(key)
            status["completed_pilots"] = completed
            status["state"] = "piloting" if clock.may_optimize() else "optimizer_deadline_reached"
            _atomic_json(run_dir / "status.json", {**status, **clock.as_status()})
            if not clock.may_optimize():
                pilot_complete = False
                break
        if not clock.may_optimize():
            break

    # Recover states from disk after an interruption or a --resume invocation.
    all_states = {}
    for config in configs:
        for seed in SEEDS:
            paths = _candidate_paths(run_dir, config, seed)
            if paths["state"].is_file():
                all_states[_run_name(config, seed)] = _safe_load_candidate_state(paths["state"], config, seed)
    selected_configs: list[dict[str, Any]] = []
    if pilot_complete and clock.may_optimize():
        ranked = sorted(configs, key=lambda c: _config_median_score(c, list(all_states.values())), reverse=True)
        selected_configs = ranked[:2]
        status["selected_top_configs"] = [
            {"config_id": item["config_id"], "median_val_mean_log_wealth": _config_median_score(item, list(all_states.values()))}
            for item in selected_configs
        ]
        status["state"] = "continuing_top_two"
        _atomic_json(run_dir / "selection.json", {
            "selected_by": "top-two median validation mean_log_wealth after 100k pilot per seed",
            "test_used_for_selection": False,
            "ranked_configs": [
                {"config_id": item["config_id"], "median_val_mean_log_wealth": _config_median_score(item, list(all_states.values()))}
                for item in ranked
            ],
            "selected_top_two": [item["config_id"] for item in selected_configs],
        })
        for config in selected_configs:
            mean, scale = normalizers[int(config["input_dim"])]
            clip_fraction = normalizer_clip[config["architecture"]]
            for seed in SEEDS:
                clock.require_hard_time("continuation configuration dispatch")
                state = _seed_one(
                    config, seed, run_dir, prepared, observations55, anchors, mean, scale,
                    raw_stage7_val, clip_fraction, args.cash_cap, clock, policy_class,
                    args.policy_device, continuation=True,
                )
                all_states[_run_name(config, seed)] = state
                status["state"] = "continuing_top_two" if clock.may_optimize() else "optimizer_deadline_reached"
                _atomic_json(run_dir / "status.json", {**status, **clock.as_status()})
                if not clock.may_optimize():
                    break
            if not clock.may_optimize():
                break

    summary_rows = []
    candidates = []
    for config in configs:
        for seed in SEEDS:
            state = all_states.get(_run_name(config, seed))
            if not state:
                continue
            reasons = _candidate_rejection_reasons(state, raw_stage7_val)
            paths = _candidate_paths(run_dir, config, seed)
            chosen_metrics = state.get("best_qualified_metrics") or state.get("best_val_metrics")
            summary_rows.append({
                "config_id": config["config_id"],
                "seed": seed,
                "architecture": config["architecture"],
                "component_delta": config["component_delta"],
                "learning_rate": config["learning_rate"],
                "num_timesteps": state.get("num_timesteps", 0),
                "best_val_metrics": state.get("best_val_metrics"),
                "best_qualified_metrics": state.get("best_qualified_metrics"),
                "rejection_reasons": reasons,
                "stop_reason": state.get("stop_reason"),
                "promotion_eligible": not reasons and paths["best_qualified"].is_file(),
            })
            if isinstance(chosen_metrics, Mapping):
                chosen_path = _best_checkpoint_for_run(paths, state)
                candidates.append({
                    "config": config,
                    "seed": seed,
                    "state": state,
                    "metrics": chosen_metrics,
                    "checkpoint": chosen_path,
                    "eligible": not reasons and chosen_path == paths["best_qualified"],
                })
    _atomic_json(run_dir / "candidate_summary.json", {"candidates": summary_rows})

    # Pick the best validation-qualified checkpoint.  If no candidate qualifies,
    # keep the best available validation model and explicitly mark not_improved.
    eligible = [item for item in candidates if item["eligible"]]
    pool = eligible if eligible else candidates
    selected = max(pool, key=lambda item: float(item["metrics"]["mean_log_wealth"])) if pool else None
    if selected is None or selected["checkpoint"] is None:
        result = {
            "state": "not_improved",
            "reason": "no_validation_checkpoint_completed",
            "promoted": False,
            "published": False,
            "candidate_count": len(summary_rows),
        }
        _atomic_json(run_dir / "result.json", result)
        status["state"] = result["state"]
        status["final_candidate"] = None
        _atomic_json(run_dir / "status.json", {**status, **clock.as_status()})
        return result

    config = selected["config"]
    selected_checkpoint = selected["checkpoint"]
    final_trace_test = None
    final_test_metrics = None
    if clock.hard_remaining() >= FINALIZATION_RESERVE_SECONDS:
        # Test is evaluated only after validation selection is frozen.
        clock.require_finalization_reserve("selected-candidate test evaluation")
        from stable_baselines3 import PPO
        env = _make_vector_env(
            prepared, observations55, anchors, *normalizers[int(config["input_dim"])],
            config, args.cash_cap, int(selected["seed"]),
        )
        model = _load_sb3_model(selected_checkpoint, env, policy_class, args.policy_device)
        final_test_metrics, final_trace_test = _evaluate_split(
            model, prepared, observations55, anchors,
            *normalizers[int(config["input_dim"])], config, args.cash_cap, "test",
        )
        test_path = run_dir / "selected_candidate" / "test_trace.npz"
        _atomic_npz(test_path, **final_trace_test)
        env.close()
    else:
        final_test_metrics = {"status": "not_evaluated_before_hard_deadline"}

    test_start, test_end = prepared["test_start_idx"], prepared["test_end_idx"]
    test_idx = _split_decision_indices(test_start, test_end)
    clock.require_finalization_reserve("test baseline evaluation")
    raw_test = {int(index): stage7["frozen_ensemble"][int(index)] for index in test_idx}
    zero_test = {int(index): anchors[int(index)] for index in test_idx}
    raw_stage7_test = evaluate_weights(raw_test, prepared["prices"], test_start, test_end)
    zero_cash_test = evaluate_weights(zero_test, prepared["prices"], test_start, test_end)
    _compact_phase_metrics(raw_stage7_test)
    _compact_phase_metrics(zero_cash_test)
    test_baselines = {"raw_stage7_test": raw_stage7_test, "zero_cash_stage7_anchor_test": zero_cash_test}
    _atomic_json(run_dir / "test_baselines.json", test_baselines)

    promotion_reasons = _compare_promotable(selected["metrics"], raw_stage7_val)
    promoted = bool(selected["eligible"] and not promotion_reasons)
    state = selected["state"]
    paths = _candidate_paths(run_dir, config, int(selected["seed"]))
    selected_trace = selected["metrics"]
    clock.require_finalization_reserve("selected actor export and frozen parity verification")
    actor_bundle = _copy_best_actor(
        selected_checkpoint,
        run_dir / "selected_candidate",
        config,
        int(selected["seed"]),
        prepared,
        anchors,
        *normalizers[int(config["input_dim"])],
        anchor_identity,
        identity,
        args.policy_device,
        args.cash_cap,
    )
    result = {
        "state": "qualified_research_candidate" if promoted else "not_improved",
        "promoted": promoted,
        "published": False,
        "test_used_for_selection": False,
        "selected_candidate": _run_name(config, int(selected["seed"])),
        "config": dict(config),
        "seed": int(selected["seed"]),
        "validation_metrics": dict(selected["metrics"]),
        "raw_stage7_validation": raw_stage7_val,
        "zero_cash_stage7_anchor_validation": zero_cash_val,
        "test_metrics_after_selection": final_test_metrics,
        "test_baselines_after_selection": test_baselines,
        "promotion_rejection_reasons": promotion_reasons,
        "candidate_rejection_reasons": state.get("rejection_reasons", []),
        "validation_checkpoint": str(selected_checkpoint.relative_to(run_dir)),
        "research_actor_bundle": actor_bundle,
        "candidate_count": len(summary_rows),
    }
    _atomic_json(run_dir / "result.json", result)
    status["state"] = result["state"]
    status["final_candidate"] = result["selected_candidate"]
    status["promoted"] = promoted
    status["published"] = False
    status["promotion_rejection_reasons"] = promotion_reasons
    _atomic_json(run_dir / "status.json", {**status, **clock.as_status()})
    return result


def _prepare_clock_and_run_dir(args: argparse.Namespace, started_wall: float) -> tuple[RunClock, dict[str, Any], dict[str, Any]]:
    cap = _validate_cash_cap(args.cash_cap)
    if not 0 < args.max_hours <= HARD_MAX_HOURS:
        raise ValueError("--max-hours must be greater than zero and no more than 12")
    if float(args.max_hours) * 3600.0 <= FINALIZATION_RESERVE_SECONDS:
        raise ValueError("--max-hours must leave at least 10 minutes for finalization")
    optimizer_hours = float(args.optimizer_hours)
    latest_optimizer_hours = float(args.max_hours) - FINALIZATION_RESERVE_SECONDS / 3600.0
    if optimizer_hours <= 0 or optimizer_hours > latest_optimizer_hours + 1e-12:
        raise ValueError("--optimizer-hours must end at least 10 minutes before --max-hours")
    clock = RunClock(started_wall, args.max_hours, optimizer_hours)
    run_dir = Path(args.run_dir).expanduser().resolve()
    source_run = Path(args.source_run).expanduser().resolve()
    data_path = Path(args.data).expanduser().resolve()
    manifest, status = _ensure_run_directory(run_dir, args.resume, cap, source_run, data_path, clock)
    return clock, manifest, status


def train_run(args: argparse.Namespace, started_wall: float | None = None) -> dict[str, Any]:
    """Validate all inputs, prepare anchors, then run the isolated bounded search."""
    started_wall = time.time() if started_wall is None else float(started_wall)
    clock, manifest, status = _prepare_clock_and_run_dir(args, started_wall)
    run_dir = Path(args.run_dir).expanduser().resolve()
    try:
        result = _fit_policy_run(args, clock, run_dir, manifest, status)
    except (TrainingDeadline, TimeoutError) as error:
        result = {"state": "deadline_before_completion", "reason": str(error), "promoted": False, "published": False}
        _atomic_json(run_dir / "result.json", result)
        status["state"] = result["state"]
        status["reason"] = result["reason"]
        _atomic_json(run_dir / "status.json", {**status, **clock.as_status()})
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Existing completed run containing signals/training_data_*.npz+JSON")
    parser.add_argument("--data", default=str(Path(__file__).resolve().parents[2] / "data" / "market_data.csv"),
                        help="Market CSV whose exact SHA-256 and dates must match the source cache")
    parser.add_argument("--run-dir", required=True, help="Fresh isolated research output directory")
    parser.add_argument("--cash-cap", type=float, choices=(0.0, 0.10), required=True,
                        help="Maximum cash weight: 0 or 0.10; this CLI never chooses implicitly")
    parser.add_argument("--max-hours", type=float, default=HARD_MAX_HOURS,
                        help="Hard run wall-clock cap, including preparation (at most 12 hours)")
    parser.add_argument("--optimizer-hours", type=float, default=DEFAULT_OPTIMIZER_HOURS,
                        help="Stop scheduling PPO chunks after this many hours; finalization uses remaining hard budget")
    parser.add_argument("--policy-device", default="cpu", help="PPO device; CPU is preferred for the small MLP")
    parser.add_argument("--resume", action="store_true", help="Resume only a recognized research_manifest/status run")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true",
                       help="Validate inputs and prepare causal features/anchors/baselines without PPO")
    modes.add_argument("--smoke", action="store_true",
                       help="Run one 8x128 SB3 rollout, then verify deterministic exported-actor parity")
    args = parser.parse_args(argv)
    args.cash_cap = _validate_cash_cap(args.cash_cap)
    return args


def main(argv: Sequence[str] | None = None) -> None:
    started_wall = time.time()
    args = _parse_args(argv)
    result = train_run(args, started_wall=started_wall)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

