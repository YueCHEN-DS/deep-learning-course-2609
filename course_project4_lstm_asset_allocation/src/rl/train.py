"""Train and validate a small PPO portfolio policy.

The RL dependencies are imported lazily so the production API can import the
rest of ``src`` without installing Stable-Baselines3.  The training inputs and
environment are supplied by the adjacent RL modules.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import shutil
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np


OBSERVATION_DIM = 35
ACTION_DIM = 8
PILOT_STEPS = 25_600
CONTINUATION_STEPS = 102_400
THROUGHPUT_PILOT_STEPS = 10_240
N_ENVS = 8
N_STEPS = 128
PILOT_SEEDS = (17, 42, 123)
PILOT_LEARNING_RATES = (1e-4, 3e-4)
PILOT_ENTROPY_COEFFICIENTS = (0.0, 0.005)
CHECKPOINT_SECONDS = 15 * 60


@dataclass(frozen=True)
class ObservationNormalizer:
    """Fixed train-only standardization parameters for 35-wide observations."""

    mean: np.ndarray
    scale: np.ndarray

    def normalize(self, observation: np.ndarray) -> np.ndarray:
        value = np.asarray(observation, dtype=np.float32)
        if value.shape[-1:] != (OBSERVATION_DIM,):
            raise ValueError(f"expected observations ending in ({OBSERVATION_DIM},), got {value.shape}")
        normalized = (value - self.mean) / self.scale
        return np.clip(normalized, -10.0, 10.0).astype(np.float32, copy=False)


def fit_observation_normalizer(
    observations: np.ndarray, train_start: int, train_end: int
) -> ObservationNormalizer:
    """Fit mean/std from the inclusive training interval only.

    The observations are assembled from out-of-fold signal features upstream;
    this function never reads validation or test rows when fitting statistics.
    """
    values = np.asarray(observations, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != OBSERVATION_DIM:
        raise ValueError(f"observations must have shape (N, {OBSERVATION_DIM})")
    if train_start < 0 or train_end < train_start or train_end >= len(values):
        raise ValueError("invalid inclusive training observation interval")
    train_values = values[train_start : train_end + 1]
    if not np.isfinite(train_values).all():
        raise ValueError("training observations contain non-finite values")
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return ObservationNormalizer(mean.astype(np.float32), scale.astype(np.float32))


def logits_to_weights(logits: np.ndarray) -> np.ndarray:
    """Clip eight PPO logits and convert them to a stable long-only simplex."""
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (ACTION_DIM,):
        raise ValueError(f"policy logits must have shape ({ACTION_DIM},), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("policy logits contain non-finite values")
    clipped = np.clip(values, -8.0, 8.0)
    exp_values = np.exp(clipped - np.max(clipped))
    weights = exp_values / exp_values.sum()
    return weights.astype(np.float32)


def make_policy_callable(
    model: Any, normalizer: ObservationNormalizer, deterministic: bool = True
) -> Callable[[np.ndarray], np.ndarray]:
    """Build the evaluator contract: raw observation -> eight allocation weights."""

    def policy(observation: np.ndarray) -> np.ndarray:
        normalized = normalizer.normalize(np.asarray(observation, dtype=np.float32))
        action, _ = model.predict(normalized, deterministic=deterministic)
        return logits_to_weights(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM))

    return policy


def pilot_configurations() -> list[dict[str, float | int]]:
    return [
        {"seed": seed, "learning_rate": learning_rate, "ent_coef": ent_coef}
        for seed in PILOT_SEEDS
        for learning_rate in PILOT_LEARNING_RATES
        for ent_coef in PILOT_ENTROPY_COEFFICIENTS
    ]


def select_best_qualifying(
    evaluations: list[dict[str, Any]], score_key: str = "mean_log_wealth"
) -> dict[str, Any] | None:
    """Choose a validation-qualified candidate by validation mean log wealth."""
    eligible = [item for item in evaluations if bool(item.get("metrics", {}).get("qualifies"))]
    if not eligible:
        return None
    return max(eligible, key=lambda item: float(item["metrics"][score_key]))


def _emit(progress: Callable[..., Any] | None, event: dict[str, Any]) -> None:
    if progress is None:
        return
    try:
        progress(event)
    except TypeError:
        # Allow lightweight callbacks that accept a human-readable message.
        progress(str(event.get("message", event.get("stage", "training progress"))))


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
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


def _candidate_id(config: Mapping[str, Any]) -> str:
    return f"seed-{int(config['seed'])}_lr-{float(config['learning_rate']):g}_ent-{float(config['ent_coef']):g}"


def _metric_float(metrics: Mapping[str, Any], key: str) -> float:
    value = float(metrics[key])
    if not math.isfinite(value):
        raise ValueError(f"evaluation metric {key!r} is non-finite")
    return value


def _validate_training_data(data: Mapping[str, Any]) -> None:
    required = {
        "observations", "prices", "dates",
        "train_start_idx", "train_end_idx", "val_start_idx", "val_end_idx",
        "test_start_idx", "test_end_idx", "signals_dir",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(f"training data missing fields: {', '.join(sorted(missing))}")
    obs = np.asarray(data["observations"])
    prices = np.asarray(data["prices"])
    dates = data["dates"]
    if obs.ndim != 2 or obs.shape[1] != OBSERVATION_DIM:
        raise ValueError(f"prepared observations must have shape (N, {OBSERVATION_DIM})")
    if prices.ndim != 2 or prices.shape != (len(obs), 7):
        raise ValueError("prepared prices must have shape (N, 7), aligned with observations")
    if len(dates) != len(obs):
        raise ValueError("prepared dates must align with observations")
    for name in ("train", "val", "test"):
        start = _split_index(data, name, "start")
        end = _split_index(data, name, "end")
        if start < 0 or end < start or end >= len(obs):
            raise ValueError(f"invalid inclusive {name} interval [{start}, {end}]")
    if _split_index(data, "train", "end") >= _split_index(data, "val", "start"):
        raise ValueError("train and validation intervals overlap or are out of order")
    if _split_index(data, "val", "end") >= _split_index(data, "test", "start"):
        raise ValueError("validation and test intervals overlap or are out of order")


def _has_completed_signal_data_cache(run_dir: Path) -> bool:
    """Recognize a complete prepared-data cache so its CPU-only load is preflight."""
    signals_root = run_dir / "signals"
    for metadata_path in signals_root.glob("training_data_*.json"):
        if not metadata_path.with_suffix(".npz").is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            result_meta = metadata.get("result_meta", {})
            bundle_dir = Path(result_meta.get("signals_dir", ""))
            if (
                metadata.get("status") == "complete"
                and bundle_dir.is_dir()
                and (bundle_dir / "bundle_complete.json").is_file()
            ):
                return True
        except (OSError, json.JSONDecodeError, TypeError):
            continue
    return False


def _split_index(data: Mapping[str, Any], split: str, edge: str) -> int:
    """Read the accepted explicit split key spellings from prepared-data providers."""
    for key in (f"{split}_{edge}_idx", f"{split}_{edge}"):
        if key in data:
            return int(data[key])
    raise ValueError(f"prepared data is missing {split}_{edge}_idx")


def _canonicalize_training_data(data: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(data)
    for split in ("train", "val", "test"):
        result[f"{split}_start_idx"] = _split_index(data, split, "start")
        result[f"{split}_end_idx"] = _split_index(data, split, "end")
    return result


def _recovery_payload(model: Any, normalizer: ObservationNormalizer, trainer_state: dict[str, Any]) -> bytes:
    """Persist the SB3 model/optimizer plus Python, NumPy, and Torch RNG state."""
    import torch

    with tempfile.TemporaryDirectory(prefix="rl-checkpoint-") as temporary_dir:
        model_path = Path(temporary_dir) / "ppo.zip"
        model.save(str(model_path))
        rng_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        with tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024) as buffer:
            with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.write(model_path, "ppo.zip")
                archive.writestr("rng.pkl", pickle.dumps(rng_state, protocol=pickle.HIGHEST_PROTOCOL))
                archive.writestr(
                    "normalizer.npz",
                    _npz_bytes(mean=normalizer.mean, scale=normalizer.scale),
                )
                archive.writestr("trainer_state.json", json.dumps(trainer_state, sort_keys=True))
            buffer.seek(0)
            return buffer.read()


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    import io

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _write_recovery_checkpoint(
    model: Any,
    normalizer: ObservationNormalizer,
    path: Path,
    trainer_state: dict[str, Any],
) -> None:
    payload = _recovery_payload(model, normalizer, trainer_state)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _restore_recovery_checkpoint(
    model_class: Any,
    path: Path,
    env: Any,
    device: str,
) -> tuple[Any, dict[str, Any]]:
    import torch

    with tempfile.TemporaryDirectory(prefix="rl-resume-") as temporary_dir:
        with zipfile.ZipFile(path, "r") as archive:
            archive.extract("ppo.zip", temporary_dir)
            state = json.loads(archive.read("trainer_state.json"))
            rng_state = pickle.loads(archive.read("rng.pkl"))
        model = model_class.load(str(Path(temporary_dir) / "ppo.zip"), env=env, device=device)
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"])
    if torch.cuda.is_available() and rng_state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
    return model, state


def _checkpoint_callback(
    recovery_path: Path,
    normalizer: ObservationNormalizer,
    state: dict[str, Any],
    status_writer: Callable[[dict[str, Any]], None],
    deadline: float,
    checkpoint_seconds: int = CHECKPOINT_SECONDS,
) -> Any:
    from stable_baselines3.common.callbacks import BaseCallback

    class RecoveryCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self.last_checkpoint = time.monotonic()

        def _on_step(self) -> bool:
            return time.monotonic() < deadline

        def _on_rollout_end(self) -> None:
            now = time.monotonic()
            if now - self.last_checkpoint >= checkpoint_seconds:
                state["num_timesteps"] = int(self.model.num_timesteps)
                state["last_checkpoint_utc"] = _utc_now()
                _write_recovery_checkpoint(self.model, normalizer, recovery_path, state)
                self.last_checkpoint = now
                status_writer({"checkpointed_steps": state["num_timesteps"]})

    return RecoveryCallback()


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _utc_from_epoch(timestamp: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


class _TrainingClock:
    """Start deadlines at the first specialist or PPO optimizer, after preflight."""

    def __init__(self, max_hours: float, optimizer_budget_hours: float) -> None:
        self.max_hours = float(max_hours)
        self.optimizer_budget_hours = float(optimizer_budget_hours)
        self.started_monotonic: float | None = None
        self.started_wall: float | None = None
        self.started_at: str | None = None
        self.optimizer_deadline_wall: float | None = None
        self.hard_deadline_wall: float | None = None

    @staticmethod
    def _parse_timestamp(value: str | None) -> float | None:
        if not value:
            return None
        from datetime import datetime

        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (ValueError, TypeError):
            return None

    def restore(self, status: Mapping[str, Any]) -> bool:
        """Restore absolute deadlines so a resumed process cannot restart the clock."""
        started_wall = self._parse_timestamp(status.get("started_at"))
        optimizer_deadline = self._parse_timestamp(status.get("optimizer_deadline_at"))
        hard_deadline = self._parse_timestamp(status.get("hard_deadline_at"))
        if started_wall is None or optimizer_deadline is None or hard_deadline is None:
            return False
        wall_now = time.time()
        mono_now = time.monotonic()
        self.started_wall = started_wall
        self.started_monotonic = mono_now - max(0.0, wall_now - started_wall)
        self.started_at = str(status["started_at"])
        self.optimizer_deadline_wall = optimizer_deadline
        self.hard_deadline_wall = hard_deadline
        return True

    def start(self) -> None:
        if self.started_monotonic is None:
            self.started_monotonic = time.monotonic()
            self.started_wall = time.time()
            self.started_at = _utc_now()
            self.optimizer_deadline_wall = self.started_wall + self.optimizer_budget_hours * 3600.0
            self.hard_deadline_wall = self.started_wall + self.max_hours * 3600.0

    def timestamp(self) -> float:
        """Unix time deadline for the signal preparer's dynamic deadline hook."""
        if self.started_monotonic is None or self.started_wall is None:
            return float("inf")
        return self.optimizer_deadline_wall

    @property
    def optimization_deadline(self) -> float:
        if self.started_monotonic is None:
            return float("inf")
        if self.optimizer_deadline_wall is None or self.started_wall is None:
            return float("inf")
        return self.started_monotonic + max(0.0, self.optimizer_deadline_wall - self.started_wall)

    @property
    def hard_deadline(self) -> float:
        if self.started_monotonic is None:
            return float("inf")
        if self.hard_deadline_wall is None or self.started_wall is None:
            return float("inf")
        return self.started_monotonic + max(0.0, self.hard_deadline_wall - self.started_wall)


def _load_rl_components() -> tuple[Any, Any, Any, Any]:
    try:
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        from src.rl.environment import PortfolioEnv, evaluate_policy
    except ImportError as error:
        raise RuntimeError(
            "RL training requires gymnasium and stable-baselines3; install them in the training environment"
        ) from error
    return gym, torch, PPO, (DummyVecEnv, PortfolioEnv, evaluate_policy)


def _make_vec_env(
    data: Mapping[str, Any],
    normalizer: ObservationNormalizer,
    seed: int,
    n_envs: int,
    gym: Any,
    dummy_vec_env: Any,
    portfolio_env: Any,
) -> Any:
    train_start = int(data["train_start_idx"])
    train_end = int(data["train_end_idx"])
    prices = np.asarray(data["prices"], dtype=np.float32)
    observations = np.asarray(data["observations"], dtype=np.float32)

    class NormalizeTrainObservations(gym.ObservationWrapper):
        def __init__(self, env: Any) -> None:
            super().__init__(env)
            self.observation_space = gym.spaces.Box(
                low=-10.0, high=10.0, shape=(OBSERVATION_DIM,), dtype=np.float32
            )

        def observation(self, observation: np.ndarray) -> np.ndarray:
            return normalizer.normalize(observation)

    class ClipPortfolioLogits(gym.ActionWrapper):
        def __init__(self, env: Any) -> None:
            super().__init__(env)
            self.action_space = gym.spaces.Box(
                low=-8.0, high=8.0, shape=(ACTION_DIM,), dtype=np.float32
            )

        def action(self, action: np.ndarray) -> np.ndarray:
            return np.clip(np.asarray(action, dtype=np.float32), -8.0, 8.0)

    class CyclePortfolioPhases(gym.Wrapper):
        """Rotate vector workers through every one of the 21 start offsets."""

        def __init__(self, env: Any, initial_phase: int) -> None:
            super().__init__(env)
            self.next_phase = int(initial_phase)

        def reset(self, **kwargs: Any) -> Any:
            self.env.unwrapped.phase = self.next_phase
            self.next_phase = (self.next_phase + n_envs) % 21
            return self.env.reset(**kwargs)

    def factory(rank: int) -> Callable[[], Any]:
        def make() -> Any:
            env = portfolio_env(
                prices,
                observations,
                train_start,
                train_end,
                phase=rank,
                drawdown_penalty=2.0,
            )
            env = CyclePortfolioPhases(env, rank)
            env = ClipPortfolioLogits(env)
            env = NormalizeTrainObservations(env)
            return env

        return make

    vector_env = dummy_vec_env([factory(rank) for rank in range(n_envs)])
    vector_env.seed(seed)
    return vector_env


def _evaluate(
    model: Any,
    data: Mapping[str, Any],
    normalizer: ObservationNormalizer,
    evaluator: Callable[..., dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    policy = make_policy_callable(model, normalizer, deterministic=True)
    return evaluator(
        policy,
        np.asarray(data["prices"], dtype=np.float32),
        np.asarray(data["observations"], dtype=np.float32),
        int(data[f"{split}_start_idx"]),
        int(data[f"{split}_end_idx"]),
    )


def _compact_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Drop per-day equity curves from files that only need score summaries."""
    result = dict(metrics)
    if isinstance(result.get("phases"), list):
        result["phases"] = [
            {key: value for key, value in phase.items() if key != "daily_values"}
            for phase in result["phases"]
        ]
    return result


def _weight_vector(weights: Mapping[str, float], asset_order: list[str]) -> np.ndarray:
    vector = np.asarray([weights[key] for key in asset_order], dtype=np.float64)
    if vector.shape != (ACTION_DIM,) or not np.isfinite(vector).all():
        raise ValueError("baseline produced invalid allocation weights")
    if np.any(vector < 0) or np.any(vector > 1) or abs(float(vector.sum()) - 1.0) > 1e-6:
        raise ValueError("baseline weights must be a normalized long-only allocation")
    return vector


def _build_baseline_weights(
    data: Mapping[str, Any], data_path: str | Path
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, Any]]:
    """Build validation/test allocation caches without invoking the mutating backtester."""
    import pandas as pd

    from src.rl.common import ASSET_ORDER, logits_to_weights

    observations = np.asarray(data["observations"], dtype=np.float32)
    row_count = len(observations)
    indices = set()
    for split in ("val", "test"):
        indices.update(range(_split_index(data, split, "start"), _split_index(data, split, "end") + 1))
    qqq = np.zeros(ACTION_DIM, dtype=np.float64)
    qqq[0] = 1.0
    equal_weight = np.zeros(ACTION_DIM, dtype=np.float64)
    equal_weight[:7] = 1.0 / 7.0
    weights: dict[str, dict[int, np.ndarray]] = {
        "qqq_buy_hold": {index: qqq.copy() for index in indices},
        "equal_weight": {index: equal_weight.copy() for index in indices},
        "simple_score": {
            index: logits_to_weights(np.r_[np.clip(observations[index, :7], -8.0, 8.0), 0.0])
            for index in indices
        },
    }
    records: dict[str, Any] = {}
    root = Path(__file__).resolve().parents[2]
    try:
        from src.allocation import HighConvictionRuleEngine
        from src.ensemble import EightModelEnsemble
        from src.features import FeatureScaler, extract_api_sequence
        import torch

        artifact_dir = root / "artifacts"
        scaler = FeatureScaler.load(artifact_dir / "scaler_params.json")
        model = EightModelEnsemble.load_ensemble(artifact_dir / "ensemble", device=torch.device("cpu"))
        rule_path = artifact_dir / "tuned_rule_engine.json"
        if rule_path.is_file():
            rule_config = json.loads(rule_path.read_text(encoding="utf-8"))
        else:
            rule_config = {"top_k": 2, "temperature": 0.08, "max_asset_weight": 0.50, "crash_threshold": 0.40}
        engine = HighConvictionRuleEngine(
            top_k=rule_config.get("top_k", 2),
            temperature=rule_config.get("temperature", 0.08),
            max_asset_weight=rule_config.get("max_asset_weight", 0.50),
            crash_threshold=rule_config.get("crash_threshold", 0.40),
        )
        frame = pd.read_csv(data_path)
        if len(frame) != row_count:
            raise ValueError("market data rows do not align with prepared observations")
        date_col = "Date" if "Date" in frame.columns else "date" if "date" in frame.columns else None
        if date_col is None:
            raise ValueError("market data is missing a Date column")
        frame[date_col] = pd.to_datetime(frame[date_col], errors="raise").dt.normalize()
        frame = frame.sort_values(date_col).reset_index(drop=True)
        prepared_dates = pd.to_datetime(pd.Series(data["dates"]), errors="raise").dt.normalize()
        if not np.array_equal(frame[date_col].to_numpy(), prepared_dates.to_numpy()):
            raise ValueError("market data dates do not align with prepared observations")
        market_assets = ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY", "VIX", "IRX"]
        if not set(market_assets).issubset(frame.columns):
            raise ValueError("market data is missing columns required by the frozen ensemble")
        ensemble_weights: dict[int, np.ndarray] = {}
        for index in sorted(indices):
            history = frame.iloc[index - 251 : index + 1]
            if len(history) != 252:
                raise ValueError("ensemble requires an exact 252-row comparison history")
            sequence = extract_api_sequence(
                history.to_dict(orient="records"), scaler, seq_len=model.seq_len
            )
            latest = sequence[0, -1, :]
            scores, crash_probability = model.predict_scores_and_risk(
                sequence, latest, device=torch.device("cpu")
            )
            allocated = engine.allocate(scores, crash_probability, history)
            ensemble_weights[index] = _weight_vector(allocated, ASSET_ORDER)
        weights["frozen_ensemble"] = ensemble_weights
        records["frozen_ensemble"] = {"status": "available", "source": "existing_artifacts"}
    except Exception:
        # Keep the simple comparator baselines available and make the missing
        # ensemble comparison explicit; never turn an artifact problem into a
        # false improvement claim.
        weights["frozen_ensemble"] = {}
        records["frozen_ensemble"] = {"status": "unavailable", "reason": "frozen ensemble artifacts could not be evaluated"}
    records["qqq_buy_hold"] = {"status": "available"}
    records["equal_weight"] = {"status": "available"}
    records["simple_score"] = {"status": "available"}
    return weights, records


def _evaluate_baselines(
    data: Mapping[str, Any],
    weights_by_strategy: Mapping[str, Mapping[int, np.ndarray]],
    split: str,
    output: dict[str, Any],
) -> None:
    from src.rl.environment import evaluate_weights

    prices = np.asarray(data["prices"], dtype=np.float32)
    output.setdefault("splits", {})[split] = {}
    start = _split_index(data, split, "start")
    end = _split_index(data, split, "end")
    for strategy, weights in weights_by_strategy.items():
        if not weights:
            continue
        metrics = evaluate_weights(weights, prices, start, end)
        output["splits"][split][strategy] = _compact_metrics(metrics)


def _release_summary_metrics(metrics: Mapping[str, Any], improved: bool | None) -> dict[str, Any]:
    result = _compact_metrics(metrics)
    result["improved_vs_frozen_ensemble"] = improved
    return result


def _baseline_deltas(metrics: Mapping[str, Any], baselines: Mapping[str, Any], split: str) -> dict[str, Any]:
    candidate_score = float(metrics["mean_log_wealth"])
    split_results = baselines.get("splits", {}).get(split, {})
    output: dict[str, Any] = {}
    for strategy in ("frozen_ensemble", "qqq_buy_hold", "equal_weight", "simple_score"):
        baseline = split_results.get(strategy)
        if not isinstance(baseline, Mapping):
            output[strategy] = None
            continue
        delta = candidate_score - float(baseline["mean_log_wealth"])
        output[strategy] = {"delta_mean_log_wealth": delta, "improved": bool(delta > 0.0)}
    return output


def _build_run_provenance(data: Mapping[str, Any], data_path: str | Path) -> dict[str, Any]:
    from src.rl.common import sha256_file

    project_root = Path(__file__).resolve().parents[2]
    source_path = Path(data_path)
    source_sha = data.get("source_sha256")
    if not source_sha and source_path.is_file():
        source_sha = sha256_file(source_path)
    package_manifest = project_root / "manifest.json"
    code_files = (
        "src/rl/train.py",
        "src/rl/signals.py",
        "src/rl/environment.py",
        "src/rl/common.py",
        "src/rl/registry.py",
        "src/ensemble.py",
        "src/features.py",
        "src/allocation.py",
        "src/dataset.py",
        "src/models.py",
        "starter/rl_server.py",
        "starter/server_template.py",
        "tools/pull_rl_releases.py",
    )
    code_paths = {relative: project_root / relative for relative in code_files}
    return {
        "source_data_sha256": source_sha,
        "released_data_sha256": data.get("released_data_sha256"),
        "package_manifest_sha256": sha256_file(package_manifest) if package_manifest.is_file() else None,
        "code_files_sha256": {
            relative: sha256_file(path) for relative, path in code_paths.items() if path.is_file()
        },
    }


def _publish_release(
    model: Any,
    normalizer: ObservationNormalizer,
    signals_dir: str | Path,
    releases_root: Path,
    metrics: Mapping[str, Any],
    improved: bool | None,
    release_role: str,
    provenance: Mapping[str, Any] | None = None,
) -> str:
    """Assemble and atomically publish one self-contained, checksummed policy."""
    from src.rl.common import ASSET_ORDER, atomic_json, export_actor, sha256_file, utc_now

    source_signals = Path(signals_dir)
    if not source_signals.is_dir() or source_signals.is_symlink():
        raise FileNotFoundError("prepared signals directory is unavailable")
    release_id = f"ppo-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    releases_root.mkdir(parents=True, exist_ok=True)
    final_dir = releases_root / release_id
    staging_dir = releases_root / f".{release_id}.staging"
    if final_dir.exists() or staging_dir.exists():
        raise FileExistsError("release id collision")
    staging_dir.mkdir()
    try:
        export_actor(model, staging_dir, normalizer.mean, normalizer.scale)
        shutil.copytree(
            source_signals,
            staging_dir / "signals",
            symlinks=True,
            ignore=shutil.ignore_patterns(".training"),
        )
        for path in staging_dir.rglob("*"):
            if path.is_symlink():
                raise ValueError("release assets cannot contain symbolic links")
        files = {
            path.relative_to(staging_dir).as_posix(): sha256_file(path)
            for path in sorted(staging_dir.rglob("*"))
            if path.is_file()
        }
        qualification = {
            "risk_qualified": bool(metrics.get("qualifies")),
            "max_drawdown": float(metrics["max_drawdown"]),
            "max_drawdown_limit": 0.25,
            "improved_vs_frozen_ensemble": improved,
            "role": release_role,
        }
        atomic_json(staging_dir / "manifest.json", {
            "schema_version": 1,
            "release_id": release_id,
            "created_at": utc_now(),
            "model_kind": "ppo",
            "asset_order": ASSET_ORDER,
            "metrics": _release_summary_metrics(metrics, improved),
            "qualification": qualification,
            "provenance": dict(provenance or {}),
            "files": files,
        })
        os.replace(staging_dir, final_dir)
        atomic_json(releases_root / "latest.json", {"release_id": release_id})
        # The API puller watches the run-root pointer and reads the immutable
        # bundle from run-root/releases/<release_id>.
        atomic_json(releases_root.parent / "latest.json", {"release_id": release_id})
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return release_id


def _export_candidate(
    model: Any,
    normalizer: ObservationNormalizer,
    directory: Path,
) -> None:
    from src.rl.common import export_actor

    directory.mkdir(parents=True, exist_ok=True)
    export_actor(model, directory, normalizer.mean, normalizer.scale)


def _save_candidate(
    model: Any,
    normalizer: ObservationNormalizer,
    destination: Path,
    metrics: dict[str, Any],
    config: dict[str, Any],
    split: str = "validation",
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    model.save(str(destination / "ppo.zip"))
    _export_candidate(model, normalizer, destination)
    _atomic_write_json(
        destination / f"{split}_metrics.json",
        {"config": config, "metrics": metrics, "evaluated_at": _utc_now()},
    )


def _write_status(run_dir: Path, status: dict[str, Any]) -> None:
    _atomic_write_json(run_dir / "status.json", status)


def train(
    data_path: str | Path,
    run_dir: str | Path,
    device: str = "cuda",
    max_hours: float = 12.0,
    publication_seconds: int = 5_400,
    epochs: int = 30,
    smoke: bool = False,
    resume: bool = False,
    progress: Callable[..., Any] | None = None,
    policy_device: str = "cpu",
) -> dict[str, Any]:
    """Run 12 pilot combinations, continue the best validation-qualified PPO,
    freeze its validation choice, and only then evaluate test diagnostics.

    Complete candidate exports and atomic release bundles are written beneath
    the supplied run directory. ``status.json`` contains progress without
    local filesystem paths.
    """
    if max_hours <= 0 or max_hours > 12:
        raise ValueError("max_hours must be positive and no greater than 12")
    if publication_seconds <= 0:
        raise ValueError("publication_seconds must be positive")
    output = Path(run_dir)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"run directory already contains files: {output}")
    output.mkdir(parents=True, exist_ok=True)

    from src.rl.common import atomic_json
    optimizer_budget_hours = min(10.5, float(max_hours) * 0.875)
    clock = _TrainingClock(max_hours, optimizer_budget_hours)
    previous_status: dict[str, Any] = {}
    status_path = output / "status.json"
    if resume and status_path.is_file():
        try:
            previous_status = json.loads(status_path.read_text(encoding="utf-8"))
            if not isinstance(previous_status, dict):
                previous_status = {}
        except (OSError, json.JSONDecodeError):
            previous_status = {}
    clock.restore(previous_status)
    if clock.started_wall is not None:
        # Preserve the original run's budget when a caller resumes with new
        # CLI defaults; a restart must never extend persisted deadlines.
        max_hours = max(0.0, (clock.hard_deadline_wall - clock.started_wall) / 3600.0)
        optimizer_budget_hours = max(
            0.0, (clock.optimizer_deadline_wall - clock.started_wall) / 3600.0
        )
    current_status: dict[str, Any] = {
        **previous_status,
        "schema_version": 1,
        "state": "preparing_signals",
        "phase": "signal_preparation",
        "queued_at": previous_status.get("queued_at", _utc_now()),
        "started_at": clock.started_at,
        "elapsed_seconds": (
            round(time.monotonic() - clock.started_monotonic, 2)
            if clock.started_monotonic is not None else 0
        ),
        "max_hours": float(max_hours),
        "optimizer_budget_hours": optimizer_budget_hours,
        "timesteps": int(previous_status.get("timesteps", 0)),
        "completed_timesteps_by_candidate": previous_status.get("completed_timesteps_by_candidate", {}),
        "candidate": None,
        "validation_candidates": previous_status.get("validation_candidates", []),
        "test_diagnostics_ready": False,
    }

    def write_progress(additions: dict[str, Any] | None = None, **fields: Any) -> None:
        nonlocal current_status
        if additions:
            fields.update(additions)
        current_status.update(fields)
        current_status["phase"] = fields.get(
            "stage", fields.get("state", current_status.get("stage", current_status.get("state", "running")))
        )
        atomic_json(output / "status.json", current_status)

    def start_clock(stage: str) -> None:
        clock.start()
        write_progress(
            state="training",
            stage=stage,
            started_at=clock.started_at,
            optimizer_deadline_at=_utc_from_epoch(clock.timestamp()),
            hard_deadline_at=_utc_from_epoch(clock.hard_deadline_wall),
        )

    def signal_progress(message: str) -> None:
        if clock.started_monotonic is None and "training " in message and message.endswith(" specialist"):
            start_clock("specialist_training")
        write_progress(
            state="training_signals" if clock.started_monotonic is not None else "preparing_signals",
            stage="specialist_training" if clock.started_monotonic is not None else "signal_preparation",
            signal_progress=message[:240],
            elapsed_seconds=(round(time.monotonic() - clock.started_monotonic, 2)
                             if clock.started_monotonic is not None else 0),
        )
        _emit(progress, {"stage": "signals", "message": message})

    write_progress()
    from src.rl.signals import prepare_training_data

    if not _has_completed_signal_data_cache(output) and clock.started_monotonic is None:
        # Count specialist feature/window preparation and model fitting in the
        # optimization budget; only a fully completed signal cache is preflight.
        start_clock("signal_training")
    _emit(progress, {"stage": "prepare", "message": "Preparing out-of-fold observations"})
    started_prepare = time.monotonic()
    try:
        data = _canonicalize_training_data(prepare_training_data(
            data_path,
            output,
            device=device,
            deadline=clock,
            epochs=epochs,
            progress=signal_progress,
        ))
    except TimeoutError:
        write_progress(state="optimization_deadline_during_signal_preparation", completed_at=_utc_now())
        raise
    except Exception as error:
        write_progress(state="failed_signal_preparation", error_type=type(error).__name__, completed_at=_utc_now())
        raise
    _validate_training_data(data)
    prepare_seconds = time.monotonic() - started_prepare
    normalizer = fit_observation_normalizer(
        np.asarray(data["observations"]),
        int(data["train_start_idx"]),
        int(data["train_end_idx"]),
    )
    provenance = _build_run_provenance(data, data_path)
    _atomic_write_json(
        output / "run_config.json",
        {
            "schema_version": 1,
            "model_kind": "ppo",
            "observation_dim": OBSERVATION_DIM,
            "action_dim": ACTION_DIM,
            "asset_order": ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY", "CASH"],
            "training": {
                "pilot_steps_per_candidate": 2_048 if smoke else PILOT_STEPS,
                "continuation_steps": 0 if smoke else CONTINUATION_STEPS,
                "pilot_configurations": (
                    pilot_configurations()[:1] if smoke else pilot_configurations()
                ),
                "signal_epochs": int(epochs),
                "gamma": 1.0,
                "gae_lambda": 0.95,
                "clip_range": 0.1,
                "n_steps": N_STEPS,
                "n_envs": N_ENVS,
                "batch_size": 64,
                "epochs": 5,
                "max_grad_norm": 0.5,
            },
            "limits": {
                "max_hours": float(max_hours),
                "optimizer_budget_hours": optimizer_budget_hours,
                "publication_seconds": int(publication_seconds),
            },
            "devices": {"signal_models": device, "ppo_policy": policy_device},
            "splits": {
                split: {
                    "start_idx": int(data[f"{split}_start_idx"]),
                    "end_idx": int(data[f"{split}_end_idx"]),
                    "start_date": str(data["dates"][int(data[f"{split}_start_idx"])]),
                    "end_date": str(data["dates"][int(data[f"{split}_end_idx"])]),
                }
                for split in ("train", "val", "test")
            },
            "provenance": provenance,
        },
    )
    gym, torch, ppo_class, (dummy_vec_env, portfolio_env, evaluator) = _load_rl_components()

    # Baseline predictions are read-only, and held-out metrics remain unopened
    # until the validation choice is frozen.
    write_progress(stage="baseline_preparation", preparation_seconds=round(prepare_seconds, 2))
    baseline_weights, baseline_records = _build_baseline_weights(data, data_path)
    baselines: dict[str, Any] = {"schema_version": 1, "strategies": baseline_records, "splits": {}}
    _evaluate_baselines(data, baseline_weights, "val", baselines)
    atomic_json(output / "baselines.json", baselines)

    # If specialist artifacts were already cached, start at the first PPO
    # optimization step. Otherwise the callback started this clock immediately
    # before the first specialist optimizer.
    if clock.started_monotonic is None:
        start_clock("policy_training")
    else:
        write_progress(stage="baseline_preparation_complete")
    optimization_started = clock.started_monotonic
    hard_deadline = clock.hard_deadline
    optimizer_deadline = clock.optimization_deadline
    next_publication_at = optimization_started + publication_seconds
    latest_release_id: str | None = previous_status.get("latest_release_id")
    final_release_id: str | None = None
    last_published_candidate: str | None = previous_status.get("latest_release_candidate")
    prior_publication = _TrainingClock._parse_timestamp(previous_status.get("latest_release_at"))
    if latest_release_id and prior_publication is not None:
        next_publication_at = time.monotonic() + max(
            0.0, prior_publication + publication_seconds - time.time()
        )
    releases_root = output / "releases"

    def update_time() -> None:
        write_progress(elapsed_seconds=round(time.monotonic() - optimization_started, 2))

    def ensemble_improvement(metrics: Mapping[str, Any]) -> bool | None:
        baseline = baselines.get("splits", {}).get("val", {}).get("frozen_ensemble")
        if not isinstance(baseline, Mapping):
            return None
        return bool(metrics.get("qualifies")) and (
            float(metrics["mean_log_wealth"]) > float(baseline["mean_log_wealth"])
        )

    def maybe_publish_latest() -> None:
        nonlocal next_publication_at, latest_release_id, last_published_candidate
        now = time.monotonic()
        if smoke or now < next_publication_at or not evaluations:
            return
        latest_tested = evaluations[-1]
        if latest_tested["candidate"] != last_published_candidate:
            chosen = str(latest_tested["candidate"])
            latest_release_id = _publish_release(
                candidate_models[chosen],
                normalizer,
                data["signals_dir"],
                releases_root,
                latest_tested["metrics"],
                ensemble_improvement(latest_tested["metrics"]),
                "latest_tested",
                provenance,
            )
            last_published_candidate = chosen
            write_progress(
                latest_release_id=latest_release_id,
                latest_release_role="latest_tested",
                latest_release_candidate=chosen,
                latest_release_at=_utc_now(),
            )
        # If a long candidate crossed multiple intervals, publish the newest
        # completed validation pick once and align to the next future slot.
        next_publication_at = time.monotonic() + publication_seconds

    configurations = pilot_configurations()
    if smoke:
        configurations = [configurations[0]]
    total_candidate_count = len(configurations)
    evaluations: list[dict[str, Any]] = []
    candidate_models: dict[str, Any] = {}
    candidate_dirs: dict[str, Path] = {}
    incomplete_candidate: str | None = None
    steps_per_candidate = 2_048 if smoke else PILOT_STEPS

    for candidate_index, config in enumerate(configurations, start=1):
        if time.monotonic() >= optimizer_deadline:
            break
        candidate_name = _candidate_id(config)
        candidate_dir = output / "candidates" / candidate_name
        candidate_dir.mkdir(parents=True, exist_ok=True)
        candidate_dirs[candidate_name] = candidate_dir
        _emit(
            progress,
            {"stage": "pilot", "candidate": candidate_name, "index": candidate_index, "total": total_candidate_count},
        )
        write_progress(
            state="training",
            stage="pilot",
            candidate=candidate_name,
            candidate_index=candidate_index,
            candidate_count=total_candidate_count,
        )

        seed = int(config["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        env = _make_vec_env(data, normalizer, seed, N_ENVS, gym, dummy_vec_env, portfolio_env)
        recovery_path = output / "recovery" / f"{candidate_name}.zip"
        trainer_state = {
            "candidate": candidate_name,
            "phase": "pilot",
            "target_timesteps": steps_per_candidate,
            "seed": seed,
            "learning_rate": float(config["learning_rate"]),
            "ent_coef": float(config["ent_coef"]),
            "started_at": _utc_now(),
            "num_timesteps": 0,
        }
        if recovery_path.exists():
            model, saved_state = _restore_recovery_checkpoint(
                ppo_class, recovery_path, env, policy_device
            )
            trainer_state.update(saved_state)
            remaining_steps = max(0, steps_per_candidate - int(model.num_timesteps))
        else:
            model = ppo_class(
                "MlpPolicy",
                env,
                learning_rate=float(config["learning_rate"]),
                n_steps=N_STEPS,
                batch_size=64,
                n_epochs=5,
                gamma=1.0,
                gae_lambda=0.95,
                clip_range=0.1,
                ent_coef=float(config["ent_coef"]),
                max_grad_norm=0.5,
                policy_kwargs={
                    "net_arch": {"pi": [32, 32], "vf": [32, 32]},
                    "activation_fn": torch.nn.Tanh,
                },
                seed=seed,
                device=policy_device,
                verbose=0,
            )
            remaining_steps = steps_per_candidate

        callback = _checkpoint_callback(
            recovery_path, normalizer, trainer_state, write_progress, optimizer_deadline
        )
        try:
            if remaining_steps and time.monotonic() < optimizer_deadline:
                if (
                    candidate_index == 1
                    and not smoke
                    and int(model.num_timesteps) == 0
                    and remaining_steps >= THROUGHPUT_PILOT_STEPS
                ):
                    throughput_start = time.monotonic()
                    model.learn(
                        total_timesteps=THROUGHPUT_PILOT_STEPS,
                        callback=callback,
                        reset_num_timesteps=False,
                        progress_bar=False,
                    )
                    throughput_elapsed = max(time.monotonic() - throughput_start, 1e-9)
                    trainer_state["num_timesteps"] = int(model.num_timesteps)
                    trainer_state["throughput_pilot"] = {
                        "steps": int(model.num_timesteps),
                        "elapsed_seconds": throughput_elapsed,
                        "steps_per_second": float(model.num_timesteps / throughput_elapsed),
                    }
                    _write_recovery_checkpoint(model, normalizer, recovery_path, trainer_state)
                    write_progress(
                        throughput_pilot=trainer_state["throughput_pilot"],
                        throughput_pilot_steps=int(model.num_timesteps),
                    )
                    remaining_steps = max(0, steps_per_candidate - int(model.num_timesteps))
                if remaining_steps and time.monotonic() < optimizer_deadline:
                    model.learn(
                        total_timesteps=remaining_steps,
                        callback=callback,
                        reset_num_timesteps=False,
                        progress_bar=False,
                    )
            trainer_state["num_timesteps"] = int(model.num_timesteps)
            trainer_state["last_checkpoint_utc"] = _utc_now()
            _write_recovery_checkpoint(model, normalizer, recovery_path, trainer_state)
        finally:
            env.close()
        completed_timesteps = dict(current_status.get("completed_timesteps_by_candidate", {}))
        completed_timesteps[candidate_name] = int(model.num_timesteps)
        current_status["completed_timesteps_by_candidate"] = completed_timesteps
        current_status["timesteps"] = sum(int(value) for value in completed_timesteps.values())
        if int(model.num_timesteps) < steps_per_candidate:
            incomplete_candidate = candidate_name
            write_progress(
                state="pilot_incomplete",
                stage="pilot",
                candidate=candidate_name,
                candidate_timesteps=int(model.num_timesteps),
                candidate_target_timesteps=steps_per_candidate,
                recovery_checkpoint_saved=True,
            )
            break
        update_time()

        metrics = _evaluate(model, data, normalizer, evaluator, "val")
        _metric_float(metrics, "mean_log_wealth")
        _metric_float(metrics, "max_drawdown")
        metrics["improved_vs_frozen_ensemble"] = ensemble_improvement(metrics)
        metrics["baseline_comparisons"] = _baseline_deltas(metrics, baselines, "val")
        record = {"candidate": candidate_name, "config": dict(config), "metrics": metrics}
        evaluations.append(record)
        candidate_models[candidate_name] = model
        _save_candidate(model, normalizer, candidate_dir, metrics, dict(config))
        write_progress(
            validation_candidates=[
                {"candidate": item["candidate"], "qualifies": bool(item["metrics"].get("qualifies")),
                 "mean_log_wealth": float(item["metrics"]["mean_log_wealth"]),
                 "max_drawdown": float(item["metrics"]["max_drawdown"])}
                for item in evaluations
            ]
        )
        maybe_publish_latest()

    if not evaluations:
        state = (
            "deadline_before_pilot_complete"
            if time.monotonic() >= optimizer_deadline
            else "pilot_incomplete" if incomplete_candidate is not None else "no_candidates"
        )
        write_progress(state=state, completed_at=_utc_now())
        return {"state": state, "evaluations": [], "incomplete_candidate": incomplete_candidate}

    best_pilot = select_best_qualifying(evaluations)
    # Prefer a risk-qualified candidate when one exists. If none qualifies,
    # freeze the validation-score leader for diagnostic-only test evaluation;
    # it can never be labeled a champion or risk-qualified release.
    frozen_record = best_pilot or max(
        evaluations, key=lambda item: float(item["metrics"]["mean_log_wealth"])
    )
    frozen_model = candidate_models[frozen_record["candidate"]]

    # Continue only the best pilot that meets the evaluator's full validation
    # qualification criterion. Keep the pilot checkpoint if continuation fails
    # validation qualification or lowers its validation score.
    if best_pilot is not None and not smoke and time.monotonic() < optimizer_deadline:
        candidate_name = str(best_pilot["candidate"])
        config = dict(best_pilot["config"])
        seed = int(config["seed"])
        continuation_name = candidate_name + "_continued"
        write_progress(stage="continuation", candidate=continuation_name)
        env = _make_vec_env(data, normalizer, seed + 10_000, N_ENVS, gym, dummy_vec_env, portfolio_env)
        recovery_path = output / "recovery" / f"{continuation_name}.zip"
        if recovery_path.exists():
            continuation_model, saved_state = _restore_recovery_checkpoint(
                ppo_class, recovery_path, env, policy_device
            )
        else:
            continuation_model = ppo_class.load(
                str(candidate_dirs[candidate_name] / "ppo.zip"), env=env, device=policy_device
            )
            saved_state = {}
        continuation_base_timesteps = int(
            saved_state.get("base_timesteps", continuation_model.num_timesteps)
        )
        target_total_timesteps = int(continuation_model.num_timesteps) + CONTINUATION_STEPS
        if saved_state.get("target_total_timesteps"):
            target_total_timesteps = int(saved_state["target_total_timesteps"])
        continuation_state = {
            "candidate": continuation_name,
            "phase": "continuation",
            "target_timesteps": CONTINUATION_STEPS,
            "target_total_timesteps": target_total_timesteps,
            "base_timesteps": continuation_base_timesteps,
            "seed": seed,
            "num_timesteps": int(continuation_model.num_timesteps),
        }
        continuation_state.update(saved_state)
        # Continue the selected policy with the requested conservative rate,
        # regardless of the pilot configuration from which it was loaded.
        continuation_model.lr_schedule = lambda _progress_remaining: 1e-4
        callback = _checkpoint_callback(
            recovery_path, normalizer, continuation_state, write_progress, optimizer_deadline
        )
        try:
            remaining_steps = max(0, target_total_timesteps - int(continuation_model.num_timesteps))
            if remaining_steps and time.monotonic() < optimizer_deadline:
                continuation_model.learn(
                    total_timesteps=remaining_steps,
                    callback=callback,
                    reset_num_timesteps=False,
                    progress_bar=False,
                )
            continuation_state["num_timesteps"] = int(continuation_model.num_timesteps)
            continuation_state["last_checkpoint_utc"] = _utc_now()
            _write_recovery_checkpoint(continuation_model, normalizer, recovery_path, continuation_state)
        finally:
            env.close()
        completed_timesteps = dict(current_status.get("completed_timesteps_by_candidate", {}))
        completed_timesteps[continuation_name] = max(
            0, int(continuation_model.num_timesteps) - continuation_base_timesteps
        )
        current_status["completed_timesteps_by_candidate"] = completed_timesteps
        current_status["timesteps"] = sum(int(value) for value in completed_timesteps.values())
        update_time()
        if int(continuation_model.num_timesteps) < target_total_timesteps:
            write_progress(
                state="continuation_incomplete",
                stage="continuation",
                candidate=continuation_name,
                candidate_timesteps=int(continuation_model.num_timesteps),
                candidate_target_timesteps=target_total_timesteps,
                recovery_checkpoint_saved=True,
            )
            _save_candidate(frozen_model, normalizer, output / "champion", frozen_record["metrics"], frozen_record["config"])
        else:
            continued_metrics = _evaluate(continuation_model, data, normalizer, evaluator, "val")
            continued_metrics["improved_vs_frozen_ensemble"] = ensemble_improvement(continued_metrics)
            continued_metrics["baseline_comparisons"] = _baseline_deltas(continued_metrics, baselines, "val")
            continued_record = {
                "candidate": continuation_name,
                "config": config,
                "metrics": continued_metrics,
                "improved_vs_frozen_ensemble": ensemble_improvement(continued_metrics),
            }
            evaluations.append(continued_record)
            candidate_models[continuation_name] = continuation_model
            candidate_dirs[continuation_name] = output / "champion"
            if (
                bool(continued_metrics.get("qualifies"))
                and _metric_float(continued_metrics, "mean_log_wealth")
                >= _metric_float(best_pilot["metrics"], "mean_log_wealth")
            ):
                frozen_model = continuation_model
                frozen_record = continued_record
                champion_dir = output / "champion"
                _save_candidate(continuation_model, normalizer, champion_dir, continued_metrics, config)
            else:
                champion_dir = output / "champion"
                _save_candidate(
                    candidate_models[candidate_name], normalizer, champion_dir,
                    best_pilot["metrics"], config,
                )
            maybe_publish_latest()
    else:
        champion_dir = output / "champion"
        _save_candidate(frozen_model, normalizer, champion_dir, frozen_record["metrics"], frozen_record["config"])

    if time.monotonic() >= hard_deadline:
        write_progress(
            state="deadline_before_test_diagnostics",
            completed_at=_utc_now(),
            best_validation_candidate=frozen_record["candidate"],
            test_diagnostics_ready=False,
        )
        return {"state": "deadline_before_test_diagnostics", "best_validation": frozen_record}

    # Freeze the validation choice before opening the held-out test interval.
    _atomic_write_json(
        output / "selection.json",
        {
            "selected_candidate": frozen_record["candidate"],
            "selection_split": "validation",
            "selected_validation_metrics": _compact_metrics(frozen_record["metrics"]),
            "improved_vs_frozen_ensemble": ensemble_improvement(frozen_record["metrics"]),
            "baseline_comparisons": _baseline_deltas(frozen_record["metrics"], baselines, "val"),
            "frozen_at": _utc_now(),
        },
    )
    test_metrics = _evaluate(frozen_model, data, normalizer, evaluator, "test")
    _evaluate_baselines(data, baseline_weights, "test", baselines)
    atomic_json(output / "baselines.json", baselines)
    test_metrics["baseline_comparisons"] = _baseline_deltas(test_metrics, baselines, "test")
    test_return_improvement = test_metrics["baseline_comparisons"]["frozen_ensemble"]
    test_metrics["return_improved_vs_frozen_ensemble"] = (
        test_return_improvement["improved"] if test_return_improvement is not None else None
    )
    test_metrics["improved_vs_frozen_ensemble"] = (
        bool(test_metrics.get("qualifies")) and bool(test_return_improvement["improved"])
        if test_return_improvement is not None
        else None
    )
    _atomic_write_json(output / "test_diagnostics.json", test_metrics)

    # Ensure the final champion reaches the API puller's next scheduled slot.
    # The hard deadline still bounds this wait and the whole post-optimization
    # finalization window.
    if not smoke and bool(frozen_record["metrics"].get("qualifies")):
        # The bootstrap is replaced as soon as the first trained final model
        # is ready. The 90-minute interval applies between trained releases;
        # a fast completed search need not idle before its first publication.
        if latest_release_id is None:
            next_publication_at = time.monotonic()
        while time.monotonic() < next_publication_at and time.monotonic() < hard_deadline:
            write_progress(
                state="awaiting_final_publication_slot",
                stage="publication_wait",
                seconds_to_publication=round(max(0.0, next_publication_at - time.monotonic()), 1),
            )
            time.sleep(min(30.0, max(0.1, next_publication_at - time.monotonic())))
        if time.monotonic() >= next_publication_at and time.monotonic() < hard_deadline:
            final_release_id = _publish_release(
                frozen_model,
                normalizer,
                data["signals_dir"],
                releases_root,
                frozen_record["metrics"],
                ensemble_improvement(frozen_record["metrics"]),
                "final_champion",
                provenance,
            )
            latest_release_id = final_release_id
            write_progress(
                latest_release_id=latest_release_id,
                final_champion_release_id=final_release_id,
                latest_release_role="final_champion",
                latest_release_candidate=frozen_record["candidate"],
                latest_release_at=_utc_now(),
            )
        else:
            write_progress(state="completed_before_final_publication_slot")
    elif (
        not smoke
        and evaluations
        and evaluations[-1]["candidate"] != last_published_candidate
    ):
        # Keep the bootstrap online until a first validated artifact reaches
        # the regular cadence, even if all candidates fail the drawdown gate.
        if latest_release_id is None:
            next_publication_at = time.monotonic()
        while time.monotonic() < next_publication_at and time.monotonic() < hard_deadline:
            write_progress(
                state="awaiting_latest_tested_publication_slot",
                stage="publication_wait",
                seconds_to_publication=round(max(0.0, next_publication_at - time.monotonic()), 1),
            )
            time.sleep(min(30.0, max(0.1, next_publication_at - time.monotonic())))
        if time.monotonic() >= next_publication_at and time.monotonic() < hard_deadline:
            latest_tested = evaluations[-1]
            latest_release_id = _publish_release(
                candidate_models[latest_tested["candidate"]],
                normalizer,
                data["signals_dir"],
                releases_root,
                latest_tested["metrics"],
                ensemble_improvement(latest_tested["metrics"]),
                "latest_tested",
                provenance,
            )
            write_progress(
                latest_release_id=latest_release_id,
                latest_release_role="latest_tested",
                latest_release_candidate=latest_tested["candidate"],
                latest_release_at=_utc_now(),
            )
            last_published_candidate = str(latest_tested["candidate"])
    write_progress(
        state="completed",
        stage="test_diagnostics",
        candidate=frozen_record["candidate"],
        completed_at=_utc_now(),
        test_diagnostics_ready=True,
        selected_validation_qualifies=bool(frozen_record["metrics"].get("qualifies")),
        test_mean_log_wealth=float(test_metrics["mean_log_wealth"]),
        test_max_drawdown=float(test_metrics["max_drawdown"]),
        latest_release_id=latest_release_id,
        final_champion_release_id=final_release_id,
    )
    return {
        "state": "completed",
        "best_validation": frozen_record,
        "test_diagnostics": test_metrics,
        "evaluations": evaluations,
        "baselines": baselines,
        "latest_release_id": latest_release_id,
        "final_champion_release_id": final_release_id,
        "champion_dir": str(output / "champion"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV source containing the public market data")
    parser.add_argument("--run-dir", required=True, help="New directory for checkpoints and results")
    parser.add_argument("--device", default="cuda", help="Signal-model Torch device, normally cuda on WSL")
    parser.add_argument("--policy-device", default="cpu", help="PPO policy device; CPU is usually faster for this small MLP")
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--publication-seconds", type=int, default=5_400)
    parser.add_argument("--epochs", type=int, default=30, help="Signal model epochs")
    parser.add_argument("--smoke", action="store_true", help="Run one small pilot and export a usable actor")
    parser.add_argument("--resume", action="store_true", help="Resume from durable per-candidate recovery archives")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = train(
        data_path=args.data,
        run_dir=args.run_dir,
        device=args.device,
        policy_device=args.policy_device,
        max_hours=args.max_hours,
        publication_seconds=args.publication_seconds,
        epochs=args.epochs,
        smoke=args.smoke,
        resume=args.resume,
        progress=lambda event: print(json.dumps(event, default=str), flush=True),
    )
    print(json.dumps(result, default=str, indent=2), flush=True)


if __name__ == "__main__":
    main()
