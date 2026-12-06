"""Training and causal inference for the RL allocator's specialist signals.

Each prediction is built from the same trailing 252-row market window accepted by
the public API.  Specialist fitting, calibration, walk-forward outputs, and their
resume cache are kept inside the caller-provided run directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import time
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from src.dataset import compute_targets
from src.ensemble import CrashGatekeeperModel, NeuralAssetSpecialist, build_domain_specialist
from src.features import (
    ASSETS,
    MAX_LOOKBACK,
    TRAIN_IRX_MEDIAN_FALLBACK,
    FeatureScaler,
    compute_raw_features,
)

SEQ_LEN = 60
HISTORY_LEN = 252
LABEL_HORIZON = 21
PUBLIC_CUTOFF = pd.Timestamp("2023-12-29")
SIGNAL_DIM = 35
_CACHE_VERSION = 2
_FOLD_BLOCKS = ((2008, 2009), (2010, 2011), (2012, 2013), (2014, 2015), (2016, 2017))
Progress = Callable[[str], Any] | None


def _notify(progress: Progress, message: str) -> None:
    if progress is not None:
        progress(message)


def _check_deadline(deadline: float | None) -> None:
    if deadline is None:
        return
    if hasattr(deadline, "timestamp"):
        expired = time.time() >= float(deadline.timestamp())
    else:
        deadline_value = float(deadline)
        # Accept either Unix timestamps or time.monotonic() deadlines.
        now = time.time() if deadline_value >= 1_000_000_000 else time.monotonic()
        expired = now >= deadline_value
    if expired:
        raise TimeoutError("specialist training reached its deadline")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def _torch_load(path: Path, map_location: Any) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was added.
        return torch.load(path, map_location=map_location)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_fingerprint(df: pd.DataFrame) -> str:
    columns = ["date", *ASSETS, "VIX", "IRX"]
    values = pd.util.hash_pandas_object(df[columns], index=False).values.tobytes()
    return hashlib.sha256("|".join(columns).encode("utf-8") + values).hexdigest()


def _normalize_market_frame(frame: pd.DataFrame, enforce_public_cutoff: bool = False) -> pd.DataFrame:
    df = frame.copy()
    date_col = "Date" if "Date" in df.columns else "date" if "date" in df.columns else None
    if date_col is None:
        raise ValueError("market data must include a Date or date column")
    required = [*ASSETS, "VIX", "IRX"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"market data is missing required columns: {', '.join(missing)}")
    df["date"] = pd.to_datetime(df[date_col], errors="raise").dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError("market data is empty")
    if df["date"].isna().any() or df["date"].duplicated().any():
        raise ValueError("market dates must be present and unique")
    if enforce_public_cutoff and df["date"].max() > PUBLIC_CUTOFF:
        raise ValueError(f"market data extends beyond the public cutoff {PUBLIC_CUTOFF.date()}")
    for column in [*ASSETS, "VIX", "IRX"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[ASSETS].isna().any().any() or (df[ASSETS] <= 0).any().any():
        raise ValueError("asset prices must be present, finite, and positive")
    if not np.isfinite(df[ASSETS].to_numpy(dtype=float)).all():
        raise ValueError("asset prices must be finite")
    if df["VIX"].isna().any() or not np.isfinite(df["VIX"].to_numpy(dtype=float)).all():
        raise ValueError("VIX values must be present and finite")
    df["IRX"] = df["IRX"].replace([np.inf, -np.inf], np.nan)
    return df


def _released_data_identity(data_path: Path, actual_sha256: str) -> tuple[bool, str | None]:
    canonical_path = Path(__file__).resolve().parents[2] / "data" / "market_data.csv"
    if Path(data_path).resolve() != canonical_path.resolve():
        return False, None
    manifest_path = canonical_path.parents[1] / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest["sha256"]["data/market_data.csv"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("could not verify the released market-data hash from manifest.json") from exc
    if actual_sha256 != expected:
        raise ValueError("released market_data.csv does not match its recorded public SHA-256")
    return True, expected


def _fit_irx_fallback(df: pd.DataFrame, fit_end_year: int) -> float:
    fit_prefix = df.loc[df["date"].dt.year <= int(fit_end_year), "IRX"].dropna()
    fallback = float(fit_prefix.median()) if len(fit_prefix) else TRAIN_IRX_MEDIAN_FALLBACK
    return fallback if np.isfinite(fallback) else TRAIN_IRX_MEDIAN_FALLBACK


def _year_indices(df: pd.DataFrame, year: int, horizon: int = LABEL_HORIZON) -> np.ndarray:
    indices = np.flatnonzero(df["date"].dt.year.to_numpy() == int(year))
    if horizon:
        indices = indices[:-int(horizon)] if len(indices) > int(horizon) else np.array([], dtype=int)
    return indices.astype(int)


def _prefix_indices(df: pd.DataFrame, fit_end_year: int, horizon: int = LABEL_HORIZON) -> np.ndarray:
    indices = np.flatnonzero(df["date"].dt.year.to_numpy() <= int(fit_end_year))
    if horizon:
        indices = indices[:-int(horizon)] if len(indices) > int(horizon) else np.array([], dtype=int)
    return indices.astype(int)


def _history_features(
    history: pd.DataFrame,
    irx_fallback: float,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    if len(history) < HISTORY_LEN:
        raise ValueError(f"specialist inference requires {HISTORY_LEN} market rows")
    context = history.tail(HISTORY_LEN)
    raw = compute_raw_features(context, train_irx_median=irx_fallback)
    sequence = raw.iloc[-SEQ_LEN:].to_numpy(dtype=np.float32, copy=True)
    latest = raw.iloc[-1].to_numpy(dtype=np.float32, copy=True)
    if sequence.shape != (SEQ_LEN, 88) or latest.shape != (88,):
        raise ValueError("raw specialist features must have shape (60, 88)")
    return sequence, latest, raw.iloc[-1]


def _context_from_full_frame(
    df: pd.DataFrame,
    index: int,
    irx_fallback: float,
    full_features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    if index < HISTORY_LEN - 1:
        raise ValueError(f"index {index} does not have a complete 252-row history")
    start = index - HISTORY_LEN + 1
    seq_start = index - SEQ_LEN + 1
    # The features at the start of the 60-step sequence can use a 63-row IRX
    # lag. If the rolling window has not seen a real yield by then, recompute
    # this rare context so the saved-prefix fallback matches live inference.
    irx_prefix_end = seq_start - MAX_LOOKBACK
    if not df["IRX"].iloc[start : irx_prefix_end + 1].notna().any():
        return _history_features(df.iloc[start : index + 1], irx_fallback)
    seq = full_features.iloc[seq_start : index + 1].to_numpy(dtype=np.float32, copy=True)
    latest = full_features.iloc[index].to_numpy(dtype=np.float32, copy=True)
    return seq, latest, full_features.iloc[index]


def _materialize_contexts(
    df: pd.DataFrame,
    indices: np.ndarray,
    irx_fallback: float,
    full_features: pd.DataFrame,
    deadline: float | None = None,
    progress: Progress = None,
    label: str = "contexts",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sequences = np.empty((len(indices), SEQ_LEN, 88), dtype=np.float32)
    latest = np.empty((len(indices), 88), dtype=np.float32)
    endpoints: list[pd.Series] = []
    for offset, index in enumerate(indices):
        if offset % 128 == 0:
            _check_deadline(deadline)
        seq, feat, endpoint = _context_from_full_frame(df, int(index), irx_fallback, full_features)
        sequences[offset] = seq
        latest[offset] = feat
        endpoints.append(endpoint)
        if progress is not None and offset and offset % 1024 == 0:
            _notify(progress, f"{label}: prepared {offset}/{len(indices)} windows")
    endpoint_frame = pd.DataFrame(endpoints, columns=full_features.columns, dtype=np.float64)
    if len(endpoint_frame):
        endpoint_frame.index = indices
    return sequences, latest, endpoint_frame


def _sanitize(values: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _cross_sectional_zscore(values: np.ndarray) -> np.ndarray:
    row = np.asarray(values, dtype=np.float64)
    std = float(np.std(row))
    if not np.isfinite(std) or std < 1e-6:
        return np.zeros(row.shape, dtype=np.float32)
    return ((row - float(np.mean(row))) / std).astype(np.float32)


def _linear_calibration(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    x = np.asarray(predicted, dtype=np.float64).ravel()
    y = np.asarray(observed, dtype=np.float64).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or float(np.std(x)) < 1e-8:
        return {"slope": 0.0, "intercept": float(np.mean(y)) if len(y) else 0.0}
    design = np.column_stack((x, np.ones_like(x)))
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return {"slope": 0.0, "intercept": float(np.mean(y))}
    return {"slope": float(slope), "intercept": float(intercept)}


def _logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(value, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def _train_neural_specialist(
    net: NeuralAssetSpecialist,
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int,
    checkpoint_path: Path,
    history_path: Path,
    asset: str,
    seed: int,
    deadline: float | None,
    progress: Progress,
) -> NeuralAssetSpecialist:
    if len(X) < 2 or len(X_val) < 2:
        raise ValueError("at least two purged training samples are required per specialist")
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.SmoothL1Loss(beta=0.01)
    start_epoch = 1
    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if checkpoint_path.exists():
        payload = _torch_load(checkpoint_path, map_location=device)
        if int(payload.get("epochs", -1)) != int(epochs):
            raise ValueError(f"in-progress specialist checkpoint for {asset} has a different epoch count")
        required = {
            "model", "best_model", "optimizer", "scheduler", "rng_state", "history",
            "best_val_loss", "best_epoch", "shuffle_generator_state",
        }
        if not required.issubset(payload):
            raise ValueError(f"in-progress specialist checkpoint for {asset} predates resumable validation training")
        net.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        best_state = {key: value.detach().cpu() for key, value in payload["best_model"].items()}
        best_val_loss = float(payload["best_val_loss"])
        best_epoch = int(payload["best_epoch"])
        history = list(payload["history"])
        rng_state = payload["rng_state"]
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"].cpu())
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])
        generator.set_state(payload["shuffle_generator_state"].cpu())
        start_epoch = int(payload["epoch"]) + 1

    X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    y_tensor = torch.from_numpy(np.asarray(y, dtype=np.float32))
    X_val_tensor = torch.from_numpy(np.asarray(X_val, dtype=np.float32))
    y_val_tensor = torch.from_numpy(np.asarray(y_val, dtype=np.float32))
    batch_size = 256
    for epoch in range(start_epoch, epochs + 1):
        _check_deadline(deadline)
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        net.train()
        order = torch.randperm(len(X_tensor), generator=generator)
        train_loss_sum = 0.0
        for offset in range(0, len(order), batch_size):
            _check_deadline(deadline)
            batch_indices = order[offset : offset + batch_size]
            bx = X_tensor[batch_indices].to(device, non_blocking=True)
            by = y_tensor[batch_indices].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += float(loss.detach().cpu()) * len(batch_indices)
        scheduler.step()
        net.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for offset in range(0, len(X_val_tensor), batch_size):
                _check_deadline(deadline)
                bx = X_val_tensor[offset : offset + batch_size].to(device, non_blocking=True)
                by = y_val_tensor[offset : offset + batch_size].to(device, non_blocking=True)
                val_loss_sum += float(criterion(net(bx), by).detach().cpu()) * len(bx)
        train_loss = train_loss_sum / len(X_tensor)
        val_loss = val_loss_sum / len(X_val_tensor)
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise RuntimeError(f"non-finite training or calibration loss for {asset} at epoch {epoch}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = _state_dict_cpu(net)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": epoch_lr,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        })
        _atomic_json(history_path, {"asset": asset, "epochs": history})
        _atomic_torch_save(
            {
                "model": _state_dict_cpu(net),
                "best_model": best_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "epochs": int(epochs),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "history": history,
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
                "shuffle_generator_state": generator.get_state(),
            },
            checkpoint_path,
        )
        if epoch == epochs or epoch % 5 == 0:
            _notify(
                progress,
                f"{asset}: epoch {epoch}/{epochs}, train_loss={train_loss:.8f}, "
                f"calibration_loss={val_loss:.8f}, best_epoch={best_epoch}",
            )
    if best_state is None:
        raise RuntimeError(f"no calibration checkpoint was produced for {asset}")
    _atomic_json(history_path, {"asset": asset, "epochs": history})
    net.load_state_dict(best_state)
    net.eval()
    return net


def _predict_neural(net: nn.Module, sequences: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    outputs = np.empty(len(sequences), dtype=np.float32)
    net.to(device)
    net.eval()
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = torch.from_numpy(np.asarray(sequences[start : start + batch_size], dtype=np.float32)).to(device)
            outputs[start : start + len(batch)] = net(batch).detach().cpu().numpy().astype(np.float32)
    return outputs


def _raw_tabular_prediction(specialist: Any, latest: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(np.asarray(latest, dtype=np.float32))
    return np.asarray(specialist.estimator.predict(X[:, specialist.subspace_indices]), dtype=np.float32)


def _gate_raw_probabilities(gatekeeper: CrashGatekeeperModel | None, latest: np.ndarray) -> np.ndarray:
    if gatekeeper is None or not getattr(gatekeeper, "is_fitted", False):
        return np.full(len(latest), 0.0, dtype=np.float32)
    X = np.atleast_2d(np.asarray(latest, dtype=np.float32))
    indices = gatekeeper.subspace_indices if X.shape[1] == 88 else list(range(X.shape[1]))
    probabilities = gatekeeper.clf.predict_proba(X[:, indices])
    classes = list(gatekeeper.clf.classes_)
    if 1 not in classes:
        return np.zeros(len(X), dtype=np.float32)
    return probabilities[:, classes.index(1)].astype(np.float32)


class SpecialistSignals:
    """Loaded 7-asset neural/tabular specialists plus their calibrated crash gate."""

    def __init__(self) -> None:
        raise TypeError("use SpecialistSignals.load(bundle_dir)")

    @classmethod
    def load(cls, bundle_dir: Path, device: str | torch.device = "cpu") -> "SpecialistSignals":
        bundle_dir = Path(bundle_dir)
        marker_path = bundle_dir / "bundle_complete.json"
        config_path = bundle_dir / "bundle_config.json"
        if not marker_path.is_file() or not config_path.is_file():
            raise ValueError(f"specialist bundle is incomplete: {bundle_dir}")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("config_sha256") != _sha256_file(config_path):
            raise ValueError("specialist bundle completion marker does not match its configuration")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self = object.__new__(cls)
        self.bundle_dir = bundle_dir
        self.device = torch.device(device)
        self.irx_fallback = float(config["irx_fallback"])
        self.scaler = FeatureScaler.load(bundle_dir / "scaler.json")
        self.neural_specialists = {}
        self.tabular_specialists = {}
        for asset in ASSETS:
            net = NeuralAssetSpecialist(input_dim=int(config["input_dim"]))
            net.load_state_dict(_torch_load(bundle_dir / f"neural_{asset}.pt", map_location="cpu"))
            net.to(self.device).eval()
            self.neural_specialists[asset] = net
        with (bundle_dir / "tabular_specialists.pkl").open("rb") as stream:
            self.tabular_specialists = pickle.load(stream)
        gate_path = bundle_dir / "crash_gatekeeper.pkl"
        if gate_path.is_file():
            with gate_path.open("rb") as stream:
                self.gatekeeper = pickle.load(stream)
        else:
            self.gatekeeper = None
        self.neural_calibration = config["neural_calibration"]
        self.tabular_calibration = config["tabular_calibration"]
        self.gate_calibration = config["gate_calibration"]
        self.input_dim = int(config["input_dim"])
        self.seq_len = int(config["seq_len"])
        return self

    def _observations_from_contexts(
        self,
        sequences: np.ndarray,
        latest_raw: np.ndarray,
        raw_rows: list[pd.Series],
    ) -> np.ndarray:
        count = len(sequences)
        if count == 0:
            return np.empty((0, SIGNAL_DIM), dtype=np.float32)
        flattened = sequences.reshape(-1, sequences.shape[-1])
        feature_frame = pd.DataFrame(flattened, columns=self.scaler.feature_names)
        scaled_sequences = self.scaler.transform(feature_frame).reshape(count, SEQ_LEN, self.input_dim)
        latest_scaled = scaled_sequences[:, -1, :]
        latest_raw = _sanitize(latest_raw)

        neural_raw = np.empty((count, len(ASSETS)), dtype=np.float32)
        tabular_raw = np.empty_like(neural_raw)
        for asset_idx, asset in enumerate(ASSETS):
            neural_raw[:, asset_idx] = _predict_neural(
                self.neural_specialists[asset], scaled_sequences, self.device
            )
            tabular_raw[:, asset_idx] = _raw_tabular_prediction(
                self.tabular_specialists[asset], latest_scaled
            )

        neural_calibrated = np.empty_like(neural_raw)
        tabular_calibrated = np.empty_like(tabular_raw)
        for asset_idx, asset in enumerate(ASSETS):
            ncal = self.neural_calibration[asset]
            tcal = self.tabular_calibration[asset]
            neural_calibrated[:, asset_idx] = ncal["slope"] * neural_raw[:, asset_idx] + ncal["intercept"]
            tabular_calibrated[:, asset_idx] = tcal["slope"] * tabular_raw[:, asset_idx] + tcal["intercept"]

        score_values = np.empty((count, len(ASSETS)), dtype=np.float32)
        for row in range(count):
            neural_z = _cross_sectional_zscore(neural_calibrated[row])
            tabular_z = _cross_sectional_zscore(tabular_calibrated[row])
            score_values[row] = _cross_sectional_zscore(0.5 * neural_z + 0.5 * tabular_z)

        raw_gate = _gate_raw_probabilities(self.gatekeeper, latest_scaled)
        gate = self.gate_calibration
        if gate["kind"] == "platt":
            crash_probability = _sigmoid(gate["slope"] * _logit(raw_gate) + gate["intercept"])
        else:
            crash_probability = np.full(count, float(gate["constant"]), dtype=np.float64)

        market = np.zeros((count, 27), dtype=np.float32)
        for row_idx, raw in enumerate(raw_rows):
            for asset_idx, asset in enumerate(ASSETS):
                market[row_idx, asset_idx] = float(raw[f"{asset}_ret21"])
                market[row_idx, 7 + asset_idx] = float(raw[f"{asset}_ret63"])
                market[row_idx, 14 + asset_idx] = float(raw[f"{asset}_vol21"])
            market[row_idx, 21] = float(raw["VIX_level"])
            market[row_idx, 22] = float(raw["VIX_change21"])
            market[row_idx, 23] = float(raw["VIX_zscore_60"])
            market[row_idx, 24] = float(raw["IRX_level"])
            market[row_idx, 25] = float(raw["IRX_change21"])
            market[row_idx, 26] = float(raw["IRX_change60"])
        output = np.column_stack((score_values, crash_probability, market)).astype(np.float32)
        if output.shape != (count, SIGNAL_DIM):
            raise RuntimeError(f"specialist observations have unexpected shape {output.shape}")
        return _sanitize(output)

    def observation(self, history: list[dict] | pd.DataFrame) -> np.ndarray:
        """Return the 35 float32 signals for a trailing 252-row market history."""
        frame = _normalize_market_frame(pd.DataFrame(history) if not isinstance(history, pd.DataFrame) else history)
        if len(frame) < HISTORY_LEN:
            raise ValueError(f"specialist inference requires {HISTORY_LEN} market rows")
        sequence, latest, raw = _history_features(frame.tail(HISTORY_LEN), self.irx_fallback)
        result = self._observations_from_contexts(
            sequence[None, :, :], latest[None, :], [raw]
        )[0]
        if result.shape != (SIGNAL_DIM,) or not np.isfinite(result).all():
            raise RuntimeError("specialist observation is not a finite 35-element vector")
        return result.astype(np.float32, copy=False)

    def observations(self, df: pd.DataFrame, indices: Iterable[int]) -> np.ndarray:
        """Batch the same rolling-window inference used by :meth:`observation`."""
        frame = _normalize_market_frame(df)
        selected = np.asarray(list(indices), dtype=int)
        if (selected < 0).any() or (selected >= len(frame)).any():
            raise IndexError("specialist observation index is out of range")
        result = np.full((len(selected), SIGNAL_DIM), np.nan, dtype=np.float32)
        supported = [(position, int(index)) for position, index in enumerate(selected) if index >= HISTORY_LEN - 1]
        if not supported:
            return result
        full_features = compute_raw_features(frame, train_irx_median=self.irx_fallback)
        seqs: list[np.ndarray] = []
        latest: list[np.ndarray] = []
        raw_rows: list[pd.Series] = []
        for _, index in supported:
            if index >= len(frame):
                raise IndexError(f"market index {index} is out of range")
            seq, feat, raw = _context_from_full_frame(frame, index, self.irx_fallback, full_features)
            seqs.append(seq)
            latest.append(feat)
            raw_rows.append(raw)
        batch = self._observations_from_contexts(
            np.stack(seqs), np.stack(latest), raw_rows
        )
        for (position, _), values in zip(supported, batch):
            result[position] = values
        return result


def fit_specialists(
    df: pd.DataFrame,
    fit_end_year: int,
    calibration_year: int,
    output_dir: Path,
    device: str | torch.device = "cpu",
    epochs: int = 30,
    deadline: float | None = None,
    progress: Progress = None,
) -> Path:
    """Fit the seven asset specialists and their past-year crash calibration.

    Training labels whose 21-day horizon crosses the fit-year boundary are
    purged. Calibration uses only ``calibration_year`` and similarly removes
    its last 21 label dates before fitting either return or crash calibration.
    """
    fit_end_year, calibration_year = int(fit_end_year), int(calibration_year)
    if calibration_year != fit_end_year + 1:
        raise ValueError("calibration_year must be the year immediately after fit_end_year")
    if int(epochs) < 1:
        raise ValueError("epochs must be positive")
    frame = _normalize_market_frame(df, enforce_public_cutoff=True)
    if len(frame) < HISTORY_LEN + LABEL_HORIZON:
        raise ValueError("market data is too short for 252-row contexts and purged labels")
    if not (frame["date"].dt.year <= fit_end_year).any():
        raise ValueError("fit prefix contains no observations")
    request = {
        "fit_end_year": fit_end_year,
        "calibration_year": calibration_year,
        "epochs": int(epochs),
        "seq_len": SEQ_LEN,
        "history_len": HISTORY_LEN,
        "label_horizon": LABEL_HORIZON,
        "training_protocol": 2,
        "frame_sha256": _frame_fingerprint(frame),
    }
    request_hash = hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    complete_path = bundle_dir / "bundle_complete.json"
    config_path = bundle_dir / "bundle_config.json"
    request_path = bundle_dir / "fit_request.json"
    if complete_path.is_file() and config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        marker = json.loads(complete_path.read_text(encoding="utf-8"))
        if config.get("request_sha256") == request_hash and marker.get("config_sha256") == _sha256_file(config_path):
            return bundle_dir
        raise FileExistsError(f"completed specialist bundle already exists with different training data: {bundle_dir}")
    if request_path.exists():
        existing = json.loads(request_path.read_text(encoding="utf-8"))
        if existing.get("request_sha256") != request_hash:
            raise FileExistsError(f"incomplete specialist bundle belongs to a different training request: {bundle_dir}")
    else:
        _atomic_json(request_path, {"request": request, "request_sha256": request_hash})

    _check_deadline(deadline)
    irx_fallback = _fit_irx_fallback(frame, fit_end_year)
    raw_features = compute_raw_features(frame, train_irx_median=irx_fallback)
    targets = compute_targets(frame, horizon=LABEL_HORIZON)
    fit_all = _prefix_indices(frame, fit_end_year)
    cal_all = _year_indices(frame, calibration_year)
    fit_indices = fit_all[(fit_all >= HISTORY_LEN - 1)]
    cal_indices = cal_all[(cal_all >= HISTORY_LEN - 1)]
    target_columns = [f"{asset}_target" for asset in ASSETS]
    fit_y_all = targets.iloc[fit_indices][target_columns].to_numpy(dtype=np.float32)
    fit_crash_all = targets.iloc[fit_indices]["crash_target"].to_numpy(dtype=np.float32)
    fit_valid = np.isfinite(fit_y_all).all(axis=1) & np.isfinite(fit_crash_all)
    fit_indices, fit_y, fit_crash = fit_indices[fit_valid], fit_y_all[fit_valid], fit_crash_all[fit_valid]
    cal_y_all = targets.iloc[cal_indices][target_columns].to_numpy(dtype=np.float32)
    cal_crash_all = targets.iloc[cal_indices]["crash_target"].to_numpy(dtype=np.float32)
    cal_valid = np.isfinite(cal_y_all).all(axis=1) & np.isfinite(cal_crash_all)
    cal_indices, cal_y, cal_crash = cal_indices[cal_valid], cal_y_all[cal_valid], cal_crash_all[cal_valid]
    if len(fit_indices) < 2:
        raise ValueError("fit prefix has fewer than two supported samples after label purging")
    if len(cal_indices) < 2:
        raise ValueError("calibration year has fewer than two supported samples after label purging")

    fit_sequences_raw, _, fit_endpoints = _materialize_contexts(
        frame, fit_indices, irx_fallback, raw_features, deadline, progress, "fit windows"
    )
    cal_sequences_raw, _, cal_endpoints = _materialize_contexts(
        frame, cal_indices, irx_fallback, raw_features, deadline, progress, "calibration windows"
    )
    scaler = FeatureScaler().fit(fit_endpoints)
    X_train = scaler.transform(
        pd.DataFrame(fit_sequences_raw.reshape(-1, 88), columns=scaler.feature_names)
    ).reshape(len(fit_sequences_raw), SEQ_LEN, 88)
    X_cal = scaler.transform(
        pd.DataFrame(cal_sequences_raw.reshape(-1, 88), columns=scaler.feature_names)
    ).reshape(len(cal_sequences_raw), SEQ_LEN, 88)
    latest_train = X_train[:, -1, :]
    latest_cal = X_cal[:, -1, :]
    target_crash_train = fit_crash.astype(np.int64)
    target_crash_cal = cal_crash.astype(np.int64)
    torch_device = torch.device(device)

    neural_calibration: dict[str, dict[str, float]] = {}
    tabular_calibration: dict[str, dict[str, float]] = {}
    tabular_specialists: dict[str, Any] = {}
    neural_dir = bundle_dir / ".training"
    neural_dir.mkdir(parents=True, exist_ok=True)
    for asset_index, asset in enumerate(ASSETS):
        _check_deadline(deadline)
        _notify(progress, f"fit through {fit_end_year}: training {asset} specialist")
        neural_path = bundle_dir / f"neural_{asset}.pt"
        checkpoint_path = neural_dir / f"neural_{asset}.checkpoint.pt"
        if neural_path.exists():
            net = NeuralAssetSpecialist(input_dim=88)
            net.load_state_dict(_torch_load(neural_path, map_location="cpu"))
            net.to(torch_device).eval()
        else:
            torch.manual_seed(1771 + asset_index + fit_end_year * 11)
            net = NeuralAssetSpecialist(input_dim=88)
            net = _train_neural_specialist(
                net,
                X_train,
                fit_y[:, asset_index],
                X_cal,
                cal_y[:, asset_index],
                torch_device,
                int(epochs),
                checkpoint_path,
                bundle_dir / "training_history" / f"{asset}.json",
                asset,
                6017 + asset_index * 101 + fit_end_year * 13,
                deadline,
                progress,
            )
            _atomic_torch_save(_state_dict_cpu(net), neural_path)
        neural_cal_path = bundle_dir / ".training" / f"neural_calibration_{asset}.json"
        if neural_cal_path.exists():
            neural_calibration[asset] = json.loads(neural_cal_path.read_text(encoding="utf-8"))
        else:
            cal_pred = _predict_neural(net, X_cal, torch_device)
            neural_calibration[asset] = _linear_calibration(cal_pred, cal_y[:, asset_index])
            _atomic_json(neural_cal_path, neural_calibration[asset])

        tab_path = bundle_dir / ".training" / f"tabular_{asset}.pkl"
        if tab_path.exists():
            with tab_path.open("rb") as stream:
                specialist = pickle.load(stream)
        else:
            specialist = build_domain_specialist(asset, input_dim=88).fit(latest_train, fit_y[:, asset_index])
            temp_tab = tab_path.with_name(tab_path.name + ".tmp")
            with temp_tab.open("wb") as stream:
                pickle.dump(specialist, stream, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temp_tab, tab_path)
        tabular_specialists[asset] = specialist
        tab_cal_path = bundle_dir / ".training" / f"tabular_calibration_{asset}.json"
        if tab_cal_path.exists():
            tabular_calibration[asset] = json.loads(tab_cal_path.read_text(encoding="utf-8"))
        else:
            tab_pred = _raw_tabular_prediction(specialist, latest_cal)
            tabular_calibration[asset] = _linear_calibration(tab_pred, cal_y[:, asset_index])
            _atomic_json(tab_cal_path, tabular_calibration[asset])

    _check_deadline(deadline)
    gatekeeper: CrashGatekeeperModel | None = None
    gate_model_path = bundle_dir / ".training" / "crash_gatekeeper.pkl"
    if gate_model_path.exists():
        with gate_model_path.open("rb") as stream:
            gatekeeper = pickle.load(stream)
    elif len(np.unique(target_crash_train)) > 1:
        gatekeeper = CrashGatekeeperModel(input_dim=88).fit(latest_train, target_crash_train)
        temp_gate = gate_model_path.with_name(gate_model_path.name + ".tmp")
        with temp_gate.open("wb") as stream:
            pickle.dump(gatekeeper, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temp_gate, gate_model_path)
    raw_cal_gate = _gate_raw_probabilities(gatekeeper, latest_cal)
    if len(np.unique(target_crash_cal)) > 1:
        platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=42)
        platt.fit(_logit(raw_cal_gate).reshape(-1, 1), target_crash_cal)
        gate_calibration = {
            "kind": "platt",
            "slope": float(platt.coef_[0, 0]),
            "intercept": float(platt.intercept_[0]),
        }
    else:
        gate_calibration = {
            "kind": "constant",
            "constant": float(np.mean(target_crash_cal)) if len(target_crash_cal) else float(np.mean(target_crash_train)),
        }

    _check_deadline(deadline)
    scaler.save(bundle_dir / "scaler.json")
    with (bundle_dir / "tabular_specialists.pkl.tmp").open("wb") as stream:
        pickle.dump(tabular_specialists, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(bundle_dir / "tabular_specialists.pkl.tmp", bundle_dir / "tabular_specialists.pkl")
    if gatekeeper is not None:
        with (bundle_dir / "crash_gatekeeper.pkl.tmp").open("wb") as stream:
            pickle.dump(gatekeeper, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(bundle_dir / "crash_gatekeeper.pkl.tmp", bundle_dir / "crash_gatekeeper.pkl")
    else:
        (bundle_dir / "crash_gatekeeper.pkl").unlink(missing_ok=True)

    config = {
        **request,
        "request_sha256": request_hash,
        "input_dim": 88,
        "seq_len": SEQ_LEN,
        "irx_fallback": irx_fallback,
        "assets": ASSETS,
        "neural_calibration": neural_calibration,
        "tabular_calibration": tabular_calibration,
        "gate_calibration": gate_calibration,
        "training_history_dir": "training_history",
    }
    _atomic_json(config_path, config)
    _atomic_json(complete_path, {"config_sha256": _sha256_file(config_path), "status": "complete"})
    _notify(progress, f"specialist bundle complete: fit through {fit_end_year}, calibrated on {calibration_year}")
    return bundle_dir


def _cache_config(
    data_sha256: str,
    is_released_data: bool,
    released_sha256: str | None,
    epochs: int,
) -> dict[str, Any]:
    return {
        "version": _CACHE_VERSION,
        "training_protocol": 2,
        "data_sha256": data_sha256,
        "is_released_data": bool(is_released_data),
        "released_data_sha256": released_sha256,
        "epochs": int(epochs),
        "history_len": HISTORY_LEN,
        "seq_len": SEQ_LEN,
        "label_horizon": LABEL_HORIZON,
        "fold_blocks": [list(block) for block in _FOLD_BLOCKS],
        "final_fit_end_year": 2016,
        "final_calibration_year": 2017,
    }


def _load_training_cache(cache_path: Path, metadata_path: Path, expected: dict[str, Any]) -> dict[str, Any] | None:
    if not cache_path.is_file() or not metadata_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("config") != expected or metadata.get("status") != "complete":
            return None
        with np.load(cache_path, allow_pickle=False) as cached:
            output = {key: cached[key].copy() for key in ("observations", "prices", "dates")}
        output.update(metadata["result_meta"])
        return output
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def prepare_training_data(
    data_path: Path,
    run_dir: Path,
    device: str | torch.device = "cuda",
    deadline: float | None = None,
    epochs: int = 30,
    progress: Progress = None,
) -> dict[str, Any]:
    """Create purged OOF specialist signals and final 2018–2023 signals.

    The five OOF blocks each use a fit prefix ending two years before the block
    and calibrate only on the intervening year. The returned full-length signal
    array is NaN before the first supported 252-row history.
    """
    data_path = Path(data_path).resolve()
    run_dir = Path(run_dir).resolve()
    actual_sha256 = _sha256_file(data_path)
    is_released, released_sha256 = _released_data_identity(data_path, actual_sha256)
    frame = _normalize_market_frame(pd.read_csv(data_path), enforce_public_cutoff=True)
    years = frame["date"].dt.year.to_numpy()
    for year in (2008, 2017, 2018, 2020, 2021, 2023):
        if not np.any(years == year):
            raise ValueError(f"market data does not contain the required {year} split")

    root = run_dir / "signals"
    root.mkdir(parents=True, exist_ok=True)
    cache_config = _cache_config(actual_sha256, is_released, released_sha256, int(epochs))
    cache_key = hashlib.sha256(json.dumps(cache_config, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    cache_path = root / f"training_data_{cache_key}.npz"
    metadata_path = root / f"training_data_{cache_key}.json"
    cached = _load_training_cache(cache_path, metadata_path, cache_config)
    if cached is not None and not (
        Path(cached["signals_dir"]).is_dir()
        and (Path(cached["signals_dir"]) / "bundle_complete.json").is_file()
    ):
        # A completed data cache without its final bundle is not a usable resume.
        cached = None
    if cached is not None:
        _notify(progress, "loaded completed specialist signal cache")
        return cached

    _check_deadline(deadline)
    observations = np.full((len(frame), SIGNAL_DIM), np.nan, dtype=np.float32)
    prices = frame[ASSETS].to_numpy(dtype=np.float32)
    dates = frame["date"].dt.strftime("%Y-%m-%d").to_numpy(dtype="U10")
    for start_year, end_year in _FOLD_BLOCKS:
        _check_deadline(deadline)
        fit_end_year = start_year - 2
        calibration_year = start_year - 1
        fold_dir = root / f"fold_{start_year}_{end_year}_{cache_key}"
        fold_indices = np.flatnonzero((years >= start_year) & (years <= end_year))
        fold_indices = fold_indices[fold_indices >= HISTORY_LEN - 1]
        fold_cache = root / f"fold_signals_{start_year}_{end_year}_{cache_key}.npz"
        if fold_cache.is_file():
            with np.load(fold_cache, allow_pickle=False) as fold_data:
                cached_indices = fold_data["indices"]
                cached_signals = fold_data["signals"]
            if (
                np.array_equal(cached_indices, fold_indices)
                and cached_signals.shape == (len(fold_indices), SIGNAL_DIM)
                and np.isfinite(cached_signals).all()
            ):
                observations[fold_indices] = cached_signals
                continue
        _notify(progress, f"walk-forward signals {start_year}–{end_year}: fit through {fit_end_year}, calibrate {calibration_year}")
        fit_specialists(
            frame,
            fit_end_year=fit_end_year,
            calibration_year=calibration_year,
            output_dir=fold_dir,
            device=device,
            epochs=epochs,
            deadline=deadline,
            progress=progress,
        )
        predictor = SpecialistSignals.load(fold_dir, device=device)
        fold_signals = predictor.observations(frame, fold_indices)
        if fold_signals.shape != (len(fold_indices), SIGNAL_DIM) or not np.isfinite(fold_signals).all():
            raise RuntimeError(f"walk-forward signals for {start_year}–{end_year} are invalid")
        observations[fold_indices] = fold_signals
        _save_npz_atomic(fold_cache, indices=fold_indices, signals=fold_signals)

    final_dir = root / f"final_bundle_{cache_key}"
    fit_specialists(
        frame,
        fit_end_year=2016,
        calibration_year=2017,
        output_dir=final_dir,
        device=device,
        epochs=epochs,
        deadline=deadline,
        progress=progress,
    )
    final_predictor = SpecialistSignals.load(final_dir, device=device)
    final_indices = np.flatnonzero(years >= 2018)
    final_indices = final_indices[final_indices >= HISTORY_LEN - 1]
    final_signals = final_predictor.observations(frame, final_indices)
    if not np.isfinite(final_signals).all():
        raise RuntimeError("final 2018–2023 specialist signals contain non-finite values")
    observations[final_indices] = final_signals

    train_indices = np.flatnonzero((years >= 2008) & (years <= 2017))
    val_indices = np.flatnonzero((years >= 2018) & (years <= 2020))
    test_indices = np.flatnonzero((years >= 2021) & (years <= 2023))
    split_values = {
        "train_start_idx": int(train_indices[0]),
        "train_end_idx": int(train_indices[-1]),
        "val_start_idx": int(val_indices[0]),
        "val_end_idx": int(val_indices[-1]),
        "test_start_idx": int(test_indices[0]),
        "test_end_idx": int(test_indices[-1]),
        "signals_dir": str(final_dir),
        "source_sha256": actual_sha256,
        "released_data_sha256": released_sha256,
    }
    _save_npz_atomic(cache_path, observations=observations, prices=prices, dates=dates)
    _atomic_json(metadata_path, {"config": cache_config, "result_meta": split_values, "status": "complete"})
    return {
        "observations": observations,
        "prices": prices,
        "dates": dates,
        **split_values,
    }
