"""Verified, hot-swappable runtime registry for frozen PPO releases.

The release tree is written by the offline publisher. This module only reads it:
it validates a complete immutable bundle, loads it on CPU, warms it, and then
replaces one active reference. Requests keep that reference for their full
inference so a concurrent publication cannot mix model versions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import re
import threading
from typing import Any, Callable

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)
RL_ASSET_ORDER = ("QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY", "CASH")
OBSERVATION_DIM = 35
_RELEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_JSON_BYTES = 2 * 1024 * 1024


class InvalidRelease(ValueError):
    """A release failed a safe, user-actionable compatibility check."""


def _json_object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidRelease("JSON contains duplicate object keys")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise InvalidRelease("JSON contains a non-finite number")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InvalidRelease("required JSON file is unavailable") from exc
    if len(raw) > _MAX_JSON_BYTES:
        raise InvalidRelease("JSON file exceeds the supported size")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_json_object_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise InvalidRelease("JSON file is invalid") from exc
    if not isinstance(value, dict):
        raise InvalidRelease("JSON file must contain an object")
    return value


def _safe_release_id(value: Any) -> str:
    if not isinstance(value, str) or not _RELEASE_ID_RE.fullmatch(value):
        raise InvalidRelease("release_id is invalid")
    if value in {".", ".."} or ".." in value:
        raise InvalidRelease("release_id is invalid")
    return value


def _safe_relative_path(value: Any) -> PurePosixPath:
    if (
        not isinstance(value, str)
        or not value
        or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", value)
    ):
        raise InvalidRelease("manifest contains an invalid file path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise InvalidRelease("manifest contains an invalid file path")
    if path.as_posix() != value:
        raise InvalidRelease("manifest contains a non-canonical file path")
    return path


def _check_no_symlink_path(root: Path, path: Path) -> None:
    """Reject symlinks in every component beneath root, including the target."""
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise InvalidRelease("release path escapes its bundle") from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        try:
            if cursor.is_symlink():
                raise InvalidRelease("release bundles cannot contain symbolic links")
        except OSError as exc:
            raise InvalidRelease("release path cannot be inspected") from exc


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise InvalidRelease("a declared release file is unavailable") from exc
    return digest.hexdigest()


def _numeric_vector(value: Any, expected: int, label: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidRelease(f"policy {label} must be a numeric vector") from exc
    if vector.shape != (expected,) or not np.isfinite(vector).all():
        raise InvalidRelease(f"policy {label} must contain {expected} finite values")
    return vector


def _validate_policy(bundle: Path, manifest_asset_order: tuple[str, ...]) -> None:
    policy = _read_json(bundle / "policy.json")
    if policy.get("schema_version") != 1:
        raise InvalidRelease("policy schema_version is incompatible")
    mean = _numeric_vector(policy.get("obs_mean"), OBSERVATION_DIM, "obs_mean")
    scale = _numeric_vector(policy.get("obs_scale"), OBSERVATION_DIM, "obs_scale")
    if np.any(scale <= 0):
        raise InvalidRelease("policy obs_scale values must be positive")
    dimension = policy.get("obs_dim", policy.get("observation_dim", OBSERVATION_DIM))
    if dimension != OBSERVATION_DIM:
        raise InvalidRelease("policy observation dimension is incompatible")
    if policy.get("asset_order") != list(manifest_asset_order):
        raise InvalidRelease("policy and manifest asset orders do not match")
    architecture = policy.get("net_arch")
    if architecture not in ([32, 32], (32, 32)):
        raise InvalidRelease("policy network architecture is incompatible")
    if policy.get("activation") != "tanh":
        raise InvalidRelease("policy activation is incompatible")
    action_clip = policy.get("action_clip")
    if action_clip != [-8, 8]:
        raise InvalidRelease("policy action clipping is incompatible")
    # Keep references alive until all shape/value checks have completed.
    del mean, scale


def _manifest_file_list(bundle: Path, manifest: dict[str, Any]) -> dict[str, str]:
    listed = manifest.get("files")
    if not isinstance(listed, dict) or not listed:
        raise InvalidRelease("manifest files must be a non-empty path-to-SHA256 object")
    normalized: dict[str, str] = {}
    for raw_path, digest in listed.items():
        relative = _safe_relative_path(raw_path)
        if raw_path == "manifest.json":
            raise InvalidRelease("manifest.json cannot hash itself")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise InvalidRelease("manifest contains an invalid SHA256")
        normalized[relative.as_posix()] = digest
        target = bundle.joinpath(*relative.parts)
        _check_no_symlink_path(bundle, target)
        if not target.is_file():
            raise InvalidRelease("a declared release file is missing")
        if _file_sha256(target) != digest:
            raise InvalidRelease("release file checksum does not match the manifest")

    required = {"actor.pt", "policy.json"}
    if not required.issubset(normalized):
        raise InvalidRelease("manifest must include actor.pt and policy.json")
    if not any(path.startswith("signals/") and path != "signals/" for path in normalized):
        raise InvalidRelease("manifest must include SpecialistSignals assets")

    actual: set[str] = set()
    for directory, dirs, filenames in os.walk(bundle, followlinks=False):
        directory_path = Path(directory)
        for dirname in dirs:
            child = directory_path / dirname
            if child.is_symlink():
                raise InvalidRelease("release bundles cannot contain symbolic links")
        for filename in filenames:
            child = directory_path / filename
            if child.is_symlink():
                raise InvalidRelease("release bundles cannot contain symbolic links")
            relative = child.relative_to(bundle).as_posix()
            if relative != "manifest.json":
                if not child.is_file():
                    raise InvalidRelease("release bundle contains a non-regular file")
                actual.add(relative)
    if actual != set(normalized):
        raise InvalidRelease("release bundle has missing or unmanifested files")
    return normalized


def _as_cpu_vector(value: Any, size: int, label: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().to("cpu").numpy()
    try:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise InvalidRelease(f"{label} must be a numeric vector") from exc
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise InvalidRelease(f"{label} must contain {size} finite values")
    return vector


def _checked_weights(value: Any) -> np.ndarray:
    weights = _as_cpu_vector(value, len(RL_ASSET_ORDER), "actor output")
    if np.any(weights < 0) or np.any(weights > 1):
        raise InvalidRelease("actor output is outside [0, 1]")
    if abs(math.fsum(float(item) for item in weights) - 1.0) > 1e-6:
        raise InvalidRelease("actor output does not sum to one")
    return weights


def validate_release_bundle(
    releases_root: str | Path,
    release_id: str,
) -> tuple[Path, dict[str, Any]]:
    """Check the complete on-disk bundle without importing PyTorch modules."""
    release_id = _safe_release_id(release_id)
    root = Path(releases_root).resolve()
    bundle = root / release_id
    _check_no_symlink_path(root, bundle)
    if not bundle.is_dir():
        raise InvalidRelease("release bundle is missing")
    manifest_path = bundle / "manifest.json"
    _check_no_symlink_path(bundle, manifest_path)
    if not manifest_path.is_file():
        raise InvalidRelease("manifest.json is missing")

    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != 1:
        raise InvalidRelease("manifest schema_version is incompatible")
    if manifest.get("release_id") != release_id:
        raise InvalidRelease("manifest release_id does not match latest.json")
    if manifest.get("model_kind") != "ppo":
        raise InvalidRelease("manifest model_kind is incompatible")
    created_at = manifest.get("created_at")
    if not isinstance(created_at, str) or not created_at:
        raise InvalidRelease("manifest created_at is required")
    try:
        datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InvalidRelease("manifest created_at must be ISO 8601") from exc

    order = manifest.get("asset_order", manifest.get("assets"))
    if not isinstance(order, list) or tuple(order) != RL_ASSET_ORDER:
        raise InvalidRelease("manifest asset order is incompatible")
    _manifest_file_list(bundle, manifest)
    _validate_policy(bundle, tuple(order))
    metrics = manifest.get("metrics", {})
    if not isinstance(metrics, dict):
        raise InvalidRelease("manifest metrics must be an object")
    return bundle, manifest


def _released_warmup_history() -> list[dict[str, Any]]:
    """Use a local, already released window to warm the full CPU inference path."""
    data_path = Path(__file__).resolve().parents[2] / "data" / "market_data.csv"
    try:
        frame = pd.read_csv(data_path)
        date_column = "Date" if "Date" in frame.columns else "date"
        frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
        frame = frame.loc[frame[date_column] <= pd.Timestamp("2023-12-29")].tail(252)
    except Exception as exc:
        raise InvalidRelease("released market data is unavailable for CPU warmup") from exc
    if len(frame) != 252:
        raise InvalidRelease("released market data has no complete 252-row warmup window")
    return frame.to_dict(orient="records")


@dataclass(frozen=True)
class ActiveRLRelease:
    release_id: str
    model_kind: str
    updated_at: str
    metrics: dict[str, Any]
    qualification: Any
    actor: Callable[[Any], Any]
    signals: Any
    bundle_sha256: str
    _inference_lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)

    def predict(self, history: list[dict[str, Any]]) -> dict[str, float]:
        # LSTM `.to()` / `.eval()` bookkeeping is shared by requests using this
        # snapshot. Keep it serialized independently of the primary API model.
        with self._inference_lock:
            observation = self.signals.observation(history)
            observation = _as_cpu_vector(observation, OBSERVATION_DIM, "specialist observation")
            weights = _checked_weights(self.actor(observation))
        return {key: float(weights[index]) for index, key in enumerate(RL_ASSET_ORDER)}


def load_verified_release(releases_root: Path, release_id: str) -> ActiveRLRelease:
    """Validate and load one immutable release on CPU, without publishing it."""
    release_id = _safe_release_id(release_id)
    bundle, manifest = validate_release_bundle(releases_root, release_id)
    metrics = manifest.get("metrics", {})
    qualification = manifest.get("qualification")

    # Imports are intentionally delayed until after every serialized bundle file
    # has been checked against the manifest.
    try:
        from src.rl.common import load_actor
        from src.rl.signals import SpecialistSignals
    except (ImportError, AttributeError) as exc:
        raise InvalidRelease("RL inference modules are unavailable") from exc

    try:
        actor = load_actor(bundle)
        signals = SpecialistSignals.load(bundle / "signals", device="cpu")
        warmup_observation = _as_cpu_vector(
            signals.observation(_released_warmup_history()),
            OBSERVATION_DIM,
            "specialist warmup observation",
        )
        _checked_weights(actor(warmup_observation))
    except InvalidRelease:
        raise
    except Exception as exc:
        raise InvalidRelease("release failed CPU loading or warmup") from exc

    manifest_hash = _file_sha256(bundle / "manifest.json")
    return ActiveRLRelease(
        release_id=release_id,
        model_kind="ppo",
        updated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        metrics=dict(metrics),
        qualification=qualification,
        actor=actor,
        signals=signals,
        bundle_sha256=manifest_hash,
    )


class RLModelRegistry:
    """Poll a local release pointer and atomically publish warmed model bundles."""

    def __init__(
        self,
        releases_root: str | Path,
        *,
        poll_seconds: float = 15.0,
        bootstrap_available: Callable[[], bool] | None = None,
        release_loader: Callable[[Path, str], ActiveRLRelease] = load_verified_release,
    ) -> None:
        self.releases_root = Path(releases_root)
        self.poll_seconds = max(0.1, float(poll_seconds))
        self._bootstrap_available = bootstrap_available or (lambda: False)
        self._release_loader = release_loader
        self._state_lock = threading.RLock()
        self._active: ActiveRLRelease | None = None
        self._publication_error: str | None = None
        self._last_failed_pointer: bytes | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def current(self) -> ActiveRLRelease | None:
        """Return one immutable active reference for request-level consistency."""
        with self._state_lock:
            return self._active

    @staticmethod
    def _read_latest(path: Path) -> tuple[bytes, str]:
        if path.is_symlink():
            raise InvalidRelease("latest.json cannot be a symbolic link")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise InvalidRelease("latest.json is unavailable") from exc
        if len(raw) > 16 * 1024:
            raise InvalidRelease("latest.json exceeds the supported size")
        try:
            pointer = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_json_object_no_duplicates,
                parse_constant=_reject_json_constant,
            )
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise InvalidRelease("latest.json is invalid") from exc
        if not isinstance(pointer, dict) or set(pointer) != {"release_id"}:
            raise InvalidRelease("latest.json must contain only release_id")
        return raw, _safe_release_id(pointer["release_id"])

    def reload_once(self) -> bool:
        """Try the current pointer once; a failure leaves the active model intact."""
        latest_path = self.releases_root / "latest.json"
        try:
            pointer_bytes, release_id = self._read_latest(latest_path)
        except InvalidRelease as exc:
            if latest_path.exists() or self.current() is not None:
                self._set_publication_error(str(exc))
            return False

        current = self.current()
        if current is not None and current.release_id == release_id:
            with self._state_lock:
                self._publication_error = None
                self._last_failed_pointer = None
            return False
        with self._state_lock:
            if self._last_failed_pointer == pointer_bytes:
                return False

        try:
            candidate = self._release_loader(self.releases_root, release_id)
            if candidate.release_id != release_id:
                raise InvalidRelease("loader returned a different release_id")
        except Exception as exc:
            safe_error = str(exc) if isinstance(exc, InvalidRelease) else "release failed to load"
            self._set_publication_error(safe_error, failed_pointer=pointer_bytes)
            logger.warning("RL release reload failed; retaining the active version (%s)", safe_error)
            return False

        with self._state_lock:
            # The active object contains the entire actor and signal bundle, so a
            # request that already captured the previous value stays consistent.
            self._active = candidate
            self._publication_error = None
            self._last_failed_pointer = None
        return True

    def _set_publication_error(self, value: str, failed_pointer: bytes | None = None) -> None:
        with self._state_lock:
            self._publication_error = value[:240]
            if failed_pointer is not None:
                self._last_failed_pointer = failed_pointer

    def _watch(self) -> None:
        while not self._stop_event.wait(self.poll_seconds):
            self.reload_once()

    def start(self) -> None:
        """Load an available release synchronously, then begin background watching."""
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
        self.reload_once()
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._watch,
                name="rl-release-watcher",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop and join the watcher during application lifespan shutdown."""
        self._stop_event.set()
        with self._state_lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        with self._state_lock:
            if self._thread is thread:
                self._thread = None

    def _training_status(self) -> dict[str, Any]:
        for filename in ("training-status.json", "status.json"):
            path = self.releases_root / filename
            if not path.is_file() or path.is_symlink():
                continue
            try:
                value = _read_json(path)
            except InvalidRelease:
                continue
            return value
        return {}

    def _publisher_status(self) -> dict[str, Any]:
        path = self.releases_root / "publisher.json"
        if path.is_symlink() or not path.is_file():
            return {}
        try:
            return _read_json(path)
        except InvalidRelease:
            return {}

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            active = self._active
            publication_error = self._publication_error
        sidecar = self._training_status()
        publisher = self._publisher_status()
        try:
            bootstrap = bool(self._bootstrap_available())
        except Exception:
            bootstrap = False

        if active is not None:
            phase = "ready"
            model_kind = active.model_kind
            ready = True
            version = active.release_id
            updated_at = active.updated_at
            metrics = dict(active.metrics)
            # Qualification belongs to the active immutable bundle. A newer
            # training sidecar may describe a candidate that failed loading.
            qualification = active.qualification
        else:
            sidecar_phase = sidecar.get("phase")
            phase = "bootstrap" if bootstrap else (
                sidecar_phase if isinstance(sidecar_phase, str) and sidecar_phase else "waiting"
            )
            sidecar_kind = sidecar.get("model_kind")
            model_kind = "bootstrap" if bootstrap else (
                sidecar_kind if isinstance(sidecar_kind, str) else None
            )
            ready = bootstrap
            version = "bootstrap" if bootstrap else None
            publisher_checked_at = publisher.get("checked_at")
            updated_at = publisher_checked_at if isinstance(publisher_checked_at, str) else None
            sidecar_metrics = sidecar.get("metrics")
            metrics = dict(sidecar_metrics) if isinstance(sidecar_metrics, dict) else {}
            qualification = sidecar.get("qualification")

        if publication_error is None:
            publisher_error = publisher.get("last_publication_error")
            if isinstance(publisher_error, str) and publisher_error:
                publication_error = (
                    publisher_error
                    if publisher_error == "release_pull_failed"
                    else "publisher reported an error"
                )
        if publication_error is None:
            sidecar_error = sidecar.get("publication_error")
            if isinstance(sidecar_error, str) and sidecar_error:
                # Do not expose remote paths, tracebacks, or credentials copied
                # into a training status file through the API status response.
                publication_error = "publisher reported an error"

        return {
            "phase": phase,
            "training_phase": sidecar.get("phase")
            if isinstance(sidecar.get("phase"), str)
            else None,
            "model_kind": model_kind,
            "ready": ready,
            "version": version,
            "updated_at": updated_at,
            "metrics": metrics,
            "qualification": qualification,
            "publication_error": publication_error,
            "training": {
                key: sidecar[key] for key in (
                    "state", "started_at", "elapsed_seconds", "max_hours",
                    "hard_deadline_at", "optimizer_deadline_at", "candidate_index",
                    "candidate_count", "timesteps", "completed_at",
                ) if key in sidecar
            },
        }
