"""Research-only inference composition for the improved frozen RL actor.

This module does not register a release or expose a service route.  It combines
the existing professor-validated 252-row request contract, the frozen improved
signals/actor artifacts, and (for hybrid actors) an explicitly injected frozen
Stage7 provider.  The wrapper returns allocations plus provenance and scope
limitations so the actor is not mistaken for a complete production stack.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.rl.common import ASSET_ORDER
from src.rl.cash_sleeve import cash_to_shy_anchor
from src.rl.residual_activation import residual_is_active, validate_residual_activation
from src.rl.improvement import (
    FEATURE_DIM,
    HYBRID_INPUT_DIM,
    augment_observation,
    load_frozen_improved_actor,
    zero_cash_anchor,
)


Stage7Provider = Callable[[list[dict[str, Any]]], Sequence[float] | Mapping[str, float]]
DEFAULT_ANCHOR_TRANSFORM = "renormalize_noncash_v1"
CASH_TO_SHY_ANCHOR_TRANSFORM = "cash_to_shy_v1"
SUPPORTED_ANCHOR_TRANSFORMS = {
    DEFAULT_ANCHOR_TRANSFORM,
    CASH_TO_SHY_ANCHOR_TRANSFORM,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_rows(history: Any) -> tuple[list[dict[str, Any]], str]:
    """Validate exactly 252 rows through the professor's shared Pydantic model."""
    # Imported lazily: this module can still be imported in environments where
    # optional API dependencies are not installed.
    from starter.server_template import PredictionRequest

    request_payload: Mapping[str, Any] | None = None
    if hasattr(history, "model_dump"):
        request_payload = history.model_dump(mode="json")
        raw_rows = request_payload.get("history")
    elif isinstance(history, Mapping):
        if "history" not in history:
            raise ValueError("request mapping must contain a history field")
        request_payload = history
        raw_rows = history["history"]
    elif isinstance(history, pd.DataFrame):
        raw_rows = history.to_dict(orient="records")
    else:
        raw_rows = history

    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)):
        raise ValueError("history must be a sequence of exactly 252 market rows")
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        if hasattr(row, "model_dump"):
            row = row.model_dump(mode="json")
        if not isinstance(row, Mapping):
            raise ValueError("every history row must be a market-row object")
        # DataFrame/numpy scalar values are converted to plain JSON primitives;
        # the reusable request model remains the authority for field validity.
        converted: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, np.generic):
                value = value.item()
            if not isinstance(value, (dict, list, tuple)) and pd.isna(value):
                value = None
            if key in ("date", "Date") and hasattr(value, "isoformat"):
                value = value.date().isoformat() if isinstance(value, pd.Timestamp) else value.isoformat()
            converted[str(key)] = value
        if "Date" in converted and "date" not in converted:
            converted["date"] = converted.pop("Date")
        rows.append(converted)

    if len(rows) != 252:
        raise ValueError("history must contain exactly 252 market rows")
    final_date = rows[-1].get("date")
    if not isinstance(final_date, str):
        raise ValueError("the final market row must include its canonical ISO date")
    if request_payload is None:
        request_payload = {"as_of_date": final_date, "history": rows}
    elif "as_of_date" not in request_payload:
        request_payload = {**request_payload, "as_of_date": final_date}
    validated = PredictionRequest.model_validate(request_payload)
    normalized_rows = [row.model_dump(mode="json") for row in validated.history]
    return normalized_rows, validated.as_of_date.isoformat()


def _weights_vector(value: Sequence[float] | Mapping[str, float], label: str) -> np.ndarray:
    if isinstance(value, Mapping):
        missing = [asset for asset in ASSET_ORDER if asset not in value]
        if missing:
            raise ValueError(f"{label} mapping is missing canonical assets: {', '.join(missing)}")
        value = [value[asset] for asset in ASSET_ORDER]
    weights = np.asarray(value, dtype=np.float64)
    if weights.shape != (len(ASSET_ORDER),) or not np.isfinite(weights).all():
        raise ValueError(f"{label} must contain eight finite weights")
    if np.any(weights < 0.0) or np.any(weights > 1.0) or abs(float(weights.sum()) - 1.0) > 1e-6:
        raise ValueError(f"{label} must be a normalized long-only allocation")
    return weights


def _bundle_identity(directory: Path, role: str) -> dict[str, Any]:
    result: dict[str, Any] = {"role": role, "directory": str(directory.resolve())}
    if role == "improved_actor":
        metadata_path = directory / "improved_policy.json"
        actor_path = directory / "improved_actor.pt"
        if not metadata_path.is_file() or not actor_path.is_file():
            raise FileNotFoundError("actor bundle is missing improved_policy.json or improved_actor.pt")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("actor_sha256") and metadata["actor_sha256"] != _sha256(actor_path):
            raise ValueError("actor bundle checksum does not match improved_policy.json")
        result.update({
            "metadata_sha256": _sha256(metadata_path),
            "actor_sha256": _sha256(actor_path),
            "model_kind": metadata.get("model_kind"),
            "input_dim": metadata.get("input_dim"),
            "action_mode": metadata.get("action_mode"),
            "cash_cap": metadata.get("cash_cap"),
            "anchor_transform": metadata.get("anchor_transform", DEFAULT_ANCHOR_TRANSFORM),
            "cash_sleeve_variant": metadata.get("cash_sleeve_variant"),
        })
    else:
        config_path = directory / "bundle_config.json"
        marker_path = directory / "bundle_complete.json"
        if not config_path.is_file() or not marker_path.is_file():
            raise FileNotFoundError("signals bundle is missing its config or completion marker")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        config_sha = _sha256(config_path)
        if marker.get("config_sha256") != config_sha:
            raise ValueError("signals completion marker does not match bundle_config.json")
        result.update({
            "config_sha256": config_sha,
            "completion_marker_sha256": _sha256(marker_path),
            "file_sha256": {
                str(path.relative_to(directory)): _sha256(path)
                for path in sorted(directory.rglob("*"))
                if path.is_file() and not path.is_symlink()
            },
        })
    return result


class ImprovedResearchInference:
    """Compose frozen signals and actor artifacts for offline research inference.

    Hybrid (63-input) policies require a callable frozen Stage7 provider and a
    nonempty identity mapping.  There is deliberately no substitute anchor.
    Pure (55-input) policies do not call or depend on that provider.
    """

    def __init__(
        self,
        actor_bundle: str | Path,
        signals_bundle: str | Path,
        *,
        stage7_provider: Stage7Provider | None = None,
        stage7_provider_identity: Mapping[str, Any] | None = None,
        frozen_actor: Any | None = None,
        signals: Any | None = None,
    ) -> None:
        self.actor_bundle = Path(actor_bundle).expanduser().resolve()
        self.signals_bundle = Path(signals_bundle).expanduser().resolve()
        self.actor = frozen_actor if frozen_actor is not None else load_frozen_improved_actor(self.actor_bundle)
        actor_injected = frozen_actor is not None
        if signals is None:
            from src.rl.improvement_signals import ImprovedSpecialistSignals
            signals = ImprovedSpecialistSignals.load(self.signals_bundle, device="cpu")
            signals_injected = False
        else:
            signals_injected = True
        self.signals = signals
        self.actor_injected = actor_injected
        self.signals_injected = signals_injected
        self.stage7_provider = stage7_provider
        self.stage7_provider_identity = dict(stage7_provider_identity or {})

        metadata = getattr(self.actor, "metadata", None)
        if not isinstance(metadata, Mapping):
            raise ValueError("frozen actor must expose its verified metadata")
        self.metadata = dict(metadata)
        self.anchor_transform = self.metadata.get("anchor_transform", DEFAULT_ANCHOR_TRANSFORM)
        if (not isinstance(self.anchor_transform, str)
                or self.anchor_transform not in SUPPORTED_ANCHOR_TRANSFORMS):
            raise ValueError(f"unsupported actor anchor_transform: {self.anchor_transform!r}")
        self.input_dim = int(getattr(self.actor, "input_dim", self.metadata.get("input_dim", -1)))
        if self.input_dim not in (FEATURE_DIM, HYBRID_INPUT_DIM):
            raise ValueError("improved actor input_dim must be 55 (pure) or 63 (hybrid)")
        if self.anchor_transform == CASH_TO_SHY_ANCHOR_TRANSFORM and self.input_dim != HYBRID_INPUT_DIM:
            raise ValueError("cash_to_shy_v1 requires a 63-input hybrid actor")
        cash_cap = float(self.metadata.get("cash_cap", np.nan))
        if not np.isfinite(cash_cap) or cash_cap not in (0.0, 0.10):
            raise ValueError("actor metadata cash_cap must be exactly 0 or 0.10")
        self.cash_cap = cash_cap
        expected_mode = "direct_softmax" if self.input_dim == FEATURE_DIM else "bounded_residual"
        if self.metadata.get("action_mode") != expected_mode:
            raise ValueError("actor input dimension and action mode are incompatible")
        self.residual_activation = validate_residual_activation(
            self.metadata.get("residual_activation"),
            parent_policy_metadata=self.metadata,
            input_dim=self.input_dim,
            anchor_transform=self.anchor_transform,
            action_mode=str(self.metadata.get("action_mode")),
        )
        if self.input_dim == HYBRID_INPUT_DIM:
            if not callable(self.stage7_provider):
                raise ValueError("hybrid actor requires an injected frozen Stage7 provider")
            if not self.stage7_provider_identity:
                raise ValueError("hybrid Stage7 provider requires an explicit identity mapping")

        self.actor_identity = _bundle_identity(self.actor_bundle, "improved_actor")
        self.signals_identity = _bundle_identity(self.signals_bundle, "improved_signals")

    def predict(self, history: Any) -> dict[str, Any]:
        """Return canonical portfolio weights and research provenance."""
        rows, as_of_date = _json_rows(history)
        frame = pd.DataFrame(rows)
        base = np.asarray(self.signals.observation(rows), dtype=np.float32)
        if base.shape != (35,) or not np.isfinite(base).all():
            raise ValueError("improved SpecialistSignals must return 35 finite values")
        observation55 = augment_observation(frame, base)

        anchor = None
        provider_identity: Mapping[str, Any] | None = None
        residual_active = True
        if self.input_dim == HYBRID_INPUT_DIM:
            # Any provider failure propagates.  No cash, momentum, or generic
            # fallback is silently substituted for the required frozen Stage7.
            stage7_weights = _weights_vector(self.stage7_provider(rows), "frozen Stage7 weights")
            if self.anchor_transform == CASH_TO_SHY_ANCHOR_TRANSFORM:
                anchor = cash_to_shy_anchor(stage7_weights)
            else:
                # Missing metadata and the explicit legacy value preserve the
                # original inference behavior byte-for-byte at this boundary.
                anchor = zero_cash_anchor(stage7_weights, frame)
            provider_identity = self.stage7_provider_identity
        if self.residual_activation.get("kind") != "always":
            residual_active = residual_is_active(self.residual_activation, rows[-1].get("VIX"))
        if residual_active:
            raw_weights = self.actor.allocate(observation55, anchor)
        elif anchor is not None:
            # The VIX gate deactivates only the learned residual. Keep the
            # zero-cash transformed Stage7 anchor as the complete allocation.
            raw_weights = np.concatenate((anchor, np.asarray([0.0], dtype=np.float64)))
        else:  # Guard against an invalid future call path despite init checks.
            raise ValueError("residual gate requires a hybrid allocation anchor")
        weights = _weights_vector(raw_weights, "improved actor weights")
        if weights[-1] > self.cash_cap + 1e-10:
            raise ValueError("improved actor output exceeds the metadata cash cap")

        anchor_identity = {
            "mode": (
                "frozen_stage7_cash_to_shy_anchor"
                if anchor is not None and self.anchor_transform == CASH_TO_SHY_ANCHOR_TRANSFORM
                else "frozen_stage7_zero_cash_anchor" if anchor is not None else "none_pure_policy"
            ),
            "actor_anchor_identity": self.metadata.get("anchor_identity"),
            "actor_anchor_file_identities": self.metadata.get("anchor_file_identities", {}),
            "stage7_provider": dict(provider_identity) if provider_identity is not None else None,
            "transform": (
                "cash_to_shy_anchor(frozen Stage7 weights; preserve QQQ/SPY/IWM/IEF/TLT/GLD/SHY and add CASH to SHY)"
                if anchor is not None and self.anchor_transform == CASH_TO_SHY_ANCHOR_TRANSFORM
                else "zero_cash_anchor(frozen Stage7 weights, the same validated 252-row history)"
                if anchor is not None else None
            ),
            "anchor_transform": self.anchor_transform,
        }
        return {
            "as_of_date": as_of_date,
            "weights": {asset: float(weights[index]) for index, asset in enumerate(ASSET_ORDER)},
            "provenance": {
                "research_only": True,
                "service_ready": False,
                "actor": self.actor_identity,
                "signals": self.signals_identity,
                "actor_loaded_from_bundle": not self.actor_injected,
                "signals_loaded_from_bundle": not self.signals_injected,
                "anchor": anchor_identity,
                "cash_cap": self.cash_cap,
                "residual_activation": {
                    "active": residual_active,
                    "metadata": dict(self.residual_activation),
                    **({"reason": "latest_vix_below_threshold"} if not residual_active else {}),
                },
                "feature_dim": FEATURE_DIM,
                "actor_input_dim": self.input_dim,
                "limitations": [
                    "This wrapper adds no API route, registry entry, or release publication.",
                    "The frozen actor expects this wrapper's 55-feature observation construction.",
                    "Hybrid inference depends on the explicitly supplied frozen Stage7 provider and its identity.",
                    "Signals and Stage7 artifacts remain separately managed upstream dependencies.",
                ],
            },
        }

