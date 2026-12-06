"""Fail-closed loader for the reviewed research hybrid actor bundle.

This module only loads frozen artifacts. It deliberately does not import the
version-1 release registry, a training module, or Stable-Baselines3.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Callable, Mapping, Sequence


RESEARCH_RELEASE_ID = "rl-hybrid-20261022-d412c28671f6"
RESEARCH_ACTOR_SHA256 = "d412c28671f6677a4331fbee647ef25d90259709159b0ad9be1a398b63628410"
RESEARCH_MODEL_KIND = "improved_hybrid"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$")
_SAFE_METRIC_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_MAX_MANIFEST_BYTES = 1024 * 1024
_REQUIRED_BUNDLE_FILES = {
    "actor/improved_actor.pt",
    "actor/improved_policy.json",
}


class InvalidResearchBundle(ValueError):
    """A private research bundle failed its immutable identity checks."""


def _json_object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidResearchBundle("manifest has duplicate JSON keys")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise InvalidResearchBundle("manifest contains a non-finite number")


def _safe_relative_path(value: Any) -> PurePosixPath:
    if not isinstance(value, str) or not _SAFE_PATH_RE.fullmatch(value):
        raise InvalidResearchBundle("manifest contains an invalid file path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise InvalidResearchBundle("manifest contains an invalid file path")
    if path.as_posix() != value:
        raise InvalidResearchBundle("manifest contains a non-canonical file path")
    return path


def _check_no_symlinks(root: Path, path: Path) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise InvalidResearchBundle("bundle path escapes its root") from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        try:
            if cursor.is_symlink():
                raise InvalidResearchBundle("bundle cannot contain symbolic links")
        except OSError as exc:
            raise InvalidResearchBundle("bundle path cannot be inspected") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise InvalidResearchBundle("a required bundle file is unavailable") from exc
    return digest.hexdigest()


def stage7_artifact_hashes(repository_root: str | Path) -> dict[str, str]:
    """Return identities for every file used by the loaded Stage7 anchor."""
    root = Path(repository_root).resolve()
    scaler_path = root / "artifacts/scaler_params.json"
    ensemble_dir = root / "artifacts/ensemble"
    paths: list[Path] = [scaler_path]
    _check_no_symlinks(root, scaler_path)
    _check_no_symlinks(root, ensemble_dir)
    if not scaler_path.is_file() or not ensemble_dir.is_dir():
        return {}

    for path in sorted(ensemble_dir.rglob("*")):
        if path.is_symlink():
            raise InvalidResearchBundle("Stage7 artifacts cannot contain symbolic links")
        if path.is_file():
            paths.append(path)
    if any(path.is_symlink() for path in paths):
        raise InvalidResearchBundle("Stage7 artifacts cannot contain symbolic links")

    tuned_rules = root / "artifacts/tuned_rule_engine.json"
    _check_no_symlinks(root, tuned_rules)
    if tuned_rules.exists():
        if not tuned_rules.is_file() or tuned_rules.is_symlink():
            raise InvalidResearchBundle("Stage7 rule artifact is invalid")
        paths.append(tuned_rules)

    identities: dict[str, str] = {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        identities[relative] = _sha256(path)
    return identities


def _bundle_inventory(root: Path) -> set[str]:
    inventory: set[str] = set()
    for directory, dirs, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in dirs:
            child = directory_path / name
            if child.is_symlink():
                raise InvalidResearchBundle("bundle cannot contain symbolic links")
        for name in filenames:
            child = directory_path / name
            if child.is_symlink() or not child.is_file():
                raise InvalidResearchBundle("bundle contains an unsupported file")
            relative = child.relative_to(root).as_posix()
            if relative != "manifest.json":
                inventory.add(relative)
    return inventory


def _read_and_verify_manifest(
    root: Path,
    expected_stage7_files: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = root / "manifest.json"
    _check_no_symlinks(root, manifest_path)
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        raise InvalidResearchBundle("manifest is unavailable") from exc
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise InvalidResearchBundle("manifest exceeds the supported size")
    try:
        manifest = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_json_object_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise InvalidResearchBundle("manifest is invalid") from exc
    if not isinstance(manifest, dict):
        raise InvalidResearchBundle("manifest must contain an object")

    required_keys = {
        "schema_version",
        "release_id",
        "actor_sha256",
        "files",
        "stage7_files",
        "experimental",
        "quality_qualified",
    }
    if not required_keys.issubset(manifest) or set(manifest) - required_keys - {"metrics"}:
        raise InvalidResearchBundle("manifest fields are incompatible")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise InvalidResearchBundle("manifest schema_version is incompatible")
    if manifest.get("release_id") != RESEARCH_RELEASE_ID:
        raise InvalidResearchBundle("manifest release_id is incompatible")
    if manifest.get("actor_sha256") != RESEARCH_ACTOR_SHA256:
        raise InvalidResearchBundle("manifest actor identity is incompatible")
    if manifest.get("experimental") is not True or manifest.get("quality_qualified") is not False:
        raise InvalidResearchBundle("manifest qualification fields are incompatible")

    listed = manifest.get("files")
    if not isinstance(listed, dict):
        raise InvalidResearchBundle("manifest files must map paths to SHA256 values")
    normalized_files: dict[str, str] = {}
    for raw_path, digest in listed.items():
        relative = _safe_relative_path(raw_path).as_posix()
        if relative == "manifest.json" or not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise InvalidResearchBundle("manifest contains an invalid file identity")
        target = root / relative
        _check_no_symlinks(root, target)
        if not target.is_file() or _sha256(target) != digest:
            raise InvalidResearchBundle("bundle file identity does not match the manifest")
        normalized_files[relative] = digest

    if not _REQUIRED_BUNDLE_FILES.issubset(normalized_files):
        raise InvalidResearchBundle("manifest omits required actor files")
    signal_files = {name for name in normalized_files if name.startswith("signals/")}
    if len(signal_files) != 20:
        raise InvalidResearchBundle("manifest must include the complete 20-file signals bundle")
    if normalized_files.get("actor/improved_actor.pt") != RESEARCH_ACTOR_SHA256:
        raise InvalidResearchBundle("actor file identity does not match the approved actor")
    if _bundle_inventory(root) != set(normalized_files):
        raise InvalidResearchBundle("bundle file set does not match its manifest")

    listed_stage7 = manifest.get("stage7_files")
    if not isinstance(listed_stage7, dict) or not listed_stage7:
        raise InvalidResearchBundle("manifest stage7_files must be a non-empty identity map")
    normalized_stage7: dict[str, str] = {}
    for raw_path, digest in listed_stage7.items():
        relative = _safe_relative_path(raw_path).as_posix()
        if not relative.startswith("artifacts/") or not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise InvalidResearchBundle("manifest contains an invalid Stage7 identity")
        normalized_stage7[relative] = digest
    if normalized_stage7 != dict(expected_stage7_files):
        raise InvalidResearchBundle("manifest Stage7 identities do not match the loaded anchor artifacts")

    metrics = manifest.get("metrics", {})
    if not isinstance(metrics, dict):
        raise InvalidResearchBundle("manifest metrics must be an object")
    return manifest, {"files": normalized_files, "stage7_files": normalized_stage7, "metrics": _sanitize_metrics(metrics)}


def _sanitize_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Expose only a bounded map of named finite numeric metrics."""
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        if len(clean) >= 32:
            break
        if not isinstance(key, str) or not _SAFE_METRIC_RE.fullmatch(key):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            clean[key] = numeric
    return clean


def unavailable_status() -> dict[str, Any]:
    """Sanitized status when the optional private research bundle is absent."""
    return {
        "ready": False,
        "version": RESEARCH_RELEASE_ID,
        "model_kind": RESEARCH_MODEL_KIND,
        "experimental": True,
        "qualification": False,
        "cash_cap": 0.10,
        "metrics": {},
    }


@dataclass(frozen=True)
class ImprovedHybridServingService:
    """Loaded, immutable-by-convention hybrid inference service."""

    inference: Any
    metrics: Mapping[str, float]
    stage7_identity: Mapping[str, str]

    @property
    def version(self) -> str:
        return RESEARCH_RELEASE_ID

    def predict(self, history: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        result = self.inference.predict(history)
        weights = result.get("weights") if isinstance(result, Mapping) else None
        if not isinstance(weights, Mapping):
            raise ValueError("improved inference returned an invalid allocation")
        return weights

    def status(self) -> dict[str, Any]:
        return {
            "ready": True,
            "version": self.version,
            "model_kind": RESEARCH_MODEL_KIND,
            "experimental": True,
            "qualification": False,
            "cash_cap": 0.10,
            "metrics": dict(self.metrics),
        }


def load_research_service(
    bundle_root: str | Path,
    *,
    expected_stage7_files: Mapping[str, str],
    stage7_provider: Callable[[list[dict[str, Any]]], Any],
    warmup_history: Sequence[Mapping[str, Any]],
) -> ImprovedHybridServingService:
    """Verify, load, and warm the one approved frozen hybrid release."""
    raw_root = Path(bundle_root).expanduser()
    if not raw_root.is_dir():
        raise InvalidResearchBundle("private research bundle is unavailable")
    root = raw_root.resolve(strict=True)
    _manifest, verified = _read_and_verify_manifest(root, expected_stage7_files)

    # Import only inference-time composition after the outer bundle manifest has
    # authenticated its exact actor, signal, and Stage7 artifact identities.
    from src.rl.improvement_inference import ImprovedResearchInference

    actor_metadata_path = root / "actor/improved_policy.json"
    try:
        actor_metadata = json.loads(
            actor_metadata_path.read_text(encoding="utf-8"),
            object_pairs_hook=_json_object_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InvalidResearchBundle("actor metadata is invalid") from exc
    if not isinstance(actor_metadata, dict):
        raise InvalidResearchBundle("actor metadata must contain an object")
    if (
        type(actor_metadata.get("schema_version")) is not int
        or actor_metadata.get("schema_version") != 1
        or actor_metadata.get("model_kind") != "improved_actor"
        or actor_metadata.get("actor_sha256") != RESEARCH_ACTOR_SHA256
        or actor_metadata.get("input_dim") != 63
        or actor_metadata.get("action_mode") != "bounded_residual"
        or actor_metadata.get("cash_cap") != 0.10
        or actor_metadata.get("component_delta") != 0.10
        or actor_metadata.get("anchor_transform", "renormalize_noncash_v1") != "renormalize_noncash_v1"
    ):
        raise InvalidResearchBundle("actor metadata does not match the approved hybrid configuration")

    canonical = json.dumps(dict(expected_stage7_files), sort_keys=True, separators=(",", ":")).encode("utf-8")
    stage7_identity = {
        "release_id": "frozen-stage7-current-runtime",
        "artifact_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    try:
        inference = ImprovedResearchInference(
            root / "actor",
            root / "signals",
            stage7_provider=stage7_provider,
            stage7_provider_identity=stage7_identity,
        )
    except Exception as exc:
        raise InvalidResearchBundle("frozen research model could not be loaded") from exc

    metadata = getattr(inference, "metadata", {})
    if (
        getattr(inference, "input_dim", None) != 63
        or getattr(inference, "cash_cap", None) != 0.10
        or getattr(inference, "anchor_transform", None) != "renormalize_noncash_v1"
        or metadata.get("component_delta") != 0.10
        or getattr(inference, "residual_activation", {}).get("kind") != "always"
        or getattr(inference, "actor_identity", {}).get("actor_sha256") != RESEARCH_ACTOR_SHA256
    ):
        raise InvalidResearchBundle("loaded model does not match the approved hybrid configuration")

    service = ImprovedHybridServingService(
        inference=inference,
        metrics=verified["metrics"],
        stage7_identity=stage7_identity,
    )
    # Warm once against the repository's public API fixture at application
    # startup; this also confirms the required frozen Stage7 provider works.
    service.predict(warmup_history)
    return service


def configured_bundle_root() -> Path | None:
    """Resolve the optional bundle root without exposing it in status output."""
    value = os.environ.get("QUANT_RL_RESEARCH_BUNDLE")
    return Path(value).expanduser() if value else None
