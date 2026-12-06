"""Focused checks for the private research hybrid serving bundle loader."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import src.rl.improvement_inference as improvement_inference
from src.rl.serving import (
    InvalidResearchBundle,
    RESEARCH_RELEASE_ID,
    load_research_service,
)


WEIGHTS = {
    "QQQ": 0.20,
    "SPY": 0.20,
    "IWM": 0.10,
    "IEF": 0.10,
    "TLT": 0.10,
    "GLD": 0.10,
    "SHY": 0.10,
    "CASH": 0.10,
}
STAGE7_FILES = {
    "artifacts/scaler_params.json": "a" * 64,
    "artifacts/ensemble/neural_QQQ.pt": "b" * 64,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeInference:
    def __init__(self, actor_bundle, signals_bundle, *, stage7_provider, stage7_provider_identity):
        self.input_dim = 63
        self.cash_cap = 0.10
        self.anchor_transform = "renormalize_noncash_v1"
        self.metadata = {"component_delta": 0.10}
        self.residual_activation = {"kind": "always"}
        self.actor_identity = {"actor_sha256": _sha256(Path(actor_bundle) / "improved_actor.pt")}
        self.stage7_provider = stage7_provider
        self.calls = []

    def predict(self, history):
        self.calls.append(history)
        return {"weights": WEIGHTS, "provenance": {"private_path": "/private/bundle"}}


class TestRLServing(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "bundle"
        actor = self.root / "actor"
        signals = self.root / "signals"
        actor.mkdir(parents=True)
        signals.mkdir()
        actor_bytes = b"approved test actor identity"
        (actor / "improved_actor.pt").write_bytes(actor_bytes)
        self.actor_sha256 = hashlib.sha256(actor_bytes).hexdigest()
        policy = {
            "schema_version": 1,
            "model_kind": "improved_actor",
            "input_dim": 63,
            "action_mode": "bounded_residual",
            "cash_cap": 0.10,
            "component_delta": 0.10,
            "actor_sha256": self.actor_sha256,
            # anchor_transform is intentionally omitted to exercise the
            # canonical inference default.
        }
        (actor / "improved_policy.json").write_text(json.dumps(policy), encoding="utf-8")
        for index in range(20):
            (signals / f"signal_{index:02d}.bin").write_bytes(f"signal-{index}".encode())
        self._write_manifest()

    def tearDown(self):
        self.temporary.cleanup()

    def _write_manifest(self, *, metrics=None):
        file_hashes = {
            path.relative_to(self.root).as_posix(): _sha256(path)
            for path in sorted(self.root.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        }
        manifest = {
            "schema_version": 1,
            "release_id": RESEARCH_RELEASE_ID,
            "actor_sha256": self.actor_sha256,
            "files": file_hashes,
            "stage7_files": STAGE7_FILES,
            "experimental": True,
            "quality_qualified": False,
        }
        if metrics is not None:
            manifest["metrics"] = metrics
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _load(self):
        return load_research_service(
            self.root,
            expected_stage7_files=STAGE7_FILES,
            stage7_provider=lambda rows: WEIGHTS,
            warmup_history=[{"date": "2023-12-29"}],
        )

    def test_verified_bundle_loads_warms_once_and_exposes_sanitized_status(self):
        with (
            patch("src.rl.serving.RESEARCH_ACTOR_SHA256", self.actor_sha256),
            patch.object(improvement_inference, "ImprovedResearchInference", FakeInference),
        ):
            service = self._load()

        self.assertEqual(service.version, RESEARCH_RELEASE_ID)
        self.assertEqual(service.predict([{"date": "2023-12-29"}]), WEIGHTS)
        self.assertEqual(service.status(), {
            "ready": True,
            "version": RESEARCH_RELEASE_ID,
            "model_kind": "improved_hybrid",
            "experimental": True,
            "qualification": False,
            "cash_cap": 0.10,
            "metrics": {},
        })
        self.assertEqual(len(service.inference.calls), 2)  # one warmup, one request

    def test_corrupt_file_fails_closed_before_loading_inference(self):
        (self.root / "signals" / "signal_03.bin").write_bytes(b"changed")
        with (
            patch("src.rl.serving.RESEARCH_ACTOR_SHA256", self.actor_sha256),
            patch.object(improvement_inference, "ImprovedResearchInference") as loader,
        ):
            with self.assertRaises(InvalidResearchBundle):
                self._load()
        loader.assert_not_called()

    def test_actor_configuration_rejects_cash_to_shy_or_risk_overlay_variants(self):
        policy_path = self.root / "actor" / "improved_policy.json"
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        policy["anchor_transform"] = "cash_to_shy_v1"
        policy_path.write_text(json.dumps(policy), encoding="utf-8")
        self._write_manifest()
        with (
            patch("src.rl.serving.RESEARCH_ACTOR_SHA256", self.actor_sha256),
            patch.object(improvement_inference, "ImprovedResearchInference") as loader,
        ):
            with self.assertRaises(InvalidResearchBundle):
                self._load()
        loader.assert_not_called()

    def test_optional_metrics_are_filtered_to_finite_numeric_values(self):
        self._write_manifest(metrics={
            "mean_log_wealth": 0.12,
            "drawdown": 0.20,
            "private_path": "/private/bundle",
            "bad_number": float("nan"),
        })
        # Re-encode the NaN-free JSON form because strict JSON rejects NaN at
        # parse time; the string value remains excluded by the sanitizer.
        manifest_path = self.root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["metrics"]["bad_number"] = "nan"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with (
            patch("src.rl.serving.RESEARCH_ACTOR_SHA256", self.actor_sha256),
            patch.object(improvement_inference, "ImprovedResearchInference", FakeInference),
        ):
            service = self._load()
        self.assertEqual(service.status()["metrics"], {"mean_log_wealth": 0.12, "drawdown": 0.2})


if __name__ == "__main__":
    unittest.main()
