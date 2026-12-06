"""Release integrity and atomic swap tests for RLModelRegistry."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.rl import common, registry, signals


ASSET_ORDER = ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY", "CASH"]
WEIGHTS = np.full(8, 0.125, dtype=np.float32)


class TestRLInferenceConcurrency(unittest.TestCase):
    def test_shared_specialists_are_serialized_per_snapshot(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time

        class TrackingSignals:
            def __init__(self):
                self.active = self.peak = 0
                self.lock = threading.Lock()

            def observation(self, history):
                with self.lock:
                    self.active += 1
                    self.peak = max(self.active, self.peak)
                time.sleep(.01)
                with self.lock:
                    self.active -= 1
                return np.zeros(35, np.float32)

        tracker = TrackingSignals()
        active = registry.ActiveRLRelease('ppo-lock', 'ppo', 'now', {}, None,
                                          lambda obs: WEIGHTS, tracker, '0' * 64)
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(active.predict, [[]] * 8))
        self.assertEqual(tracker.peak, 1)
        self.assertTrue(all(result == results[0] for result in results))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_bundle(root: Path, release_id: str) -> Path:
    bundle = root / release_id
    signals_dir = bundle / "signals"
    signals_dir.mkdir(parents=True)
    (bundle / "actor.pt").write_bytes(b"frozen actor weights")
    policy = {
        "schema_version": 1,
        "obs_dim": 35,
        "asset_order": ASSET_ORDER,
        "net_arch": [32, 32],
        "activation": "tanh",
        "action_clip": [-8, 8],
        "obs_mean": [0.0] * 35,
        "obs_scale": [1.0] * 35,
    }
    (bundle / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    (signals_dir / "bundle.dat").write_bytes(b"complete specialist bundle")
    files = {
        "actor.pt": _sha256(bundle / "actor.pt"),
        "policy.json": _sha256(bundle / "policy.json"),
        "signals/bundle.dat": _sha256(signals_dir / "bundle.dat"),
    }
    manifest = {
        "schema_version": 1,
        "release_id": release_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_kind": "ppo",
        "asset_order": ASSET_ORDER,
        "metrics": {"sharpe": 0.8},
        "qualification": {"qualified": True},
        "files": files,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle


class _FakeSignals:
    def observation(self, history):
        assert len(history) == 252
        return np.zeros(35, dtype=np.float32)


def _fake_actor(_observation):
    return WEIGHTS


def _fake_active(release_id: str):
    return registry.ActiveRLRelease(
        release_id=release_id,
        model_kind="ppo",
        updated_at="2026-10-22T00:00:00Z",
        metrics={"sharpe": 0.8},
        qualification={"qualified": True},
        actor=_fake_actor,
        signals=_FakeSignals(),
        bundle_sha256=release_id,
    )


class TestVerifiedRelease(unittest.TestCase):
    def test_valid_release_loads_after_hashes_and_runs_full_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = _write_bundle(root, "release-001")
            with (
                patch.object(common, "load_actor", return_value=_fake_actor),
                patch.object(signals.SpecialistSignals, "load", return_value=_FakeSignals()),
            ):
                loaded = registry.load_verified_release(root, "release-001")

            self.assertEqual(loaded.release_id, "release-001")
            self.assertEqual(loaded.model_kind, "ppo")
            prediction = loaded.predict([{}] * 252)
            self.assertEqual(tuple(prediction), tuple(ASSET_ORDER))
            self.assertAlmostEqual(sum(prediction.values()), 1.0)
            self.assertTrue(bundle.is_dir())

    def test_hash_mismatch_fails_before_actor_or_pickle_loader_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = _write_bundle(root, "release-002")
            (bundle / "signals" / "bundle.dat").write_bytes(b"changed after publication")
            with (
                patch.object(common, "load_actor") as load_actor,
                patch.object(signals.SpecialistSignals, "load") as load_signals,
            ):
                with self.assertRaisesRegex(registry.InvalidRelease, "checksum"):
                    registry.load_verified_release(root, "release-002")
            load_actor.assert_not_called()
            load_signals.assert_not_called()

    def test_manifest_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = _write_bundle(root, "release-003")
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            manifest["files"]["../outside"] = "0" * 64
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(registry.InvalidRelease, "path"):
                registry.validate_release_bundle(root, "release-003")

    def test_incompatible_actor_preprocessing_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = _write_bundle(root, "release-004")
            policy_path = bundle / "policy.json"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            policy["activation"] = "relu"
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            manifest_path = bundle / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["policy.json"] = _sha256(policy_path)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(registry.InvalidRelease, "activation"):
                registry.validate_release_bundle(root, "release-004")

    def test_failed_reload_keeps_previous_active_version_and_reports_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "latest.json").write_text(json.dumps({"release_id": "release-new"}))

            def fail_load(_root, _release_id):
                raise registry.InvalidRelease("checksum mismatch")

            model_registry = registry.RLModelRegistry(root, release_loader=fail_load)
            model_registry._active = _fake_active("release-old")
            self.assertFalse(model_registry.reload_once())
            self.assertEqual(model_registry.current().release_id, "release-old")
            self.assertEqual(model_registry.status()["version"], "release-old")
            self.assertIn("checksum", model_registry.status()["publication_error"])

    def test_swap_changes_one_reference_while_captured_request_keeps_old_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pointer = root / "latest.json"
            pointer.write_text(json.dumps({"release_id": "release-new"}))
            new_active = _fake_active("release-new")
            model_registry = registry.RLModelRegistry(
                root,
                release_loader=lambda _root, _release_id: new_active,
            )
            old_snapshot = _fake_active("release-old")
            model_registry._active = old_snapshot
            captured_request_bundle = model_registry.current()
            self.assertTrue(model_registry.reload_once())
            self.assertIs(captured_request_bundle, old_snapshot)
            self.assertEqual(model_registry.current().release_id, "release-new")
            self.assertEqual(captured_request_bundle.release_id, "release-old")

    def test_status_keeps_active_version_metrics_and_exposes_training_and_pull_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "status.json").write_text(
                json.dumps(
                    {
                        "phase": "training",
                        "metrics": {"sharpe": 999.0},
                        "qualification": {"qualified": False},
                    }
                ),
                encoding="utf-8",
            )
            (root / "publisher.json").write_text(
                json.dumps(
                    {
                        "checked_at": "2026-10-22T12:00:00Z",
                        "last_publication_error": "release_pull_failed",
                    }
                ),
                encoding="utf-8",
            )
            model_registry = registry.RLModelRegistry(root)
            model_registry._active = _fake_active("release-active")

            status = model_registry.status()

            self.assertEqual(status["phase"], "ready")
            self.assertEqual(status["training_phase"], "training")
            self.assertEqual(status["version"], "release-active")
            self.assertEqual(status["metrics"], {"sharpe": 0.8})
            self.assertEqual(status["qualification"], {"qualified": True})
            self.assertEqual(status["publication_error"], "release_pull_failed")


if __name__ == "__main__":
    unittest.main()
