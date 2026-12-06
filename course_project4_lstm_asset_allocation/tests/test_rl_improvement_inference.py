"""Focused tests for research-only improved RL inference composition."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.rl.common import ASSET_ORDER
from src.rl.improvement import FEATURE_DIM, HYBRID_INPUT_DIM, zero_cash_anchor
from src.rl.improvement_inference import ImprovedResearchInference


def professor_rows(count: int = 252) -> list[dict[str, object]]:
    dates = pd.bdate_range("2022-01-03", periods=count)
    t = np.arange(count, dtype=np.float64)
    rows = []
    for day, timestamp in enumerate(dates):
        row: dict[str, object] = {
            "date": timestamp.date().isoformat(),
            "VIX": float(18.0 + 2.0 * np.sin(day / 17.0)),
            "IRX": float(2.0 + day / 1000.0),
        }
        for index, asset in enumerate(ASSET_ORDER[:7]):
            row[asset] = float((70.0 + 11.0 * index) * np.exp(
                (0.0001 * (index - 2)) * t[day] + 0.004 * np.sin(day / (4.0 + index))
            ))
        rows.append(row)
    return rows


class FakeSignals:
    def __init__(self):
        self.calls = 0

    def observation(self, history):
        self.calls += 1
        if len(history) != 252:
            raise AssertionError("fake signals must receive the full validated history")
        return np.linspace(-1.0, 1.0, 35, dtype=np.float32)


class FakeActor:
    def __init__(self, input_dim: int, cash_cap: float = 0.10, weights=None):
        self.input_dim = input_dim
        self.metadata = {
            "model_kind": "improved_actor",
            "input_dim": input_dim,
            "action_mode": "direct_softmax" if input_dim == FEATURE_DIM else "bounded_residual",
            "cash_cap": cash_cap,
            "anchor_identity": {"source": "test-anchor"},
            "anchor_file_identities": {"test-anchor.bin": "abc123"},
        }
        self.weights = np.asarray(
            weights if weights is not None else [0.2, 0.2, 0.15, 0.12, 0.1, 0.1, 0.08, 0.05],
            dtype=np.float64,
        )
        self.inputs = []

    def allocate(self, observation, anchor=None):
        self.inputs.append((np.asarray(observation).copy(), None if anchor is None else np.asarray(anchor).copy()))
        return self.weights.copy()


class ImprovedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.actor_bundle = root / "actor"
        self.signals_bundle = root / "signals"
        self.actor_bundle.mkdir()
        self.signals_bundle.mkdir()
        (self.actor_bundle / "improved_actor.pt").write_bytes(b"test actor identity")
        actor_metadata = {"model_kind": "improved_actor", "actor_sha256": hashlib.sha256(b"test actor identity").hexdigest()}
        (self.actor_bundle / "improved_policy.json").write_text(json.dumps(actor_metadata))
        config_bytes = json.dumps({"bundle": "test"}, sort_keys=True).encode()
        (self.signals_bundle / "bundle_config.json").write_bytes(config_bytes)
        marker = {"config_sha256": hashlib.sha256(config_bytes).hexdigest()}
        (self.signals_bundle / "bundle_complete.json").write_text(json.dumps(marker))
        self.history = professor_rows()
        self.provider_identity = {"release_id": "frozen-stage7-test", "artifact_sha256": "f" * 64}

    def tearDown(self):
        self.temp.cleanup()

    def test_hybrid_uses_same_validated_history_for_frozen_stage7_anchor(self):
        signals = FakeSignals()
        actor = FakeActor(HYBRID_INPUT_DIM)
        provider_calls = []
        stage7 = {asset: weight for asset, weight in zip(ASSET_ORDER, [0.4, 0.2, 0.1, 0.1, 0.08, 0.07, 0.03, 0.02])}

        def provider(rows):
            provider_calls.append(rows)
            return stage7

        wrapper = ImprovedResearchInference(
            self.actor_bundle, self.signals_bundle,
            stage7_provider=provider,
            stage7_provider_identity=self.provider_identity,
            frozen_actor=actor,
            signals=signals,
        )
        result = wrapper.predict(self.history)
        expected_anchor = zero_cash_anchor([stage7[name] for name in ASSET_ORDER], pd.DataFrame(self.history))
        self.assertEqual(len(provider_calls), 1)
        self.assertEqual(len(provider_calls[0]), 252)
        self.assertEqual(signals.calls, 1)
        np.testing.assert_allclose(actor.inputs[0][1], expected_anchor, rtol=0, atol=1e-12)
        self.assertEqual(len(actor.inputs[0][0]), FEATURE_DIM)
        weights = np.asarray([result["weights"][name] for name in ASSET_ORDER])
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights >= 0))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        self.assertLessEqual(float(weights[-1]), 0.10)
        provenance = result["provenance"]
        self.assertTrue(provenance["research_only"])
        self.assertFalse(provenance["service_ready"])
        self.assertEqual(provenance["actor"]["actor_sha256"], actor_metadata_hash(self.actor_bundle))
        self.assertEqual(provenance["anchor"]["stage7_provider"], self.provider_identity)

    def test_hybrid_fails_closed_without_provider(self):
        with self.assertRaisesRegex(ValueError, "requires an injected frozen Stage7 provider"):
            ImprovedResearchInference(
                self.actor_bundle, self.signals_bundle,
                frozen_actor=FakeActor(HYBRID_INPUT_DIM), signals=FakeSignals(),
            )

    def test_pure_actor_has_no_anchor_or_stage7_dependency(self):
        signals = FakeSignals()
        actor = FakeActor(FEATURE_DIM)
        wrapper = ImprovedResearchInference(
            self.actor_bundle, self.signals_bundle,
            frozen_actor=actor,
            signals=signals,
        )
        result = wrapper.predict(self.history)
        self.assertEqual(len(actor.inputs), 1)
        self.assertIsNone(actor.inputs[0][1])
        self.assertEqual(result["provenance"]["anchor"]["mode"], "none_pure_policy")
        self.assertEqual(result["provenance"]["anchor"]["stage7_provider"], None)

    def test_professor_request_validation_rejects_wrong_length_and_order(self):
        wrapper = ImprovedResearchInference(
            self.actor_bundle, self.signals_bundle,
            frozen_actor=FakeActor(FEATURE_DIM),
            signals=FakeSignals(),
        )
        with self.assertRaises(Exception):
            wrapper.predict(self.history[:-1])
        unordered = self.history.copy()
        unordered[0], unordered[1] = unordered[1], unordered[0]
        with self.assertRaises(Exception):
            wrapper.predict(unordered)

    def test_actor_metadata_and_allocations_cannot_exceed_ten_percent_cash(self):
        with self.assertRaisesRegex(ValueError, "cash_cap"):
            ImprovedResearchInference(
                self.actor_bundle, self.signals_bundle,
                frozen_actor=FakeActor(FEATURE_DIM, cash_cap=0.1001),
                signals=FakeSignals(),
            )
        over_cash = [0.2, 0.2, 0.15, 0.12, 0.1, 0.08, 0.04, 0.11]
        wrapper = ImprovedResearchInference(
            self.actor_bundle, self.signals_bundle,
            frozen_actor=FakeActor(FEATURE_DIM, weights=over_cash),
            signals=FakeSignals(),
        )
        with self.assertRaisesRegex(ValueError, "cash cap"):
            wrapper.predict(self.history)


def actor_metadata_hash(actor_bundle: Path) -> str:
    return hashlib.sha256((actor_bundle / "improved_actor.pt").read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
