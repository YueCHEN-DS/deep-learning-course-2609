"""Focused tests for the isolated cash-to-SHY actor variant."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.rl.cash_sleeve import cash_to_shy_anchor
from src.rl.common import ASSET_ORDER
from src.rl.improvement import FEATURE_DIM, HYBRID_INPUT_DIM, zero_cash_anchor
from src.rl.improvement_inference import ImprovedResearchInference

ANCHOR_TRANSFORM = "cash_to_shy_v1"


def history_rows(count: int = 252) -> list[dict[str, object]]:
    dates = pd.bdate_range("2022-01-03", periods=count)
    return [
        {
            "date": timestamp.date().isoformat(),
            "VIX": 18.0,
            "IRX": 2.0,
            **{asset: float(50 + 10 * index + day * (index + 1) / 10) for index, asset in enumerate(ASSET_ORDER[:7])},
        }
        for day, timestamp in enumerate(dates)
    ]


class FakeSignals:
    def observation(self, history):
        return np.zeros(35, dtype=np.float32)


class FakeActor:
    def __init__(self, metadata, weights=None):
        self.input_dim = metadata.get("input_dim", HYBRID_INPUT_DIM)
        self.metadata = metadata
        self.weights = np.asarray(
            weights if weights is not None else [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1],
            dtype=np.float64,
        )
        self.anchors = []

    def allocate(self, observation, anchor=None):
        self.anchors.append(None if anchor is None else np.asarray(anchor).copy())
        return self.weights.copy()


def metadata(input_dim=HYBRID_INPUT_DIM, **extra):
    return {
        "model_kind": "improved_actor",
        "input_dim": input_dim,
        "action_mode": "bounded_residual" if input_dim == HYBRID_INPUT_DIM else "direct_softmax",
        "cash_cap": 0.1,
        **extra,
    }


class CashSleeveTests(unittest.TestCase):
    def test_transfers_cash_into_existing_shy_without_rescaling_other_etfs(self):
        weights = np.asarray([0.2, 0.1, 0.05, 0.1, 0.1, 0.05, 0.2, 0.2])
        anchor = cash_to_shy_anchor(weights)
        np.testing.assert_allclose(anchor[:6], weights[:6], rtol=0, atol=0)
        self.assertAlmostEqual(anchor[6], 0.4)
        self.assertAlmostEqual(float(anchor.sum()), 1.0)

    def test_twenty_percent_qqq_eighty_percent_cash_becomes_qqq_and_shy(self):
        anchor = cash_to_shy_anchor([0.2, 0, 0, 0, 0, 0, 0, 0.8])
        np.testing.assert_allclose(anchor, [0.2, 0, 0, 0, 0, 0, 0.8], rtol=0, atol=0)

    def test_all_cash_becomes_all_shy(self):
        np.testing.assert_array_equal(cash_to_shy_anchor([0, 0, 0, 0, 0, 0, 0, 1]), [0, 0, 0, 0, 0, 0, 1])

    def test_rejects_invalid_vectors_and_incomplete_mappings(self):
        for weights in (
            [0.1] * 7,
            [0.0] * 8,
            [0, 0, 0, 0, 0, 0, 0, np.nan],
            [-0.1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.1],
            [0.2] * 8,
        ):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                cash_to_shy_anchor(weights)
        with self.assertRaisesRegex(ValueError, "every asset"):
            cash_to_shy_anchor({"QQQ": 1.0})

    def test_missing_transform_metadata_preserves_legacy_anchor_behavior(self):
        wrapper, actor = self._wrapper({})
        wrapper.predict(history_rows())
        expected = zero_cash_anchor([0.2, 0, 0, 0, 0, 0, 0, 0.8], pd.DataFrame(history_rows()))
        np.testing.assert_allclose(actor.anchors[0], expected, rtol=0, atol=0)
        self.assertAlmostEqual(actor.anchors[0][0], 1.0)
        self.assertEqual(wrapper.anchor_transform, "renormalize_noncash_v1")

    def test_cash_to_shy_metadata_selects_direct_cash_transfer(self):
        wrapper, actor = self._wrapper({"anchor_transform": ANCHOR_TRANSFORM})
        result = wrapper.predict(history_rows())
        np.testing.assert_allclose(actor.anchors[0], [0.2, 0, 0, 0, 0, 0, 0.8], rtol=0, atol=0)
        self.assertEqual(result["provenance"]["anchor"]["anchor_transform"], ANCHOR_TRANSFORM)
        self.assertEqual(result["provenance"]["anchor"]["mode"], "frozen_stage7_cash_to_shy_anchor")

    def test_unknown_transform_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported actor anchor_transform"):
            self._wrapper({"anchor_transform": "cash_to_long_bonds_v1"})

    def test_cash_to_shy_transform_is_rejected_for_pure_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actor_bundle = root / "actor"
            signals_bundle = root / "signals"
            actor_bundle.mkdir()
            signals_bundle.mkdir()
            actor_bytes = b"fake actor"
            (actor_bundle / "improved_actor.pt").write_bytes(actor_bytes)
            (actor_bundle / "improved_policy.json").write_text(json.dumps({
                "model_kind": "improved_actor",
                "actor_sha256": hashlib.sha256(actor_bytes).hexdigest(),
            }))
            config_bytes = b'{"bundle":"test"}'
            (signals_bundle / "bundle_config.json").write_bytes(config_bytes)
            (signals_bundle / "bundle_complete.json").write_text(json.dumps({
                "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            }))
            with self.assertRaisesRegex(ValueError, "requires a 63-input hybrid actor"):
                ImprovedResearchInference(
                    actor_bundle,
                    signals_bundle,
                    frozen_actor=FakeActor(metadata(FEATURE_DIM, anchor_transform=ANCHOR_TRANSFORM)),
                    signals=FakeSignals(),
                )

    def _wrapper(self, extra_metadata):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        actor_bundle = root / "actor"
        signals_bundle = root / "signals"
        actor_bundle.mkdir()
        signals_bundle.mkdir()
        actor_bytes = b"fake actor"
        (actor_bundle / "improved_actor.pt").write_bytes(actor_bytes)
        (actor_bundle / "improved_policy.json").write_text(json.dumps({
            "model_kind": "improved_actor",
            "actor_sha256": hashlib.sha256(actor_bytes).hexdigest(),
        }))
        config_bytes = b'{"bundle":"test"}'
        (signals_bundle / "bundle_config.json").write_bytes(config_bytes)
        (signals_bundle / "bundle_complete.json").write_text(json.dumps({
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        }))
        stage7_weights = [0.2, 0, 0, 0, 0, 0, 0, 0.8]

        def provider(_rows):
            return stage7_weights

        actor = FakeActor(metadata(**extra_metadata))
        wrapper = ImprovedResearchInference(
            actor_bundle,
            signals_bundle,
            stage7_provider=provider,
            stage7_provider_identity={"release_id": "frozen-stage7-test"},
            frozen_actor=actor,
            signals=FakeSignals(),
        )
        return wrapper, actor


if __name__ == "__main__":
    unittest.main()
