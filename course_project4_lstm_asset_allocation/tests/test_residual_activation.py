"""Tests for frozen train-only VIX activation of the improved actor residual."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.rl.common import ASSET_ORDER
from src.rl.improvement_inference import ImprovedResearchInference
from src.rl.residual_activation import (
    ALWAYS,
    FIT_END,
    FIT_START,
    VIX_UPPER_TRAINING_QUANTILE,
    fit_vix_upper_training_quantile,
    residual_is_active,
    validate_residual_activation,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def market_frame(validation_price: float = 50.0, test_price: float = 75.0) -> pd.DataFrame:
    return pd.DataFrame([
        {"Date": FIT_START, "VIX": 10.0, "QQQ": 100.0},
        {"Date": "2012-01-03", "VIX": 20.0, "QQQ": 110.0},
        {"Date": FIT_END, "VIX": 30.0, "QQQ": 120.0},
        {"Date": "2018-01-02", "VIX": 1000.0, "QQQ": validation_price},
        {"Date": "2021-01-04", "VIX": 2000.0, "QQQ": test_price},
    ])


def write_market(path: Path, validation_price: float = 50.0, test_price: float = 75.0) -> str:
    market_frame(validation_price, test_price).to_csv(path, index=False)
    return sha256(path)


def parent_metadata(market_sha: str) -> dict:
    return {"file_identities": {"market_csv": market_sha}}


def gate_config(threshold: float = 28.0, market_sha: str = "a" * 64) -> dict:
    return {
        "kind": VIX_UPPER_TRAINING_QUANTILE,
        "quantile": 0.90,
        "threshold": threshold,
        "fit_start": FIT_START,
        "fit_end": FIT_END,
        "source_sha256": market_sha,
        "rows": 3,
    }


class FakeSignals:
    def observation(self, history):
        if len(history) != 252:
            raise AssertionError("gate test must use the validated 252-row input")
        return np.zeros(35, dtype=np.float32)


class FakeActor:
    def __init__(self, actor_metadata):
        self.input_dim = 63
        self.metadata = actor_metadata
        self.calls = 0

    def allocate(self, observation, anchor=None):
        self.calls += 1
        return np.asarray([0.15, 0.15, 0.15, 0.15, 0.15, 0.1, 0.05, 0.1], dtype=np.float64)


def request_history(last_vix: float) -> list[dict[str, object]]:
    dates = pd.bdate_range("2022-01-03", periods=252)
    rows = []
    for day, timestamp in enumerate(dates):
        row: dict[str, object] = {
            "date": timestamp.date().isoformat(),
            "VIX": float(last_vix if day == 251 else 18.0),
            "IRX": 2.0,
        }
        row.update({asset: float(70 + index * 10 + day * (index + 1) / 20) for index, asset in enumerate(ASSET_ORDER[:7])})
        rows.append(row)
    return rows


class ResidualActivationTests(unittest.TestCase):
    def test_fit_uses_only_fixed_training_window_and_not_validation_or_test_prices(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_csv = Path(tmp) / "first.csv"
            second_csv = Path(tmp) / "second.csv"
            first_sha = write_market(first_csv)
            second_sha = write_market(second_csv, validation_price=999999.0, test_price=0.001)
            self.assertNotEqual(first_sha, second_sha)
            first = fit_vix_upper_training_quantile(first_csv, parent_metadata(first_sha))
            second = fit_vix_upper_training_quantile(second_csv, parent_metadata(second_sha))
            expected = float(np.quantile([10.0, 20.0, 30.0], 0.90, method="linear"))
            self.assertEqual(first["threshold"], expected)
            self.assertEqual(second["threshold"], expected)
            self.assertEqual(first["rows"], 3)
            self.assertEqual(first["fit_start"], FIT_START)
            self.assertEqual(first["fit_end"], FIT_END)
            self.assertEqual(first["source_sha256"], first_sha)

    def test_fit_rejects_csv_that_differs_from_parent_market_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "released.csv"
            actual_sha = write_market(csv_path)
            with self.assertRaisesRegex(ValueError, "does not match parent"):
                fit_vix_upper_training_quantile(csv_path, parent_metadata("f" * 64))
            self.assertEqual(len(actual_sha), 64)

    def test_gate_triggers_at_or_above_threshold(self):
        config = gate_config()
        self.assertFalse(residual_is_active(config, 27.999))
        self.assertTrue(residual_is_active(config, 28.0))
        self.assertTrue(residual_is_active(config, 41.0))
        with self.assertRaisesRegex(ValueError, "latest VIX must be finite"):
            residual_is_active(config, None)
        for invalid_vix in (True, np.bool_(False)):
            with self.subTest(invalid_vix=invalid_vix), self.assertRaisesRegex(
                ValueError, "latest VIX must be finite and nonnegative"
            ):
                residual_is_active(config, invalid_vix)

    def test_legacy_default_is_always_on(self):
        default = validate_residual_activation(
            None,
            parent_policy_metadata={},
            input_dim=55,
            anchor_transform="renormalize_noncash_v1",
            action_mode="direct_softmax",
        )
        explicit = validate_residual_activation(
            {"kind": ALWAYS},
            parent_policy_metadata={},
            input_dim=55,
            anchor_transform="renormalize_noncash_v1",
            action_mode="direct_softmax",
        )
        self.assertEqual(default, {"kind": ALWAYS})
        self.assertEqual(explicit, {"kind": ALWAYS})
        self.assertTrue(residual_is_active(default, None))

    def test_malformed_gate_or_inapplicable_actor_fails_closed(self):
        valid = gate_config()
        with self.assertRaisesRegex(ValueError, "source SHA differs"):
            validate_residual_activation(
                valid,
                parent_policy_metadata=parent_metadata("b" * 64),
                input_dim=63,
                anchor_transform="cash_to_shy_v1",
                action_mode="bounded_residual",
            )
        with self.assertRaisesRegex(ValueError, "requires a cash_to_shy_v1"):
            validate_residual_activation(
                valid,
                parent_policy_metadata=parent_metadata("a" * 64),
                input_dim=55,
                anchor_transform="renormalize_noncash_v1",
                action_mode="direct_softmax",
            )
        with self.assertRaisesRegex(ValueError, "missing or unknown fields"):
            validate_residual_activation(
                {**valid, "extra": True},
                parent_policy_metadata=parent_metadata("a" * 64),
                input_dim=63,
                anchor_transform="cash_to_shy_v1",
                action_mode="bounded_residual",
            )

    def test_inference_skips_actor_below_threshold_and_runs_at_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actor_bundle = root / "actor"
            signals_bundle = root / "signals"
            actor_bundle.mkdir()
            signals_bundle.mkdir()
            actor_bytes = b"frozen test actor"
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
            actor_metadata = {
                "model_kind": "improved_actor",
                "input_dim": 63,
                "action_mode": "bounded_residual",
                "cash_cap": 0.10,
                "anchor_transform": "cash_to_shy_v1",
                "file_identities": {"market_csv": "a" * 64},
                "residual_activation": gate_config(),
            }
            actor = FakeActor(actor_metadata)
            wrapper = ImprovedResearchInference(
                actor_bundle,
                signals_bundle,
                stage7_provider=lambda rows: [0.2, 0, 0, 0, 0, 0, 0, 0.8],
                stage7_provider_identity={"release_id": "stage7-test"},
                frozen_actor=actor,
                signals=FakeSignals(),
            )
            low = wrapper.predict(request_history(27.0))
            self.assertEqual(actor.calls, 0)
            self.assertEqual(low["weights"], {
                "QQQ": 0.2, "SPY": 0.0, "IWM": 0.0, "IEF": 0.0,
                "TLT": 0.0, "GLD": 0.0, "SHY": 0.8, "CASH": 0.0,
            })
            self.assertFalse(low["provenance"]["residual_activation"]["active"])
            self.assertEqual(low["provenance"]["residual_activation"]["metadata"], gate_config())
            high = wrapper.predict(request_history(28.0))
            self.assertEqual(actor.calls, 1)
            self.assertTrue(high["provenance"]["residual_activation"]["active"])


if __name__ == "__main__":
    unittest.main()
