"""Focused invariants for causal inputs and cash-bounded improved allocations."""
import unittest

import numpy as np
import pandas as pd
import torch

from src.features import ASSETS
from src.rl.improvement import (
    FEATURE_DIM,
    HYBRID_INPUT_DIM,
    ImprovedActor,
    actor_input,
    augment_observation,
    bounded_residual_allocation,
    causal_market_features,
    direct_softmax_allocation,
    zero_cash_anchor,
)


def synthetic_history(rows: int = 252) -> pd.DataFrame:
    """Deterministic positive prices with distinct trends and volatility."""
    t = np.arange(rows, dtype=np.float64)
    frame = {}
    for index, asset in enumerate(ASSETS):
        frame[asset] = (80.0 + index * 17.0) * np.exp(
            (0.0003 * (index - 2) * t)
            + 0.008 * np.sin(t / (7.0 + index) + index)
            + 0.002 * np.cos(t / (13.0 + index))
        )
    frame["IRX"] = 2.0 + 0.0004 * t + 0.03 * np.sin(t / 19.0)
    return pd.DataFrame(frame)


class ImprovedAllocationTests(unittest.TestCase):
    def assert_valid_weights(self, weights, cash_cap=1.0):
        weights = np.asarray(weights, dtype=np.float64)
        self.assertEqual(weights.shape, (8,))
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights >= -1e-10))
        self.assertTrue(np.all(weights <= 1.0 + 1e-10))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
        self.assertLessEqual(float(weights[-1]), cash_cap + 1e-10)
        self.assertGreaterEqual(float(weights[:7].sum()), 1.0 - cash_cap - 1e-10)

    def test_stage7_anchor_renormalizes_noncash_and_residual_zero_is_exact(self):
        history = synthetic_history()
        stage7 = np.array([0.28, 0.14, 0.10, 0.16, 0.12, 0.08, 0.02, 0.10])
        anchor = zero_cash_anchor(stage7, history)
        expected = stage7[:7] / stage7[:7].sum()
        np.testing.assert_allclose(anchor, expected, rtol=0, atol=1e-14)

        allocation = bounded_residual_allocation(anchor, np.zeros(8), delta=0.10, cash_cap=0.10)
        np.testing.assert_array_equal(allocation, np.r_[anchor, 0.0])
        self.assert_valid_weights(allocation, cash_cap=0.10)

    def test_all_cash_stage7_anchor_falls_back_to_causal_momentum(self):
        history = synthetic_history()
        anchor = zero_cash_anchor(np.array([0.0] * 7 + [1.0]), history)
        self.assertEqual(anchor.shape, (7,))
        self.assertTrue(np.isfinite(anchor).all())
        self.assertTrue(np.all(anchor >= 0.0))
        self.assertAlmostEqual(float(anchor.sum()), 1.0, places=12)
        self.assertGreater(float(np.count_nonzero(anchor)), 0)
        # The fallback itself is 100% ETF; passing its anchor through a new
        # residual policy still preserves the required 90% ETF floor.
        candidate = bounded_residual_allocation(anchor, np.ones(8), cash_cap=0.10)
        self.assert_valid_weights(candidate, cash_cap=0.10)

    def test_residual_projection_is_finite_normalized_and_respects_component_bounds(self):
        anchor = np.array([0.42, 0.18, 0.12, 0.10, 0.08, 0.06, 0.04])
        delta = 0.10
        allocation = bounded_residual_allocation(
            anchor,
            [2.0, -1.2, 0.6, -0.4, 1.1, -2.0, 0.1, 3.0],
            delta=delta,
            cash_cap=0.10,
        )
        self.assert_valid_weights(allocation, cash_cap=0.10)
        anchor8 = np.r_[anchor, 0.0]
        self.assertTrue(np.all(allocation >= np.maximum(0.0, anchor8 - delta) - 1e-9))
        self.assertTrue(np.all(allocation <= np.minimum(1.0, anchor8 + delta) + 1e-9))

    def test_direct_softmax_respects_zero_and_ten_percent_cash_caps(self):
        for cap, expected_cash in ((0.0, 0.0), (0.10, 0.10)):
            weights = direct_softmax_allocation(np.zeros(8), cash_cap=cap)
            self.assert_valid_weights(weights, cash_cap=cap)
            self.assertAlmostEqual(float(weights[-1]), expected_cash, places=9)

    def test_pure_and_hybrid_actor_allocations_keep_at_least_ninety_percent_in_etfs(self):
        history = synthetic_history()
        observation = augment_observation(history, np.zeros(35, dtype=np.float32))
        anchor = zero_cash_anchor(np.array([0.24, 0.16, 0.12, 0.14, 0.12, 0.12, 0.10, 0.0]), history)
        for input_dim in (FEATURE_DIM, HYBRID_INPUT_DIM):
            model = ImprovedActor(input_dim=input_dim)
            allocation = model.deterministic_allocation(observation, anchor=anchor, cash_cap=0.10)
            self.assert_valid_weights(allocation, cash_cap=0.10)

    def test_feature_window_ignores_rows_before_trailing_252(self):
        history = synthetic_history(252)
        older_prefix = synthetic_history(25)
        extended = pd.concat([older_prefix, history], ignore_index=True)
        first = causal_market_features(history)
        second = causal_market_features(extended)
        self.assertEqual(first.shape, (20,))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)

        changed_latest = history.copy()
        changed_latest.loc[len(changed_latest) - 1, "QQQ"] *= 1.1
        self.assertFalse(np.array_equal(first, causal_market_features(changed_latest)))

    def test_augmented_observation_and_hybrid_anchor_are_stateless(self):
        history = synthetic_history()
        base = np.linspace(-1.0, 1.0, 35, dtype=np.float32)
        stage7 = np.array([0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0])
        observation_a = augment_observation(history, base)
        observation_b = augment_observation(history.copy(), base.copy())
        np.testing.assert_array_equal(observation_a, observation_b)
        self.assertEqual(observation_a.shape, (FEATURE_DIM,))

        anchor = zero_cash_anchor(stage7, history)
        pure_input = actor_input(observation_a)
        hybrid_input = actor_input(observation_a, anchor=anchor, input_dim=HYBRID_INPUT_DIM)
        self.assertEqual(pure_input.shape, (FEATURE_DIM,))
        self.assertEqual(hybrid_input.shape, (HYBRID_INPUT_DIM,))
        np.testing.assert_array_equal(hybrid_input[-8:], np.r_[anchor, 0.0].astype(np.float32))

    def test_both_actor_shapes_emit_finite_eight_component_actions(self):
        for input_dim in (FEATURE_DIM, HYBRID_INPUT_DIM):
            model = ImprovedActor(input_dim=input_dim)
            observation = torch.zeros((3, input_dim), dtype=torch.float32)
            action = model(observation)
            self.assertEqual(tuple(action.shape), (3, 8))
            self.assertTrue(torch.isfinite(action).all().item())
            with self.assertRaises(ValueError):
                model(torch.zeros((1, input_dim - 1), dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
