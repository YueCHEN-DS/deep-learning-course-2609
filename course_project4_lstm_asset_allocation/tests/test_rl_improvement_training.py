"""Focused arithmetic and optional Stable-Baselines3 PPO smoke tests."""
import unittest

import numpy as np
import pandas as pd

from src.features import ASSETS
from src.rl.improvement import (
    _validate_cash_cap,
    bounded_residual_allocation,
    causal_market_features,
    direct_softmax_allocation,
    zero_cash_anchor,
)
from src.rl.improvement_train import (
    ACTION_DIM,
    _compact_phase_metrics,
    _improvement_policy_kwargs,
    _market_relative,
    _make_ppo,
    _past_only_train_anchor,
    _squashed_policy_class,
)


class ImprovementTrainingArithmeticTests(unittest.TestCase):
    def test_market_relative_uses_the_terminal_21_day_price_ratio(self):
        prices = np.ones((24, 7), dtype=np.float64)
        prices[1] = [100.0, 80.0, 50.0, 40.0, 60.0, 20.0, 10.0]
        prices[22] = [110.0, 72.0, 55.0, 42.0, 60.0, 22.0, 9.0]
        weights = np.array([0.20, 0.15, 0.10, 0.15, 0.10, 0.15, 0.05, 0.10])
        ratios = prices[22] / prices[1]
        expected = float(ratios @ weights[:7] + weights[7])
        self.assertAlmostEqual(_market_relative(prices, weights, 1, 22), expected, places=12)

    def test_all_allows_only_the_user_selected_cash_caps(self):
        self.assertEqual(_validate_cash_cap(0.0), 0.0)
        self.assertEqual(_validate_cash_cap(0.10), 0.10)
        with self.assertRaises(ValueError):
            direct_softmax_allocation(np.zeros(8), cash_cap=0.5)
        with self.assertRaises(ValueError):
            bounded_residual_allocation(np.full(7, 1.0 / 7.0), np.zeros(8), cash_cap=0.5)

    def test_irx_missing_values_use_fixed_zero_without_backfill(self):
        t = np.arange(252, dtype=np.float64)
        frame = {asset: 100.0 * np.exp(0.0005 * (index + 1) * t) for index, asset in enumerate(ASSETS)}
        frame["IRX"] = np.full(252, np.nan)
        all_missing = causal_market_features(pd.DataFrame(frame))
        self.assertEqual(float(all_missing[-1]), 0.0)

        frame["IRX"] = np.linspace(2.0, 3.0, 252)
        frame["IRX"][:126] = np.nan
        leading_gap = causal_market_features(pd.DataFrame(frame))
        self.assertAlmostEqual(float(leading_gap[-1]), 3.0 - 0.0, places=6)

    def test_all_cash_anchor_with_negative_momentum_uses_inverse_volatility(self):
        t = np.arange(252, dtype=np.float64)
        frame = {}
        for index, asset in enumerate(ASSETS):
            log_price = -(0.0004 + 0.00008 * index) * t + (0.001 + 0.00025 * index) * np.sin(t / (4.0 + index))
            frame[asset] = 100.0 * np.exp(log_price)
        frame["IRX"] = np.full(252, np.nan)
        history = pd.DataFrame(frame)
        self.assertTrue(all(history[asset].iloc[-1] < history[asset].iloc[-22] for asset in ASSETS))
        self.assertTrue(all(history[asset].iloc[-1] < history[asset].iloc[-64] for asset in ASSETS))
        anchor = zero_cash_anchor(np.r_[np.zeros(7), 1.0], history)
        inverse_vol = np.asarray([
            1.0 / np.std(np.diff(np.log(history[asset].to_numpy())[-63:]), ddof=1)
            for asset in ASSETS
        ])
        np.testing.assert_allclose(anchor, inverse_vol / inverse_vol.sum(), rtol=1e-10, atol=1e-12)

    def test_training_anchor_is_only_the_predeclared_trailing_price_teacher(self):
        t = np.arange(252, dtype=np.float64)
        frame = {
            asset: 100.0 * np.exp((0.0002 + index * 0.00003) * t + 0.003 * np.sin(t / (5 + index)))
            for index, asset in enumerate(ASSETS)
        }
        frame["IRX"] = np.full(252, np.nan)
        history = pd.DataFrame(frame)
        expected = zero_cash_anchor(np.zeros(ACTION_DIM), history)
        actual = _past_only_train_anchor(history)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
        self.assertAlmostEqual(float(actual.sum()), 1.0, places=12)

    def test_phase_compaction_keeps_all_summaries_and_removes_only_daily_paths(self):
        metrics = {"phases": [
            {"phase": index, "sharpe": float(index), "daily_values": [1.0, 1.1]}
            for index in range(21)
        ]}
        _compact_phase_metrics(metrics)
        self.assertEqual(len(metrics["phases"]), 21)
        self.assertEqual([phase["phase"] for phase in metrics["phases"]], list(range(21)))
        self.assertTrue(all("sharpe" in phase and "daily_values" not in phase for phase in metrics["phases"]))

    def test_squashed_distribution_does_not_request_gsde_output_squashing(self):
        import torch

        self.assertFalse(_improvement_policy_kwargs(torch)["squash_output"])


try:
    import gymnasium as gym
    from gymnasium import spaces
    import torch
    import stable_baselines3  # noqa: F401
    HAS_SB3 = True
except ImportError:
    gym = None
    spaces = None
    torch = None
    HAS_SB3 = False


@unittest.skipUnless(HAS_SB3, "Gymnasium and Stable-Baselines3 are available in the WSL training environment")
class SquashedPolicySmokeTests(unittest.TestCase):
    def test_real_sb3_policy_samples_bounded_actions_and_finishes_one_rollout(self):
        class TinyContinuousEnv(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self):
                super().__init__()
                self.observation_space = spaces.Box(-10.0, 10.0, shape=(55,), dtype=np.float32)
                self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
                self.actions = []
                self.steps = 0

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                self.steps = 0
                return np.zeros(55, dtype=np.float32), {}

            def step(self, action):
                self.steps += 1
                self.actions.append(np.asarray(action, dtype=np.float32).copy())
                reward = -float(np.square(action).mean())
                truncated = self.steps >= 32
                return np.zeros(55, dtype=np.float32), reward, False, truncated, {}

        env = TinyContinuousEnv()
        config = {"learning_rate": 1e-4}
        model = _make_ppo(config, env, seed=17, device="cpu", policy_class=_squashed_policy_class())
        distribution = model.policy.get_distribution(torch.zeros((1, 55), dtype=torch.float32))
        sample = distribution.get_actions()
        log_probability = distribution.log_prob(sample)
        self.assertEqual(tuple(sample.shape), (1, ACTION_DIM))
        self.assertTrue(torch.isfinite(log_probability).all())
        self.assertTrue(bool(torch.all(sample >= -1.0)))
        self.assertTrue(bool(torch.all(sample <= 1.0)))

        model.learn(total_timesteps=128, progress_bar=False)
        self.assertEqual(len(env.actions), 128)
        actions = np.stack(env.actions)
        self.assertTrue(np.isfinite(actions).all())
        self.assertTrue(np.all(actions >= -1.0))
        self.assertTrue(np.all(actions <= 1.0))
        env.close()


if __name__ == "__main__":
    unittest.main()
