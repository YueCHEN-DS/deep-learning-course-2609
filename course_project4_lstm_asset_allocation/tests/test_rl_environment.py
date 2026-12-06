"""Independent accounting examples for delayed execution and daily drawdown."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from src.rl.common import make_actor, atomic_json, load_actor, ASSET_ORDER, logits_to_weights
from src.rl.environment import PortfolioEnv, evaluate_policy, portfolio_path, spaces


class AccountingTests(unittest.TestCase):
    def test_decision_price_jump_before_execution_is_not_earned(self):
        prices = np.full((50, 7), 100.0)
        prices[1:, 0] = 200.0
        prices[22:, 0] = 220.0
        obs = np.zeros((50, 35), np.float32)
        result = evaluate_policy(lambda _: np.eye(8)[0], prices, obs, 0, 22)
        self.assertAlmostEqual(result['phases'][0]['final_value'], 11000.0)
        self.assertAlmostEqual(result['phases'][0]['total_return'], .1)

    def test_fractional_holdings_drift_between_execution_closes(self):
        prices = np.full((24, 7), 100.0)
        prices[10:, 0] = 200.0
        weights = np.array([.5, 0, 0, 0, 0, 0, 0, .5])
        path = portfolio_path(prices, weights, 1, 22)
        self.assertEqual(path[0], 1)
        self.assertEqual(path[-1], 1.5)

    def test_daily_drawdown_does_not_disappear_at_recovery(self):
        prices = np.full((45, 7), 100.0)
        prices[5:12, 0] = 60.0
        obs = np.zeros((45, 35), np.float32)
        result = evaluate_policy(lambda _: np.eye(8)[0], prices, obs, 0, 22)
        self.assertAlmostEqual(result['phases'][0]['max_drawdown'], .4)
        self.assertFalse(result['qualifies'])

    @unittest.skipIf(spaces is None, 'gymnasium is a training-only dependency')
    def test_reward_drawdown_penalty_is_incremental(self):
        prices = np.full((45, 7), 100.0)
        prices[5:12, 0] = 60.0
        obs = np.zeros((45, 35), np.float32)
        env = PortfolioEnv(prices, obs, 0, 44)
        env.reset()
        action = np.array([8] + [-8] * 7, np.float32)
        _, reward, _, _, info = env.step(action)
        self.assertAlmostEqual(reward, -2 * (info['max_drawdown'] - .25), places=5)
        _, reward2, terminated, _, _ = env.step(action)
        self.assertAlmostEqual(reward2, 0, places=6)
        self.assertTrue(terminated)


class PortableActorTests(unittest.TestCase):
    def test_export_contract_and_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            actor = make_actor()
            torch.save(actor.state_dict(), path / 'actor.pt')
            atomic_json(path / 'policy.json', {'schema_version': 1, 'obs_dim': 35,
                'asset_order': ASSET_ORDER, 'net_arch': [32, 32],
                'obs_mean': [0] * 35, 'obs_scale': [1] * 35})
            frozen = load_actor(path)
            weights = frozen(np.zeros(35, np.float32))
            np.testing.assert_array_equal(weights, frozen(np.zeros(35, np.float32)))
            self.assertEqual(weights.shape, (8,))
            self.assertAlmostEqual(weights.sum(), 1, places=12)
            with self.assertRaises(ValueError):
                frozen(np.full(35, np.nan))

    def test_extreme_logits_and_cash_are_bounded(self):
        weights = logits_to_weights([1000] + [-1000] * 7)
        self.assertTrue(np.all(weights >= 0))
        self.assertTrue(np.all(weights <= 1))
        self.assertAlmostEqual(weights.sum(), 1)


if __name__ == '__main__':
    unittest.main()
