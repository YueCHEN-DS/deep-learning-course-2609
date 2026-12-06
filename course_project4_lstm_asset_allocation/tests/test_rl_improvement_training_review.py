"""Regression checks for improved-policy training and frozen export contracts."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features import ASSETS
from src.rl.improvement import (
    FEATURE_DIM,
    HYBRID_INPUT_DIM,
    ImprovedActor,
    actor_input,
    bounded_residual_allocation,
    build_improved_metadata,
    causal_market_features,
    direct_softmax_allocation,
    export_improved_actor,
    load_frozen_improved_actor,
    zero_cash_anchor,
)
from src.rl.improvement_train import (
    ACTION_DIM,
    _atomic_npz,
    _make_env_class,
    _trace_policy,
    fit_train_normalizer,
)


def market_history(rows: int = 252) -> pd.DataFrame:
    t = np.arange(rows, dtype=np.float64)
    frame = {
        asset: (80.0 + i * 17.0) * np.exp(0.0002 * (i - 3) * t + (0.001 + i * 0.0004) * np.sin(t / (5 + i)))
        for i, asset in enumerate(ASSETS)
    }
    frame["IRX"] = np.linspace(1.0, 4.0, rows)
    return pd.DataFrame(frame)


class ImprovedTrainingReviewTests(unittest.TestCase):
    def test_trace_policy_persists_exact_cash_cap_in_float64(self):
        class FixedActionHead(torch.nn.Module):
            def forward(self, values):
                actions = torch.zeros((len(values), ACTION_DIM), dtype=values.dtype, device=values.device)
                actions[:, -1] = 10.0
                return actions

        class ActorExtractor:
            def forward_actor(self, features):
                return features

        class Distribution:
            def __init__(self, count):
                self.count = count

            def entropy(self):
                return torch.zeros(self.count, dtype=torch.float32)

        class TinyPolicy:
            def __init__(self):
                self.action_net = FixedActionHead()
                self.mlp_extractor = ActorExtractor()

            def extract_features(self, observations):
                return observations

            def get_distribution(self, observations):
                return Distribution(len(observations))

        class TinyModel:
            device = torch.device("cpu")

            def __init__(self):
                self.policy = TinyPolicy()

        indices = np.asarray([0], dtype=np.int64)
        _, trace = _trace_policy(
            TinyModel(),
            np.zeros((1, FEATURE_DIM), dtype=np.float32),
            np.zeros((1, ACTION_DIM), dtype=np.float64),
            np.zeros(FEATURE_DIM, dtype=np.float32),
            np.ones(FEATURE_DIM, dtype=np.float32),
            np.asarray(["2020-01-02"], dtype="U10"),
            indices,
            {"input_dim": FEATURE_DIM, "action_mode": "direct_softmax", "component_delta": 0.0},
            cash_cap=0.10,
        )

        self.assertEqual(trace["weights"].dtype, np.float64)
        self.assertEqual(float(trace["weights"][0, -1]), 0.10)
        with tempfile.TemporaryDirectory() as temporary:
            trace_path = Path(temporary) / "policy_trace.npz"
            _atomic_npz(trace_path, **trace)
            with np.load(trace_path, allow_pickle=False) as saved:
                self.assertEqual(saved["weights"].dtype, np.float64)
                self.assertEqual(float(saved["weights"][0, -1]), 0.10)

    def test_public_allocation_and_metadata_paths_reject_cash_above_ten_percent(self):
        with self.assertRaises(ValueError):
            direct_softmax_allocation(np.zeros(8), cash_cap=0.100001)
        with self.assertRaises(ValueError):
            bounded_residual_allocation(np.full(7, 1 / 7), np.zeros(8), cash_cap=0.100001)
        with self.assertRaises(ValueError):
            build_improved_metadata(
                cash_cap=0.100001,
                component_delta=0.10,
                anchor_identity="test",
                anchor_file_identities={},
            )

    def test_frozen_loader_rejects_bundle_that_claims_more_than_ten_percent_cash(self):
        with tempfile.TemporaryDirectory() as directory:
            export_improved_actor(
                ImprovedActor(input_dim=FEATURE_DIM),
                directory,
                cash_cap=0.10,
                component_delta=0.10,
                action_mode="direct_softmax",
                anchor_identity="test",
                anchor_file_identities={},
            )
            metadata_path = Path(directory) / "improved_policy.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["cash_cap"] = 0.100001
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_frozen_improved_actor(directory)

    def test_direct_softmax_export_load_matches_the_saved_raw_head(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ImprovedActor(input_dim=FEATURE_DIM)
            with torch.no_grad():
                model.network[-1].bias.copy_(torch.tensor([0.5, -0.3, 0.1, 0.2, -0.2, 0.4, -0.1, 1.0]))
            export_improved_actor(
                model,
                directory,
                cash_cap=0.10,
                component_delta=0.0,
                action_mode="direct_softmax",
                anchor_identity="test",
                anchor_file_identities={},
                obs_mean=np.zeros(FEATURE_DIM),
                obs_scale=np.ones(FEATURE_DIM),
            )
            frozen = load_frozen_improved_actor(directory)
            observation = np.linspace(-0.5, 0.5, FEATURE_DIM, dtype=np.float32)
            with torch.inference_mode():
                raw_head = model(torch.from_numpy(observation)).numpy()
            expected = direct_softmax_allocation(raw_head, cash_cap=0.10)
            actual = frozen.allocate(observation)
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
            self.assertLessEqual(float(actual[-1]), 0.10 + 1e-10)
            self.assertGreaterEqual(float(actual[:7].sum()), 0.90 - 1e-10)

    def test_zero_residual_export_returns_the_valid_zero_cash_anchor_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ImprovedActor(input_dim=HYBRID_INPUT_DIM)
            with torch.no_grad():
                model.network[-1].weight.zero_()
                model.network[-1].bias.zero_()
            export_improved_actor(
                model,
                directory,
                cash_cap=0.10,
                component_delta=0.10,
                action_mode="bounded_residual",
                anchor_identity="test",
                anchor_file_identities={},
                input_dim=HYBRID_INPUT_DIM,
            )
            frozen = load_frozen_improved_actor(directory)
            observation = np.linspace(-0.25, 0.25, FEATURE_DIM, dtype=np.float32)
            anchor = np.asarray([0.30, 0.20, 0.15, 0.12, 0.10, 0.08, 0.05])
            allocation = frozen.allocate(observation, anchor)
            np.testing.assert_array_equal(allocation, np.r_[anchor, 0.0])

    def test_squashed_sb3_predict_matches_exported_actor_for_both_action_modes(self):
        try:
            import gymnasium as gym
            from stable_baselines3 import PPO
        except ImportError:
            self.skipTest("Gymnasium and Stable-Baselines3 are installed in the WSL training environment")

        from src.rl.improvement_train import _improvement_policy_kwargs, _squashed_policy_class

        class PredictionOnlyEnv(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self, input_dim):
                self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(input_dim,), dtype=np.float32)
                self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return np.zeros(self.observation_space.shape, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}

        policy_class = _squashed_policy_class()
        history = market_history()
        observation55 = np.linspace(-0.4, 0.4, FEATURE_DIM, dtype=np.float32)
        anchor = zero_cash_anchor(np.asarray([0.3, 0.2, 0.15, 0.12, 0.1, 0.08, 0.05, 0.0]), history)
        cases = (
            ("direct_softmax", FEATURE_DIM, 0.0, None),
            ("bounded_residual", HYBRID_INPUT_DIM, 0.10, anchor),
        )
        with tempfile.TemporaryDirectory() as temporary_root:
            for action_mode, input_dim, delta, selected_anchor in cases:
                with self.subTest(action_mode=action_mode):
                    env = PredictionOnlyEnv(input_dim)
                    ppo = PPO(
                        policy_class,
                        env,
                        n_steps=8,
                        batch_size=8,
                        n_epochs=1,
                        seed=19,
                        device="cpu",
                        verbose=0,
                        policy_kwargs=_improvement_policy_kwargs(torch),
                    )
                    model = ImprovedActor(input_dim=input_dim)
                    actor_net = ppo.policy.mlp_extractor.policy_net
                    model.load_state_dict({
                        "network.0.weight": actor_net[0].weight.detach().cpu(),
                        "network.0.bias": actor_net[0].bias.detach().cpu(),
                        "network.2.weight": actor_net[2].weight.detach().cpu(),
                        "network.2.bias": actor_net[2].bias.detach().cpu(),
                        "network.4.weight": ppo.policy.action_net.weight.detach().cpu(),
                        "network.4.bias": ppo.policy.action_net.bias.detach().cpu(),
                    }, strict=True)
                    model.eval()
                    raw_input = actor_input(observation55, selected_anchor, input_dim)
                    mean = np.linspace(-0.1, 0.1, input_dim, dtype=np.float32)
                    scale = np.linspace(0.8, 1.2, input_dim, dtype=np.float32)
                    normalized = np.clip((raw_input - mean) / scale, -10.0, 10.0).astype(np.float32)
                    predicted_action, _ = ppo.predict(normalized, deterministic=True)

                    bundle_path = Path(temporary_root) / action_mode
                    export_improved_actor(
                        model,
                        bundle_path,
                        cash_cap=0.10,
                        component_delta=delta,
                        action_mode=action_mode,
                        anchor_identity="SB3 parity smoke",
                        anchor_file_identities={},
                        input_dim=input_dim,
                        obs_mean=mean,
                        obs_scale=scale,
                    )
                    frozen = load_frozen_improved_actor(bundle_path)
                    frozen_raw = frozen.raw_action(observation55, selected_anchor)
                    np.testing.assert_allclose(np.tanh(frozen_raw), predicted_action, rtol=1e-5, atol=1e-6)
                    if action_mode == "direct_softmax":
                        expected = direct_softmax_allocation(predicted_action, cash_cap=0.10, action_is_squashed=True)
                        actual = frozen.allocate(observation55)
                    else:
                        expected = bounded_residual_allocation(
                            selected_anchor, predicted_action, delta=delta, cash_cap=0.10,
                            action_is_squashed=True,
                        )
                        actual = frozen.allocate(observation55, selected_anchor)
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
                    self.assertLessEqual(float(actual[-1]), 0.10 + 1e-10)
                    env.close()

    def test_environment_reward_matches_manual_next_close_21_session_wealth(self):
        try:
            import gymnasium as gym
        except ImportError:
            self.skipTest("Gymnasium is installed in the WSL training environment")

        rows = 80
        t = np.arange(rows, dtype=np.float64)
        prices = np.column_stack([
            (90.0 + 11.0 * asset) * np.exp(
                (asset - 3.0) * 0.00035 * t + 0.003 * np.sin(t / (4.0 + asset))
            )
            for asset in range(7)
        ])
        observations = np.zeros((rows, FEATURE_DIM), dtype=np.float32)
        anchor = np.asarray([0.36, 0.20, 0.14, 0.10, 0.08, 0.07, 0.05])
        anchors = np.tile(np.r_[anchor, 0.0], (rows, 1))
        env_class = _make_env_class(gym, gym.spaces)
        decision = 7
        env = env_class(
            prices, observations, anchors, 5, 60, np.zeros(FEATURE_DIM, dtype=np.float32),
            np.ones(FEATURE_DIM, dtype=np.float32), FEATURE_DIM, "bounded_residual",
            0.10, 0.10, phase=decision - 5,
        )
        env.reset(seed=5)
        action = np.asarray([0.8, -0.2, 0.5, -0.4, 0.2, 0.1, -0.6, 0.9])
        _, reward, terminated, _, info = env.step(action)
        env.close()

        execution_close = decision + 1
        holding_end_close = decision + 22
        manual_weights = bounded_residual_allocation(
            anchor, action, delta=0.10, cash_cap=0.10, action_is_squashed=True,
        )
        endpoint_relatives = prices[holding_end_close] / prices[execution_close]
        manual_policy_relative = float(endpoint_relatives @ manual_weights[:7] + manual_weights[7])
        manual_anchor_relative = float(endpoint_relatives @ anchor)
        manual_reward = 100.0 * (math.log(manual_policy_relative) - math.log(manual_anchor_relative))

        self.assertEqual(info["index"], decision)
        self.assertFalse(terminated)
        np.testing.assert_allclose(info["weights"], manual_weights, rtol=0, atol=1e-12)
        self.assertAlmostEqual(float(reward), manual_reward, places=10)

    def test_train_normalizer_does_not_change_when_validation_or_test_rows_change(self):
        rng = np.random.default_rng(17)
        observations = rng.normal(size=(100, 55)).astype(np.float32)
        anchors = rng.uniform(size=(100, 8))
        anchors[:, :7] /= anchors[:, :7].sum(axis=1, keepdims=True)
        anchors[:, 7] = 0.0
        first = fit_train_normalizer(observations, anchors, 0, 69, 63)

        changed = observations.copy()
        changed[70:] = rng.normal(loc=1e4, scale=100.0, size=changed[70:].shape)
        changed_anchors = anchors.copy()
        changed_anchors[70:] = rng.uniform(size=changed_anchors[70:].shape)
        second = fit_train_normalizer(changed, changed_anchors, 0, 69, 63)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_missing_irx_uses_fixed_fallback_without_backfilling(self):
        history = market_history()
        history["IRX"] = np.nan
        self.assertEqual(float(causal_market_features(history)[-1]), 0.0)

        history = market_history()
        history.loc[:149, "IRX"] = np.nan
        features = causal_market_features(history)
        # Row -127 is still in the leading gap; its fixed value is 0, while
        # the latest observed yield is 4, so backfilling would give a different result.
        self.assertAlmostEqual(float(features[-1]), 4.0, places=6)

    def test_all_nonpositive_momentum_uses_normalized_inverse_volatility(self):
        rows = 252
        t = np.arange(rows, dtype=np.float64)
        history = {}
        for index, asset in enumerate(ASSETS):
            amplitude = 0.0005 + index * 0.0007
            history[asset] = (100.0 + index) * np.exp(
                -0.01 * t + amplitude * np.sin(t / (4.0 + index))
            )
        history["IRX"] = np.full(rows, 2.0)
        frame = pd.DataFrame(history)

        actual = zero_cash_anchor(np.r_[np.zeros(7), 1.0], frame)
        vols = np.asarray([
            np.std(np.diff(np.log(frame[asset].to_numpy())[-63:]), ddof=1)
            for asset in ASSETS
        ])
        expected = (1.0 / vols) / np.sum(1.0 / vols)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
