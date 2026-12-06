"""Fast unit tests for the RL trainer's data and selection helpers."""

import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.rl.train import (
    fit_observation_normalizer,
    logits_to_weights,
    pilot_configurations,
    select_best_qualifying,
    ObservationNormalizer,
    _TrainingClock,
    _publish_release,
    _parse_args,
    _utc_from_epoch,
    _validate_training_data,
    train,
)


class TestRLTrainingHelpers(unittest.TestCase):
    def test_normalizer_uses_only_inclusive_training_rows(self):
        observations = np.zeros((8, 35), dtype=np.float32)
        observations[:4, 0] = [1.0, 3.0, 5.0, 7.0]
        observations[4:, 0] = 10_000.0
        normalizer = fit_observation_normalizer(observations, 0, 3)

        self.assertAlmostEqual(float(normalizer.mean[0]), 4.0)
        self.assertAlmostEqual(float(normalizer.scale[0]), np.std([1.0, 3.0, 5.0, 7.0]))
        self.assertEqual(float(normalizer.scale[1]), 1.0)
        self.assertAlmostEqual(float(normalizer.normalize(observations[0])[0]), -3.0 / np.std([1, 3, 5, 7]), places=6)

    def test_logits_are_clipped_and_softmaxed_to_eight_weights(self):
        weights = logits_to_weights(np.array([100.0, -100.0, 0.0, 1, 2, 3, 4, 5]))

        self.assertEqual(weights.shape, (8,))
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights >= 0.0))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)
        self.assertGreater(float(weights[0]), float(weights[1]))

    def test_logits_reject_wrong_shape_and_non_finite_values(self):
        with self.assertRaises(ValueError):
            logits_to_weights(np.zeros(7))
        with self.assertRaises(ValueError):
            logits_to_weights(np.array([0, 0, 0, 0, 0, 0, 0, np.nan]))

    def test_pilot_grid_has_all_seed_learning_rate_entropy_pairs(self):
        configurations = pilot_configurations()

        self.assertEqual(len(configurations), 12)
        self.assertEqual(len({(item["seed"], item["learning_rate"], item["ent_coef"]) for item in configurations}), 12)

    def test_selection_uses_only_qualifying_validation_candidates(self):
        candidates = [
            {"candidate": "dd-fail", "metrics": {"qualifies": False, "mean_log_wealth": 9.0}},
            {"candidate": "lower-score", "metrics": {"qualifies": True, "mean_log_wealth": 0.1}},
            {"candidate": "winner", "metrics": {"qualifies": True, "mean_log_wealth": 0.2}},
        ]

        self.assertEqual(select_best_qualifying(candidates)["candidate"], "winner")
        self.assertIsNone(select_best_qualifying(candidates[:1]))

    def test_prepared_data_requires_aligned_inclusive_splits(self):
        data = {
            "observations": np.zeros((6, 35), dtype=np.float32),
            "prices": np.ones((6, 7), dtype=np.float32),
            "dates": [str(index) for index in range(6)],
            "train_start_idx": 0,
            "train_end_idx": 1,
            "val_start_idx": 2,
            "val_end_idx": 3,
            "test_start_idx": 4,
            "test_end_idx": 5,
            "signals_dir": "signals",
        }
        _validate_training_data(data)

        data["val_start_idx"] = 1
        with self.assertRaises(ValueError):
            _validate_training_data(data)

    def test_training_clock_restore_keeps_original_wall_deadlines(self):
        started = time.time() - 600.0
        optimizer_deadline = started + 8 * 3600.0
        hard_deadline = started + 12 * 3600.0
        status = {
            "started_at": _utc_from_epoch(started),
            "optimizer_deadline_at": _utc_from_epoch(optimizer_deadline),
            "hard_deadline_at": _utc_from_epoch(hard_deadline),
        }

        clock = _TrainingClock(12.0, 10.5)
        self.assertTrue(clock.restore(status))
        observed_deadline = clock.optimization_deadline
        expected_deadline = time.monotonic() + max(0.0, optimizer_deadline - time.time())
        self.assertAlmostEqual(observed_deadline, expected_deadline, delta=0.1)
        self.assertEqual(clock.started_at, status["started_at"])

    def test_cli_keeps_signal_cuda_and_defaults_ppo_policy_to_cpu(self):
        with mock.patch("sys.argv", ["train.py", "--data", "data.csv", "--run-dir", "runs/ppo"]):
            args = _parse_args()
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.policy_device, "cpu")

        with mock.patch(
            "sys.argv",
            ["train.py", "--data", "data.csv", "--run-dir", "runs/ppo", "--policy-device", "cuda"],
        ):
            args = _parse_args()
        self.assertEqual(args.policy_device, "cuda")

    def test_release_updates_run_root_pointer_and_cleans_failed_staging(self):
        normalizer = ObservationNormalizer(np.zeros(35, np.float32), np.ones(35, np.float32))
        metrics = {"qualifies": False, "max_drawdown": 0.31, "mean_log_wealth": 0.02}
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            releases = run_dir / "releases"
            signals = run_dir / "signals"
            signals.mkdir()
            (signals / "bundle.json").write_text("{}", encoding="utf-8")
            training_recovery = signals / ".training"
            training_recovery.mkdir()
            (training_recovery / "optimizer.pt").write_bytes(b"optimizer")
            (signals / "training_history.json").write_text("[]", encoding="utf-8")

            def fake_export(_model, directory, _mean, _scale):
                (Path(directory) / "actor.pt").write_bytes(b"actor")
                (Path(directory) / "policy.json").write_text("{}", encoding="utf-8")

            with mock.patch("src.rl.common.export_actor", side_effect=fake_export):
                release_id = _publish_release(
                    object(), normalizer, signals, releases, metrics, False, "latest_tested"
                )
            self.assertEqual(json.loads((run_dir / "latest.json").read_text())["release_id"], release_id)
            manifest = json.loads((releases / release_id / "manifest.json").read_text())
            self.assertFalse(manifest["qualification"]["risk_qualified"])
            self.assertEqual(manifest["qualification"]["role"], "latest_tested")
            published_signals = releases / release_id / "signals"
            self.assertFalse((published_signals / ".training").exists())
            self.assertTrue((published_signals / "training_history.json").is_file())

            with mock.patch("src.rl.common.export_actor", side_effect=fake_export), mock.patch(
                "src.rl.train.shutil.copytree", side_effect=OSError("copy interrupted")
            ):
                with self.assertRaises(OSError):
                    _publish_release(
                        object(), normalizer, signals, releases, metrics, False, "latest_tested"
                    )
            self.assertFalse(any(path.name.endswith(".staging") for path in releases.iterdir()))

    @unittest.skipUnless(
        importlib.util.find_spec("gymnasium") and importlib.util.find_spec("stable_baselines3"),
        "requires the optional PPO training dependencies",
    )
    def test_smoke_uses_real_ppo_and_exports_frozen_test_diagnostics(self):
        rng = np.random.default_rng(11)
        row_count = 220
        observations = rng.normal(size=(row_count, 35)).astype(np.float32)
        prices = np.cumprod(1.0 + rng.normal(0.0002, 0.002, size=(row_count, 7)), axis=0).astype(np.float32)
        dates = [f"2008-01-{(index % 28) + 1:02d}" for index in range(row_count)]

        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            data = {
                "observations": observations,
                "prices": prices,
                "dates": dates,
                "train_start_idx": 0,
                "train_end_idx": 119,
                "val_start_idx": 120,
                "val_end_idx": 169,
                "test_start_idx": 170,
                "test_end_idx": 219,
            }
            cash = np.zeros(8, dtype=np.float32)
            cash[-1] = 1.0
            baseline = {
                "cash_baseline": {index: cash.copy() for index in range(row_count)},
            }
            def prepare_synthetic_data(_data_path, requested_run_dir, **_kwargs):
                signals_dir = Path(requested_run_dir) / "signals"
                signals_dir.mkdir(parents=True, exist_ok=True)
                (signals_dir / "specialist.txt").write_text("synthetic", encoding="utf-8")
                return {**data, "signals_dir": str(signals_dir)}

            with mock.patch("src.rl.signals.prepare_training_data", side_effect=prepare_synthetic_data), mock.patch(
                "src.rl.train._build_baseline_weights", return_value=(baseline, {})
            ):
                result = train(
                    data_path=Path(temporary) / "synthetic.csv",
                    run_dir=run_dir,
                    device="cpu",
                    max_hours=0.1,
                    publication_seconds=1,
                    epochs=1,
                    smoke=True,
                )

            self.assertEqual(result["state"], "completed")
            self.assertTrue((run_dir / "champion" / "actor.pt").is_file())
            self.assertTrue((run_dir / "selection.json").is_file())
            self.assertTrue((run_dir / "test_diagnostics.json").is_file())

    @unittest.skipUnless(
        importlib.util.find_spec("gymnasium") and importlib.util.find_spec("stable_baselines3"),
        "requires the optional PPO training dependencies",
    )
    def test_interrupted_ppo_pilot_is_checkpointed_but_not_selected(self):
        from stable_baselines3.common.callbacks import BaseCallback

        class StopAfterOneRollout(BaseCallback):
            def _on_step(self):
                return self.num_timesteps < 1024

        rng = np.random.default_rng(19)
        row_count = 220
        data = {
            "observations": rng.normal(size=(row_count, 35)).astype(np.float32),
            "prices": np.cumprod(1.0 + rng.normal(0.0002, 0.002, size=(row_count, 7)), axis=0).astype(np.float32),
            "dates": [f"2008-{(index // 28) + 1:02d}-{(index % 28) + 1:02d}" for index in range(row_count)],
            "train_start_idx": 0,
            "train_end_idx": 119,
            "val_start_idx": 120,
            "val_end_idx": 169,
            "test_start_idx": 170,
            "test_end_idx": 219,
        }

        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            cash = np.zeros(8, dtype=np.float32)
            cash[-1] = 1.0
            baseline = {"cash": {index: cash.copy() for index in range(row_count)}}
            def prepare_synthetic_data(_data_path, requested_run_dir, **_kwargs):
                signals_dir = Path(requested_run_dir) / "signals"
                signals_dir.mkdir(parents=True, exist_ok=True)
                (signals_dir / "specialist.txt").write_text("synthetic", encoding="utf-8")
                return {**data, "signals_dir": str(signals_dir)}

            with mock.patch("src.rl.signals.prepare_training_data", side_effect=prepare_synthetic_data), mock.patch(
                "src.rl.train._build_baseline_weights", return_value=(baseline, {})
            ), mock.patch(
                "src.rl.train._checkpoint_callback", side_effect=lambda *_args, **_kwargs: StopAfterOneRollout()
            ):
                result = train(
                    data_path=Path(temporary) / "synthetic.csv",
                    run_dir=run_dir,
                    device="cpu",
                    max_hours=0.1,
                    epochs=1,
                    smoke=True,
                )

            self.assertEqual(result["state"], "pilot_incomplete")
            self.assertEqual(result["evaluations"], [])
            self.assertTrue((run_dir / "recovery" / "seed-17_lr-0.0001_ent-0.zip").is_file())
            self.assertFalse((run_dir / "champion" / "actor.pt").exists())


if __name__ == "__main__":
    unittest.main()
