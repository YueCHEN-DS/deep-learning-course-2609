"""Focused validation tests for isolated improved-RL continuation planning."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from src.rl import improvement_train as trainer
from src.rl.improvement_continue import prepare_child_run


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ImprovementContinueTests(unittest.TestCase):
    def _parent_fixture(self, parent: Path, candidate: str | None = None) -> str:
        configs = trainer._candidate_configs()
        selected_config = next(
            config for config in configs if config["config_id"] == "hybrid-d0.10-lr3e-04"
        )
        candidate = candidate or trainer._run_name(selected_config, 123)
        now = datetime.now(timezone.utc)
        started = now - timedelta(minutes=15)
        optimizer = now + timedelta(minutes=25)
        hard = now + timedelta(minutes=35)
        _write_json(parent / "research_manifest.json", {
            "schema_version": 1,
            "trainer": "improvement_train_v1",
            "run_id": "parent-run-test",
            "source_run": "/tmp/source-signals",
            "data_path": "/tmp/market.csv",
            "cash_cap": 0.10,
            "research_only": True,
            "published": False,
        })
        _write_json(parent / "status.json", {
            "state": "not_improved",
            "training_started": True,
            "published": False,
            "started_at": _iso(started),
            "optimizer_deadline_at": _iso(optimizer),
            "hard_deadline_at": _iso(hard),
        })
        _write_json(parent / "selection.json", {
            "selected_by": "validation median",
            "test_used_for_selection": False,
            "selected_top_two": [selected_config["config_id"], "hybrid-d0.25-lr1e-04"],
        })

        for config in configs:
            for seed in trainer.SEEDS:
                name = trainer._run_name(config, seed)
                state_path = parent / "candidates" / name / "run_state.json"
                state = {
                    "config_id": config["config_id"],
                    "seed": seed,
                    "phase": "complete",
                    "num_timesteps": 894_976 if name == candidate else 1_000_448,
                    "pilot_complete": True,
                    "continuation_complete": True,
                    "stop_reason": "max_steps",
                    "best_val_score": 0.42,
                    "best_val_metrics": {"mean_log_wealth": 0.42, "max_drawdown": 0.10},
                    "best_qualified_score": 0.42,
                    "best_qualified_metrics": {"mean_log_wealth": 0.42, "max_drawdown": 0.10},
                    "no_improvement_checks": 0,
                    "evaluations": [{
                        "num_timesteps": 894_976 if name == candidate else 1_000_448,
                        "validation": {"mean_log_wealth": 0.42, "max_drawdown": 0.10},
                        "trace_file": f"candidates/{name}/traces/val_000894976.npz",
                    }],
                }
                _write_json(state_path, state)
                (state_path.parent / "last.zip").write_bytes(b"checkpoint")
                (state_path.parent / "traces" / "val_000894976.npz").parent.mkdir(parents=True, exist_ok=True)
                (state_path.parent / "traces" / "val_000894976.npz").write_bytes(b"validation trace")
                _write_json(state_path.parent / "evaluation_history.json", {"evaluations": state["evaluations"]})

        (parent / "result.json").write_text('{"should_not_be_read_or_copied": true}', encoding="utf-8")
        (parent / "test_baselines.json").write_text('{"test": "stale"}', encoding="utf-8")
        (parent / "selected_candidate").mkdir()
        (parent / "selected_candidate" / "test_trace.npz").write_bytes(b"stale test trace")
        (parent / "selected_candidate" / "actor.pt").write_bytes(b"preserve selected candidate artifacts")
        return candidate

    def test_child_copy_preserves_deadlines_and_validation_state_but_excludes_stale_test_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "parent"
            child = root / "child"
            parent.mkdir()
            candidate = self._parent_fixture(parent)
            parent_status_before = (parent / "status.json").read_bytes()
            parent_candidate_before = (parent / "candidates" / candidate / "run_state.json").read_bytes()
            other_state_bytes = {
                path.relative_to(parent): path.read_bytes()
                for path in (parent / "candidates").glob("*/run_state.json")
                if path.parent.name != candidate
            }

            plan = prepare_child_run(parent, child, candidate, 3_000_000)

            self.assertEqual(plan["effective_max_steps"], (3_000_000 // 1024) * 1024)
            self.assertEqual((parent / "status.json").read_bytes(), parent_status_before)
            self.assertEqual((parent / "candidates" / candidate / "run_state.json").read_bytes(), parent_candidate_before)
            self.assertTrue((parent / "result.json").is_file())
            self.assertTrue((parent / "selected_candidate" / "test_trace.npz").is_file())

            self.assertFalse((child / "result.json").exists())
            self.assertFalse((child / "test_baselines.json").exists())
            self.assertFalse((child / "selected_candidate").exists())
            selected_state = json.loads((child / "candidates" / candidate / "run_state.json").read_text())
            self.assertFalse(selected_state["continuation_complete"])
            self.assertIsNone(selected_state["stop_reason"])
            for relative, contents in other_state_bytes.items():
                self.assertEqual((child / relative).read_bytes(), contents)
            child_status = json.loads((child / "status.json").read_text())
            parent_status = json.loads(parent_status_before)
            for field in ("started_at", "optimizer_deadline_at", "hard_deadline_at"):
                self.assertEqual(child_status[field], parent_status[field])
            lineage = plan["child_manifest"]["continuation_lineage"]
            self.assertEqual(lineage["candidate_id"], candidate)
            self.assertEqual(lineage["effective_max_steps"], plan["effective_max_steps"])
            self.assertFalse(lineage["test_used_for_selection"])
            self.assertIn("other validation-selected continuation candidates", lineage["other_candidate_states"])
            self.assertTrue((parent / "selected_candidate" / "actor.pt").is_file())

    def test_rejects_existing_or_nested_child_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "parent"
            parent.mkdir()
            candidate = self._parent_fixture(parent)
            existing = root / "existing"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                prepare_child_run(parent, existing, candidate, 2_000_000)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                prepare_child_run(parent, parent / "nested", candidate, 2_000_000)

    def test_rejects_unselected_candidate_incomplete_parent_or_expired_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "parent"
            parent.mkdir()
            candidate = self._parent_fixture(parent)
            with self.assertRaisesRegex(ValueError, "top two"):
                prepare_child_run(parent, root / "bad-selection", "pure-d0.00-lr1e-04-seed17", 2_000_000)
            with self.assertRaisesRegex(ValueError, "exceed the candidate's current"):
                prepare_child_run(parent, root / "too-small", candidate, 800_000)

            status_path = parent / "status.json"
            status = json.loads(status_path.read_text())
            status["optimizer_deadline_at"] = _iso(datetime.now(timezone.utc) - timedelta(seconds=1))
            _write_json(status_path, status)
            with self.assertRaisesRegex(ValueError, "optimizer budget is exhausted"):
                prepare_child_run(parent, root / "expired", candidate, 2_000_000)


if __name__ == "__main__":
    unittest.main()
