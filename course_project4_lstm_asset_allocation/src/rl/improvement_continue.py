"""Continue one validation-selected improved-RL candidate in a child run.

This research-only driver preserves the parent run byte-for-byte, copies its
resumable candidate state into a fresh child, and invokes the existing trainer
with a larger absolute PPO-step ceiling. It does not use parent test results
for selection and does not publish an actor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence


ACCEPTED_PARENT_STATES = {"not_improved", "qualified_research_candidate"}
ROLLOUT_QUANTUM = 8 * 128


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _trainer_module():
    # Keep imports local so tests and help work in environments without SB3.
    from src.rl import improvement_train
    return improvement_train


def _candidate_catalog(trainer) -> dict[str, tuple[dict[str, Any], int]]:
    return {
        trainer._run_name(config, seed): (config, seed)
        for config in trainer._candidate_configs()
        for seed in trainer.SEEDS
    }


def _parse_deadlines(status: Mapping[str, Any]) -> tuple[float, float, float]:
    parse = _trainer_module()._parse_utc_epoch
    started = parse(status.get("started_at"))
    optimizer = parse(status.get("optimizer_deadline_at"))
    hard = parse(status.get("hard_deadline_at"))
    if started is None or optimizer is None or hard is None:
        raise ValueError("parent status is missing persistent start/optimizer/hard deadlines")
    if not started < optimizer <= hard:
        raise ValueError("parent status deadlines are not ordered")
    now = time.time()
    if optimizer <= now or hard - now <= _trainer_module().FINALIZATION_RESERVE_SECONDS:
        raise ValueError("parent's original optimizer budget is exhausted or finalization reserve has begun")
    max_hours = (hard - started) / 3600.0
    optimizer_hours = (optimizer - started) / 3600.0
    if not 0 < max_hours <= _trainer_module().HARD_MAX_HOURS + 1e-9:
        raise ValueError("parent hard deadline exceeds the trainer's original 12-hour ceiling")
    if optimizer_hours > max_hours - _trainer_module().FINALIZATION_RESERVE_SECONDS / 3600.0 + 1e-9:
        raise ValueError("parent optimizer deadline does not preserve the required finalization reserve")
    return started, optimizer, hard


def _preflight_parent(parent: Path, candidate_id: str, max_steps: int) -> dict[str, Any]:
    if not parent.is_dir():
        raise NotADirectoryError(parent)
    if any(path.is_symlink() for path in parent.rglob("*")):
        raise ValueError("parent run must not contain symlinks")
    manifest_path = parent / "research_manifest.json"
    status_path = parent / "status.json"
    selection_path = parent / "selection.json"
    if not all(path.is_file() for path in (manifest_path, status_path, selection_path)):
        raise FileNotFoundError("parent is missing its research manifest, status, or validation selection")
    manifest = _read_json(manifest_path)
    status = _read_json(status_path)
    selection = _read_json(selection_path)
    if manifest.get("schema_version") != 1 or manifest.get("trainer") != "improvement_train_v1":
        raise ValueError("parent is not a recognized improved-RL trainer run")
    if manifest.get("published") is not False or manifest.get("research_only") is not True:
        raise ValueError("parent must remain an unpublished research-only run")
    if status.get("state") not in ACCEPTED_PARENT_STATES or status.get("published") is True:
        raise ValueError(f"parent status is not a completed unpublished run: {status.get('state')}")
    if selection.get("test_used_for_selection") is not False:
        raise ValueError("parent selection is not explicitly validation-only")

    trainer = _trainer_module()
    catalog = _candidate_catalog(trainer)
    if candidate_id not in catalog:
        raise ValueError(f"candidate must be an exact known candidate id: {candidate_id}")
    config, seed = catalog[candidate_id]
    selected_configs = selection.get("selected_top_two")
    if not isinstance(selected_configs, list) or config["config_id"] not in selected_configs:
        raise ValueError("requested candidate's config is not in the parent's validation-selected top two")
    if len(selected_configs) != 2 or len(set(selected_configs)) != 2:
        raise ValueError("parent validation selection must contain exactly two distinct configs")

    candidate_states = {}
    for known_id, (known_config, known_seed) in catalog.items():
        path = parent / "candidates" / known_id / "run_state.json"
        if not path.is_file():
            raise FileNotFoundError(f"parent is missing candidate state: {path}")
        state = _read_json(path)
        if state.get("config_id") != known_config["config_id"] or int(state.get("seed", -1)) != known_seed:
            raise ValueError(f"candidate state identity mismatch: {path}")
        if not state.get("pilot_complete"):
            raise ValueError(f"parent has an incomplete pilot; refusing to rerun its search: {known_id}")
        if not (parent / "candidates" / known_id / "last.zip").is_file():
            raise FileNotFoundError(f"parent candidate checkpoint is missing: {known_id}")
        candidate_states[known_id] = state

    for known_id, (known_config, _) in catalog.items():
        if known_config["config_id"] in selected_configs and known_id != candidate_id:
            if not candidate_states[known_id].get("continuation_complete"):
                raise ValueError(
                    f"other validation-selected candidate continuation is not complete: {known_id}"
                )

    state = candidate_states[candidate_id]
    steps = int(state.get("num_timesteps", -1))
    if steps < 0 or max_steps <= steps:
        raise ValueError(f"max-steps must exceed the candidate's current {steps} absolute timesteps")
    if not isinstance(state.get("evaluations"), list) or not state["evaluations"]:
        raise ValueError("requested candidate has no saved validation evaluation history")
    latest = max(state["evaluations"], key=lambda item: int(item.get("num_timesteps", -1)))
    validation = latest.get("validation")
    if not isinstance(validation, Mapping) or not isinstance(validation.get("mean_log_wealth"), (int, float)):
        raise ValueError("latest candidate record has no validation score")
    if not math.isfinite(float(validation["mean_log_wealth"])):
        raise ValueError("latest candidate validation score is not finite")
    started, optimizer, hard = _parse_deadlines(status)
    effective_steps = (int(max_steps) // ROLLOUT_QUANTUM) * ROLLOUT_QUANTUM
    if effective_steps <= steps:
        raise ValueError("rollout-aligned max-steps does not exceed the existing candidate checkpoint")
    return {
        "manifest": manifest,
        "status": status,
        "selection": selection,
        "candidate_states": candidate_states,
        "candidate_id": candidate_id,
        "candidate_config": config,
        "candidate_seed": seed,
        "parent_timesteps": steps,
        "parent_latest_validation": dict(validation),
        "parent_latest_validation_timesteps": int(latest["num_timesteps"]),
        "requested_max_steps": int(max_steps),
        "effective_max_steps": effective_steps,
        "started_epoch": started,
        "optimizer_deadline_epoch": optimizer,
        "hard_deadline_epoch": hard,
    }


def _copy_ignore(parent: Path):
    def ignore(directory: str, names: list[str]) -> set[str]:
        relative = Path(directory).resolve().relative_to(parent).as_posix()
        excluded: set[str] = set()
        if relative == ".":
            excluded.update(
                name for name in ("result.json", "test_baselines.json", "selected_candidate")
                if name in names
            )
        return excluded
    return ignore


def prepare_child_run(
    parent_run: str | Path,
    run_dir: str | Path,
    candidate_id: str,
    max_steps: int,
) -> dict[str, Any]:
    """Copy an eligible parent run and prepare a single-candidate extension."""
    parent = Path(parent_run).expanduser().resolve()
    child = Path(run_dir).expanduser().resolve()
    if child.exists() or child.is_symlink():
        raise FileExistsError(f"child run directory must be fresh: {child}")
    if parent == child or parent in child.parents or child in parent.parents:
        raise ValueError("parent and child run directories must be disjoint, with no nesting")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise ValueError("max-steps must be a positive integer absolute timestep ceiling")

    plan = _preflight_parent(parent, candidate_id, max_steps)
    child.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{child.name}.continue-", dir=child.parent))
    try:
        shutil.copytree(parent, staging, ignore=_copy_ignore(parent), dirs_exist_ok=True)
        candidate_catalog = _candidate_catalog(_trainer_module())
        for known_id in candidate_catalog:
            if known_id != candidate_id:
                continue
            state_path = staging / "candidates" / known_id / "run_state.json"
            state = _read_json(state_path)
            state["continuation_complete"] = False
            state["stop_reason"] = None
            _atomic_json(state_path, state)

        driver_path = Path(__file__).resolve()
        manifest_path = staging / "research_manifest.json"
        manifest = _read_json(manifest_path)
        parent_status = plan["status"]
        lineage = {
            "protocol": "validation_selected_single_candidate_extension_v1",
            "parent_run": str(parent),
            "parent_run_id": plan["manifest"].get("run_id"),
            "parent_manifest_sha256": _sha256(parent / "research_manifest.json"),
            "parent_status_sha256": _sha256(parent / "status.json"),
            "candidate_id": candidate_id,
            "config_id": plan["candidate_config"]["config_id"],
            "seed": plan["candidate_seed"],
            "parent_num_timesteps": plan["parent_timesteps"],
            "parent_latest_validation_timesteps": plan["parent_latest_validation_timesteps"],
            "parent_latest_validation_mean_log_wealth": float(plan["parent_latest_validation"]["mean_log_wealth"]),
            "selection_source": "parent selection.json validation-only top-two; exact candidate explicitly supplied",
            "test_used_for_selection": False,
            "other_candidate_states": "preserved byte-for-byte; other validation-selected continuation candidates must already be complete",
            "driver_path": str(driver_path),
            "driver_sha256": _sha256(driver_path),
            "requested_max_steps": plan["requested_max_steps"],
            "effective_max_steps": plan["effective_max_steps"],
            "rollout_quantum": ROLLOUT_QUANTUM,
            "original_started_at": parent_status["started_at"],
            "original_optimizer_deadline_at": parent_status["optimizer_deadline_at"],
            "original_hard_deadline_at": parent_status["hard_deadline_at"],
            "published": False,
            "research_only": True,
        }
        manifest["continuation_lineage"] = lineage
        manifest["run_id"] = f"{manifest.get('run_id', 'improvement')}-child-{_sha256(driver_path)[:8]}-{int(time.time())}"
        _atomic_json(manifest_path, manifest)

        status = _read_json(staging / "status.json")
        # Preserve the original absolute deadlines; only mark this child ready.
        status["state"] = "continuation_child_ready"
        status["continuation_parent_run"] = str(parent)
        status["continuation_candidate"] = candidate_id
        status["continuation_max_steps"] = plan["effective_max_steps"]
        status["published"] = False
        _atomic_json(staging / "status.json", status)
        os.replace(staging, child)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    plan["child_run"] = child
    plan["child_manifest"] = _read_json(child / "research_manifest.json")
    return plan


def run_extension(
    parent_run: str | Path,
    run_dir: str | Path,
    candidate_id: str,
    max_steps: int,
    *,
    policy_device: str = "cpu",
) -> dict[str, Any]:
    """Prepare a child and run only its validation-selected extension."""
    plan = prepare_child_run(parent_run, run_dir, candidate_id, max_steps)
    trainer = _trainer_module()
    previous_cap = trainer.MAX_TRAIN_STEPS
    trainer.MAX_TRAIN_STEPS = plan["effective_max_steps"]
    try:
        parent_manifest = plan["manifest"]
        args = argparse.Namespace(
            source_run=parent_manifest["source_run"],
            data=parent_manifest["data_path"],
            run_dir=str(plan["child_run"]),
            cash_cap=float(parent_manifest["cash_cap"]),
            max_hours=(plan["hard_deadline_epoch"] - plan["started_epoch"]) / 3600.0,
            optimizer_hours=(plan["optimizer_deadline_epoch"] - plan["started_epoch"]) / 3600.0,
            policy_device=policy_device,
            resume=True,
            prepare_only=False,
            smoke=False,
        )
        result = trainer.train_run(args, started_wall=plan["started_epoch"])
    finally:
        trainer.MAX_TRAIN_STEPS = previous_cap
    return {
        "state": "continuation_finished",
        "published": False,
        "research_only": True,
        "child_run": str(plan["child_run"]),
        "candidate_id": candidate_id,
        "requested_max_steps": plan["requested_max_steps"],
        "effective_max_steps": plan["effective_max_steps"],
        "trainer_result": result,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", required=True, help="Completed improved-RL research run to copy read-only")
    parser.add_argument("--run-dir", required=True, help="Fresh sibling/independent child-run directory")
    parser.add_argument("--candidate", required=True, help="Exact validation-selected candidate id, including seed")
    parser.add_argument("--max-steps", required=True, type=int,
                        help="New absolute timestep ceiling, rollout-aligned down to a multiple of 1024")
    parser.add_argument("--policy-device", default="cpu", help="PPO device (defaults to CPU)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_extension(
        args.parent_run, args.run_dir, args.candidate, args.max_steps,
        policy_device=args.policy_device,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
