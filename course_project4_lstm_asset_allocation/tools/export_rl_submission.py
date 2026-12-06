"""Build a minimal self-contained frozen RL inference package."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

from src.rl.registry import InvalidRelease, validate_release_bundle


ROOT = Path(__file__).resolve().parents[1]
_RL_MODULES = ("__init__.py", "common.py", "signals.py", "registry.py")
_STARTER_FILES = ("__init__.py", "server_template.py", "rl_server.py")


def _copy_file(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError("submission source contains a missing or symbolic-link file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _write_readme(package_root: Path, release_id: str) -> None:
    readme = f"""# Frozen RL allocation predictor

This package serves the verified PPO release `{release_id}` as a standalone,
offline inference API.

The API requires the included trained release at startup. It does not fall back
to a bootstrap model, watch for new releases, or run a release publisher. Its
only route is `POST /predict`, which uses the same 252-row request and eight-
weight response contract as the main package API. Successful responses include
`X-RL-Model-Version`.

## Run

Use Python 3.11 or newer. From this package directory, install the included
runtime dependencies and run the loopback-only service:

```sh
python -m pip install -r requirements.txt
QUANT_RL_ROOT="$PWD/rl_releases" python -m uvicorn starter.rl_server:app --host 127.0.0.1 --port 8745
```

The included `data/market_data.csv` file is the public dataset window used to
warm and verify inference at startup.
"""
    (package_root / "README.md").write_text(readme, encoding="utf-8")


def _copy_inference_sources(package_root: Path, project_root: Path) -> None:
    source_root = project_root / "src"
    target_root = package_root / "src"
    target_root.mkdir()
    _copy_file(source_root / "__init__.py", target_root / "__init__.py")

    # server_template is imported for its shared request and response models;
    # copy its flat src dependencies but omit unrelated RL training modules.
    for source in sorted(source_root.glob("*.py")):
        if source.name == "__init__.py":
            continue
        _copy_file(source, target_root / source.name)

    target_rl = target_root / "rl"
    target_rl.mkdir()
    source_rl = source_root / "rl"
    for filename in _RL_MODULES:
        _copy_file(source_rl / filename, target_rl / filename)

    target_starter = package_root / "starter"
    target_starter.mkdir()
    source_starter = project_root / "starter"
    for filename in _STARTER_FILES:
        _copy_file(source_starter / filename, target_starter / filename)

    _copy_file(
        source_starter / "requirements_api.txt",
        package_root / "requirements.txt",
    )
    _copy_file(
        project_root / "data" / "market_data.csv",
        package_root / "data" / "market_data.csv",
    )


def export_submission(
    release_root: str | Path,
    release_id: str,
    output: str | Path,
    *,
    project_root: str | Path = ROOT,
) -> Path:
    """Export a single validated immutable release into a fresh package dir."""
    release_root = Path(release_root).expanduser()
    output_path = Path(output).expanduser().absolute()
    project_root = Path(project_root).resolve()
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError("submission output directory must be new")
    if not isinstance(release_id, str) or not release_id:
        raise ValueError("release_id is required")

    bundle, _manifest = validate_release_bundle(release_root, release_id)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.staging-", dir=output_path.parent))
    try:
        _copy_inference_sources(staging, project_root)

        local_release_root = staging / "rl_releases"
        local_release_root.mkdir()
        copied_bundle = local_release_root / release_id
        shutil.copytree(bundle, copied_bundle, symlinks=False)
        # Verify the copied artifact independently before adding the pointer.
        validate_release_bundle(local_release_root, release_id)
        (local_release_root / "latest.json").write_text(
            json.dumps({"release_id": release_id}, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        (staging / "EXPORT.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "release_id": release_id,
                    "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        _write_readme(staging, release_id)
        os.replace(staging, output_path)
        try:
            descriptor = os.open(output_path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            pass
        return output_path
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", required=True, help="directory containing <release-id>/")
    parser.add_argument("--release-id", required=True, help="immutable trained release identifier")
    parser.add_argument("--output", required=True, help="new output directory for the frozen package")
    args = parser.parse_args(argv)
    try:
        output = export_submission(args.release_root, args.release_id, args.output)
    except (OSError, ValueError, InvalidRelease) as exc:
        parser.error(str(exc))
    print(f"Exported frozen RL release {args.release_id} to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
