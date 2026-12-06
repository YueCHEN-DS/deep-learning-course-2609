from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from starter import rl_server
from tools.export_rl_submission import export_submission


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REQUEST = json.loads(
    (ROOT / "examples" / "sample_request_252.json").read_text(encoding="utf-8")
)
ASSET_ORDER = ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY", "CASH"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_release(release_root: Path, release_id: str = "ppo-submission-test") -> Path:
    bundle = release_root / release_id
    signals_dir = bundle / "signals"
    signals_dir.mkdir(parents=True)
    (bundle / "actor.pt").write_bytes(b"test actor state dictionary")
    (bundle / "policy.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "obs_dim": 35,
                "asset_order": ASSET_ORDER,
                "net_arch": [32, 32],
                "activation": "tanh",
                "action_clip": [-8, 8],
                "obs_mean": [0.0] * 35,
                "obs_scale": [1.0] * 35,
            }
        ),
        encoding="utf-8",
    )
    (signals_dir / "bundle.dat").write_bytes(b"test complete signals bundle")
    manifest = {
        "schema_version": 1,
        "release_id": release_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_kind": "ppo",
        "asset_order": ASSET_ORDER,
        "metrics": {"sharpe": 0.7},
        "qualification": {"qualified": True},
        "files": {
            "actor.pt": _sha256(bundle / "actor.pt"),
            "policy.json": _sha256(bundle / "policy.json"),
            "signals/bundle.dat": _sha256(signals_dir / "bundle.dat"),
        },
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle


class TestRLSubmissionExport(unittest.TestCase):
    def test_exports_validated_release_and_only_offline_inference_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            temporary_root = Path(temporary)
            releases = temporary_root / "source-releases"
            _make_release(releases)
            output = export_submission(
                releases,
                "ppo-submission-test",
                temporary_root / "submission",
            )

            self.assertTrue((output / "rl_releases" / "latest.json").is_file())
            self.assertTrue((output / "rl_releases" / "ppo-submission-test" / "manifest.json").is_file())
            self.assertEqual(
                json.loads((output / "rl_releases" / "latest.json").read_text()),
                {"release_id": "ppo-submission-test"},
            )
            self.assertEqual(
                (output / "rl_releases" / "ppo-submission-test" / "actor.pt").read_bytes(),
                (releases / "ppo-submission-test" / "actor.pt").read_bytes(),
            )
            self.assertEqual(
                {path.name for path in (output / "src" / "rl").iterdir()},
                {"__init__.py", "common.py", "signals.py", "registry.py"},
            )
            self.assertTrue((output / "starter" / "rl_server.py").is_file())
            self.assertTrue((output / "starter" / "server_template.py").is_file())
            self.assertTrue((output / "data" / "market_data.csv").is_file())
            self.assertTrue((output / "requirements.txt").is_file())
            readme = (output / "README.md").read_text(encoding="utf-8")
            self.assertIn("QUANT_RL_ROOT=\"$PWD/rl_releases\" python -m uvicorn", readme)
            self.assertIn("--host 127.0.0.1 --port 8745", readme)
            self.assertFalse((output / "artifacts").exists())
            self.assertFalse((output / "tools").exists())
            self.assertFalse((output / "src" / "rl" / "train.py").exists())
            self.assertFalse((output / "src" / "rl" / "environment.py").exists())

            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import starter.rl_server as appmod; "
                    "print(sorted((m, r.path) for r in appmod.app.routes "
                    "for m in (r.methods or set())))",
                ],
                cwd=output,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("('POST', '/predict')", result.stdout)
            self.assertNotIn("predict-rl", result.stdout)

    def test_export_rejects_invalid_release_and_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            releases = root / "releases"
            bundle = _make_release(releases)
            (bundle / "actor.pt").write_bytes(b"tampered")
            output = root / "not-created"
            with self.assertRaisesRegex(ValueError, "checksum"):
                export_submission(releases, "ppo-submission-test", output)
            self.assertFalse(output.exists())

            existing = root / "existing"
            existing.mkdir()
            with self.assertRaisesRegex(FileExistsError, "must be new"):
                export_submission(releases, "ppo-submission-test", existing)


class TestFrozenRLHTTPValidation(unittest.TestCase):
    def test_invalid_252_extra_boolean_date_and_nan_json_bodies_return_422(self):
        active = SimpleNamespace(release_id="trained-test", predict=lambda _history: {})
        too_short = deepcopy(SAMPLE_REQUEST)
        too_short["history"] = too_short["history"][:-1]
        extra = deepcopy(SAMPLE_REQUEST)
        extra["unknown"] = 1
        boolean = deepcopy(SAMPLE_REQUEST)
        boolean["history"][0]["QQQ"] = True
        bad_date = deepcopy(SAMPLE_REQUEST)
        bad_date["as_of_date"] = "2023-13-40"
        not_finite = deepcopy(SAMPLE_REQUEST)
        not_finite["history"][0]["QQQ"] = float("nan")

        bodies = [
            json.dumps(payload).encode("utf-8")
            for payload in (too_short, extra, boolean, bad_date)
        ]
        bodies.append(json.dumps(not_finite, allow_nan=True).encode("utf-8"))

        with (
            patch.object(rl_server.registry, "reload_once", return_value=False),
            patch.object(rl_server.registry, "current", return_value=active),
            TestClient(rl_server.app, raise_server_exceptions=False) as client,
        ):
            for body in bodies:
                response = client.post(
                    "/predict", content=body, headers={"Content-Type": "application/json"}
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIsInstance(response.json().get("detail"), list)


if __name__ == "__main__":
    unittest.main()
