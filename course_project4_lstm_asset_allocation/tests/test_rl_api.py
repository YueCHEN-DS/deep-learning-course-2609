"""Contract tests for the isolated RL routes and frozen offline entrypoint."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import Response

from starter import rl_server, server_template


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REQUEST = json.loads(
    (ROOT / "examples" / "sample_request_252.json").read_text(encoding="utf-8")
)
WEIGHTS = {
    "QQQ": 0.125,
    "SPY": 0.125,
    "IWM": 0.125,
    "IEF": 0.125,
    "TLT": 0.125,
    "GLD": 0.125,
    "SHY": 0.125,
    "CASH": 0.125,
}


class TestRLAPI(unittest.TestCase):
    def test_hybrid_service_uses_shared_response_contract_and_research_headers(self):
        request = server_template.PredictionRequest.model_validate(SAMPLE_REQUEST)
        service = SimpleNamespace(version="rl-hybrid-20261022-d412c28671f6", predict=lambda history: WEIGHTS)
        response = Response()
        with patch.object(server_template, "research_service", service):
            payload = server_template.predict_rl(request, response)

        validated = server_template.PredictionResponse.model_validate(payload)
        self.assertEqual(validated.model_dump(), {"weights": WEIGHTS})
        self.assertEqual(response.headers["X-RL-Model-Version"], "rl-hybrid-20261022-d412c28671f6")
        self.assertEqual(response.headers["X-RL-Experimental"], "true")
        self.assertEqual(response.headers["X-RL-Quality-Qualified"], "false")

    def test_unavailable_research_service_returns_503_without_stage7_fallback(self):
        request = server_template.PredictionRequest.model_validate(SAMPLE_REQUEST)
        response = Response()
        with (
            patch.object(server_template, "research_service", None),
            patch.object(server_template, "predict") as predict,
        ):
            with self.assertRaises(server_template.HTTPException) as raised:
                server_template.predict_rl(request, response)

        self.assertEqual(raised.exception.status_code, 503)
        predict.assert_not_called()

    def test_status_reports_only_sanitized_research_metadata(self):
        status = {
            "ready": True,
            "version": "rl-hybrid-20261022-d412c28671f6",
            "model_kind": "improved_hybrid",
            "experimental": True,
            "qualification": False,
            "cash_cap": 0.10,
            "metrics": {"mean_log_wealth": 0.12},
        }
        with patch.object(server_template, "_research_service_status", status):
            result = server_template.predict_rl_status()
        self.assertEqual(json.loads(result.body), status)
        self.assertNotIn("bundle_path", json.loads(result.body))
        self.assertNotIn("error", json.loads(result.body))

    def test_bad_optional_bundle_does_not_break_stage7_startup_or_health(self):
        fake_scaler = object()
        fake_ensemble = SimpleNamespace(seq_len=252)
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(server_template.FeatureScaler, "load", return_value=fake_scaler),
                patch.object(server_template.EightModelEnsemble, "load_ensemble", return_value=fake_ensemble),
                patch.object(server_template, "configured_bundle_root", return_value=Path(temporary) / "bundle"),
                patch.object(server_template, "stage7_artifact_hashes", return_value={
                    "artifacts/scaler_params.json": "a" * 64,
                }),
                patch.object(server_template, "load_research_service", side_effect=ValueError("private detail")),
            ):
                async def start():
                    async with server_template.lifespan(server_template.app):
                        self.assertIs(server_template.runtime_state["scaler"], fake_scaler)
                        self.assertIs(server_template.runtime_state["ensemble"], fake_ensemble)
                        self.assertIsNotNone(server_template.runtime_state["rule_engine"])
                        self.assertIsNone(server_template.research_service)
                        self.assertFalse(json.loads(server_template.predict_rl_status().body)["ready"])
                        health = server_template.health()
                        self.assertEqual(health.status_code, 200)
                        self.assertTrue(json.loads(health.body)["models"]["ensemble"])

                asyncio.run(start())

    def test_frozen_entrypoint_has_only_the_root_predict_route(self):
        paths = {
            (method, route.path)
            for route in rl_server.app.routes
            for method in (route.methods or set())
        }
        self.assertIn(("POST", "/predict"), paths)
        self.assertFalse(any(path.startswith("/predict-rl") for _, path in paths))

    def test_frozen_predict_uses_same_contract_and_model_version_header(self):
        request = server_template.PredictionRequest.model_validate(SAMPLE_REQUEST)
        active = SimpleNamespace(
            release_id="release-2026-02",
            predict=lambda history: WEIGHTS,
        )
        response = Response()
        with patch.object(rl_server.registry, "current", return_value=active):
            payload = rl_server.predict(request, response)

        validated = server_template.PredictionResponse.model_validate(payload)
        self.assertEqual(validated.model_dump(), {"weights": WEIGHTS})
        self.assertEqual(response.headers["X-RL-Model-Version"], "release-2026-02")

    def test_frozen_entrypoint_refuses_start_without_a_trained_release(self):
        async def start_without_release():
            async with rl_server.lifespan(rl_server.app):
                raise AssertionError("untrained frozen server unexpectedly started")

        with (
            patch.object(rl_server.registry, "reload_once", return_value=False),
            patch.object(rl_server.registry, "current", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "trained RL release is required"):
                asyncio.run(start_without_release())


if __name__ == "__main__":
    unittest.main()
