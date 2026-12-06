"""Integration tests for FastAPI endpoints POST /predict and POST /predict-alternative."""
import copy
import json
import math
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.features import FeatureScaler, compute_raw_features, extract_api_sequence
from starter.server_template import PredictionResponse, app
from tools.api_smoke_test import validate_response

ROOT = Path(__file__).resolve().parents[1]


class TestAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        req_path = ROOT / "examples" / "sample_request_252.json"
        cls.sample_req = json.loads(req_path.read_text(encoding="utf-8"))
        cls.client = TestClient(app)

    def test_predict_endpoint(self):
        """Test POST /predict with sample_request_252.json."""
        with self.client as client:
            t0 = time.time()
            resp = client.post("/predict", json=self.sample_req)
            elapsed_ms = (time.time() - t0) * 1000

            self.assertEqual(resp.status_code, 200, f"Error: {resp.text}")
            data = resp.json()

            self.assertTrue(validate_response(data))

            print(f"\n[POST /predict] Latency: {elapsed_ms:.2f} ms")
            self.assertLess(elapsed_ms, 200.0, "Latency exceeded 200ms threshold")

    def test_predict_alternative_endpoint(self):
        """Test POST /predict-alternative with sample_request_252.json."""
        with self.client as client:
            t0 = time.time()
            resp = client.post("/predict-alternative", json=self.sample_req)
            elapsed_ms = (time.time() - t0) * 1000

            self.assertEqual(resp.status_code, 200, f"Error: {resp.text}")
            data = resp.json()

            self.assertTrue(validate_response(data))

            print(f"[POST /predict-alternative] Latency: {elapsed_ms:.2f} ms")
            self.assertLess(elapsed_ms, 200.0, "Latency exceeded 200ms threshold")

    def test_all_endpoints_accept_null_irx(self):
        """IRX is required as a field, but null is a supported missing observation."""
        request = copy.deepcopy(self.sample_req)
        request["history"][-1]["IRX"] = None
        with self.client as client:
            for endpoint in ("/predict", "/predict-alternative"):
                with self.subTest(endpoint=endpoint):
                    response = client.post(endpoint, json=request)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertTrue(validate_response(response.json()))

    def test_zero_vix_edges_remain_valid_on_every_endpoint(self):
        """Allowed zero VIX values must not create NaN ratios or pct changes."""
        all_zero_vix = copy.deepcopy(self.sample_req)
        for row in all_zero_vix["history"]:
            row["VIX"] = 0.0
            row["IRX"] = None

        prior_zero_vix = copy.deepcopy(self.sample_req)
        prior_zero_vix["history"][-2]["VIX"] = 0.0

        scaler = FeatureScaler.load(ROOT / "artifacts" / "scaler_params.json")
        raw_features = compute_raw_features(pd.DataFrame(all_zero_vix["history"]))
        self.assertTrue(np.isfinite(raw_features.iloc[-60:].to_numpy()).all())
        self.assertTrue((raw_features["VIX_ratio_sma60"].iloc[-60:] == 0.0).all())
        self.assertTrue(np.isfinite(extract_api_sequence(all_zero_vix["history"], scaler)).all())

        routes = ("/predict", "/predict-alternative")
        with self.client as client:
            for case_name, request in (("all-zero VIX plus null IRX", all_zero_vix), ("prior VIX zero", prior_zero_vix)):
                for endpoint in routes:
                    with self.subTest(case=case_name, endpoint=endpoint):
                        response = client.post(endpoint, json=request)
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertTrue(validate_response(response.json()))

    def test_invalid_contract_requests_return_422(self):
        """Reject wrong lengths, chronology, extras, date formats, and coerced/non-finite numbers."""
        mutations = []

        short = copy.deepcopy(self.sample_req)
        short["history"].pop()
        mutations.append(("short history", short))

        duplicate_date = copy.deepcopy(self.sample_req)
        duplicate_date["history"][-2]["date"] = duplicate_date["history"][-1]["date"]
        mutations.append(("duplicate date", duplicate_date))

        mismatched_as_of = copy.deepcopy(self.sample_req)
        mismatched_as_of["as_of_date"] = "2023-12-28"
        mutations.append(("mismatched as_of_date", mismatched_as_of))

        extra_row_field = copy.deepcopy(self.sample_req)
        extra_row_field["history"][-1]["future_price"] = 1.0
        mutations.append(("extra row field", extra_row_field))

        missing_irx = copy.deepcopy(self.sample_req)
        del missing_irx["history"][-1]["IRX"]
        mutations.append(("missing required IRX", missing_irx))

        invalid_date = copy.deepcopy(self.sample_req)
        invalid_date["history"][-1]["date"] = "2023-12-29T00:00:00"
        mutations.append(("non-canonical date", invalid_date))

        string_price = copy.deepcopy(self.sample_req)
        string_price["history"][-1]["QQQ"] = "404.0923"
        mutations.append(("string price", string_price))

        bool_vix = copy.deepcopy(self.sample_req)
        bool_vix["history"][-1]["VIX"] = True
        mutations.append(("boolean VIX", bool_vix))

        zero_price = copy.deepcopy(self.sample_req)
        zero_price["history"][-1]["QQQ"] = 0.0
        mutations.append(("nonpositive ETF price", zero_price))

        with self.client as client:
            for description, request in mutations:
                with self.subTest(case=description):
                    response = client.post("/predict", json=request)
                    self.assertEqual(response.status_code, 422, response.text)

            nonfinite = copy.deepcopy(self.sample_req)
            nonfinite["history"][-1]["VIX"] = float("nan")
            response = client.post(
                "/predict",
                content=json.dumps(nonfinite, allow_nan=True),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(response.status_code, 422, response.text)

    def test_outputs_are_deterministic_and_isolated_between_requests(self):
        """Repeated requests survive interleaving another history and another endpoint."""
        changed_history = copy.deepcopy(self.sample_req)
        changed_history["history"][-1]["QQQ"] *= 1.05
        changed_history["history"][-1]["SPY"] *= 1.02

        with self.client as client:
            for endpoint in ("/predict", "/predict-alternative"):
                with self.subTest(endpoint=endpoint):
                    first = client.post(endpoint, json=self.sample_req)
                    other = client.post(endpoint, json=changed_history)
                    again = client.post(endpoint, json=self.sample_req)
                    self.assertEqual(first.status_code, 200, first.text)
                    self.assertEqual(other.status_code, 200, other.text)
                    self.assertEqual(again.status_code, 200, again.text)
                    self.assertEqual(first.json(), again.json())

    def test_response_model_rejects_invalid_weight_sums_and_extra_fields(self):
        valid_weights = {key: 0.125 for key in ("QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY", "CASH")}
        self.assertAlmostEqual(math.fsum(PredictionResponse.model_validate({"weights": valid_weights}).weights.model_dump().values()), 1.0)

        invalid_sum = copy.deepcopy(valid_weights)
        invalid_sum["CASH"] = 0.0
        with self.assertRaises(ValidationError):
            PredictionResponse.model_validate({"weights": invalid_sum})

        with self.assertRaises(ValidationError):
            PredictionResponse.model_validate({"weights": valid_weights, "model": "ensemble"})


if __name__ == "__main__":
    unittest.main()
