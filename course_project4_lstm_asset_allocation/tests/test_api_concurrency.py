"""Concurrency and admission limit tests for the inference API."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from starter import server_template


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "QQQ": 0.2,
    "SPY": 0.2,
    "IWM": 0.1,
    "IEF": 0.1,
    "TLT": 0.1,
    "GLD": 0.1,
    "SHY": 0.1,
    "CASH": 0.1,
}


class _ActiveCallTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.active = 0
        self.maximum = 0

    def run(self, value):
        with self._lock:
            self.active += 1
            self.maximum = max(self.maximum, self.active)
        try:
            time.sleep(0.02)
            return value
        finally:
            with self._lock:
                self.active -= 1


class _FakeEnsemble:
    seq_len = 60

    def __init__(self, tracker):
        self.tracker = tracker

    def predict_scores_and_risk(self, sequence, latest, device):
        return self.tracker.run((np.zeros(7, dtype=np.float32), 0.2))


class _FakeLegacyModel:
    def __init__(self, tracker):
        self.tracker = tracker

    def __call__(self, sequence):
        values = self.tracker.run(np.full(7, 0.1, dtype=np.float32))
        return torch.from_numpy(values).unsqueeze(0)


class _FakeStrategy:
    def allocate(self, *args):
        return dict(WEIGHTS)


class _FakeRuleEngine:
    def allocate(self, scores, risk, history):
        return dict(WEIGHTS)


class TestRequestAdmissionLimit(unittest.TestCase):
    def test_eight_active_http_requests_are_admitted_ninth_is_rejected_and_capacity_recovers(self):
        async def scenario():
            active = 0
            maximum = 0
            eight_started = asyncio.Event()
            release = asyncio.Event()

            async def blocked_app(scope, receive, send):
                nonlocal active, maximum
                active += 1
                maximum = max(maximum, active)
                if active == 8:
                    eight_started.set()
                await release.wait()
                active -= 1
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"ok"})

            limited = server_template.InFlightHTTPRequestLimit(blocked_app, max_requests=8)

            async def invoke(path="/test", scope_type="http"):
                sent = []

                async def receive():
                    return {"type": "http.request", "body": b"", "more_body": False}

                async def send(message):
                    sent.append(message)

                await limited(
                    {
                        "type": scope_type,
                        "asgi": {"version": "3.0"},
                        "method": "GET",
                        "path": path,
                        "headers": [],
                    },
                    receive,
                    send,
                )
                return sent

            admitted = [asyncio.create_task(invoke()) for _ in range(8)]
            await asyncio.wait_for(eight_started.wait(), timeout=2)

            rejected = await invoke()
            self.assertEqual(rejected[0]["status"], 503)
            self.assertEqual(
                json.loads(rejected[1]["body"]),
                {"detail": "Server is busy; retry shortly."},
            )
            self.assertEqual(maximum, 8)

            release.set()
            responses = await asyncio.gather(*admitted)
            self.assertTrue(all(response[0]["status"] == 200 for response in responses))

            recovered = await invoke("/health")
            self.assertEqual(recovered[0]["status"], 200)
            self.assertEqual(limited._active_requests, 0)

            websocket_called = False

            async def websocket_app(scope, receive, send):
                nonlocal websocket_called
                websocket_called = True

            websocket_limiter = server_template.InFlightHTTPRequestLimit(
                websocket_app, max_requests=0
            )

            async def websocket_receive():
                return {"type": "websocket.disconnect", "code": 1000}

            async def websocket_send(message):
                pass

            await websocket_limiter(
                {"type": "websocket", "path": "/ws"},
                websocket_receive,
                websocket_send,
            )
            self.assertTrue(websocket_called)

        asyncio.run(scenario())


class TestSharedInferenceLock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_request = json.loads(
            (ROOT / "examples/sample_request_252.json").read_text(encoding="utf-8")
        )
        cls.request = server_template.PredictionRequest.model_validate(cls.sample_request)

    def _run_concurrent(self, functions, tracker):
        barrier = threading.Barrier(8)

        def invoke(function):
            barrier.wait(timeout=2)
            result = function()
            validated = server_template.PredictionResponse.model_validate(result)
            self.assertEqual(validated.weights.model_dump(), WEIGHTS)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(invoke, functions[index % len(functions)]) for index in range(16)]
            for future in futures:
                future.result(timeout=10)
        self.assertEqual(tracker.maximum, 1)

    def test_ensemble_route_serializes_concurrent_calls(self):
        tracker = _ActiveCallTracker()
        with patch.dict(
            server_template.runtime_state,
            {
                "scaler": object(),
                "ensemble": _FakeEnsemble(tracker),
                "rule_engine": _FakeRuleEngine(),
            },
        ), patch(
            "starter.server_template.extract_api_sequence",
            return_value=np.zeros((1, 60, 88), dtype=np.float32),
        ):
            self._run_concurrent(
                [lambda: server_template.predict(self.request)],
                tracker,
            )

    def test_legacy_lstm_route_serializes_concurrent_calls(self):
        tracker = _ActiveCallTracker()
        with patch.dict(
            server_template.runtime_state,
            {
                "scaler": object(),
                "ensemble": None,
                "rule_engine": None,
                "model": _FakeLegacyModel(tracker),
                "config": {"seq_len": 60},
                "lstm_strategy": _FakeStrategy(),
            },
        ), patch(
            "starter.server_template.extract_api_sequence",
            return_value=np.zeros((1, 60, 88), dtype=np.float32),
        ):
            self._run_concurrent(
                [lambda: server_template.predict(self.request)],
                tracker,
            )


if __name__ == "__main__":
    unittest.main()
