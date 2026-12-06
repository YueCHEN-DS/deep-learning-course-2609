"""Regression coverage for the research-only single-class calibration fix."""
import unittest
from unittest.mock import patch

import numpy as np

from src.rl.improvement_signals import corrected_gate_probabilities, needs_raw_fallback


class FittedGate:
    is_fitted = True


class SingleClassGateCorrectionTests(unittest.TestCase):
    def test_zero_calibration_does_not_silence_a_fitted_crash_classifier(self):
        gate = FittedGate()
        features = np.ones((3, 88), dtype=np.float32)
        previous = np.zeros(3, dtype=np.float32)
        raw = np.array([.02, .85, .3], dtype=np.float32)
        with patch("src.rl.improvement_signals._gate_raw_probabilities", return_value=raw):
            result = corrected_gate_probabilities(gate, features, {"kind": "constant", "constant": 0}, previous)
        np.testing.assert_array_equal(result, raw)
        np.testing.assert_array_equal(previous, np.zeros(3))

    def test_valid_platt_probabilities_are_unchanged(self):
        previous = np.array([.1, .9], dtype=np.float32)
        with patch("src.rl.improvement_signals._gate_raw_probabilities") as predict:
            result = corrected_gate_probabilities(FittedGate(), np.ones((2, 88)), {"kind": "platt"}, previous)
        predict.assert_not_called()
        np.testing.assert_array_equal(result, previous)

    def test_missing_classifier_is_not_replaced_by_a_fabricated_signal(self):
        self.assertFalse(needs_raw_fallback({"kind": "constant"}, None))
        previous = np.array([.01], dtype=np.float32)
        np.testing.assert_array_equal(corrected_gate_probabilities(None, None, {"kind": "constant"}, previous), previous)

    def test_invalid_raw_probabilities_fail_closed(self):
        for bad in (np.array([np.nan]), np.array([1.1]), np.array([-.1]), np.array([.1, .2])):
            with self.subTest(raw=bad):
                with patch("src.rl.improvement_signals._gate_raw_probabilities", return_value=bad):
                    with self.assertRaises(ValueError):
                        corrected_gate_probabilities(FittedGate(), np.ones((1, 88)), {"kind": "constant"}, np.zeros(1))


if __name__ == "__main__":
    unittest.main()
