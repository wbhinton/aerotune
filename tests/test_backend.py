import unittest
import numpy as np
from pidcts.betaflight.damping_pd import estimate_step_response_wiener, compute_metrics, generate_tuning_report
from pidcts.core.models import PIDAxis
from pidcts.core.filters import PT1, Notch, compute_stack_latency_summary
from pidcts.core.telemetry import compute_throttle_spectrogram

class TestPIDCTSRestructuredBackend(unittest.TestCase):
    def setUp(self):
        self.fs = 2000
        self.t = np.arange(2000) / self.fs
        self.setpoint = np.sin(2 * np.pi * 10 * self.t)
        self.gyro = np.sin(2 * np.pi * 10 * self.t - 0.05)

    def test_pt1_filter(self):
        pt1 = PT1(100)
        resp = pt1.response(np.array([100.0]))
        # At cutoff, mag should be roughly 1/sqrt(2) = 0.707
        self.assertAlmostEqual(np.abs(resp[0]), 1.0 / np.sqrt(2.0), places=2)

    def test_notch_filter(self):
        notch = Notch(230, 1.5)
        resp = notch.response(np.array([230.0]))
        # Exactly at notch center freq, response magnitude should be extremely close to 0
        self.assertAlmostEqual(np.abs(resp[0]), 0.0, places=5)

    def test_compute_stack_latency(self):
        stack = [PT1(100), Notch(230, 1.5)]
        freqs, mag, delay, res_metrics = compute_stack_latency_summary(stack, resonance_f=50.0)
        self.assertEqual(len(freqs), 1000)
        self.assertTrue(res_metrics["group_delay_ms"] > 0)

    def test_step_response_wiener(self):
        step, t_resp = estimate_step_response_wiener(self.setpoint, self.gyro, fs=self.fs)
        self.assertEqual(len(step), len(t_resp))
        metrics = compute_metrics(step, t_resp)
        self.assertTrue(metrics.overshoot_pct >= 0.0)

    def test_tuning_report_safety(self):
        # Test safe D-term
        rep_safe = generate_tuning_report(PIDAxis.PITCH, 45.0, 50.0, 150.0)
        self.assertFalse(rep_safe.reduction_applied)
        self.assertEqual(rep_safe.suggested_d, 150.0)

        # Test safety cap active (>250)
        rep_cap = generate_tuning_report(PIDAxis.PITCH, 45.0, 50.0, 280.0)
        self.assertTrue(rep_cap.reduction_applied)
        self.assertEqual(rep_cap.suggested_d, 50.0) # caps at current
        self.assertEqual(rep_cap.suggested_p, 38.0) # 45 * 0.85 = 38.25 -> rounded to 38

if __name__ == "__main__":
    unittest.main()
