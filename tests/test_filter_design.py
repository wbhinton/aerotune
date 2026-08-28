import unittest
import numpy as np

from aerotune.core.filter_design import (
    bf_ptn_gain, bf_ptn_response, group_delay_ms, controller_response,
    noise_transmission, predicted_motor_noise_rms, noise_delay_tradeoff,
    recommend_from_pareto, recommend_notches, notch_stack_response,
)
from aerotune.core.filters import get_pt1_coefficients
from aerotune.core.noise_analysis import SpectralPeak


class TestBetaflightPTn(unittest.TestCase):
    def test_ptn_minus3db_at_cutoff(self):
        fs = 8000.0
        freqs = np.linspace(1, 1000, 4000)
        for order in (1, 2, 3):
            h = bf_ptn_response(120.0, fs, freqs, order)
            mag_db = 20 * np.log10(np.abs(h))
            at_fc = mag_db[np.argmin(np.abs(freqs - 120.0))]
            # Betaflight cutoff correction keeps -3 dB at fc regardless of order
            self.assertAlmostEqual(at_fc, -3.0, delta=0.6)

    def test_naive_pt2_is_more_than_3db_down(self):
        # the OLD model (PT1^2, no correction) over-attenuates at fc -> proves the fix matters
        fs = 8000.0
        freqs = np.linspace(1, 1000, 4000)
        b, a = get_pt1_coefficients(120.0, fs)
        from scipy.signal import freqz
        h_naive = freqz(b, a, worN=freqs, fs=fs)[1] ** 2
        naive_db = 20 * np.log10(np.abs(h_naive))[np.argmin(np.abs(freqs - 120.0))]
        self.assertLess(naive_db, -5.0)

    def test_gain_monotone_in_cutoff(self):
        self.assertLess(bf_ptn_gain(80, 8000, 2), bf_ptn_gain(200, 8000, 2))


class TestGroupDelay(unittest.TestCase):
    def test_pt1_group_delay_positive_and_dc_value(self):
        fs = 8000.0
        freqs = np.linspace(1, 500, 2000)
        b, a = get_pt1_coefficients(100.0, fs)
        gd = group_delay_ms(b, a, freqs, fs)
        self.assertTrue(np.all(gd[freqs < 300] > 0))
        # DC group delay of a 1st-order LPF ~ 1/(2*pi*fc) seconds
        self.assertAlmostEqual(gd[0], 1000.0 / (2 * np.pi * 100.0), delta=0.3)


class TestNoiseTransmission(unittest.TestCase):
    def _setup(self):
        fs = 4000.0
        freqs = np.linspace(1.0, 1000.0, 1000)
        # simple plant: -2 slope-ish
        G = 1.0 / (1.0 + 1j * freqs / 40.0) ** 2
        pids = {"P": 45.0, "I": 50.0, "D": 40.0, "FF": 0.0}
        noise_psd = np.ones_like(freqs) * 1e-3
        noise_psd += 5e-3 * np.exp(-0.5 * ((freqs - 250.0) / 12.0) ** 2)
        return fs, freqs, G, pids, noise_psd

    def test_more_lowpass_reduces_predicted_noise(self):
        fs, freqs, G, pids, noise_psd = self._setup()
        C = controller_response(pids, freqs)
        from scipy.signal import freqz
        def hn(fc):
            b, a = get_pt1_coefficients(fc, fs)
            return freqz(b, a, worN=freqs, fs=fs)[1]
        n_open = predicted_motor_noise_rms(noise_transmission(C, hn(400), G), noise_psd, freqs)
        n_tight = predicted_motor_noise_rms(noise_transmission(C, hn(90), G), noise_psd, freqs)
        self.assertLess(n_tight, n_open)

    def test_pareto_front_nonempty_and_monotone(self):
        fs, freqs, G, pids, noise_psd = self._setup()
        pts = noise_delay_tradeoff(
            G, freqs, noise_psd, pids, fs, peak_freqs=[250.0],
            lpf1_grid=np.arange(60, 260, 40), lpf2_grid=[0.0, 150.0, 300.0],
        )
        front = [p for p in pts if p.on_front]
        self.assertTrue(front)
        front.sort(key=lambda p: p.delay_ms)
        # along the front, increasing delay buys noise reduction => noise non-increasing
        for a, b in zip(front, front[1:]):
            self.assertLessEqual(b.noise_rms, a.noise_rms + 1e-9)

    def test_recommend_from_pareto_respects_budget(self):
        fs, freqs, G, pids, noise_psd = self._setup()
        pts = noise_delay_tradeoff(G, freqs, noise_psd, pids, fs,
                                   lpf1_grid=np.arange(60, 260, 40), lpf2_grid=[0.0, 200.0])
        rec = recommend_from_pareto(pts, delay_budget_ms=0.8)
        self.assertIsNotNone(rec)
        self.assertLessEqual(rec.delay_ms, max(0.8, min(p.delay_ms for p in pts if p.on_front)) + 1e-6)


class TestNotchRecommendation(unittest.TestCase):
    def test_recommends_notch_for_sharp_resonance(self):
        peaks = [
            SpectralPeak(f0=230.0, q=18.0, fwhm=12.8, power_db=-20, prominence_db=14, fit_ok=True),
            SpectralPeak(f0=95.0, q=1.5, fwhm=63.0, power_db=-25, prominence_db=8, fit_ok=True),  # broadband
        ]
        recs = recommend_notches(peaks, fs=8000.0)
        self.assertEqual(len(recs), 1)
        self.assertAlmostEqual(recs[0].center_hz, 230.0, delta=1.0)
        self.assertLessEqual(recs[0].q, 8.0)
        self.assertGreaterEqual(recs[0].q, 2.0)

    def test_motor_order_peak_flagged_for_rpm_filter(self):
        pk = SpectralPeak(f0=200.0, q=15.0, fwhm=13.3, power_db=-18, prominence_db=12,
                          fit_ok=True, order_ratio=2.0)
        recs = recommend_notches([pk], fs=8000.0)
        self.assertEqual(len(recs), 1)
        self.assertIn("RPM", recs[0].reason)

    def test_notch_stack_attenuates_at_center(self):
        recs = recommend_notches(
            [SpectralPeak(f0=250.0, q=10.0, fwhm=25.0, power_db=-15, prominence_db=15, fit_ok=True)],
            fs=8000.0,
        )
        freqs = np.linspace(1, 1000, 4000)
        h = notch_stack_response(recs, freqs, 8000.0)
        at_center = 20 * np.log10(np.abs(h[np.argmin(np.abs(freqs - 250.0))]) + 1e-9)
        self.assertLess(at_center, -10.0)


class TestDynamicFilterSpeed(unittest.TestCase):
    def test_tv_pt1_matches_reference_loop(self):
        from aerotune.core.test_signal import _tv_pt1
        rng = np.random.default_rng(0)
        x = rng.standard_normal(5000)
        k = np.clip(rng.random(5000) * 0.1 + 0.02, 0, 1)
        y = _tv_pt1(np.ascontiguousarray(x), np.ascontiguousarray(k))
        # reference
        ref = np.empty_like(x)
        prev = 0.0
        for i in range(x.size):
            prev = k[i] * x[i] + (1 - k[i]) * prev
            ref[i] = prev
        np.testing.assert_allclose(y, ref, rtol=1e-9, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
