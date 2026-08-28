import unittest
import numpy as np

from aerotune.core.noise_analysis import (
    robust_welch, spectral_flatness, estimate_frf, stft_spectrogram,
    order_track, detect_spectral_peaks, nmf_unmix, bootstrap_psd_ci,
    bootstrap_metric_ci,
)


def _tone(fs, dur, freqs_amps, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    x = np.zeros_like(t)
    for f, a in freqs_amps:
        x += a * np.sin(2 * np.pi * f * t + rng.random())
    if noise:
        x += noise * rng.standard_normal(t.size)
    return x, t


class TestRobustSpectra(unittest.TestCase):
    def test_welch_finds_tone(self):
        fs = 2000.0
        x, _ = _tone(fs, 4.0, [(220.0, 1.0)], noise=0.05)
        f, p = robust_welch(x, fs)
        self.assertAlmostEqual(f[np.argmax(p)], 220.0, delta=5.0)

    def test_multitaper_lower_variance(self):
        fs = 2000.0
        x, _ = _tone(fs, 4.0, [(150.0, 1.0)], noise=0.5, seed=1)
        _, p_welch = robust_welch(x, fs)
        _, p_mt = robust_welch(x, fs, multitaper=True)
        # both should still peak near 150 Hz
        f, _ = robust_welch(x, fs)
        self.assertAlmostEqual(f[np.argmax(p_mt)], 150.0, delta=6.0)
        # multitaper noise floor should be less spiky (lower coefficient of variation)
        noise_band = (f > 400) & (f < 900)
        cv_welch = np.std(p_welch[noise_band]) / np.mean(p_welch[noise_band])
        cv_mt = np.std(p_mt[noise_band]) / np.mean(p_mt[noise_band])
        self.assertLess(cv_mt, cv_welch)

    def test_flatness_bounds(self):
        rng = np.random.default_rng(0)
        white = rng.random(4096) + 0.5  # flattish non-negative "PSD"
        tone = np.full(2048, 1e-6)
        tone[100] = 1.0
        self.assertGreater(spectral_flatness(white), spectral_flatness(tone) * 5)
        self.assertLess(spectral_flatness(tone), 0.05)


class TestFRF(unittest.TestCase):
    def test_known_lowpass_frf(self):
        fs = 2000.0
        rng = np.random.default_rng(0)
        u = rng.standard_normal(20000)
        from scipy.signal import butter, lfilter
        b, a = butter(2, 80.0 / (fs / 2), btype="low")
        y = lfilter(b, a, u) + 0.01 * rng.standard_normal(u.size)
        frf = estimate_frf(u, y, fs)
        # coherence high in-band, gain ~0 dB at low freq, rolls off past 80 Hz
        lo = frf.freqs < 40
        self.assertGreater(np.median(frf.coherence[lo]), 0.9)
        self.assertLess(abs(frf.mag_db[np.argmin(np.abs(frf.freqs - 20))]), 1.5)
        self.assertLess(frf.mag_db[np.argmin(np.abs(frf.freqs - 200))], -10.0)

    def test_uncorrelated_low_coherence(self):
        fs = 2000.0
        rng = np.random.default_rng(1)
        u = rng.standard_normal(16000)
        y = rng.standard_normal(16000)
        frf = estimate_frf(u, y, fs)
        self.assertLess(np.median(frf.coherence), 0.3)


class TestSTFT(unittest.TestCase):
    def test_shape_and_time_axis(self):
        fs = 2000.0
        x, _ = _tone(fs, 3.0, [(180.0, 1.0)], noise=0.1)
        t, f, sdb = stft_spectrogram(x, fs, max_freq=500)
        self.assertEqual(sdb.shape, (f.size, t.size))
        self.assertLessEqual(f.max(), 500.0 + 1e-6)
        # tone shows up
        self.assertAlmostEqual(f[np.argmax(sdb.mean(axis=1))], 180.0, delta=15.0)


class TestOrderTrack(unittest.TestCase):
    def test_sweeping_motor_tone_becomes_stationary_order(self):
        fs = 4000.0
        dur = 5.0
        t = np.arange(int(fs * dur)) / fs
        # motor frequency sweeps 100 -> 300 Hz
        fm = 100.0 + 40.0 * t
        phase = 2 * np.pi * np.cumsum(fm) / fs
        gyro = 1.0 * np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.05 * np.random.default_rng(0).standard_normal(t.size)
        # eRPM back out of fm: fm = erpm*100/(poles/2)/60  => erpm = fm*(poles/2)*60/100
        poles = 14
        erpm = fm * (poles / 2) * 60.0 / 100.0
        os = order_track(gyro, erpm, fs, poles=poles, max_order=4.0)
        # 1st and 2nd order should dominate
        self.assertIn(1, os.order_rms)
        self.assertIn(2, os.order_rms)
        self.assertGreater(os.order_rms[1], os.order_rms.get(3, 0.0) * 3)


class TestPeakFit(unittest.TestCase):
    def test_lorentzian_recovers_center_and_q(self):
        fs = 2000.0
        # resonant system: narrowband peak at 240 Hz
        rng = np.random.default_rng(0)
        u = rng.standard_normal(30000)
        from scipy.signal import iirpeak, lfilter
        b, a = iirpeak(240.0 / (fs / 2), Q=20.0)
        y = lfilter(b, a, u)
        f, p = robust_welch(y, fs, nperseg=4096)
        peaks = detect_spectral_peaks(f, p, fs, prominence_db=6.0)
        self.assertTrue(peaks)
        top = max(peaks, key=lambda pk: pk.prominence_db)
        self.assertAlmostEqual(top.f0, 240.0, delta=6.0)
        self.assertGreater(top.q, 6.0)

    def test_no_peaks_on_white_noise(self):
        fs = 2000.0
        y = np.random.default_rng(2).standard_normal(20000)
        f, p = robust_welch(y, fs)
        peaks = detect_spectral_peaks(f, p, fs, prominence_db=10.0)
        self.assertLessEqual(len(peaks), 1)


class TestNMF(unittest.TestCase):
    def test_separates_throttle_tone_from_fixed_resonance(self):
        n_bins, n_freq = 40, 128
        freqs = np.linspace(0, 500, n_freq)
        throttle_bins = np.linspace(0.05, 0.95, n_bins)
        # source A: fixed 90 Hz resonance, throttle-independent
        specA = np.exp(-0.5 * ((freqs - 90.0) / 6.0) ** 2)
        actA = np.ones(n_bins)
        # source B: tone that rises 150->400 Hz with throttle, amplitude grows
        V = np.outer(actA, specA)
        for i, thr in enumerate(throttle_bins):
            fc = 150.0 + 250.0 * thr
            V[i] += (0.3 + thr) * np.exp(-0.5 * ((freqs - fc) / 8.0) ** 2)
        V += 0.01
        sources = nmf_unmix(V, throttle_bins, freqs, n_components=2)
        self.assertEqual(len(sources), 2)
        labels = " ".join(s.label for s in sources)
        self.assertIn("throttle-rising", labels)
        self.assertTrue(any("fixed resonance" in s.label or "broadband" in s.label for s in sources))


class TestBootstrap(unittest.TestCase):
    def test_psd_ci_brackets_median(self):
        fs = 2000.0
        x, _ = _tone(fs, 4.0, [(120.0, 1.0)], noise=0.3)
        f, med, lo, hi = bootstrap_psd_ci(x, fs, n_boot=40)
        self.assertTrue(np.all(lo <= med + 1e-6))
        self.assertTrue(np.all(hi >= med - 1e-6))
        self.assertAlmostEqual(f[np.argmax(med)], 120.0, delta=6.0)

    def test_metric_ci_contains_point(self):
        rng = np.random.default_rng(0)
        sp = np.sin(np.linspace(0, 40 * np.pi, 6000)) + 0.01 * rng.standard_normal(6000)
        gy = sp * 0.9 + 0.02 * rng.standard_normal(6000)
        fn = lambda a, b: float(np.std(b) / (np.std(a) + 1e-9))
        pt, lo, hi = bootstrap_metric_ci(fn, sp, gy, n_boot=30)
        self.assertLessEqual(lo, pt + 1e-6)
        self.assertGreaterEqual(hi, pt - 1e-6)


if __name__ == "__main__":
    unittest.main()
