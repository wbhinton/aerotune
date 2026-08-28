"""Noise-analysis engine: robust spectra, coherence-weighted FRF, order tracking,
spectral-peak fitting, NMF source separation, and bootstrap confidence intervals.

Pure NumPy / SciPy / scikit-learn. No Streamlit imports — everything here is
testable in isolation and cached at the call site.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as signal
from dataclasses import dataclass, field
from typing import Callable, Sequence

try:  # scikit-learn is a hard dep (pixi), but keep the import defensive
    from sklearn.decomposition import NMF
    _HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False


# --------------------------------------------------------------------------- #
# 1. Robust power spectra
# --------------------------------------------------------------------------- #
def _auto_nperseg(n: int, fs: float, target_sec: float = 0.5) -> int:
    seg = int(min(n, max(256, target_sec * fs)))
    return max(16, min(seg, n))


def robust_welch(
    sig: np.ndarray,
    fs: float,
    nperseg: int | None = None,
    multitaper: bool = False,
    nw: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Low-variance PSD estimate.

    ``multitaper=True`` uses DPSS (Thomson) tapers — lower variance than a single
    Hann window at the same resolution, which makes narrowband-vs-broadband
    decisions reliable. Otherwise a median-averaged Welch (robust to glitches).
    """
    sig = np.asarray(sig, dtype=float)
    sig = sig - np.mean(sig)
    n = sig.size
    if n < 16 or fs <= 0:
        return np.array([0.0]), np.array([0.0])

    nperseg = nperseg or _auto_nperseg(n, fs)
    nperseg = min(nperseg, n)

    if multitaper:
        k = max(2, int(2 * nw) - 1)
        tapers = signal.windows.dpss(nperseg, nw, k)
        step = max(1, nperseg // 2)
        starts = range(0, n - nperseg + 1, step)
        if not starts:
            starts = [0]
        psd_acc = None
        freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
        u = fs * np.sum(tapers**2, axis=1)  # per-taper normalisation
        for s in starts:
            seg = sig[s:s + nperseg]
            if seg.size < nperseg:
                seg = np.pad(seg, (0, nperseg - seg.size))
            seg_psd = np.zeros(freqs.size)
            for ti, tap in enumerate(tapers):
                X = np.fft.rfft(seg * tap)
                seg_psd += (np.abs(X) ** 2) / u[ti]
            seg_psd /= k
            psd_acc = seg_psd if psd_acc is None else psd_acc + seg_psd
        psd = psd_acc / len(list(starts))
        return freqs, psd

    f, psd = signal.welch(
        sig, fs=fs, window="hann", nperseg=nperseg,
        noverlap=nperseg // 2, average="median", detrend="constant",
    )
    return f, psd


def spectral_flatness(psd: np.ndarray) -> float:
    """Wiener entropy: geometric mean / arithmetic mean of the PSD in [0, 1].

    ~1 => white/broadband noise; ~0 => a few dominant tones.
    """
    p = np.asarray(psd, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    gm = np.exp(np.mean(np.log(p)))
    am = np.mean(p)
    return float(gm / am) if am > 0 else 0.0


# --------------------------------------------------------------------------- #
# 2. Coherence-weighted frequency-response estimate (H1)
# --------------------------------------------------------------------------- #
@dataclass
class FRFEstimate:
    freqs: np.ndarray
    H1: np.ndarray            # complex transfer estimate Y/U
    coherence: np.ndarray     # γ²(f) in [0, 1]
    reliable_mask: np.ndarray  # coherence >= threshold
    reliable_band: tuple[float, float]  # (f_lo, f_hi) contiguous reliable span

    @property
    def mag_db(self) -> np.ndarray:
        return 20.0 * np.log10(np.abs(self.H1) + 1e-12)

    @property
    def phase_deg(self) -> np.ndarray:
        return np.unwrap(np.angle(self.H1)) * 180.0 / np.pi


def estimate_frf(
    u: np.ndarray,
    y: np.ndarray,
    fs: float,
    nperseg: int | None = None,
    coherence_threshold: float = 0.6,
) -> FRFEstimate:
    """Welch/CSD H1 estimator with a magnitude-squared coherence quality metric.

    Unlike a single-FFT division, this averages over segments so ``coherence``
    is meaningful: bands with poor input excitation or high extraneous noise
    show low γ² and should not be trusted in any downstream fit.
    """
    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(u.size, y.size)
    u, y = u[:n] - np.mean(u[:n]), y[:n] - np.mean(y[:n])
    if n < 32 or fs <= 0:
        z = np.zeros(1)
        return FRFEstimate(z, z.astype(complex), z, z.astype(bool), (0.0, 0.0))

    nperseg = nperseg or _auto_nperseg(n, fs)
    nperseg = min(nperseg, n)
    kw = dict(fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend="constant")

    f, Pxx = signal.welch(u, **kw)
    _, Pyy = signal.welch(y, **kw)
    _, Pxy = signal.csd(u, y, **kw)

    H1 = Pxy / (Pxx + 1e-20)
    coh = (np.abs(Pxy) ** 2) / (Pxx * Pyy + 1e-20)
    coh = np.clip(coh, 0.0, 1.0)
    mask = coh >= coherence_threshold

    # Largest contiguous reliable frequency span
    band = (0.0, 0.0)
    if mask.any():
        idx = np.flatnonzero(mask)
        splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        longest = max(splits, key=len)
        band = (float(f[longest[0]]), float(f[longest[-1]]))

    return FRFEstimate(f, H1, coh, mask, band)


# --------------------------------------------------------------------------- #
# 3. Time-resolved spectrogram (STFT)
# --------------------------------------------------------------------------- #
def stft_spectrogram(
    sig: np.ndarray,
    fs: float,
    win_sec: float = 0.10,
    overlap: float = 0.75,
    max_freq: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(t_sec, freqs_hz, psd_db)`` — a true time/frequency map.

    Complements the throttle-binned view: reveals transient bursts, maneuver-
    specific resonance, and slow bearing-noise drift over a flight.
    """
    sig = np.asarray(sig, dtype=float)
    sig = sig - np.mean(sig)
    n = sig.size
    if n < 64 or fs <= 0:
        return np.array([0.0]), np.array([0.0]), np.zeros((1, 1))

    nperseg = max(64, min(n, int(win_sec * fs)))
    noverlap = int(overlap * nperseg)
    f, t, Sxx = signal.spectrogram(
        sig, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
        detrend="constant", mode="psd",
    )
    if max_freq is not None:
        keep = f <= max_freq
        f, Sxx = f[keep], Sxx[keep]
    return t, f, 10.0 * np.log10(Sxx + 1e-12)


# --------------------------------------------------------------------------- #
# 4. Order-domain (angular) resampling from eRPM
# --------------------------------------------------------------------------- #
@dataclass
class OrderSpectrum:
    orders: np.ndarray          # x-axis in "motor orders" (1.0 == fundamental)
    amplitude: np.ndarray       # amplitude spectrum in gyro units
    order_rms: dict[int, float] = field(default_factory=dict)  # RMS per integer order
    mean_motor_hz: float = 0.0


def order_track(
    gyro: np.ndarray,
    erpm: np.ndarray,
    fs: float,
    poles: int = 14,
    max_order: float = 6.0,
    samples_per_rev: int = 32,
) -> OrderSpectrum:
    """Resample the gyro into the angular domain so motor harmonics become
    stationary tones regardless of throttle changes, then FFT.

    ``erpm`` is electrical RPM (Betaflight ``eRPM`` is stored /100). Physical
    motor frequency ``f_m = eRPM * 100 / (poles/2) / 60``.
    """
    gyro = np.asarray(gyro, dtype=float)
    erpm = np.asarray(erpm, dtype=float)
    n = min(gyro.size, erpm.size)
    gyro, erpm = gyro[:n], erpm[:n]
    if n < 128 or fs <= 0:
        return OrderSpectrum(np.array([0.0]), np.array([0.0]))

    f_m = (erpm * 100.0) / (poles / 2.0) / 60.0
    f_m = np.clip(f_m, 1e-6, fs / 2.0)

    t = np.arange(n) / fs
    # Cumulative motor revolutions
    revs = np.concatenate([[0.0], np.cumsum(0.5 * (f_m[1:] + f_m[:-1]) * np.diff(t))])
    total_rev = revs[-1]
    if total_rev < 4.0:
        return OrderSpectrum(np.array([0.0]), np.array([0.0]), mean_motor_hz=float(np.mean(f_m)))

    n_rev_samples = int(total_rev * samples_per_rev)
    even_revs = np.linspace(0.0, total_rev, n_rev_samples)
    gyro_ang = np.interp(even_revs, revs, gyro)
    gyro_ang -= np.mean(gyro_ang)
    gyro_ang *= np.hanning(gyro_ang.size)

    spec = np.abs(np.fft.rfft(gyro_ang)) / gyro_ang.size * 2.0
    # frequency bins in cycles-per-revolution == orders
    orders = np.fft.rfftfreq(gyro_ang.size, d=1.0 / samples_per_rev)
    keep = orders <= max_order
    orders, spec = orders[keep], spec[keep]

    order_rms: dict[int, float] = {}
    for k in range(1, int(max_order) + 1):
        sel = np.abs(orders - k) <= 0.15
        if sel.any():
            order_rms[k] = float(np.sqrt(np.sum(spec[sel] ** 2)))

    return OrderSpectrum(orders, spec, order_rms, float(np.mean(f_m)))


# --------------------------------------------------------------------------- #
# 5. Spectral-peak detection + Lorentzian fitting
# --------------------------------------------------------------------------- #
@dataclass
class SpectralPeak:
    f0: float            # fitted centre frequency (Hz)
    q: float             # quality factor f0 / FWHM
    fwhm: float          # -3 dB bandwidth (Hz)
    power_db: float      # peak PSD level (dB)
    prominence_db: float
    fit_ok: bool
    order_ratio: float = 0.0   # f0 / mean_motor_hz, if known (0 => unknown)

    @property
    def classification(self) -> str:
        if self.order_ratio > 0:
            nearest = round(self.order_ratio)
            if nearest >= 1 and abs(self.order_ratio - nearest) < 0.12:
                return f"motor order {nearest}x"
        if self.q >= 12.0:
            return "sharp resonance (frame / structural)"
        if self.q >= 4.0:
            return "moderate resonance"
        return "broadband hump"


def _lorentzian(f, a, f0, gamma, c):
    return a / (1.0 + ((f - f0) / (gamma / 2.0)) ** 2) + c


def detect_spectral_peaks(
    freqs: np.ndarray,
    psd: np.ndarray,
    fs: float,
    min_freq: float = 40.0,
    prominence_db: float = 6.0,
    max_peaks: int = 6,
    mean_motor_hz: float = 0.0,
) -> list[SpectralPeak]:
    """Find spectral peaks and fit a Lorentzian to each => ``(f0, Q, FWHM)``.

    That triple is exactly what parameterises a notch, so this is the input to
    :func:`aerotune.core.filter_design.recommend_notches`.
    """
    freqs = np.asarray(freqs, dtype=float)
    psd = np.asarray(psd, dtype=float)
    if freqs.size < 8:
        return []
    band = (freqs >= min_freq) & (freqs <= fs / 2.0)
    f = freqs[band]
    p = psd[band]
    if f.size < 8:
        return []

    p_db = 10.0 * np.log10(p + 1e-12)
    df = np.median(np.diff(f))
    distance = max(1, int(round(15.0 / df)))  # >=15 Hz apart
    idx, props = signal.find_peaks(p_db, prominence=prominence_db, distance=distance)
    if idx.size == 0:
        return []

    order = np.argsort(props["prominences"])[::-1][:max_peaks]
    idx = idx[order]
    proms = props["prominences"][order]

    peaks: list[SpectralPeak] = []
    for pk, prom in zip(idx, proms):
        f_pk = f[pk]
        half_win = max(3, int(round((f_pk / 8.0) / df)))
        lo, hi = max(0, pk - half_win), min(f.size, pk + half_win + 1)
        fw, pw = f[lo:hi], p[lo:hi]
        base0 = np.min(pw)
        a0 = max(pw.max() - base0, 1e-9)
        g0 = max(2.0 * df, f_pk / 20.0)
        fit_ok = True
        try:
            from scipy.optimize import curve_fit
            popt, _ = curve_fit(
                _lorentzian, fw, pw,
                p0=[a0, f_pk, g0, base0],
                bounds=([0, fw[0], df, 0], [np.inf, fw[-1], (fw[-1] - fw[0]), np.inf]),
                maxfev=4000,
            )
            a_f, f0_f, gamma_f, c_f = popt
        except Exception:
            a_f, f0_f, gamma_f, c_f = a0, f_pk, g0, base0
            fit_ok = False

        fwhm = float(max(gamma_f, df))
        q = float(f0_f / fwhm) if fwhm > 0 else 0.0
        order_ratio = float(f0_f / mean_motor_hz) if mean_motor_hz > 0 else 0.0
        peaks.append(SpectralPeak(
            f0=float(f0_f), q=q, fwhm=fwhm,
            power_db=float(10.0 * np.log10(a_f + c_f + 1e-12)),
            prominence_db=float(prom), fit_ok=fit_ok, order_ratio=order_ratio,
        ))
    peaks.sort(key=lambda pk: pk.f0)
    return peaks


# --------------------------------------------------------------------------- #
# 6. NMF source separation of the throttle x frequency PSD matrix
# --------------------------------------------------------------------------- #
@dataclass
class NoiseSource:
    activation: np.ndarray     # weight vs throttle bin  (len == n_bins)
    spectrum: np.ndarray       # basis PSD vs frequency  (len == n_freq)
    peak_freq: float
    throttle_corr: float       # corr(activation, throttle) in [-1, 1]
    flatness: float
    label: str


def nmf_unmix(
    psd_matrix: np.ndarray,
    throttle_bins: np.ndarray,
    freqs: np.ndarray,
    n_components: int = 3,
    random_state: int = 0,
) -> list[NoiseSource]:
    """Non-negative matrix factorisation of the (throttle x frequency) PSD grid
    into a few additive sources, each labelled by its throttle dependence and
    spectral shape.

    ``psd_matrix`` is exactly ``compute_spectrogram_100_bins`` output
    (n_bins x n_freq, non-negative power).
    """
    V = np.asarray(psd_matrix, dtype=float)
    V = np.clip(V, 0.0, None)
    if V.ndim != 2 or V.shape[0] < n_components or V.shape[1] < n_components:
        return []
    # log-compress dynamic range so weak resonances aren't swamped, keep >= 0
    Vc = np.log1p(V / (np.median(V[V > 0]) + 1e-12)) if np.any(V > 0) else V

    if _HAVE_SKLEARN:
        model = NMF(n_components=n_components, init="nndsvda", random_state=random_state,
                    max_iter=1000, tol=6e-4)
        W = model.fit_transform(Vc)      # (n_bins x k)
        H = model.components_             # (k x n_freq)
    else:  # pragma: no cover - fallback multiplicative-update NMF
        W, H = _nmf_mu(Vc, n_components, random_state)

    throttle = np.asarray(throttle_bins, dtype=float)
    sources: list[NoiseSource] = []
    for k in range(W.shape[1]):
        act = W[:, k]
        spec = H[k, :]
        if spec.sum() <= 0:
            continue
        pf = float(freqs[int(np.argmax(spec))])
        tc = float(np.corrcoef(act, throttle)[0, 1]) if np.std(act) > 0 else 0.0
        flat = spectral_flatness(spec)
        peak_to_median = float(spec.max() / (np.median(spec) + 1e-12))
        if tc > 0.35:
            label = f"throttle-rising tone ~{pf:.0f} Hz (motor / prop)"
        elif peak_to_median > 4.0:
            label = f"fixed resonance ~{pf:.0f} Hz (frame / structural)"
        else:
            label = "broadband (loop noise / airflow)"
        sources.append(NoiseSource(act, spec, pf, tc, flat, label))
    sources.sort(key=lambda s: -float(s.spectrum.sum()))
    return sources


def _nmf_mu(V, k, seed, iters=400):  # pragma: no cover
    rng = np.random.default_rng(seed)
    m, n = V.shape
    W = rng.random((m, k)) + 1e-3
    H = rng.random((k, n)) + 1e-3
    for _ in range(iters):
        H *= (W.T @ V) / (W.T @ W @ H + 1e-12)
        W *= (V @ H.T) / (W @ H @ H.T + 1e-12)
    return W, H


# --------------------------------------------------------------------------- #
# 7. Bootstrap confidence intervals
# --------------------------------------------------------------------------- #
def _circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
    return idx[:n]


def bootstrap_psd_ci(
    sig: np.ndarray,
    fs: float,
    n_boot: int = 150,
    ci: float = 90.0,
    nperseg: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(freqs, psd_median_db, lo_db, hi_db)`` — a confidence band on the
    PSD from circular block bootstrap, so "is that a real peak?" has an answer.
    """
    sig = np.asarray(sig, dtype=float)
    n = sig.size
    if n < 64 or fs <= 0:
        z = np.zeros(1)
        return z, z, z, z
    nperseg = nperseg or _auto_nperseg(n, fs)
    nperseg = min(nperseg, n)
    block = max(nperseg, n // 10)
    rng = np.random.default_rng(seed)

    f0, _ = signal.welch(sig, fs=fs, nperseg=nperseg)
    acc = np.empty((n_boot, f0.size))
    for b in range(n_boot):
        idx = _circular_block_indices(n, block, rng)
        _, p = signal.welch(sig[idx], fs=fs, nperseg=nperseg, average="median")
        acc[b] = 10.0 * np.log10(p + 1e-12)
    lo_q, hi_q = (100.0 - ci) / 2.0, 100.0 - (100.0 - ci) / 2.0
    return (
        f0,
        np.median(acc, axis=0),
        np.percentile(acc, lo_q, axis=0),
        np.percentile(acc, hi_q, axis=0),
    )


def bootstrap_metric_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    setpoint: np.ndarray,
    gyro: np.ndarray,
    n_boot: int = 80,
    ci: float = 90.0,
    block_frac: float = 0.1,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Circular block bootstrap of a paired ``(setpoint, gyro)`` metric.

    ``metric_fn`` maps resampled ``(setpoint, gyro)`` -> scalar (e.g. a
    step-response rise time). Returns ``(point, lo, hi)``; NaNs are dropped.
    """
    setpoint = np.asarray(setpoint, dtype=float)
    gyro = np.asarray(gyro, dtype=float)
    n = min(setpoint.size, gyro.size)
    setpoint, gyro = setpoint[:n], gyro[:n]
    point = float(metric_fn(setpoint, gyro))
    if n < 128:
        return point, point, point
    block = max(16, int(block_frac * n))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = _circular_block_indices(n, block, rng)
        try:
            v = float(metric_fn(setpoint[idx], gyro[idx]))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if len(vals) < 5:
        return point, point, point
    lo_q, hi_q = (100.0 - ci) / 2.0, 100.0 - (100.0 - ci) / 2.0
    return point, float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q))
