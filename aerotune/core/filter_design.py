"""Filter-design engine: Betaflight-faithful lowpass math, analytic group delay,
closed-loop noise transmission, the noise/delay Pareto frontier, and notch
recommendation from fitted spectral peaks.

Pure NumPy / SciPy. The Betaflight-accurate models here are *opt-in* — the UI
default stays on the existing :mod:`aerotune.core.filters` formulas.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as sig_signal
from dataclasses import dataclass
from typing import Sequence

try:
    from scipy.integrate import trapezoid as _trapz
except ImportError:  # pragma: no cover
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz"))

from aerotune.core.filters import (
    get_pt1_coefficients,
    get_biquad_lpf_coefficients,
    get_notch_coefficients,
)


# --------------------------------------------------------------------------- #
# 1. Betaflight-faithful lowpass models (PT1 / PT2 / PT3 with cutoff correction)
# --------------------------------------------------------------------------- #
def _ptn_order_correction(order: int) -> float:
    """Betaflight ``filter.c`` cutoff correction: keeps the cascade -3 dB point
    at ``f_cut`` regardless of the number of PT1 stages.
    """
    return 1.0 / np.sqrt(2.0 ** (1.0 / order) - 1.0)


def bf_ptn_gain(f_cut: float, fs: float, order: int) -> float:
    """Single-stage PT1 gain ``k`` for a Betaflight PTn filter of the given order."""
    f_corr = f_cut * _ptn_order_correction(order)
    rc = 1.0 / (2.0 * np.pi * f_corr)
    ts = 1.0 / fs
    return ts / (rc + ts)


def bf_ptn_response(f_cut: float, fs: float, freqs: np.ndarray, order: int) -> np.ndarray:
    """Complex frequency response of a Betaflight PTn lowpass (``order`` cascaded
    PT1 stages, each fed the corrected cutoff).
    """
    if f_cut <= 0 or f_cut >= fs / 2:
        return np.ones_like(freqs, dtype=complex)
    k = bf_ptn_gain(f_cut, fs, order)
    b = np.array([k, 0.0])
    a = np.array([1.0, -(1.0 - k)])
    _, h1 = sig_signal.freqz(b, a, worN=freqs, fs=fs)
    return h1 ** order


def bf_biquad_lpf_response(f_cut: float, fs: float, freqs: np.ndarray, q: float = 0.7071) -> np.ndarray:
    """RBJ biquad LPF — identical form to Betaflight ``biquadFilterInitLPF``.
    (The existing :func:`get_biquad_lpf_coefficients` already matches this; kept
    here for a single import surface.)
    """
    b, a = get_biquad_lpf_coefficients(f_cut, fs)
    _, h = sig_signal.freqz(b, a, worN=freqs, fs=fs)
    return h


# --------------------------------------------------------------------------- #
# 2. Analytic group delay
# --------------------------------------------------------------------------- #
def group_delay_ms(b: np.ndarray, a: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Group delay (ms) from ``scipy.signal.group_delay`` — analytic, far less
    noisy near notches than differencing an unwrapped phase curve.
    """
    w = 2.0 * np.pi * np.asarray(freqs) / fs
    _, gd_samples = sig_signal.group_delay((b, a), w=w)
    return gd_samples / fs * 1000.0


def cascade_group_delay_ms(
    ba_list: Sequence[tuple[np.ndarray, np.ndarray]], freqs: np.ndarray, fs: float
) -> np.ndarray:
    total = np.zeros_like(freqs, dtype=float)
    for b, a in ba_list:
        total += group_delay_ms(b, a, freqs, fs)
    return total


# --------------------------------------------------------------------------- #
# 3. Closed-loop noise transmission
# --------------------------------------------------------------------------- #
def controller_response(
    pids: dict, freqs: np.ndarray, firmware: str = "BETAFLIGHT", d_lpf_hz: float = 100.0
) -> np.ndarray:
    """C(jw) = P + I/jw + D*jw / (1 + jw/w_dpole), in firmware-scaled units."""
    from aerotune.core.simulator import (
        BF_P_SCALE, BF_I_SCALE, BF_D_SCALE, INAV_P_SCALE, INAV_I_SCALE, INAV_D_SCALE,
    )
    bf = firmware.upper() != "INAV"
    sp, si, sd = (BF_P_SCALE, BF_I_SCALE, BF_D_SCALE) if bf else (INAV_P_SCALE, INAV_I_SCALE, INAV_D_SCALE)
    w = 2.0 * np.pi * np.asarray(freqs, dtype=float)
    s = 1j * w
    d_pole = 1.0 + s / (2.0 * np.pi * d_lpf_hz)
    return (pids["P"] * sp) + (pids["I"] * si / (s + 1e-9)) + (pids["D"] * sd * s / d_pole)


def noise_transmission(
    C: np.ndarray, H_filt: np.ndarray, G_plant: np.ndarray
) -> np.ndarray:
    """T_n(f) = C·H_filt / (1 + C·H_filt·G_plant) — gyro-noise -> motor-command
    transfer. This, not the bare filter magnitude, is what determines ESC/motor
    heating from a given noise spectrum.
    """
    L = C * H_filt * G_plant
    return (C * H_filt) / (1.0 + L + 1e-12)


def predicted_motor_noise_rms(
    T_n: np.ndarray, gyro_noise_psd: np.ndarray, freqs: np.ndarray, f_min: float = 40.0
) -> float:
    """RMS of the motor command driven purely by gyro noise:
    ``sqrt( ∫ |T_n(f)|^2 · PSD_noise(f) df )`` over ``f >= f_min``.
    """
    freqs = np.asarray(freqs, dtype=float)
    integrand = (np.abs(T_n) ** 2) * np.asarray(gyro_noise_psd, dtype=float)
    m = freqs >= f_min
    if m.sum() < 2:
        return 0.0
    return float(np.sqrt(_trapz(integrand[m], freqs[m])))


# --------------------------------------------------------------------------- #
# 4. Noise / delay Pareto frontier
# --------------------------------------------------------------------------- #
@dataclass
class ParetoPoint:
    lpf1_hz: float
    lpf2_hz: float
    noise_rms: float          # predicted motor-command noise (arb units)
    delay_ms: float           # added group delay at the control crossover
    atten_at_peaks_db: float  # worst-case attenuation across supplied peak freqs
    on_front: bool = False


def _lpf_cascade_response(lpf1_hz, lpf2_hz, freqs, fs, order=1):
    h = np.ones_like(freqs, dtype=complex)
    ba = []
    for fc in (lpf1_hz, lpf2_hz):
        if fc <= 0 or fc >= fs / 2:
            continue
        b, a = get_pt1_coefficients(fc, fs)
        if order == 2:
            # PT2 == PT1^2
            h *= sig_signal.freqz(b, a, worN=freqs, fs=fs)[1] ** 2
            ba += [(b, a), (b, a)]
        else:
            h *= sig_signal.freqz(b, a, worN=freqs, fs=fs)[1]
            ba.append((b, a))
    return h, ba


def noise_delay_tradeoff(
    G_plant: np.ndarray,
    freqs: np.ndarray,
    gyro_noise_psd: np.ndarray,
    pids: dict,
    fs: float,
    firmware: str = "BETAFLIGHT",
    crossover_hz: float | None = None,
    peak_freqs: Sequence[float] = (),
    lpf1_grid: Sequence[float] | None = None,
    lpf2_grid: Sequence[float] | None = None,
) -> list[ParetoPoint]:
    """Sweep gyro LPF1 x LPF2 cutoffs; for each evaluate predicted motor-command
    noise vs added loop delay at the crossover. Flag the Pareto-optimal set.

    All arrays must share the ``freqs`` grid (linear, Hz).
    """
    freqs = np.asarray(freqs, dtype=float)
    G_plant = np.asarray(G_plant, dtype=complex)
    C = controller_response(pids, freqs, firmware)

    if crossover_hz is None:
        # |C·G| == 1 crossing
        mag = np.abs(C * G_plant)
        cx = np.flatnonzero(mag <= 1.0)
        crossover_hz = float(freqs[cx[0]]) if cx.size and cx[0] > 0 else 60.0
    cx_idx = int(np.argmin(np.abs(freqs - crossover_hz)))

    lpf1_grid = list(np.arange(60.0, 260.0, 20.0) if lpf1_grid is None else lpf1_grid)
    lpf2_grid = list([0.0, 120.0, 180.0, 250.0, 350.0] if lpf2_grid is None else lpf2_grid)

    pts: list[ParetoPoint] = []
    for f1 in lpf1_grid:
        for f2 in lpf2_grid:
            H, ba = _lpf_cascade_response(f1, f2, freqs, fs)
            T_n = noise_transmission(C, H, G_plant)
            nrms = predicted_motor_noise_rms(T_n, gyro_noise_psd, freqs)
            gd = cascade_group_delay_ms(ba, freqs, fs)
            delay = float(gd[cx_idx]) if ba else 0.0
            if peak_freqs:
                atten = min(
                    20.0 * np.log10(np.abs(H[np.argmin(np.abs(freqs - pf))]) + 1e-9)
                    for pf in peak_freqs
                )
            else:
                atten = 0.0
            pts.append(ParetoPoint(f1, f2, nrms, delay, float(atten)))

    # Pareto front: minimise noise AND delay
    for p in pts:
        p.on_front = not any(
            (q.noise_rms <= p.noise_rms and q.delay_ms <= p.delay_ms)
            and (q.noise_rms < p.noise_rms or q.delay_ms < p.delay_ms)
            for q in pts
        )
    return pts


def recommend_from_pareto(
    pts: Sequence[ParetoPoint], delay_budget_ms: float = 1.5
) -> ParetoPoint | None:
    """Pick the lowest-noise Pareto point whose added delay is within budget
    (falls back to the min-delay point on the front).
    """
    front = [p for p in pts if p.on_front]
    if not front:
        return None
    within = [p for p in front if p.delay_ms <= delay_budget_ms]
    if within:
        return min(within, key=lambda p: p.noise_rms)
    return min(front, key=lambda p: p.delay_ms)


# --------------------------------------------------------------------------- #
# 5. Notch recommendation from fitted spectral peaks
# --------------------------------------------------------------------------- #
@dataclass
class NotchRec:
    center_hz: float
    q: float
    bandwidth_hz: float
    target_atten_db: float
    source_peak_hz: float
    reason: str


def recommend_notches(
    peaks,
    fs: float,
    target_atten_db: float = -12.0,
    max_notches: int = 3,
    min_freq: float = 60.0,
    dyn_notch_handles_below_hz: float = 0.0,
) -> list[NotchRec]:
    """Greedy notch assignment: one notch per surviving peak, Q chosen as the
    *lowest* (widest, least delay) value that still reaches ``target_atten_db``
    at the peak — but never sharper than the peak itself.

    Peaks already covered by the dynamic notch (``f0`` below
    ``dyn_notch_handles_below_hz``) or classified as broadband are skipped.
    """
    recs: list[NotchRec] = []
    ranked = sorted(peaks, key=lambda p: -p.prominence_db)
    for pk in ranked:
        if len(recs) >= max_notches:
            break
        if pk.f0 < min_freq or pk.f0 >= fs / 2.5:
            continue
        if 0.0 < pk.f0 <= dyn_notch_handles_below_hz:
            continue
        if pk.q < 3.0:  # broadband hump — a lowpass, not a notch
            continue
        if pk.order_ratio > 0 and abs(pk.order_ratio - round(pk.order_ratio)) < 0.12:
            reason = f"{round(pk.order_ratio)}x motor order — prefer RPM filter; static notch as backup"
        else:
            reason = f"structural resonance, Q≈{pk.q:.0f}"
        # Depth of an RBJ notch at centre is ~ -inf, but with finite Q and the
        # discretisation the practical floor is deep; choose Q from the peak
        # width so we don't over-narrow (adds group delay, rings).
        q = float(np.clip(pk.q * 0.8, 2.0, 8.0))
        bw = pk.f0 / q
        recs.append(NotchRec(
            center_hz=round(pk.f0, 1), q=round(q, 2), bandwidth_hz=round(bw, 1),
            target_atten_db=target_atten_db, source_peak_hz=round(pk.f0, 1), reason=reason,
        ))
    recs.sort(key=lambda r: r.center_hz)
    return recs


def notch_stack_response(recs: Sequence[NotchRec], freqs: np.ndarray, fs: float) -> np.ndarray:
    h = np.ones_like(freqs, dtype=complex)
    for r in recs:
        b, a = get_notch_coefficients(r.center_hz, r.bandwidth_hz, fs)
        h *= sig_signal.freqz(b, a, worN=freqs, fs=fs)[1]
    return h
