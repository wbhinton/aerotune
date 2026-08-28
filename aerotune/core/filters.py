import numpy as np
from typing import List, Tuple, Dict, Any, Union
from scipy.signal import bilinear, freqz


def get_pt1_coefficients(fc: float, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns discrete transfer function coefficients (b, a) for a PT1 (1st-Order LPF) filter.
    Bilinear (Tustin) transform-aligned.
    """
    if fc <= 0 or fc >= fs / 2:
        return np.array([1.0, 0.0]), np.array([1.0, 0.0])
    Ts = 1.0 / fs
    RC = 1.0 / (2.0 * np.pi * fc)
    k = Ts / (RC + Ts)
    b = np.array([k, 0.0])
    a = np.array([1.0, -(1.0 - k)])
    return b, a


def get_biquad_lpf_coefficients(fc: float, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns discrete transfer function coefficients (b, a) for a 2nd-Order Butterworth LPF.
    Damping ratio (zeta) = 1/sqrt(2) = 0.707.
    """
    if fc <= 0 or fc >= fs / 2:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    w0 = 2.0 * np.pi * fc / fs
    alpha = np.sin(w0) / np.sqrt(2.0)
    cos_w0 = np.cos(w0)

    b0 = (1.0 - cos_w0) / 2.0
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    b = np.array([b0, b1, b2]) / a0
    a = np.array([a0, a1, a2]) / a0
    return b, a


def get_notch_coefficients(center_freq: float, bandwidth_hz: float, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns discrete transfer function coefficients (b, a) for a standard band-reject notch filter.
    Quality factor Q = center_freq / bandwidth_hz.
    """
    if center_freq <= 0 or bandwidth_hz <= 0 or center_freq >= fs / 2:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    w0 = 2.0 * np.pi * center_freq / fs
    Q = center_freq / bandwidth_hz
    alpha = np.sin(w0) / (2.0 * Q)
    cos_w0 = np.cos(w0)

    b0 = 1.0
    b1 = -2.0 * cos_w0
    b2 = 1.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    b = np.array([b0, b1, b2]) / a0
    a = np.array([a0, a1, a2]) / a0
    return b, a


def get_dynamic_cutoff(throttle, min_hz: float, max_hz: float, expo: float):
    """
    Calculates active dynamic lowpass frequency cutoff.
    Formula aligns with Betaflight dynamic_curve_expo parameters:
    cutoff = min_hz + (max_hz - min_hz) * (throttle^expo)
    Supports both scalar float inputs and vectorized numpy arrays.
    """
    if expo <= 0:
        expo = 1.0
    scale = np.asarray(throttle, dtype=float) ** expo
    cutoff = min_hz + (max_hz - min_hz) * scale
    if np.isscalar(throttle) or (isinstance(throttle, np.ndarray) and throttle.ndim == 0):
        return float(cutoff)
    return cutoff


def compute_filter_frequency_response(b: np.ndarray, a: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """
    Computes frequency response H(f) over custom freq range using scipy.signal.freqz.
    """
    w, h = freqz(b, a, worN=freqs, fs=fs)
    return h


def compute_cumulative_phase_and_delay(b_a_list: List[Tuple[np.ndarray, np.ndarray]], freqs: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Takes a list of (b, a) coefficient tuples, computes the cascaded complex frequency response
    H_total(f) = H_1(f) * H_2(f) * ...
    Returns:
    - attenuation_db (dB): attenuation array across the frequency band
    - phase_deg (degrees): cumulative phase shift
    - group_delay_ms (ms): cumulative group delay (negative derivative of phase)
    """
    H_total = np.ones_like(freqs, dtype=complex)

    for b, a in b_a_list:
        h = compute_filter_frequency_response(b, a, freqs, fs)
        H_total *= h

    attenuation_db = 20.0 * np.log10(np.abs(H_total) + 1e-12)
    phase_rad = np.unwrap(np.angle(H_total))
    phase_deg = phase_rad * (180.0 / np.pi)

    # Negative derivative of phase with respect to angular frequency: gd = -d(phase)/dw
    w = 2.0 * np.pi * freqs
    group_delay_sec = -np.gradient(phase_rad) / (np.gradient(w) + 1e-12)
    group_delay_ms = group_delay_sec * 1000.0

    # Clip numerical edge noise
    group_delay_ms = np.clip(group_delay_ms, 0.0, 50.0)

    return attenuation_db, phase_deg, group_delay_ms


# Object-Oriented Filter Stack Classes for Backward Compatibility
class PT1:
    def __init__(self, fc: float):
        self.fc = fc
        self.wc = 2.0 * np.pi * fc

    def response(self, freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * np.pi * freqs
        s = 1j * w
        return self.wc / (s + self.wc)

    def response_discrete(self, freqs: np.ndarray, fs: float) -> np.ndarray:
        b, a = get_pt1_coefficients(self.fc, fs)
        return compute_filter_frequency_response(b, a, freqs, fs)


class PT2:
    def __init__(self, fc: float):
        self.fc = fc
        self.wc = 2.0 * np.pi * fc

    def response(self, freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * np.pi * freqs
        s = 1j * w
        return (self.wc ** 2) / ((s + self.wc) ** 2)

    def response_discrete(self, freqs: np.ndarray, fs: float) -> np.ndarray:
        pt1 = PT1(self.fc)
        return pt1.response_discrete(freqs, fs) ** 2


class Biquad:
    def __init__(self, f0: float, Q: float = 0.707):
        self.f0 = f0
        self.Q = Q
        self.w0 = 2.0 * np.pi * f0

    def response(self, freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * np.pi * freqs
        s = 1j * w
        num = self.w0 ** 2
        den = s**2 + (self.w0 / self.Q) * s + self.w0**2
        return num / den

    def response_discrete(self, freqs: np.ndarray, fs: float) -> np.ndarray:
        b, a = get_biquad_lpf_coefficients(self.f0, fs)
        return compute_filter_frequency_response(b, a, freqs, fs)


class Notch:
    def __init__(self, f0: float, Q: float):
        self.f0 = f0
        self.Q = Q
        self.w0 = 2.0 * np.pi * f0

    def response(self, freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * np.pi * freqs
        s = 1j * w
        num = s**2 + self.w0**2
        den = s**2 + (self.w0 / self.Q) * s + self.w0**2
        return num / den

    def response_discrete(self, freqs: np.ndarray, fs: float) -> np.ndarray:
        bw = self.f0 / self.Q if self.Q > 0 else self.f0
        b, a = get_notch_coefficients(self.f0, bw, fs)
        return compute_filter_frequency_response(b, a, freqs, fs)


class RPMNotch:
    """
    Models dynamic RPM notches tracking motor harmonics with weights and fade-in logic.
    """
    def __init__(self, base_freq: float, weights: List[float], Q_gui: float):
        self.base_freq = base_freq
        self.weights = weights
        self.Q = Q_gui / 100.0

    def response(self, freqs: np.ndarray) -> np.ndarray:
        h_total = np.ones_like(freqs, dtype=complex)
        for i, weight in enumerate(self.weights):
            if weight <= 0.0:
                continue
            harmonic_f = self.base_freq * (i + 1)
            fade_in = 1.0 if harmonic_f > 50.0 else (harmonic_f / 50.0)
            effective_Q = self.Q * (weight / 100.0) * fade_in
            if effective_Q > 0.05:
                notch = Notch(harmonic_f, effective_Q)
                h_total *= notch.response(freqs)
        return h_total

    def response_discrete(self, freqs: np.ndarray, fs: float) -> np.ndarray:
        h_total = np.ones_like(freqs, dtype=complex)
        for i, weight in enumerate(self.weights):
            if weight <= 0.0:
                continue
            harmonic_f = self.base_freq * (i + 1)
            fade_in = 1.0 if harmonic_f > 50.0 else (harmonic_f / 50.0)
            effective_Q = self.Q * (weight / 100.0) * fade_in
            if effective_Q > 0.05:
                notch = Notch(harmonic_f, effective_Q)
                h_total *= notch.response_discrete(freqs, fs)
        return h_total


class YawLP:
    """
    Yaw Lowpass Filter is modeled as being applied only to the P-term on Yaw axis.
    """
    def __init__(self, fc: float):
        self.fc = fc
        self.pt1 = PT1(fc)

    def response(self, freqs: np.ndarray, is_p_term: bool = True) -> np.ndarray:
        if is_p_term:
            return self.pt1.response(freqs)
        return np.ones_like(freqs, dtype=complex)

    def response_discrete(self, freqs: np.ndarray, fs: float, is_p_term: bool = True) -> np.ndarray:
        if is_p_term:
            return self.pt1.response_discrete(freqs, fs)
        return np.ones_like(freqs, dtype=complex)


def calculate_q_factor(center_freq: float, bw_hz: float) -> float:
    """
    QGUI = (Center_Freq / BW) * 100
    """
    if bw_hz <= 0.0:
        return 100.0
    return (center_freq / bw_hz) * 100.0


def compute_phase_and_group_delay(b: np.ndarray, a: np.ndarray, freqs: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes Phase Delay (degrees) and Group Delay (ms) for digital filter coefficients (b, a).
    """
    w, h = freqz(b, a, worN=freqs, fs=fs)
    phase_rad = np.unwrap(np.angle(h))
    phase_deg = phase_rad * (180.0 / np.pi)

    df = freqs[1] - freqs[0]
    group_delay_ms = -np.gradient(phase_rad) / (2.0 * np.pi * df) * 1000.0
    return phase_deg, group_delay_ms


def compute_stack_latency_summary(
    filters_list: List[Any], 
    resonance_f: float = 230.0,
    freqs: np.ndarray = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Calculates Phase Shift (degrees) and Group Delay (ms) across the filter stack.
    """
    if freqs is None:
        freqs = np.linspace(1.0, 999.0, 1000)

    h_total = np.ones_like(freqs, dtype=complex)
    for filt in filters_list:
        h_total *= filt.response(freqs)

    magnitude = np.abs(h_total)
    phase = np.unwrap(np.angle(h_total))

    df = freqs[1] - freqs[0]
    group_delay_ms = -np.gradient(phase) / (2.0 * np.pi * df) * 1000.0

    res_idx = np.argmin(np.abs(freqs - resonance_f))
    res_mag = magnitude[res_idx]
    res_phase_deg = np.degrees(phase[res_idx])
    res_delay = group_delay_ms[res_idx]

    resonance_metrics = {
        "frequency": resonance_f,
        "magnitude_db": float(20.0 * np.log10(res_mag + 1e-6)),
        "phase_shift_deg": float(res_phase_deg),
        "group_delay_ms": float(res_delay)
    }

    return freqs, magnitude, group_delay_ms, resonance_metrics


def compute_stack_latency_summary_discrete(
    filters_list: List[Any],
    fs: float,
    resonance_f: float = 230.0,
    freqs: np.ndarray = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Calculates Phase Shift (degrees) and Group Delay (ms) across the discrete filter stack.
    """
    if freqs is None:
        freqs = np.linspace(1.0, 999.0, 1000)

    h_total = np.ones_like(freqs, dtype=complex)
    for filt in filters_list:
        h_total *= filt.response_discrete(freqs, fs)

    magnitude = np.abs(h_total)
    phase = np.unwrap(np.angle(h_total))
    phase_deg = phase * (180.0 / np.pi)

    df = freqs[1] - freqs[0]
    group_delay_ms = -np.gradient(phase) / (2.0 * np.pi * df) * 1000.0

    res_idx = np.argmin(np.abs(freqs - resonance_f))
    res_mag = magnitude[res_idx]
    res_phase_deg = phase_deg[res_idx]
    res_delay = group_delay_ms[res_idx]

    resonance_metrics = {
        "frequency": resonance_f,
        "magnitude_db": float(20.0 * np.log10(res_mag + 1e-6)),
        "phase_shift_deg": float(res_phase_deg),
        "group_delay_ms": float(res_delay)
    }

    return freqs, magnitude, group_delay_ms, resonance_metrics
