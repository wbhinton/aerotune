import numpy as np
from typing import List, Tuple, Dict, Any

class PT1:
    def __init__(self, fc: float):
        self.fc = fc
        self.wc = 2.0 * np.pi * fc

    def response(self, freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * np.pi * freqs
        s = 1j * w
        return self.wc / (s + self.wc)

class PT2:
    def __init__(self, fc: float):
        self.fc = fc
        self.wc = 2.0 * np.pi * fc

    def response(self, freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * np.pi * freqs
        s = 1j * w
        return (self.wc ** 2) / ((s + self.wc) ** 2)

class Biquad:
    def __init__(self, f0: float, Q: float):
        self.f0 = f0
        self.Q = Q
        self.w0 = 2.0 * np.pi * f0

    def response(self, freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * np.pi * freqs
        s = 1j * w
        num = self.w0 ** 2
        den = s**2 + (self.w0 / self.Q) * s + self.w0**2
        return num / den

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

class RPMNotch:
    """
    Models dynamic RPM notches tracking motor harmonics with weights and fade-in logic.
    """
    def __init__(self, base_freq: float, weights: List[float], Q_gui: float):
        self.base_freq = base_freq
        self.weights = weights
        # QGUI = (Center_Freq / BW) * 100
        # Q_real = Q_gui / 100
        self.Q = Q_gui / 100.0

    def response(self, freqs: np.ndarray) -> np.ndarray:
        h_total = np.ones_like(freqs, dtype=complex)
        # Apply harmonics (1x, 2x, 3x)
        for i, weight in enumerate(self.weights):
            if weight <= 0.0:
                continue
            harmonic_f = self.base_freq * (i + 1)
            # Frequency based fade-in: RPM filters are less active at very low frequencies (< 50Hz)
            fade_in = 1.0 if harmonic_f > 50.0 else (harmonic_f / 50.0)
            
            # Scale Q based on harmonic weight and fade-in
            effective_Q = self.Q * (weight / 100.0) * fade_in
            if effective_Q > 0.05:
                notch = Notch(harmonic_f, effective_Q)
                h_total *= notch.response(freqs)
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

def calculate_q_factor(center_freq: float, bw_hz: float) -> float:
    """
    QGUI = (Center_Freq / BW) * 100
    """
    if bw_hz <= 0.0:
        return 100.0
    return (center_freq / bw_hz) * 100.0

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
    
    # Group delay (ms) = -d(phase)/df * (1 / (2*pi)) * 1000
    df = freqs[1] - freqs[0]
    group_delay_ms = -np.gradient(phase) / (2.0 * np.pi * df) * 1000.0
    
    # Calculate response at resonance frequency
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
