import numpy as np
from scipy.fft import fft, ifft
from pidcts.core.models import PIDAxis, TimeDomainMetrics, TuningReport

PTERM_SCALE = 0.032029
ITERM_SCALE = 0.244381
DTERM_SCALE = 0.000529

def estimate_step_response_wiener(
    setpoint: np.ndarray, 
    gyro: np.ndarray, 
    fs: int = 2000, 
    snr_ratio: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Isolates vehicle step response from pilot setpoint inputs via Wiener Deconvolution.
    
    Formula:
    G(f) = H*(f) / (|H(f)|^2 + lambda), where lambda = 1 / SNR.
    """
    n = len(setpoint)
    if n == 0 or len(gyro) != n:
        return np.zeros(100), np.arange(100) / fs
        
    snr_linear = 10.0 ** (snr_ratio / 10.0)
    reg_param = 1.0 / snr_linear
    
    X = fft(setpoint)
    Y = fft(gyro)
    
    X_max_power = np.max(np.abs(X) ** 2)
    reg_val = reg_param * X_max_power
    
    G = np.conj(X) / (np.abs(X) ** 2 + reg_val)
    H = Y * G
    
    impulse_response = np.real(ifft(H))
    
    # Taper the impulse response to 0 between 80ms and 120ms to prevent low-frequency integration drift
    window_samples = int(0.3 * fs)
    impulse_response = impulse_response[:window_samples]
    
    t_ms = np.arange(window_samples) * (1000.0 / fs)
    taper = np.ones(window_samples)
    
    t_start = 150.0
    t_end = 200.0
    
    taper_mask = (t_ms >= t_start) & (t_ms <= t_end)
    taper[taper_mask] = 0.5 * (1.0 + np.cos(np.pi * (t_ms[taper_mask] - t_start) / (t_end - t_start)))
    taper[t_ms > t_end] = 0.0
    
    impulse_tapered = impulse_response * taper
    
    dt = 1.0 / fs
    step_response = np.cumsum(impulse_tapered) * dt
    
    # Normalize to 1.0 steady-state based on the fully settled portion (220ms to 300ms)
    settled_mask = t_ms >= 220.0
    ss_val = np.mean(step_response[settled_mask]) if np.any(settled_mask) else 1.0
    if abs(ss_val) > 1e-5:
        step_response = step_response / ss_val
        
    t_response_ms = t_ms
    
    return step_response, t_response_ms

def compute_metrics(step_response: np.ndarray, t_response_ms: np.ndarray) -> TimeDomainMetrics:
    """
    Computes rise-time (10-90%), settling time (5%), and overshoot.
    """
    # 10% and 90% crossings
    idx_10 = np.where(step_response >= 0.1)[0]
    idx_90 = np.where(step_response >= 0.9)[0]
    
    t_10 = t_response_ms[idx_10[0]] if len(idx_10) > 0 else None
    t_90 = t_response_ms[idx_90[0]] if len(idx_90) > 0 else None
    
    rise_time = t_90
    
    # 5% settling time (remains within [0.95, 1.05] range)
    outside_5 = np.where((step_response < 0.95) | (step_response > 1.05))[0]
    if len(outside_5) > 0:
        last_outside_idx = outside_5[-1]
        # Settling time is the next sample after the last time it left the 5% band
        if last_outside_idx < len(t_response_ms) - 1:
            settling_time = t_response_ms[last_outside_idx + 1]
        else:
            settling_time = None
    else:
        settling_time = t_response_ms[0]
        
    # Overshoot
    peak_idx = np.argmax(step_response)
    peak_val = step_response[peak_idx]
    overshoot = max(0.0, (peak_val - 1.0) * 100.0)
    peak_time = t_response_ms[peak_idx]
    
    return TimeDomainMetrics(
        rise_time_ms=rise_time,
        settling_time_ms=settling_time,
        overshoot_pct=overshoot,
        peak_time_ms=peak_time
    )

def generate_tuning_report(
    axis: PIDAxis,
    current_p: float,
    current_d: float,
    target_d: float
) -> TuningReport:
    """
    Evaluates target tuning inputs, applying a safety cap constraint on D-term
    to prevent high-frequency noise amplification and motor heat.
    """
    warnings = []
    suggested_d = target_d
    suggested_p = current_p
    reduction_applied = False
    
    # D-term safety limit is +6dB (doubling of gain) relative to current tuning
    if current_d > 0.0 and target_d > 0.0:
        gain_increase_db = 20.0 * np.log10(target_d / current_d)
    else:
        gain_increase_db = 0.0
        
    if gain_increase_db > 6.0:
        # Capping D-term at maximum +6dB increase (which corresponds to 2 * current_d)
        suggested_d = current_d * 2.0
        suggested_p = float(round(current_p * 0.85))
        reduction_applied = True
        warnings.append(
            f"D-Term safety limit exceeded: Target D={target_d:.1f} is a +{gain_increase_db:.1f} dB increase, "
            f"exceeding the safe +6.0 dB limit (max D={suggested_d:.1f}). "
            f"Capping D-term to {suggested_d:.1f} (+6 dB) and scaling P-term down by 15% to {suggested_p} "
            f"to protect motors."
        )
    else:
        warnings.append("System damping within safe limits.")
        
    return TuningReport(
        axis=axis,
        current_p=current_p,
        current_d=current_d,
        suggested_p=suggested_p,
        suggested_d=suggested_d,
        warnings=warnings,
        reduction_applied=reduction_applied
    )
