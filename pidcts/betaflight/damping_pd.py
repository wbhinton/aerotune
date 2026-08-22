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
    
    # Crop to 100ms window
    window_samples = int(0.1 * fs)
    impulse_response = impulse_response[:window_samples]
    
    dt = 1.0 / fs
    step_response = np.cumsum(impulse_response) * dt
    
    # Normalize to 1.0 steady-state
    half_idx = int(window_samples * 0.5)
    ss_val = np.mean(step_response[half_idx:]) if half_idx < len(step_response) else 1.0
    if abs(ss_val) > 1e-5:
        step_response = step_response / ss_val
        
    t_response_ms = np.arange(window_samples) * dt * 1000.0
    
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
    
    rise_time = (t_90 - t_10) if (t_10 is not None and t_90 is not None) else None
    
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
    
    if target_d > 250.0:
        suggested_d = current_d
        suggested_p = float(round(current_p * 0.85))
        reduction_applied = True
        warnings.append(
            f"D-Term safety cap exceeded (Target D={target_d:.1f} > 250). "
            f"Capping D-term at current ({current_d}) and scaling P-term down by 15% to {suggested_p} "
            f"to prevent motor thermal runaway."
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
