import numpy as np
from scipy.signal import welch, coherence

# Use scipy.integrate.trapezoid or numpy.trapz/np.trapezoid safely for all numpy/scipy versions
try:
    from scipy.integrate import trapezoid as _trapz
except ImportError:
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def detect_propwash_severity_index(gyro, throttle, fs=2000):
    """
    Unsupervised propwash event detector.
    Searches for rapid throttle cuts (< 15%) followed instantly by throttle punches (> 50%)
    coupled with sharp rate corrections.

    Returns:
        PSI_score (float): Integrated RMS power in the 20 Hz - 80 Hz propwash band.
    """
    N = len(throttle)
    window_samples = int(fs * 1.5)  # 1.5 second analysis window
    propwash_rms_values = []

    # Calculate rolling envelope
    # Simple search for throttle drop-punch triggers
    i = int(fs * 0.5)
    while i < N - window_samples:
        # Check for throttle cut: recent minimum throttle is < 15%
        recent_min_throttle = np.min(throttle[i - int(fs * 0.3):i])
        if recent_min_throttle < 15.0:
            # Check for sudden punch: current throttle is > 50%
            if throttle[i] > 50.0:
                # Isolate 1.5 second window following the punch
                gyro_window = gyro[i:i + window_samples]

                # Run Welch PSD on this isolated event segment
                f, psd = welch(gyro_window, fs=fs, nperseg=min(len(gyro_window), 256))

                # Integrate power in 20 Hz - 80 Hz propwash band
                mask_band = (f >= 20.0) & (f <= 80.0)
                if np.sum(mask_band) > 0:
                    band_power = np.sqrt(_trapz(psd[mask_band], f[mask_band]))
                    propwash_rms_values.append(band_power)

                # Advance pointer to skip overlapping detections within this event
                i += window_samples
                continue
        i += 1

    if len(propwash_rms_values) > 0:
        return float(np.mean(propwash_rms_values))
    return 0.0


def auto_detect_tpa_breakpoint(gyro, d_term, throttle, fs=2000):
    """
    Slices flight log across ten throttle brackets (0-10%, 10-20%... 90-100%).
    Computes integrated RMS noise of the D-term in the 30-80 Hz band across brackets.
    Identifies where noise rises > 6dB and returns the proposed TPA Breakpoint and TPA Rate.
    """
    bins = np.linspace(0.0, 100.0, 11)
    noise_by_bracket = []

    for i in range(10):
        mask = (throttle >= bins[i]) & (throttle < bins[i + 1])
        if np.sum(mask) < fs * 0.2:  # Minimum 200ms
            noise_by_bracket.append(0.0)
            continue

        d_sub = d_term[mask]
        f, psd = welch(d_sub, fs=fs, nperseg=min(len(d_sub), 128))
        mask_band = (f >= 30.0) & (f <= 80.0)

        if np.sum(mask_band) > 0:
            rms_noise = np.sqrt(_trapz(psd[mask_band], f[mask_band]))
            noise_by_bracket.append(rms_noise)
        else:
            noise_by_bracket.append(0.0)

    # Locate where the noise floor steepens (crosses a 6dB rise from base)
    base_noise = np.median(noise_by_bracket[:3]) + 1e-12
    tpa_breakpoint_pct = 100.0
    suggested_tpa_rate = 0.0

    for i in range(3, 10):
        ratio_db = 20.0 * np.log10(noise_by_bracket[i] / base_noise)
        if ratio_db > 6.0:  # Identifies >6dB rise
            tpa_breakpoint_pct = bins[i]
            # Estimate required attenuation rate to drop it back to base
            suggested_tpa_rate = min(0.85, (ratio_db - 6.0) / 15.0)
            break

    # Map throttle % to standard Betaflight microseconds (1000 - 2000us)
    tpa_breakpoint_us = int(1000 + (tpa_breakpoint_pct / 100.0) * 1000)

    return {
        "noise_curve": noise_by_bracket,
        "breakpoint_us": tpa_breakpoint_us,
        "suggested_rate": round(suggested_tpa_rate, 2)
    }


def analyze_rc_jitter_spikes(setpoint, d_term, fs=2000):
    """
    Analyzes high-frequency packet stepping/jitter on the setpoint.
    Calculates derivative of setpoint to isolate packet intervals.
    Runs coherence between setpoint derivative and D-term motor command feedback.
    """
    # First derivative of setpoint isolates packet steps
    d_setpoint = np.diff(setpoint) * fs
    # Pad to match length
    d_setpoint = np.append(d_setpoint, 0.0)

    # Calculate cross-spectral coherence
    f, coh = coherence(d_setpoint, d_term, fs=fs, nperseg=256)

    # Jitter bleed is calculated as the average coherence in the high frequency band
    jitter_mask = (f >= 100.0) & (f <= 500.0)
    if np.sum(jitter_mask) > 0:
        jitter_bleed_index = np.mean(coh[jitter_mask])
    else:
        jitter_bleed_index = 0.0

    return {
        "jitter_to_heat_pct": float(jitter_bleed_index * 100.0),
        "coherence_curve": (f.tolist(), coh.tolist())
    }

