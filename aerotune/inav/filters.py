import numpy as np


def biquad_notch_coefficients(center_freq, bandwidth, fs):
    """
    Generates discrete Biquad notch filter coefficients (b, a).
    """
    w0 = 2 * np.pi * center_freq / fs
    alpha = np.sin(w0) / (2.0 * (center_freq / bandwidth))

    b0 = 1.0
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0
    a0 = 1.0 + alpha
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha

    b = np.array([b0, b1, b2]) / a0
    a = np.array([a0, a1, a2]) / a0
    return b, a


def simulate_inav_filter_delay(freqs, gyro_lpf1_hz, adaptive_lpf_min, adaptive_lpf_max, matrix_notches, fs=2000):
    """
    Simulates the cumulative group delay of INAV's unique DSP pipeline:
    1. Static Gyro Lowpass (typically PT1 or PT2)
    2. Adaptive Lowpass (Model as PT1 at its active dynamic frequency)
    3. Matrix Filters (3 cascaded dynamic Biquad notch filters)

    Returns group_delay (ms) and attenuation (dB) arrays over freqs.
    """
    w = 2 * np.pi * freqs
    dt = 1.0 / fs

    # Initialize complex frequency response
    H_total = np.ones_like(freqs, dtype=complex)

    # 1. Base Gyro LPF1 (Model as PT1)
    if gyro_lpf1_hz > 0:
        tau = 1.0 / (2.0 * np.pi * gyro_lpf1_hz)
        H_lpf = 1.0 / (1.0 + 1j * w * tau)
        H_total *= H_lpf

    # 2. Adaptive LPF (Estimating active center frequency during hover)
    # Model as an active PT1 at the midpoint of min/max cutoff limits
    active_adaptive_hz = (adaptive_lpf_min + adaptive_lpf_max) / 2.0
    if active_adaptive_hz > 0:
        tau_ad = 1.0 / (2.0 * np.pi * active_adaptive_hz)
        H_ad = 1.0 / (1.0 + 1j * w * tau_ad)
        H_total *= H_ad

    # 3. 3-Peak Matrix Notch Filters (Cascading 3 Biquads per axis)
    for center_hz, bw in matrix_notches:
        if center_hz > 0 and bw > 0:
            b, a = biquad_notch_coefficients(center_hz, bw, fs)
            # Evaluate biquad transfer response across frequencies w
            # H(e^(j*w*dt)) = (b0 + b1*e^(-j*w*dt) + b2*e^(-2j*w*dt)) / (a0 + a1*e^(-j*w*dt) + a2*e^(-2j*w*dt))
            num = b[0] + b[1] * np.exp(-1j * w * dt) + b[2] * np.exp(-2j * w * dt)
            den = a[0] + a[1] * np.exp(-1j * w * dt) + a[2] * np.exp(-2j * w * dt)
            H_notch = num / (den + 1e-12)
            H_total *= H_notch

    # Calculate Attenuation (dB) and Group Delay (ms)
    attenuation_db = 20.0 * np.log10(np.abs(H_total) + 1e-12)

    # Group delay is the negative derivative of phase response: dg = -d(phase)/dw
    phase = np.unwrap(np.angle(H_total))
    group_delay_sec = -np.gradient(phase) / (np.gradient(w) + 1e-12)
    group_delay_ms = group_delay_sec * 1000.0

    # Crop negative numerical noise at high frequencies
    group_delay_ms = np.clip(group_delay_ms, 0.0, 50.0)

    return attenuation_db, group_delay_ms

