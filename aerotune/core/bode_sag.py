import numpy as np
import sqlite3
from scipy.signal import welch
from aerotune.betaflight.damping_pd import estimate_step_response_wiener

# Scaling Constants
BF_P_SCALE = 0.032029
BF_I_SCALE = 0.244381
BF_D_SCALE = 0.000529


def calculate_bode_margins(G_plant, freqs, current_pids, fs=2000):
    """
    Calculates Gain Margin (GM), Phase Margin (PM), and crossover frequencies
    from the open-loop transfer function: L(f) = C(f) * G_plant(f).

    Returns:
        margins_dict: {
            "GM_db": float or None,
            "PM_deg": float or None,
            "crossover_hz": float or None,
            "phase_crossing_hz": float or None
        }
    """
    p, i, d = current_pids["P"], current_pids["I"], current_pids["D"]
    w = 2 * np.pi * freqs
    s = 1j * w

    # Reconstruct controller frequency response C(f)
    C = (p * BF_P_SCALE) + (i * BF_I_SCALE / (s + 1e-6)) + (d * BF_D_SCALE * s)

    # Open-loop transfer function L(f)
    L = C * G_plant

    magnitude = np.abs(L)
    phase_rad = np.unwrap(np.angle(L))
    phase_deg = phase_rad * (180.0 / np.pi)

    # 1. Phase Margin (PM)
    # PM is evaluated at the crossover frequency where |L(f)| = 1.0 (0 dB)
    # Search for the frequency where magnitude crosses 1.0
    crossover_idx = np.argmin(np.abs(magnitude - 1.0))
    crossover_hz = freqs[crossover_idx]

    # PM = 180 + Phase at crossover frequency
    phase_at_crossover = phase_deg[crossover_idx]
    # Normalize phase to -180 to 180 range
    phase_at_crossover_normalized = ((phase_at_crossover + 180) % 360) - 180
    PM_deg = 180.0 + phase_at_crossover_normalized

    # 2. Gain Margin (GM)
    # GM is evaluated at the phase crossing frequency where phase = -180 deg (or -pi rad)
    # Search for the frequency where phase crosses -180 deg
    phase_crossing_idx = np.argmin(np.abs(phase_at_crossover_normalized + 180.0))
    phase_crossing_hz = freqs[phase_crossing_idx]

    magnitude_at_phase_crossing = magnitude[phase_crossing_idx]
    if magnitude_at_phase_crossing > 0:
        GM_db = -20.0 * np.log10(magnitude_at_phase_crossing)
    else:
        GM_db = None

    return {
        "GM_db": float(GM_db) if GM_db is not None else None,
        "PM_deg": float(PM_deg),
        "crossover_hz": float(crossover_hz),
        "phase_crossing_hz": float(phase_crossing_hz)
    }


def analyze_vbat_gain_degradation(setpoint, gyro, vbat, fs=2000):
    """
    Splits a single flight log segment into three distinct battery voltage epochs:
    1. High Voltage (> 4.0V per cell)
    2. Mid Voltage (3.7V - 4.0V per cell)
    3. Low Voltage (< 3.7V per cell)

    Identifies cell count automatically from peak voltage.
    Runs Wiener deconvolution separately over each segment.
    Returns:
        epoch_responses: {
            "high": (t_ms, step_response),
            "mid": (t_ms, step_response),
            "low": (t_ms, step_response)
        }
    """
    # Estimate cells (e.g. 4S ~ 16.8V max, 6S ~ 25.2V max)
    max_v = np.max(vbat)
    if max_v > 18.0:
        cells = 6.0
    else:
        cells = 4.0

    vbat_cell = vbat / cells

    # Binary masks for epochs
    mask_high = vbat_cell >= 4.0
    mask_mid = (vbat_cell < 4.0) & (vbat_cell >= 3.7)
    mask_low = vbat_cell < 3.7

    epochs = {"high": mask_high, "mid": mask_mid, "low": mask_low}
    epoch_responses = {}

    for name, mask in epochs.items():
        if np.sum(mask) < fs * 0.5:  # Require at least 0.5 seconds of data to compute
            epoch_responses[name] = (None, None)
            continue

        # Extract subset of arrays
        sp_sub = setpoint[mask]
        gyro_sub = gyro[mask]

        # Run deconvolution (returns step_response, t_ms)
        step_resp, t_ms = estimate_step_response_wiener(sp_sub, gyro_sub, fs=fs)
        epoch_responses[name] = (t_ms, step_resp)

    return epoch_responses

