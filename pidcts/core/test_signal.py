import numpy as np
from scipy.signal import lfilter
from pidcts.core.filters import (
    get_pt1_coefficients,
    get_biquad_lpf_coefficients,
    get_notch_coefficients,
    get_dynamic_cutoff
)


def run_offline_filter_sandbox(
    raw_gyro_signal,
    throttle_signal,
    fs,
    gyro_lpf1_enabled,
    gyro_lpf1_min,
    gyro_lpf1_max,
    gyro_lpf1_expo,
    gyro_lpf1_type,
    gyro_lpf2_enabled,
    gyro_lpf2_static,
    gyro_lpf2_type,
    rpm_enabled,
    rpm_q,
    static_notch_enabled,
    static_notch_freq,
    static_notch_bw
):
    """
    Sequentially applies the user's virtual filter stack over a raw, in-memory telemetry array.
    To support dynamic lowpasses (where the cutoff moves sample-by-sample with throttle),
    we discretize throttle into sample bins or use sample-by-sample PT1 update structures.
    """
    sig = np.ascontiguousarray(raw_gyro_signal, dtype=float)
    N = len(sig)

    # 1. Apply Gyro Lowpass 2 (Static)
    if gyro_lpf2_enabled and gyro_lpf2_static > 0:
        if gyro_lpf2_type == "PT1":
            b, a = get_pt1_coefficients(gyro_lpf2_static, fs)
        else:
            b, a = get_biquad_lpf_coefficients(gyro_lpf2_static, fs)
        sig = lfilter(b, a, sig)

    # 2. Apply Static Notch Filter
    if static_notch_enabled and static_notch_freq > 0 and static_notch_bw > 0:
        b, a = get_notch_coefficients(static_notch_freq, static_notch_bw, fs)
        sig = lfilter(b, a, sig)

    # 3. Apply Gyro Lowpass 1 (Dynamic / Throttle-dependent)
    if gyro_lpf1_enabled and gyro_lpf1_min > 0 and gyro_lpf1_max > 0:
        # Pre-compute the moving cutoffs samples
        cutoffs = get_dynamic_cutoff(throttle_signal, gyro_lpf1_min, gyro_lpf1_max, gyro_lpf1_expo)

        # Vectorized sample-by-sample simulation of a PT1 filter with variable cutoff:
        # y[n] = k[n]*x[n] + (1-k[n])*y[n-1]
        # Ts = 1 / fs; RC = 1 / (2*pi*fc) => k = Ts / (RC + Ts)
        Ts = 1.0 / fs
        RC = 1.0 / (2.0 * np.pi * cutoffs)
        k_array = Ts / (RC + Ts)

        # Executing the dynamic difference equation in Python:
        # Pre-allocate output array
        sig_filtered = np.zeros(N, dtype=float)
        last_y = 0.0
        for i in range(N):
            k = k_array[i]
            y = k * sig[i] + (1.0 - k) * last_y
            sig_filtered[i] = y
            last_y = y
        sig = sig_filtered

    return sig

