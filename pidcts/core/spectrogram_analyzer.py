import numpy as np
import scipy.signal as signal
import plotly.graph_objects as go
import streamlit as st
from typing import Dict, Any, Tuple

def calculate_sdft_resolution(max_freq: float) -> float:
    """
    Calculates the Sliding DFT bin resolution based on active max frequency.
    Ref: 500Hz = 13.89Hz resolution.
    """
    return max_freq / 36.0

def calculate_q_factor_at_3db(freqs: np.ndarray, psd: np.ndarray) -> Tuple[float, float, float]:
    """
    Finds the dominant peak in the PSD and calculates its Q-factor at the -3dB points (50% power).
    Returns: (peak_frequency, q_factor, bandwidth)
    """
    if len(psd) == 0:
        return 0.0, 0.0, 0.0
        
    peak_idx = np.argmax(psd)
    fc = freqs[peak_idx]
    peak_val = psd[peak_idx]
    
    # Target power at -3dB is half of the peak power (linear PSD power scale)
    target_power = peak_val / 2.0
    
    # Find f1 (left crossing)
    f1 = freqs[0]
    for i in range(peak_idx, -1, -1):
        if psd[i] <= target_power:
            f1 = freqs[i]
            break
            
    # Find f2 (right crossing)
    f2 = freqs[-1]
    for i in range(peak_idx, len(psd)):
        if psd[i] <= target_power:
            f2 = freqs[i]
            break
            
    bw = f2 - f1
    if bw <= 0:
        bw = 1.0  # Avoid division by zero
    q = fc / bw
    return fc, q, bw

def compute_spectrogram_100_bins(
    throttle: np.ndarray,
    gyro: np.ndarray,
    fs: float,
    max_freq: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bins gyro telemetry into 100 discrete throttle buckets and computes Welch PSD for each.
    """
    num_bins = 100
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    throttle_bins = np.linspace(0.005, 0.995, num_bins)
    
    nperseg = min(len(gyro), int(2.5 * fs))
    if nperseg < 16:
        nperseg = 16
        
    # Get frequency list
    dummy_f, dummy_p = signal.welch(gyro[:nperseg], fs=fs, window='hann', nperseg=nperseg)
    freq_mask = dummy_f <= max_freq
    freqs = dummy_f[freq_mask]
    
    psd_matrix = np.zeros((num_bins, len(freqs)))
    
    for i in range(num_bins):
        mask = (throttle >= bins[i]) & (throttle < bins[i+1])
        if np.sum(mask) > 10:
            actual_seg = min(np.sum(mask), nperseg)
            if actual_seg < 8:
                actual_seg = 8
            f, p = signal.welch(gyro[mask], fs=fs, window='hann', nperseg=actual_seg)
            p_interp = np.interp(freqs, f, p)
            psd_matrix[i, :] = p_interp
        else:
            psd_matrix[i, :] = 1e-12
            
    return freqs, throttle_bins, psd_matrix
