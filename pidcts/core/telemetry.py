import numpy as np
import logging
from scipy.signal import welch
from typing import Tuple

logger = logging.getLogger("pidcts.telemetry")

def calculate_fs(median_dT_micros: float) -> float:
    """
    Computes sampling frequency from microsecond delta time.
    Raises warnings if F4 board rate mismatch indicates potential aliasing.
    """
    if median_dT_micros <= 0.0:
        return 2000.0
        
    fs = 1e6 / median_dT_micros
    
    # Check for F4 mismatch (8kHz Gyro rate vs 4kHz PID/logging rate)
    # A typical F4 system is running 8000Hz gyro, but logs at 4000Hz, leading to delta time ~125 or ~250.
    # If the system is running at 8kHz, it might cause high CPU load or aliasing on lower-end MCUs.
    if abs(fs - 8000.0) < 500.0:
        logger.warning(
            "F4 rate mismatch detected! 8kHz Gyro rate vs 4kHz loop rate may introduce "
            "folding/aliasing of high frequency motor harmonics. Notch filter placement is highly critical."
        )
        print("WARNING: F4 Board rate mismatch detected! High risk of aliasing.")
        
    return fs

def compute_throttle_spectrogram(
    throttle: np.ndarray, 
    gyro_signal: np.ndarray, 
    fs: float, 
    num_bins: int = 15, 
    freq_max: float = 500.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Correlates throttle energy against frequency domain using Welch's method.
    Processes contiguous raw NumPy buffers.
    """
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    
    test_f, _ = welch(np.zeros(1000), fs=fs, nperseg=512)
    freq_indices = test_f <= freq_max
    freqs = test_f[freq_indices]
    
    psd_grid = []
    
    for i in range(num_bins):
        low = bins[i]
        high = bins[i+1]
        
        mask = (throttle >= low) & (throttle < high)
        
        if np.sum(mask) > 256:
            segment = gyro_signal[mask]
            f, psd = welch(segment, fs=fs, nperseg=min(512, len(segment)))
            psd_interp = np.interp(freqs, f, psd)
            psd_grid.append(psd_interp)
        else:
            psd_grid.append(np.zeros_like(freqs))
            
    return freqs, bin_centers, np.array(psd_grid)
