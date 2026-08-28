import numpy as np
import logging
from scipy.signal import welch
from typing import Tuple, Dict, Any

logger = logging.getLogger("aerotune.telemetry")

def calculate_fs(median_dT_micros: float) -> float:
    """
    Computes sampling frequency from microsecond delta time.
    Raises warnings if F4 board rate mismatch indicates potential aliasing.
    """
    if median_dT_micros is None or np.isnan(median_dT_micros) or median_dT_micros <= 0.0:
        return 2000.0
        
    fs = 1e6 / float(median_dT_micros)
    if np.isnan(fs) or np.isinf(fs) or fs <= 0.0:
        return 2000.0
    
    if abs(fs - 8000.0) < 500.0:
        logger.warning(
            "F4 rate mismatch detected! 8kHz Gyro rate vs 4kHz loop rate may introduce "
            "folding/aliasing of high frequency motor harmonics. Notch filter placement is highly critical."
        )
        print("WARNING: F4 Board rate mismatch detected! High risk of aliasing.")
        
    return float(fs)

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

def compute_band_noise(signals: np.ndarray, fs: float) -> dict:
    """
    Computes the RMS energy band noise (dB) across Propwash, Low Motor, Primary Motor,
    and High Frequency bands for each channel.
    """
    num_channels = signals.shape[0]
    n_samples = signals.shape[1]
    
    # Welch parameters: ~2.5 seconds with 90% overlap
    nperseg = min(n_samples, int(2.5 * fs))
    if nperseg < 16:
        nperseg = 16
    noverlap = int(0.9 * nperseg) if nperseg > 10 else 0
    
    bands = {
        "propwash": (20.0, 80.0),
        "low_motor": (80.0, 200.0),
        "primary_motor": (200.0, 500.0),
        "high_freq": (500.0, fs / 2.0)
    }
    
    channel_results = {}
    for ch in range(num_channels):
        sig = signals[ch]
        sig_detrend = sig - np.mean(sig)
        
        f, psd = welch(sig_detrend, fs=fs, nperseg=nperseg, noverlap=noverlap)
        
        ch_band_db = {}
        for band_name, (f_min, f_max) in bands.items():
            mask = (f >= f_min) & (f <= f_max)
            if np.any(mask):
                mean_psd = np.mean(psd[mask])
                db_val = float(10.0 * np.log10(mean_psd + 1e-12))
            else:
                db_val = -120.0
            ch_band_db[band_name] = db_val
        channel_results[ch] = ch_band_db
        
    overall_dbs = []
    for ch in range(num_channels):
        ch_avg_db = np.mean(list(channel_results[ch].values()))
        overall_dbs.append(ch_avg_db)
        
    worst_ch = int(np.argmax(overall_dbs))
    best_ch = int(np.argmin(overall_dbs))
    spread = float(overall_dbs[worst_ch] - overall_dbs[best_ch])
    
    return {
        "channels": channel_results,
        "worst_channel": worst_ch,
        "best_channel": best_ch,
        "spread_db": spread,
        "overall_dbs": overall_dbs
    }

def compute_rpm_harmonics_and_notch(data: dict, poles: int = 14) -> dict:
    """
    Given motor pole count and raw eRPM columns, converts electric RPM to physical motor frequency (Hz).
    Interpolates frequencies over 100 throttle bins, returning 1st, 2nd, and 3rd harmonics
    along with dynamic notch frequency tracks.
    """
    # 1. Physical Motor Frequency
    rpm_keys = [k for k in data.keys() if any(x in k.lower() for x in ["motorrpm", "erpm", "rpm"]) and k != "rpm" and k != "rpm_weights"]
    
    if len(rpm_keys) > 0:
        total_rpm = np.zeros_like(data[rpm_keys[0]])
        for k in rpm_keys:
            total_rpm += data[k]
        avg_erpm = total_rpm / len(rpm_keys)
        # Formula: physical frequency in Hz = (eRPM * 100) / (Poles / 2) / 60
        motor_freq_hz = (avg_erpm * 100.0) / (poles / 2.0) / 60.0
    else:
        # Fallback simulated motor frequency based on throttle
        throttle = data.get("throttle", np.zeros(100))
        rpm_sim = 2000.0 + throttle * 23000.0
        motor_freq_hz = rpm_sim / 60.0

    # 2. Dynamic Notch frequency tracking
    debug_keys = [k for k in data.keys() if "debug" in k.lower()]
    if len(debug_keys) > 0:
        total_debug = np.zeros_like(data[debug_keys[0]])
        for k in debug_keys:
            total_debug += data[k]
        avg_debug = total_debug / len(debug_keys)
    else:
        avg_debug = None

    # Interpolate over 100 throttle bins matching compute_throttle_spectrogram
    num_bins = 100
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    
    freq_bins = np.zeros(num_bins)
    notch_bins = np.zeros(num_bins)
    throttle = data.get("throttle", np.zeros(len(motor_freq_hz)))
    
    for i in range(num_bins):
        mask = (throttle >= bins[i]) & (throttle < bins[i+1])
        
        # Interpolate motor frequency
        if np.any(mask):
            freq_bins[i] = np.mean(motor_freq_hz[mask])
        else:
            freq_bins[i] = (2000.0 + bin_centers[i] * 23000.0) / 60.0
            
        # Interpolate dynamic notch
        if avg_debug is not None:
            if np.any(mask):
                active_mask = mask & (avg_debug > 10.0)
                if np.any(active_mask):
                    notch_bins[i] = np.mean(avg_debug[active_mask])
                else:
                    notch_bins[i] = np.mean(avg_debug[mask])
            else:
                notch_bins[i] = 0.0
        else:
            notch_bins[i] = 150.0 + bin_centers[i] * 200.0

    return {
        "throttle_pct": bin_centers * 100.0,
        "harmonic_1": freq_bins,
        "harmonic_2": 2.0 * freq_bins,
        "harmonic_3": 3.0 * freq_bins,
        "dynamic_notch": notch_bins
    }
