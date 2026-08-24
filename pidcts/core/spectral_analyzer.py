import msgspec
import numpy as np
import scipy.signal as signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
from typing import Dict, Any, Tuple

class TelemetrySignal(msgspec.Struct):
    roll: list[float]
    pitch: list[float]
    yaw: list[float]

class SpectralDataset(msgspec.Struct):
    gyroADC: TelemetrySignal
    gyroData: TelemetrySignal

def get_gyro_dataset(
    log_data: Dict[str, np.ndarray],
    fs: float,
    lpf1_cut: float,
    lpf2_cut: float,
    lpf1_type: str = "PT1",
    lpf2_type: str = "PT2"
) -> SpectralDataset:
    """
    Extracts raw (gyroADC) and filtered (gyroData) signals from log telemetry.
    Simulates filtering if gyroData is not natively logged.
    """
    # 1. Match gyroADC (raw rates)
    adc_roll = None
    adc_pitch = None
    adc_yaw = None
    
    for k in ["gyroADC[0]", "gyro_roll", "gyroADC_roll"]:
        if k in log_data:
            adc_roll = log_data[k]
            break
    for k in ["gyroADC[1]", "gyro_pitch", "gyroADC_pitch"]:
        if k in log_data:
            adc_pitch = log_data[k]
            break
    for k in ["gyroADC[2]", "gyro_yaw", "gyroADC_yaw"]:
        if k in log_data:
            adc_yaw = log_data[k]
            break
            
    if adc_roll is None:
        adc_roll = log_data.get("gyro_roll", np.zeros(100))
        adc_pitch = log_data.get("gyro_pitch", np.zeros(100))
        adc_yaw = log_data.get("gyro_yaw", np.zeros(100))
        
    # 2. Match gyroData (filtered rates)
    data_roll = None
    data_pitch = None
    data_yaw = None
    
    for k in ["gyroData[0]", "gyroData_roll", "gyroData"]:
        if k in log_data:
            data_roll = log_data[k]
            break
    for k in ["gyroData[1]", "gyroData_pitch"]:
        if k in log_data:
            data_pitch = log_data[k]
            break
    for k in ["gyroData[2]", "gyroData_yaw"]:
        if k in log_data:
            data_yaw = log_data[k]
            break
            
    # Simulate filter chain if gyroData is not present in raw logs
    if data_roll is None:
        # Pass raw through LPF1
        if lpf1_type == "PT1":
            ts = 1.0 / fs
            rc = 1.0 / (2.0 * np.pi * lpf1_cut)
            k_val = ts / (rc + ts)
            b1 = [k_val, 0.0]
            a1 = [1.0, -(1.0 - k_val)]
            temp_roll = signal.lfilter(b1, a1, adc_roll)
            temp_pitch = signal.lfilter(b1, a1, adc_pitch)
            temp_yaw = signal.lfilter(b1, a1, adc_yaw)
        elif lpf1_type == "PT2":
            ts = 1.0 / fs
            rc = 1.0 / (2.0 * np.pi * lpf1_cut)
            k_val = ts / (rc + ts)
            b1 = [k_val, 0.0]
            a1 = [1.0, -(1.0 - k_val)]
            temp_roll = signal.lfilter(b1, a1, signal.lfilter(b1, a1, adc_roll))
            temp_pitch = signal.lfilter(b1, a1, signal.lfilter(b1, a1, adc_pitch))
            temp_yaw = signal.lfilter(b1, a1, signal.lfilter(b1, a1, adc_yaw))
        else:
            b_but, a_but = signal.butter(2, lpf1_cut / (fs / 2.0), btype='low')
            temp_roll = signal.lfilter(b_but, a_but, adc_roll)
            temp_pitch = signal.lfilter(b_but, a_but, adc_pitch)
            temp_yaw = signal.lfilter(b_but, a_but, adc_yaw)
            
        # Pass through LPF2
        if lpf2_type == "PT1":
            ts = 1.0 / fs
            rc = 1.0 / (2.0 * np.pi * lpf2_cut)
            k_val = ts / (rc + ts)
            b2 = [k_val, 0.0]
            a2 = [1.0, -(1.0 - k_val)]
            data_roll = signal.lfilter(b2, a2, temp_roll)
            data_pitch = signal.lfilter(b2, a2, temp_pitch)
            data_yaw = signal.lfilter(b2, a2, temp_yaw)
        elif lpf2_type == "PT2":
            ts = 1.0 / fs
            rc = 1.0 / (2.0 * np.pi * lpf2_cut)
            k_val = ts / (rc + ts)
            b2 = [k_val, 0.0]
            a2 = [1.0, -(1.0 - k_val)]
            data_roll = signal.lfilter(b2, a2, signal.lfilter(b2, a2, temp_roll))
            data_pitch = signal.lfilter(b2, a2, signal.lfilter(b2, a2, temp_pitch))
            data_yaw = signal.lfilter(b2, a2, signal.lfilter(b2, a2, temp_yaw))
        else:
            b_but2, a_but2 = signal.butter(2, lpf2_cut / (fs / 2.0), btype='low')
            data_roll = signal.lfilter(b_but2, a_but2, temp_roll)
            data_pitch = signal.lfilter(b_but2, a_but2, temp_pitch)
            data_yaw = signal.lfilter(b_but2, a_but2, temp_yaw)
            
    raw_dict = {
        "gyroADC": {
            "roll": adc_roll.tolist(),
            "pitch": adc_pitch.tolist(),
            "yaw": adc_yaw.tolist()
        },
        "gyroData": {
            "roll": data_roll.tolist(),
            "pitch": data_pitch.tolist(),
            "yaw": data_yaw.tolist()
        }
    }
    
    # Use msgspec to parse/validate the dataset structure
    dataset = msgspec.json.decode(msgspec.json.encode(raw_dict), type=SpectralDataset)
    return dataset

def render_matplotlib_psd_grid(
    dataset: SpectralDataset,
    fs: float,
    zoom_sub_100hz: bool = False
) -> matplotlib.figure.Figure:
    """
    Renders a headless matplotlib 3-axis subplots grid of Raw vs Filtered PSDs.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig.patch.set_facecolor("#0e1117")
    
    axes_labels = ["Roll", "Pitch", "Yaw"]
    signals_adc = [dataset.gyroADC.roll, dataset.gyroADC.pitch, dataset.gyroADC.yaw]
    signals_data = [dataset.gyroData.roll, dataset.gyroData.pitch, dataset.gyroData.yaw]
    
    # Welsh Segment setup
    if fs is None or np.isnan(fs) or fs <= 0:
        fs = 2000.0
    
    n_samples = len(signals_adc[0]) if len(signals_adc) > 0 and len(signals_adc[0]) > 0 else 0
    if n_samples < 16:
        nperseg = 16
    else:
        nperseg = min(n_samples, max(16, int(2.5 * fs)))
    
    for i, ax in enumerate(axes):
        ax.set_facecolor("#1f242d")
        
        # PSD Calculations using Welch Hann window
        sig_adc = np.asarray(signals_adc[i])
        sig_dat = np.asarray(signals_data[i])
        f_adc, p_adc = signal.welch(sig_adc, fs=fs, window='hann', nperseg=nperseg)
        f_dat, p_dat = signal.welch(sig_dat, fs=fs, window='hann', nperseg=nperseg)
        
        # Plotting Raw as dotted, Filtered as solid lines
        ax.plot(f_adc, 10 * np.log10(p_adc + 1e-12), linestyle=":", color="#ff9800", label="gyroADC (Raw)")
        ax.plot(f_dat, 10 * np.log10(p_dat + 1e-12), linestyle="-", color="#00bcd4", label="gyroData (Filtered)")
        
        ax.set_title(f"{axes_labels[i]} PSD Spectrum", color="white")
        ax.set_ylabel("Power (dB)", color="white")
        ax.tick_params(colors="white")
        ax.grid(True, color="#444444", linestyle="--", alpha=0.5)
        
        if zoom_sub_100hz:
            ax.set_xlim(0, 100)
        else:
            ax.set_xlim(0, min(500.0, fs / 2.0))
            
        if i == 0:
            ax.legend(facecolor="#1f242d", edgecolor="#444444", labelcolor="white")
            
    axes[-1].set_xlabel("Frequency (Hz)", color="white")
    plt.tight_layout()
    return fig

def run_aliasing_and_latency_diagnostics(
    headers: Dict[str, Any],
    static_notch_freq: float,
    lpf1_cut: float,
    lpf2_cut: float,
    lpf1_type: str = "PT1",
    lpf2_type: str = "PT2"
):
    """
    Evaluates loop rate mismatches for aliasing warnings, checks for static vs dynamic notches,
    and estimates the latency penalty (theoretical phase shift at 100Hz).
    """
    props = headers.get("raw_properties", headers) if isinstance(headers, dict) else {}
    
    # 1. Aliasing Logic
    gyro_sync_denom = int(props.get("gyro_sync_denom", headers.get("gyro_sync_denom", 1)))
    pid_process_denom = int(props.get("pid_process_denom", headers.get("pid_process_denom", 1)))
    
    # Base Gyro rate from headers or default 8kHz
    gyro_rate = 8000.0 / max(1, gyro_sync_denom)
    pid_rate = gyro_rate / max(1, pid_process_denom)
    
    if gyro_rate != pid_rate:
        st.info("LPF2 Antialiasing Status: REQUIRED (Gyro / PID Loop mismatch).")
        
    # 2. Dynamic vs. Static Notch Filter Inspection
    dyn_notch_count = 0
    dyn_notch_q = 0.0
    dyn_notch_min_hz = 0.0
    static_notch_active = False
    rpm_filter_active = False

    for k, v in props.items():
        k_clean = k.lower().replace("-", "_").strip()
        try:
            val_f = float(v)
        except Exception:
            val_f = 0.0

        if "dyn_notch_count" in k_clean or "gyro_dyn_notch_count" in k_clean:
            dyn_notch_count = int(val_f)
        elif "dyn_notch_q" in k_clean or "gyro_dyn_notch_q" in k_clean:
            dyn_notch_q = val_f
        elif "dyn_notch_min_hz" in k_clean or "gyro_dyn_notch_min_hz" in k_clean:
            dyn_notch_min_hz = val_f
        elif "gyro_rpm_notch_harmonics" in k_clean or "dshot_rpm_telemetry" in k_clean:
            if val_f > 0:
                rpm_filter_active = True
        elif ("gyro_soft_notch_hz" in k_clean or "gyro_notch1_hz" in k_clean or "gyro_notch2_hz" in k_clean or "static_notch" in k_clean):
            if val_f > 0:
                static_notch_active = True

    # Check manual static notch argument
    if static_notch_freq > 0:
        static_notch_active = True

    # If dynamic notch count > 0 or dyn_notch_min_hz > 0, dynamic notch is active
    dyn_notch_active = (dyn_notch_count > 0 or dyn_notch_min_hz > 0 or dyn_notch_q > 0)

    if dyn_notch_active:
        st.success(f"Dynamic Notch Active: `{dyn_notch_count if dyn_notch_count > 0 else 'Enabled'}` notches (Min: `{dyn_notch_min_hz:.0f}Hz`, Q: `{dyn_notch_q:.0f}`).")
    if rpm_filter_active:
        st.success("Bidirectional DSHOT RPM Filtering Active.")
    if static_notch_active:
        st.warning("Brittle Filtering: Static Notches detected. Consider relying on Dynamic/RPM Notch.")
    elif not dyn_notch_active and not rpm_filter_active:
        st.info("No Notch Filters Detected.")

    # 3. Phase Delay Estimate (Theoretical phase shift at 100Hz)
    total_phase_rad = 0.0
    
    # LPF1 phase shift
    if lpf1_cut > 0:
        if lpf1_type == "PT1":
            total_phase_rad += -np.arctan(100.0 / lpf1_cut)
        elif lpf1_type == "PT2":
            total_phase_rad += -2.0 * np.arctan(100.0 / lpf1_cut)
        else:
            # Butterworth 2nd order phase response
            b, a = signal.butter(2, lpf1_cut, analog=True)
            w, h = signal.freqs(b, a, worN=[100.0 * 2.0 * np.pi])
            total_phase_rad += np.angle(h[0])
        
    # LPF2 phase shift
    if lpf2_cut > 0:
        if lpf2_type == "PT1":
            total_phase_rad += -np.arctan(100.0 / lpf2_cut)
        elif lpf2_type == "PT2":
            total_phase_rad += -2.0 * np.arctan(100.0 / lpf2_cut)
        else:
            # Butterworth 2nd order phase response
            b, a = signal.butter(2, lpf2_cut, analog=True)
            w, h = signal.freqs(b, a, worN=[100.0 * 2.0 * np.pi])
            total_phase_rad += np.angle(h[0])
        
    total_phase_deg = total_phase_rad * (180.0 / np.pi)
    
    # Latency penalty in degrees and milliseconds equivalent at 100Hz: dt = (phase_deg / 360) * (1000 / 100)
    delay_equiv_ms = (abs(total_phase_deg) / 360.0) * 10.0
    st.metric(
        label="Filter Phase Lag (at 100Hz)", 
        value=f"{abs(total_phase_deg):.1f}°",
        delta=f"{delay_equiv_ms:.2f} ms delay",
        delta_color="inverse"
    )
