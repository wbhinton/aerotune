import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os

import importlib
import pidcts.core.database
importlib.reload(pidcts.core.database)
from pidcts.core.database import BlackboxDB

from pidcts.core.models import PIDAxis

import pidcts.betaflight.damping_pd
importlib.reload(pidcts.betaflight.damping_pd)
from pidcts.betaflight.damping_pd import estimate_step_response_wiener, compute_metrics, generate_tuning_report
import pidcts.core.telemetry
importlib.reload(pidcts.core.telemetry)
from pidcts.core.telemetry import calculate_fs, compute_throttle_spectrogram, compute_band_noise, compute_rpm_harmonics_and_notch

import pidcts.core.spectral_analyzer
importlib.reload(pidcts.core.spectral_analyzer)
from pidcts.core.spectral_analyzer import get_gyro_dataset, render_matplotlib_psd_grid, run_aliasing_and_latency_diagnostics

import pidcts.core.spectrogram_analyzer
importlib.reload(pidcts.core.spectrogram_analyzer)
from pidcts.core.spectrogram_analyzer import calculate_sdft_resolution, calculate_q_factor_at_3db, compute_spectrogram_100_bins

import pidcts.core.mechanical_diagnostics
importlib.reload(pidcts.core.mechanical_diagnostics)
from pidcts.core.mechanical_diagnostics import run_mechanical_health_analysis

import pidcts.core.filters
importlib.reload(pidcts.core.filters)
from pidcts.core.filters import PT1, PT2, Biquad, Notch, RPMNotch, YawLP, compute_stack_latency_summary, compute_stack_latency_summary_discrete

st.set_page_config(
    page_title="PIDCTS Dashboard",
    layout="wide"
)

st.title("PIDCTS: PID CLI Tuning Suite")
st.caption("High-frequency UAS telemetry analysis and filter chain modeler.")

def cleanup_old_dbs(max_age_seconds: float = 1800):
    import glob
    import time
    import os
    db_files = glob.glob("parsed_*.db")
    now = time.time()
    for f in db_files:
        try:
            mtime = os.path.getmtime(f)
            if now - mtime > max_age_seconds:
                os.remove(f)
        except Exception as e:
            pass

cleanup_old_dbs(max_age_seconds=1800)

# Caching DB connection and telemetry data in session state
sim_db = "blackbox_all.db"

# If DB doesn't exist, let's generate it
if not os.path.exists(sim_db):
    st.info("Generating simulated flight database...")
    from pidcts.core.simulate import generate_telemetry_log
    generate_telemetry_log(sim_db)

if "loaded_logs" not in st.session_state:
    sim_db_instance = BlackboxDB(sim_db)
    st.session_state["loaded_logs"] = {
        "Simulated Flight": sim_db_instance.get_telemetry_arrays()
    }
    st.session_state["loaded_headers"] = {
        "Simulated Flight": sim_db_instance.get_headers()
    }

# Sidebar
st.sidebar.header("Configuration")

# File upload
st.sidebar.subheader("Load Flight Logs")
uploaded_files = st.sidebar.file_uploader(
    "Upload raw BBL / TXT flight logs", 
    type=["bbl", "txt"], 
    accept_multiple_files=True
)

if uploaded_files:
    if st.sidebar.button("Parse and Load Logs"):
        with st.sidebar.status("Parsing log files...", expanded=True) as status:
            import tempfile
            import subprocess
            import sys
            import hashlib
            
            for uploaded_file in uploaded_files:
                log_name = uploaded_file.name
                
                # Check if already loaded
                if log_name in st.session_state["loaded_logs"]:
                    status.write(f"Log {log_name} already loaded.")
                    continue
                    
                with tempfile.NamedTemporaryFile(suffix=".bbl", delete=False) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name
                    
                try:
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    parser_dir = os.path.join(base_dir, "blackbox-parser")
                    binary_name = "blackbox-parser"
                    if sys.platform.startswith("win"):
                        binary_name += ".exe"
                    parser_bin = os.path.join(parser_dir, "target", "release", binary_name)
                    
                    if not os.path.exists(parser_bin):
                        status.write("Rust parser binary not found. Triggering compilation...")
                        subprocess.run(["cargo", "build", "--release"], cwd=parser_dir, check=True)
                        status.write("Rust parser compiled successfully!")
                    
                    # Generate unique DB file name based on filename hash to avoid locking conflicts
                    name_hash = hashlib.md5(log_name.encode('utf-8')).hexdigest()[:8]
                    target_db = f"parsed_{name_hash}.db"
                    
                    if os.path.exists(target_db):
                        try:
                            os.remove(target_db)
                        except Exception:
                            try:
                                import sqlite3
                                with sqlite3.connect(target_db) as conn:
                                    conn.execute("DROP TABLE IF EXISTS headers")
                                    conn.execute("DROP TABLE IF EXISTS log_data")
                                    conn.execute("DROP TABLE IF EXISTS telemetry")
                                    conn.commit()
                            except Exception:
                                pass
                                
                    status.write(f"Parsing {log_name}...")
                    result = subprocess.run(
                        [parser_bin, "-i", tmp_path, "-o", target_db],
                        capture_output=True,
                        text=True
                    )
                    if result.returncode != 0:
                        raise Exception(f"Parser binary failed with exit code {result.returncode}.\nError details: {result.stderr or result.stdout}")
                    
                    db_instance = BlackboxDB(target_db)
                    st.session_state["loaded_logs"][log_name] = db_instance.get_telemetry_arrays()
                    st.session_state["loaded_headers"][log_name] = db_instance.get_headers()
                    status.write(f"Successfully loaded {log_name}!")
                except Exception as e:
                    status.write(f"Error loading {log_name}: {e}")
                finally:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass
            
            status.update(label="Logs parsed and loaded successfully!", state="complete", expanded=False)
            st.rerun()

selected_log_names = st.sidebar.multiselect(
    "Logs to Compare",
    options=list(st.session_state["loaded_logs"].keys()),
    default=list(st.session_state["loaded_logs"].keys())[:1]
)

if not selected_log_names:
    st.sidebar.warning("Please select at least one log.")
    st.stop()

snr_slider = st.sidebar.slider("Wiener Deconvolution SNR (dB)", 5, 50, 30)

# Filter stack configuration in sidebar
st.sidebar.subheader("Filter Stack Setup")
filter_type_lp2 = st.sidebar.selectbox("Gyro Lowpass 2 Type", ["PT1", "Biquad"], index=0)
lp2_cutoff = st.sidebar.slider("Gyro Lowpass 2 Cutoff (Hz)", 50, 300, 100)

static_notch_freq = st.sidebar.slider("Static Notch Center (Hz)", 100, 400, 230)
static_notch_bw = st.sidebar.slider("Static Notch Bandwidth (Hz)", 10, 100, 40)

# Q factor scaling conversion: Q_GUI = (Center / BW) * 100
q_gui_static = (static_notch_freq / static_notch_bw) * 100.0
st.sidebar.caption(f"Static Notch Q-GUI: `{q_gui_static:.1f}`")

# RPM Notch configuration
rpm_w1 = st.sidebar.slider("RPM Harmonic 1 Weight", 0, 100, 100)
rpm_w2 = st.sidebar.slider("RPM Harmonic 2 Weight", 0, 100, 0) # Dimmed by default for triblades
rpm_w3 = st.sidebar.slider("RPM Harmonic 3 Weight", 0, 100, 80)
rpm_weights = [float(rpm_w1), float(rpm_w2), float(rpm_w3)]

# Load and show metadata for selected logs in sidebar
st.sidebar.subheader("Log Metadata")
for log_name in selected_log_names:
    headers = st.session_state["loaded_headers"].get(log_name)
    if headers:
        st.sidebar.markdown(f"""
        **{log_name}**:
        - Firmware: `{headers.get('firmware', 'Unknown')}`
        - Loop Rate: `{headers.get('logging_rate', 'Unknown')} Hz`
        - Hardware: `{headers.get('hardware', 'Unknown')}`
        """)

# Compute baseline sampling rate from first selected log (for theoretical filter graphs)
first_log_name = selected_log_names[0]
first_log_data = st.session_state["loaded_logs"][first_log_name]
diff_t = np.diff(first_log_data["microseconds"])
median_dt = np.median(diff_t)
fs_baseline = calculate_fs(median_dt)

# Check for feedforward across any of the selected logs and axes
global_ff_warning = False
for log_name in selected_log_names:
    log_data = st.session_state["loaded_logs"][log_name]
    for axis_name in ["roll", "pitch", "yaw"]:
        f_col = f"pid_f_{axis_name}"
        if f_col in log_data and np.any(np.abs(log_data[f_col]) > 1e-3):
            global_ff_warning = True
            break
    if global_ff_warning:
        break

if global_ff_warning:
    st.warning(
        "Feedforward (FF) detected in the loaded logs. The presence of feedforward stick-command "
        "shaping bypasses the feedback error loop. This open-loop contribution corrupts "
        "Wiener deconvolution, invalidating the calculated step response, rise-time, and overshoot metrics."
    )

# Active layout tabs at the top of the page
tab_time, tab_spectral, tab_step, tab_filter, tab_3d = st.tabs([
    "Time Domain Analysis", 
    "Spectral & Noise Analysis", 
    "Step Response & Tuning Safety", 
    "Filter Stack & Latency Summary",
    "3D Flight Topography"
])

# ----------------- TAB 1: Time Domain Analysis -----------------
with tab_time:
    for axis in [PIDAxis.ROLL, PIDAxis.PITCH, PIDAxis.YAW]:
        axis_str = axis.value
        axis_title = axis_str.capitalize()
        is_expanded = axis != PIDAxis.YAW
        
        with st.expander(f"{axis_title} Axis", expanded=is_expanded):
            cols_td = st.columns(len(selected_log_names))
            for idx, log_name in enumerate(selected_log_names):
                with cols_td[idx]:
                    st.subheader(f"Time-Domain - {log_name}")
                    log_data = st.session_state["loaded_logs"][log_name]
                    t_sec = log_data["microseconds"] / 1e6
                    
                    gyro_col = f"gyro_{axis_str}"
                    setpoint_col = f"setpoint_{axis_str}"
                    p_col = f"pid_p_{axis_str}"
                    i_col = f"pid_i_{axis_str}"
                    d_col = f"pid_d_{axis_str}"
                    f_col = f"pid_f_{axis_str}"
                    
                    fig_td = go.Figure()
                    fig_td.add_trace(go.Scatter(x=t_sec, y=log_data[setpoint_col], name="Setpoint", line=dict(color="#00bcd4")))
                    fig_td.add_trace(go.Scatter(x=t_sec, y=log_data[gyro_col], name="Gyro", line=dict(color="#ff9800")))
                    fig_td.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Rate (deg/s)", height=320)
                    st.plotly_chart(fig_td, width='stretch', key=f"chart_td_{axis_str}_{idx}")
                    
                    st.subheader(f"PID Contributions - {log_name}")
                    fig_pid = go.Figure()
                    fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[p_col], name="P", line=dict(color="#e91e63")))
                    fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[i_col], name="I", line=dict(color="#9c27b0")))
                    fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[d_col], name="D", line=dict(color="#4caf50")))
                    if f_col in log_data:
                        fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[f_col], name="FF", line=dict(color="#2196f3")))
                    fig_pid.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="PID Sum", height=250)
                    st.plotly_chart(fig_pid, width='stretch', key=f"chart_pid_{axis_str}_{idx}")

# ----------------- TAB 2: Spectral & Noise Analysis -----------------
with tab_spectral:
    # 1. Main Spectral Analyzer & Aliasing Check Panel
    with st.expander("Main Spectral Analyzer & Aliasing Check", expanded=True):
        st.subheader("Raw (gyroADC) vs. Filtered (gyroData) PSD Comparison")
        
        # Checkbox for zooming
        zoom_sub_100hz = st.checkbox("Sub-100Hz Zoom (0-100Hz)", value=False, key="sub_100hz_zoom")
        
        # Load simulated or session-state active filter settings for Roll axis as reference
        lpf1_type_ref = st.session_state.get("sim_lpf1_type_roll", "PT1")
        lpf1_cut_ref = st.session_state.get("sim_lpf1_cut_roll", 150.0)
        lpf2_type_ref = st.session_state.get("sim_lpf2_type_roll", "Biquad")
        lpf2_cut_ref = st.session_state.get("sim_lpf2_cut_roll", 100.0)
        
        cols_specs_global = st.columns(len(selected_log_names))
        for idx, log_name in enumerate(selected_log_names):
            with cols_specs_global[idx]:
                st.markdown(f"### {log_name}")
                log_data = st.session_state["loaded_logs"][log_name]
                log_headers = st.session_state["loaded_headers"].get(log_name, {})
                
                diff_t = np.diff(log_data["microseconds"])
                median_dt = np.median(diff_t)
                fs = calculate_fs(median_dt)
                
                # Perform Diagnostics first
                diag_cols = st.columns([1, 1])
                with diag_cols[0]:
                    run_aliasing_and_latency_diagnostics(
                        log_headers,
                        static_notch_freq,
                        lpf1_cut_ref, lpf2_cut_ref,
                        lpf1_type_ref, lpf2_type_ref
                    )
                
                # Generate dataset and plot
                dataset = get_gyro_dataset(log_data, fs, lpf1_cut_ref, lpf2_cut_ref, lpf1_type_ref, lpf2_type_ref)
                fig_psd = render_matplotlib_psd_grid(dataset, fs, zoom_sub_100hz)
                st.pyplot(fig_psd)

    # 2. Spectrograms & Motor Vibration collapsible axes below
    for axis in [PIDAxis.ROLL, PIDAxis.PITCH, PIDAxis.YAW]:
        axis_str = axis.value
        axis_title = axis_str.capitalize()
        is_expanded = axis != PIDAxis.YAW
        
        with st.expander(f"{axis_title} Axis Detail", expanded=is_expanded):
            # Resolution Math & Max Freq selector
            col_max_f, col_palette, col_trace_mode = st.columns(3)
            with col_max_f:
                max_freq_spec = st.slider("Max Spectrogram Frequency (Hz)", 100, 1000, 500, step=50, key=f"max_freq_spec_{axis_str}")
            with col_palette:
                heatmap_palette = st.selectbox(
                    "Heatmap Palette", 
                    ["Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Hot", "Jet", "Rainbow"], 
                    index=5, 
                    key=f"colorscale_{axis_str}"
                )
            with col_trace_mode:
                trace_contrast_mode = st.selectbox(
                    "Trace Contrast Mode",
                    ["Dark Traces", "Light Traces"],
                    index=1,
                    key=f"trace_mode_{axis_str}"
                )
            
            sdft_res = calculate_sdft_resolution(max_freq_spec)
            st.markdown(f"**SDFT Bin Resolution:** `{sdft_res:.2f} Hz` (computed from {max_freq_spec}Hz max frequency)")
            
            cols_spec = st.columns(len(selected_log_names))
            for idx, log_name in enumerate(selected_log_names):
                with cols_spec[idx]:
                    st.markdown(f"**{log_name}**")
                    log_data = st.session_state["loaded_logs"][log_name]
                    
                    diff_t = np.diff(log_data["microseconds"])
                    median_dt = np.median(diff_t)
                    fs = calculate_fs(median_dt)
                    
                    gyro_col = f"gyro_{axis_str}"
                    throttle_col = "throttle"
                    
                    if throttle_col in log_data and len(log_data[throttle_col]) > 0:
                        throttle_vals = log_data[throttle_col]
                    else:
                        throttle_vals = np.zeros_like(log_data[gyro_col])
                        
                    if len(log_data[gyro_col]) > 100:
                        # 100 discrete throttle bins
                        freqs, throttle_bins, psd_spec = compute_spectrogram_100_bins(
                            throttle_vals, log_data[gyro_col], fs=fs, max_freq=max_freq_spec
                        )
                        psd_db = 10 * np.log10(psd_spec + 1e-12)
                        
                        # Contrast slider
                        z_contrast_max = st.slider("Spectrogram Contrast (dB Max)", -50, 50, 0, step=5, key=f"z_contrast_{axis_str}_{idx}")
                        
                        fig_spec = go.Figure(data=go.Heatmap(
                            z=psd_db, x=freqs, y=throttle_bins * 100,
                            colorscale=heatmap_palette,
                            zmin=z_contrast_max - 45,
                            zmax=z_contrast_max
                        ))
                        
                        # Set high-contrast trace colors based on toggle
                        if trace_contrast_mode == "Dark Traces":
                            color_1x = "#000000"     # Black
                            color_2x = "#0d47a1"     # Dark Blue
                            color_3x = "#b71c1c"     # Dark Red
                            color_notch = "#1b5e20"  # Dark Green
                        else:
                            color_1x = "#ffffff"     # White
                            color_2x = "#ffeb3b"     # Neon Yellow
                            color_3x = "#ff1744"     # Neon Red
                            color_notch = "#00e676"  # Neon Green
                        
                        # Real RPM harmonics and dynamic notch overlays
                        overlays = compute_rpm_harmonics_and_notch(log_data)
                        
                        fig_spec.add_trace(go.Scatter(
                            x=overlays["harmonic_1"], y=overlays["throttle_pct"],
                            mode="lines", name="1x RPM Harmonic", line=dict(color=color_1x, dash="dot")
                        ))
                        fig_spec.add_trace(go.Scatter(
                            x=overlays["harmonic_2"], y=overlays["throttle_pct"],
                            mode="lines", name="2x RPM Harmonic", line=dict(color=color_2x, dash="dash")
                        ))
                        fig_spec.add_trace(go.Scatter(
                            x=overlays["harmonic_3"], y=overlays["throttle_pct"],
                            mode="lines", name="3x RPM Harmonic", line=dict(color=color_3x, dash="dashdot")
                        ))
                        fig_spec.add_trace(go.Scatter(
                            x=overlays["dynamic_notch"], y=overlays["throttle_pct"],
                            mode="lines", name="Dynamic Notch Filter", line=dict(color=color_notch, width=2.5, dash="solid")
                        ))
                        
                        fig_spec.update_layout(
                            template="plotly_dark", 
                            xaxis_title="Frequency (Hz)", 
                            yaxis_title="Throttle (%)", 
                            width=1200,
                            height=1200,
                            xaxis_range=[10, max_freq_spec],
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="center",
                                x=0.5
                            )
                        )
                        st.plotly_chart(fig_spec, use_container_width=True, key=f"chart_spec_{axis_str}_{idx}")
                        
                        # Q-Factor Calculation
                        # Average PSD across all throttle bins to find dominant resonance peak
                        avg_psd = np.mean(psd_spec, axis=0)
                        fc, q_val, bw = calculate_q_factor_at_3db(freqs, avg_psd)
                        q_scaled = q_val * 100.0
                        
                        st.markdown("**Resonance Peak Q-Factor Diagnostics**")
                        st.write(f"**Resonance Center ($f_c$):** `{fc:.1f} Hz` | **-3dB Bandwidth (BW):** `{bw:.1f} Hz` | **Betaflight Q-Factor (100x):** `{q_scaled:.0f}`")
                    else:
                        st.info("Insufficient data to compute spectrogram.")

            st.markdown("---")
            st.subheader("Motor Noise & Mechanical Diagnostics")
            cols_noise = st.columns(len(selected_log_names))
            for idx, log_name in enumerate(selected_log_names):
                with cols_noise[idx]:
                    st.markdown(f"**{log_name}**")
                    log_data = st.session_state["loaded_logs"][log_name]
                    
                    diff_t = np.diff(log_data["microseconds"])
                    median_dt = np.median(diff_t)
                    fs = calculate_fs(median_dt)
                    
                    motor_signals = np.vstack([
                        log_data["motor_0"],
                        log_data["motor_1"],
                        log_data["motor_2"],
                        log_data["motor_3"]
                    ])
                    
                    throttle_col = "throttle"
                    if throttle_col in log_data and len(log_data[throttle_col]) > 0:
                        throttle_vals = log_data[throttle_col]
                    else:
                        throttle_vals = np.zeros_like(log_data["motor_0"])
                        
                    run_mechanical_health_analysis(
                        motor_signals,
                        throttle_vals,
                        fs,
                        key_suffix=f"{axis_str}_{idx}"
                    )

# ----------------- TAB 2: Step Response & Tuning Safety -----------------
with tab_step:
    for axis in [PIDAxis.ROLL, PIDAxis.PITCH, PIDAxis.YAW]:
        axis_str = axis.value
        axis_title = axis_str.capitalize()
        is_expanded = axis != PIDAxis.YAW
        
        with st.expander(f"{axis_title} Axis", expanded=is_expanded):
            col_step_left, col_step_right = st.columns([2, 1])
            
            comparison_metrics = []
            
            with col_step_left:
                fig_step = go.Figure()
                
                colors = ["#4caf50", "#2196f3", "#ff9800", "#e91e63", "#9c27b0"]
                for idx, log_name in enumerate(selected_log_names):
                    log_data = st.session_state["loaded_logs"][log_name]
                    
                    diff_t = np.diff(log_data["microseconds"])
                    median_dt = np.median(diff_t)
                    fs = calculate_fs(median_dt)
                    
                    gyro_col = f"gyro_{axis_str}"
                    setpoint_col = f"setpoint_{axis_str}"
                    
                    step_resp, t_resp_ms = estimate_step_response_wiener(
                        log_data[setpoint_col], log_data[gyro_col], fs=int(fs), snr_ratio=float(snr_slider)
                    )
                    metrics = compute_metrics(step_resp, t_resp_ms)
                    comparison_metrics.append((log_name, metrics))
                    
                    color = colors[idx % len(colors)]
                    fig_step.add_trace(go.Scatter(x=t_resp_ms, y=step_resp, name=log_name, line=dict(color=color, width=3)))
                
                # Add target line
                fig_step.add_trace(go.Scatter(x=t_resp_ms, y=np.ones_like(t_resp_ms), name="Steady State Target", line=dict(color="#888888", dash="dash")))
                
                fig_step.update_layout(
                    template="plotly_dark", 
                    xaxis_title="Time (ms)", 
                    yaxis_title="Normalized Response", 
                    height=400
                )
                st.plotly_chart(fig_step, width='stretch', key=f"chart_step_{axis_str}")
                
            with col_step_right:
                st.subheader("Performance Indicators")
                rows = []
                for log_name, metrics in comparison_metrics:
                    rows.append({
                        "Log": log_name,
                        "Overshoot": f"{metrics.overshoot_pct:.1f}%",
                        "Rise Time": f"{metrics.rise_time_ms:.2f} ms" if metrics.rise_time_ms else "N/A",
                        "Settling Time": f"{metrics.settling_time_ms:.2f} ms" if metrics.settling_time_ms else "N/A"
                    })
                st.table(pd.DataFrame(rows))
                
            st.markdown("---")
            st.subheader("PID Configurations & Gain Ratios Report")
            
            rows_pid = []
            for log_name in selected_log_names:
                headers = st.session_state["loaded_headers"].get(log_name, {})
                properties = headers.get("raw_properties", {}) if headers else {}
                
                # Retrieve parsed gains based on active axis
                p_val, i_val, d_val = None, None, None
                for k, v in properties.items():
                    k_lower = k.lower()
                    if k_lower == f"p_{axis_str}":
                        p_val = float(v)
                    elif k_lower == f"i_{axis_str}":
                        i_val = float(v)
                    elif k_lower == f"d_{axis_str}":
                        d_val = float(v)
                        
                # Default fallbacks if not present in the sqlite blackbox headers
                if p_val is None or i_val is None or d_val is None:
                    if axis_str == "roll":
                        p_val, i_val, d_val = 45.0, 50.0, 40.0
                    elif axis_str == "pitch":
                        p_val, i_val, d_val = 47.0, 52.0, 42.0
                    else:  # yaw
                        p_val, i_val, d_val = 50.0, 45.0, 20.0
                        
                pi_ratio = p_val / i_val if i_val != 0 else 0.0
                pd_ratio = p_val / d_val if d_val != 0 else 0.0
                id_ratio = i_val / d_val if d_val != 0 else 0.0
                
                rows_pid.append({
                    "Log Name": log_name,
                    "P-Gain": p_val,
                    "I-Gain": i_val,
                    "D-Gain": d_val,
                    "P:I Ratio": f"{pi_ratio:.2f}",
                    "P:D Ratio": f"{pd_ratio:.2f}",
                    "I:D Ratio": f"{id_ratio:.2f}"
                })
                
            st.table(pd.DataFrame(rows_pid))

# ----------------- TAB 3: Filter Stack & Latency Summary -----------------
with tab_filter:
    for axis in [PIDAxis.ROLL, PIDAxis.PITCH, PIDAxis.YAW]:
        axis_str = axis.value
        axis_title = axis_str.capitalize()
        is_expanded = axis != PIDAxis.YAW
        
        with st.expander(f"{axis_title} Axis", expanded=is_expanded):
            st.subheader("Interactive Filter Stack Simulator")
            
            # Interactive controls for Gyro LPF1, LPF2, and Dynamic Notch
            col_lpf1, col_lpf2, col_dyn = st.columns(3)
            with col_lpf1:
                st.markdown("**Gyro LPF1**")
                lpf1_type = st.selectbox("LPF1 Type", ["PT1", "PT2", "Biquad"], index=0, key=f"sim_lpf1_type_{axis_str}")
                lpf1_cutoff = st.slider("LPF1 Cutoff (Hz)", 20, 500, 150, step=5, key=f"sim_lpf1_cut_{axis_str}")
            with col_lpf2:
                st.markdown("**Gyro LPF2**")
                lpf2_type = st.selectbox("LPF2 Type", ["PT1", "PT2", "Biquad"], index=2, key=f"sim_lpf2_type_{axis_str}")
                lpf2_cutoff = st.slider("LPF2 Cutoff (Hz)", 20, 500, 100, step=5, key=f"sim_lpf2_cut_{axis_str}")
            with col_dyn:
                st.markdown("**Dynamic Notch**")
                dyn_notch_f = st.slider("Notch Center (Hz)", 50, 500, 200, step=5, key=f"sim_dyn_f_{axis_str}")
                dyn_notch_q = st.slider("Notch Q-Factor (100x)", 50, 500, 150, step=5, key=f"sim_dyn_q_{axis_str}")
                
            # Build filters
            sim_stack = []
            if lpf1_type == "PT1":
                sim_stack.append(PT1(lpf1_cutoff))
            elif lpf1_type == "PT2":
                sim_stack.append(PT2(lpf1_cutoff))
            else:
                sim_stack.append(Biquad(lpf1_cutoff, 0.707))
                
            if lpf2_type == "PT1":
                sim_stack.append(PT1(lpf2_cutoff))
            elif lpf2_type == "PT2":
                sim_stack.append(PT2(lpf2_cutoff))
            else:
                sim_stack.append(Biquad(lpf2_cutoff, 0.707))
                
            sim_stack.append(Notch(dyn_notch_f, dyn_notch_q / 100.0))
            
            # Static Notch and RPM notch model from sidebar parameters
            static_notch = Notch(static_notch_freq, q_gui_static / 100.0)
            rpm_notch = RPMNotch(225.0, rpm_weights, Q_gui=150.0)
            
            sim_stack.extend([static_notch, rpm_notch])
            
            # Run discrete model simulation
            freqs_f, mag, delay_ms, res_metrics = compute_stack_latency_summary_discrete(
                sim_stack, fs=fs_baseline
            )
            
            # Phase calculation for the stack
            h_total = np.ones_like(freqs_f, dtype=complex)
            for filt in sim_stack:
                h_total *= filt.response_discrete(freqs_f, fs_baseline)
            phase_deg = np.unwrap(np.angle(h_total)) * (180.0 / np.pi)
            
            # Plot Attenuation (dB) and Phase Delay (degrees)
            col_filt_left, col_filt_right = st.columns([1, 1])
            
            with col_filt_left:
                fig_filt_mag = go.Figure()
                fig_filt_mag.add_trace(go.Scatter(x=freqs_f, y=20*np.log10(mag + 1e-6), name="Stack Attenuation", line=dict(color="#e91e63", width=2.5)))
                fig_filt_mag.update_layout(
                    template="plotly_dark", xaxis_title="Frequency (Hz)", yaxis_title="Magnitude (dB)",
                    xaxis_range=[10, 500], yaxis_range=[-30, 2], height=350,
                    title="Cumulative Filter Attenuation (dB)"
                )
                st.plotly_chart(fig_filt_mag, width='stretch', key=f"chart_filt_mag_{axis_str}")
                
            with col_filt_right:
                fig_filt_delay = go.Figure()
                fig_filt_delay.add_trace(go.Scatter(x=freqs_f, y=phase_deg, name="Stack Phase Lag", line=dict(color="#00e676", width=2.5)))
                fig_filt_delay.update_layout(
                    template="plotly_dark", xaxis_title="Frequency (Hz)", yaxis_title="Phase (degrees)",
                    xaxis_range=[10, 500], yaxis_range=[-360, 10], height=350,
                    title="Cumulative Phase Lag (degrees)"
                )
                st.plotly_chart(fig_filt_delay, width='stretch', key=f"chart_filt_delay_{axis_str}")
                
            st.subheader("Filter Latency & Performance Diagnostics")
            
            # Target resonance input selection
            res_freq_sel = st.number_input(
                "Target Frame Resonance Frequency (Hz)",
                min_value=10.0, max_value=500.0, value=230.0, step=5.0,
                key=f"sim_target_res_f_{axis_str}"
            )
            
            _, _, _, res_metrics_sim = compute_stack_latency_summary_discrete(
                sim_stack, fs=fs_baseline, resonance_f=res_freq_sel
            )
            
            # Attenuation vs Phase Shift comparative table at target resonance
            pt1_comp = PT1(lpf2_cutoff)
            bq_comp = Biquad(lpf2_cutoff, 0.707)
            _, _, _, pt1_metrics = compute_stack_latency_summary_discrete([pt1_comp], fs=fs_baseline, resonance_f=res_freq_sel)
            _, _, _, bq_metrics = compute_stack_latency_summary_discrete([bq_comp], fs=fs_baseline, resonance_f=res_freq_sel)
            
            st.markdown(f"### PT1 vs Biquad Latency Comparison at {res_freq_sel}Hz Target Resonance")
            df_compare = pd.DataFrame([
                {
                    "Filter Type": "PT1",
                    "Cutoff Frequency": f"{lpf2_cutoff} Hz",
                    "Phase Shift (deg)": f"{pt1_metrics['phase_shift_deg']:.1f}°",
                    "Group Delay (ms)": f"{pt1_metrics['group_delay_ms']:.2f} ms",
                    "Attenuation at target (dB)": f"{pt1_metrics['magnitude_db']:.1f} dB"
                },
                {
                    "Filter Type": "Biquad (Q=0.707)",
                    "Cutoff Frequency": f"{lpf2_cutoff} Hz",
                    "Phase Shift (deg)": f"{bq_metrics['phase_shift_deg']:.1f}°",
                    "Group Delay (ms)": f"{bq_metrics['group_delay_ms']:.2f} ms",
                    "Attenuation at target (dB)": f"{bq_metrics['magnitude_db']:.1f} dB"
                }
            ])
            st.table(df_compare)
            
            st.info(
                f"**Total Stack Path Latency at {res_freq_sel}Hz:** `{res_metrics_sim['group_delay_ms']:.2f} ms`  \n"
                f"**Stack Phase Shift at {res_freq_sel}Hz:** `{res_metrics_sim['phase_shift_deg']:.1f}°`  \n"
                f"**Stack Attenuation at {res_freq_sel}Hz:** `{res_metrics_sim['magnitude_db']:.1f} dB`"
            )

# ----------------- TAB 4: 3D Flight Topography -----------------
with tab_3d:
    for axis in [PIDAxis.ROLL, PIDAxis.PITCH, PIDAxis.YAW]:
        axis_str = axis.value
        axis_title = axis_str.capitalize()
        is_expanded = axis != PIDAxis.YAW
        
        with st.expander(f"{axis_title} Axis", expanded=is_expanded):
            st.subheader("3D Flight Topography")
            st.markdown("WebGL scatter plot mapping command deflections vs response.")
            cols_3d = st.columns(len(selected_log_names))
            for idx, log_name in enumerate(selected_log_names):
                with cols_3d[idx]:
                    st.markdown(f"**{log_name}**")
                    log_data = st.session_state["loaded_logs"][log_name]
                    
                    step = max(1, len(log_data["throttle"]) // 1500)
                    df_3d = pd.DataFrame({
                        "Roll Stick": log_data["setpoint_roll"][::step],
                        "Pitch Stick": log_data["setpoint_pitch"][::step],
                        "Throttle": log_data["throttle"][::step] * 100,
                        "Gyro Rate": log_data[f"gyro_{axis_str}"][::step]
                    })
                    
                    fig_3d = px.scatter_3d(
                        df_3d, x="Roll Stick", y="Pitch Stick", z="Throttle", color="Gyro Rate",
                        color_continuous_scale="RdBu", title=f"Stick Input vs Response - {log_name}"
                    )
                    fig_3d.update_layout(template="plotly_dark", height=400)
                    st.plotly_chart(fig_3d, width='stretch', key=f"chart_3d_{axis_str}_{idx}")
