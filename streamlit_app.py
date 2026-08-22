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
from pidcts.core.telemetry import calculate_fs, compute_throttle_spectrogram
from pidcts.core.filters import PT1, PT2, Biquad, Notch, RPMNotch, YawLP, compute_stack_latency_summary

st.set_page_config(
    page_title="PIDCTS Dashboard",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 PIDCTS: PID CLI Tuning Suite")
st.caption("High-frequency UAS telemetry analysis and filter chain modeler.")

# Caching DB connection and telemetry data in session state
if "db_path" not in st.session_state:
    st.session_state["db_path"] = "blackbox_all.db"

# If DB doesn't exist, let's generate it
if not os.path.exists(st.session_state["db_path"]):
    st.info("Generating simulated flight database...")
    from pidcts.core.simulate import generate_telemetry_log
    generate_telemetry_log(st.session_state["db_path"])

if "db_instance" not in st.session_state:
    st.session_state["db_instance"] = BlackboxDB(st.session_state["db_path"])

if "flight_data" not in st.session_state:
    st.session_state["flight_data"] = st.session_state["db_instance"].get_telemetry_arrays()

data = st.session_state["flight_data"]
headers = st.session_state["db_instance"].get_headers()

# Sidebar
st.sidebar.header("⚙️ Configuration")

# File upload
st.sidebar.subheader("📂 Load Flight Log")
uploaded_file = st.sidebar.file_uploader("Upload raw BBL / TXT flight log", type=["bbl", "txt"])

if uploaded_file is not None:
    if st.sidebar.button("Parse and Load Log"):
        with st.sidebar.status("Parsing log file...", expanded=True) as status:
            import tempfile
            import subprocess
            import sys
            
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
                
                parsed_db_path = "real_blackbox.db"
                
                if os.path.exists(parsed_db_path):
                    try:
                        os.remove(parsed_db_path)
                    except Exception:
                        try:
                            import sqlite3
                            with sqlite3.connect(parsed_db_path) as conn:
                                conn.execute("DROP TABLE IF EXISTS headers")
                                conn.execute("DROP TABLE IF EXISTS log_data")
                                conn.execute("DROP TABLE IF EXISTS telemetry")
                                conn.commit()
                        except Exception:
                            pass

                status.write(f"Parsing log file into {parsed_db_path}...")
                result = subprocess.run(
                    [parser_bin, "-i", tmp_path, "-o", parsed_db_path],
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    raise Exception(f"Parser binary failed with exit code {result.returncode}.\nError details: {result.stderr or result.stdout}")
                
                # Force reload of database connection and telemetry arrays
                status.write("Reloading dashboard data...")
                db_instance = BlackboxDB(parsed_db_path)
                st.session_state["db_path"] = parsed_db_path
                st.session_state["db_instance"] = db_instance
                st.session_state["flight_data"] = db_instance.get_telemetry_arrays()
                status.update(label="Log parsed and loaded successfully!", state="complete", expanded=False)
                st.rerun()
            except Exception as e:
                status.update(label=f"Failed to parse log: {e}", state="error")
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
axis_selection = st.sidebar.selectbox("Analysis Axis", [PIDAxis.ROLL, PIDAxis.PITCH, PIDAxis.YAW], index=1)
snr_slider = st.sidebar.slider("Wiener Deconvolution SNR (dB)", 5, 50, 30)

# Filter stack configuration in sidebar
st.sidebar.subheader("🛡️ Filter Stack Setup")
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

# Load headers
if headers:
    st.sidebar.markdown(f"""
    **Log Metadata:**
    - Firmware: `{headers['firmware']}`
    - Loop Rate: `{headers['logging_rate']} Hz`
    - Hardware: `{headers['hardware']}`
    """)

# Compute sampling rate from data (microseconds diff)
diff_t = np.diff(data["microseconds"])
median_dt = np.median(diff_t)
fs = calculate_fs(median_dt)

# Axis columns selection
axis_str = axis_selection.value
gyro_col = f"gyro_{axis_str}"
setpoint_col = f"setpoint_{axis_str}"
p_col = f"pid_p_{axis_str}"
i_col = f"pid_i_{axis_str}"
d_col = f"pid_d_{axis_str}"
f_col = f"pid_f_{axis_str}"

# Check if feedforward is present on this axis
has_ff = False
if f_col in data and np.any(np.abs(data[f_col]) > 1e-3):
    has_ff = True

if has_ff:
    st.warning(
        "⚠️ **Feedforward (FF) detected in the log!** The presence of feedforward stick-command "
        "shaping bypasses the feedback error loop. This open-loop contribution corrupts "
        "Wiener deconvolution, invalidating the calculated step response, rise-time, and overshoot metrics."
    )

# Active layout tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Time & Spectral Analysis", 
    "🌀 Step Response & Tuning Safety", 
    "🛡️ Filter Stack & Latency Summary",
    "🌐 3D Flight Topography"
])

# ----------------- TAB 1: Time & Spectral -----------------
with tab1:
    col1, col2 = st.columns([1, 1])
    
    t_sec = data["microseconds"] / 1e6
    
    with col1:
        st.subheader("Time-Domain Gyro vs Setpoint")
        fig_td = go.Figure()
        fig_td.add_trace(go.Scatter(x=t_sec, y=data[setpoint_col], name="Setpoint", line=dict(color="#00bcd4")))
        fig_td.add_trace(go.Scatter(x=t_sec, y=data[gyro_col], name="Gyro", line=dict(color="#ff9800")))
        fig_td.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Rate (deg/s)", height=350)
        st.plotly_chart(fig_td, width='stretch')
        
        st.subheader("PID Output Contributions")
        fig_pid = go.Figure()
        fig_pid.add_trace(go.Scatter(x=t_sec, y=data[p_col], name="P", line=dict(color="#e91e63")))
        fig_pid.add_trace(go.Scatter(x=t_sec, y=data[i_col], name="I", line=dict(color="#9c27b0")))
        fig_pid.add_trace(go.Scatter(x=t_sec, y=data[d_col], name="D", line=dict(color="#4caf50")))
        fig_pid.add_trace(go.Scatter(x=t_sec, y=data[f_col], name="FF", line=dict(color="#2196f3")))
        fig_pid.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="PID Sum", height=300)
        st.plotly_chart(fig_pid, width='stretch')
        
    with col2:
        st.subheader("Throttle vs. Frequency Gyro Spectrogram")
        # Compute spectrogram
        freqs, throttle_bins, psd_spec = compute_throttle_spectrogram(
            data["throttle"], data[gyro_col], fs=fs, num_bins=12, freq_max=500
        )
        psd_db = 10 * np.log10(psd_spec + 1e-6)
        
        fig_spec = go.Figure(data=go.Heatmap(
            z=psd_db, x=freqs, y=throttle_bins * 100,
            colorscale="Viridis"
        ))
        
        # RPM overlays
        thr_line = np.linspace(0.1, 0.9, 100)
        rpm_est = 2000.0 + thr_line * 23000.0
        f_1x = rpm_est / 60.0
        
        fig_spec.add_trace(go.Scatter(x=f_1x, y=thr_line*100, mode="lines", name="1x RPM Harmonic", line=dict(color="#ffffff", dash="dot")))
        fig_spec.add_trace(go.Scatter(x=2*f_1x, y=thr_line*100, mode="lines", name="2x RPM Harmonic", line=dict(color="#ffeb3b", dash="dot")))
        fig_spec.add_trace(go.Scatter(x=3*f_1x, y=thr_line*100, mode="lines", name="3x RPM Harmonic", line=dict(color="#f44336", dash="dot")))
        
        fig_spec.update_layout(
            template="plotly_dark", 
            xaxis_title="Frequency (Hz)", 
            yaxis_title="Throttle (%)", 
            height=450,
            xaxis_range=[10, 500]
        )
        st.plotly_chart(fig_spec, width='stretch')

# ----------------- TAB 2: Step Response & Tuning Safety -----------------
with tab2:
    st.subheader("System Step Response Extraction")
    col_step_left, col_step_right = st.columns([2, 1])
    
    # Estimate deconvolution step response
    step_resp, t_resp_ms = estimate_step_response_wiener(
        data[setpoint_col], data[gyro_col], fs=int(fs), snr_ratio=float(snr_slider)
    )
    metrics = compute_metrics(step_resp, t_resp_ms)
    
    with col_step_left:
        fig_step = go.Figure()
        fig_step.add_trace(go.Scatter(x=t_resp_ms, y=step_resp, name="Wiener Step Response", line=dict(color="#4caf50", width=3)))
        fig_step.add_trace(go.Scatter(x=t_resp_ms, y=np.ones_like(t_resp_ms), name="Steady State Target", line=dict(color="#888888", dash="dash")))
        
        # Annotate peak and rise-time
        if metrics.rise_time_ms:
            fig_step.add_vline(x=metrics.rise_time_ms, line_dash="dot", line_color="#00bcd4", annotation_text=f"Rise Time: {metrics.rise_time_ms:.1f}ms")
            
        fig_step.update_layout(
            template="plotly_dark", 
            xaxis_title="Time (ms)", 
            yaxis_title="Normalized Response", 
            height=400
        )
        st.plotly_chart(fig_step, width='stretch')
        
    with col_step_right:
        st.markdown("### Performance Indicators")
        st.metric("Overshoot", f"{metrics.overshoot_pct:.1f}%")
        st.metric("Rise Time (10-90%)", f"{f'{metrics.rise_time_ms:.2f} ms' if metrics.rise_time_ms else 'N/A'}")
        st.metric("Settling Time (5%)", f"{f'{metrics.settling_time_ms:.2f} ms' if metrics.settling_time_ms else 'N/A'}")
        
        st.markdown("### 🦺 Iterative Safety Tuning Report")
        # Simulating a tuning request where target D-term is high
        target_d_sim = st.number_input("Target D-Term to evaluate", min_value=10.0, max_value=400.0, value=265.0, step=5.0)
        
        # Current gains extracted (using default scale to mock actual gains)
        current_p = 45.0
        current_d = 1.2 / 0.000529 # scale back from scaled terms
        
        report = generate_tuning_report(axis_selection, current_p, current_d, target_d_sim)
        
        if report.reduction_applied:
            st.error("🚨 Safety Cap Triggered!")
        else:
            st.success("✅ Gains Safe")
            
        for warning in report.warnings:
            st.write(f"- {warning}")
            
        st.json(report.model_dump())

# ----------------- TAB 3: Filter Stack & Latency Summary -----------------
with tab3:
    st.subheader("Betaflight 2026.06 Filter Stack Modeling")
    
    # Instantiating the user-selected filters
    if filter_type_lp2 == "PT1":
        gyro_lp2 = PT1(lp2_cutoff)
    else:
        # Biquad lowpass with default Q=0.707
        gyro_lp2 = Biquad(lp2_cutoff, 0.707)
        
    static_notch = Notch(static_notch_freq, q_gui_static / 100.0)
    
    # We define a standard stack: LP2 -> Static Notch -> RPM Notch
    # Average RPM estimated at 50% throttle is ~13500 RPM -> 225Hz base frequency
    rpm_notch = RPMNotch(225.0, rpm_weights, Q_gui=150.0)
    
    # Aggregate filters
    filters_stack = [gyro_lp2, static_notch, rpm_notch]
    
    freqs_f, mag, delay_ms, res_metrics = compute_stack_latency_summary(filters_stack, resonance_f=230.0)
    
    col_filt_left, col_filt_right = st.columns([1, 1])
    
    with col_filt_left:
        fig_filt_mag = go.Figure()
        fig_filt_mag.add_trace(go.Scatter(x=freqs_f, y=20*np.log10(mag + 1e-6), name="Stack Magnitude", line=dict(color="#e91e63")))
        fig_filt_mag.update_layout(
            template="plotly_dark", xaxis_title="Frequency (Hz)", yaxis_title="Magnitude (dB)",
            xaxis_range=[10, 500], yaxis_range=[-30, 2], height=350
        )
        st.plotly_chart(fig_filt_mag, width='stretch')
        
    with col_filt_right:
        fig_filt_delay = go.Figure()
        fig_filt_delay.add_trace(go.Scatter(x=freqs_f, y=delay_ms, name="Stack Delay", line=dict(color="#00e676")))
        fig_filt_delay.update_layout(
            template="plotly_dark", xaxis_title="Frequency (Hz)", yaxis_title="Group Delay (ms)",
            xaxis_range=[10, 500], yaxis_range=[0, 15], height=350
        )
        st.plotly_chart(fig_filt_delay, width='stretch')
        
    # Phase shift and Group Delay at resonance (230Hz)
    st.subheader("Filter Latency & Performance Summary")
    
    # Let's compare PT1 vs Biquad specifically at resonance frequency
    pt1_comp = PT1(lp2_cutoff)
    bq_comp = Biquad(lp2_cutoff, 0.707)
    
    _, _, _, pt1_metrics = compute_stack_latency_summary([pt1_comp], resonance_f=230.0)
    _, _, _, bq_metrics = compute_stack_latency_summary([bq_comp], resonance_f=230.0)
    
    st.markdown("### PT1 vs Biquad Latency Comparison at 230Hz Frame Resonance")
    df_compare = pd.DataFrame([
        {
            "Filter Type": "PT1",
            "Cutoff Frequency": f"{lp2_cutoff} Hz",
            "Phase Shift (deg)": f"{pt1_metrics['phase_shift_deg']:.1f}°",
            "Group Delay (ms)": f"{pt1_metrics['group_delay_ms']:.2f} ms",
            "Attenuation at 230Hz (dB)": f"{pt1_metrics['magnitude_db']:.1f} dB"
        },
        {
            "Filter Type": "Biquad (Q=0.707)",
            "Cutoff Frequency": f"{lp2_cutoff} Hz",
            "Phase Shift (deg)": f"{bq_metrics['phase_shift_deg']:.1f}°",
            "Group Delay (ms)": f"{bq_metrics['group_delay_ms']:.2f} ms",
            "Attenuation at 230Hz (dB)": f"{bq_metrics['magnitude_db']:.1f} dB"
        }
    ])
    st.table(df_compare)
    
    # Total stack latency
    total_latency_res = res_metrics["group_delay_ms"]
    st.info(
        f"**Total Stack Path Latency at 230Hz Resonance:** `{total_latency_res:.2f} ms`  \n"
        f"**Stack Attenuation at 230Hz:** `{res_metrics['magnitude_db']:.1f} dB`"
    )

# ----------------- TAB 4: 3D Flight Topography -----------------
with tab4:
    st.header("3D Flight Topography")
    st.markdown("WebGL scatter plot mapping command deflections vs airframe response.")
    
    step = max(1, len(data["throttle"]) // 1500)
    df_3d = pd.DataFrame({
        "Roll Stick": data["setpoint_roll"][::step],
        "Pitch Stick": data["setpoint_pitch"][::step],
        "Throttle": data["throttle"][::step] * 100,
        "Gyro Rate": data[gyro_col][::step]
    })
    
    fig_3d = px.scatter_3d(
        df_3d, x="Roll Stick", y="Pitch Stick", z="Throttle", color="Gyro Rate",
        color_continuous_scale="RdBu", title="Stick Input vs Quad Response"
    )
    fig_3d.update_layout(template="plotly_dark", height=600)
    st.plotly_chart(fig_3d, width='stretch')
