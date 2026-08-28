import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os

import importlib
import aerotune.core.database
importlib.reload(aerotune.core.database)
from aerotune.core.database import BlackboxDB, BetaflightPresetParser, OnlinePresetScraper

import aerotune.core.simulate
importlib.reload(aerotune.core.simulate)

from aerotune.core.models import PIDAxis

import aerotune.betaflight.damping_pd
importlib.reload(aerotune.betaflight.damping_pd)
from aerotune.betaflight.damping_pd import estimate_step_response_wiener, compute_metrics, generate_tuning_report
import aerotune.core.telemetry
importlib.reload(aerotune.core.telemetry)
from aerotune.core.telemetry import calculate_fs, compute_throttle_spectrogram, compute_band_noise, compute_rpm_harmonics_and_notch

import aerotune.core.spectral_analyzer
importlib.reload(aerotune.core.spectral_analyzer)
from aerotune.core.spectral_analyzer import get_gyro_dataset, render_matplotlib_psd_grid, run_aliasing_and_latency_diagnostics

import aerotune.core.spectrogram_analyzer
importlib.reload(aerotune.core.spectrogram_analyzer)
from aerotune.core.spectrogram_analyzer import calculate_sdft_resolution, calculate_q_factor_at_3db, compute_spectrogram_100_bins

import aerotune.core.mechanical_diagnostics
importlib.reload(aerotune.core.mechanical_diagnostics)
from aerotune.core.mechanical_diagnostics import run_mechanical_health_analysis

import aerotune.core.filters
importlib.reload(aerotune.core.filters)
from aerotune.core.filters import (
    PT1, PT2, Biquad, Notch, RPMNotch, YawLP,
    compute_stack_latency_summary, compute_stack_latency_summary_discrete,
    get_pt1_coefficients, get_biquad_lpf_coefficients, get_notch_coefficients,
    get_dynamic_cutoff, compute_cumulative_phase_and_delay, compute_filter_frequency_response
)

import aerotune.core.test_signal
importlib.reload(aerotune.core.test_signal)
from aerotune.core.test_signal import run_offline_filter_sandbox
from scipy.signal import welch

import aerotune.core.router
importlib.reload(aerotune.core.router)
from aerotune.core.router import FirmwareRouter

import aerotune.inav.piff_tuning
importlib.reload(aerotune.inav.piff_tuning)
from aerotune.inav.piff_tuning import INAVPiffController

import aerotune.inav.filters
importlib.reload(aerotune.inav.filters)
from aerotune.inav.filters import simulate_inav_filter_delay, biquad_notch_coefficients

import aerotune.core.simulator
importlib.reload(aerotune.core.simulator)
from aerotune.core.simulator import (
    calculate_betaflight_gains,
    calculate_inav_gains,
    extract_physical_plant,
    simulate_non_parametric_response,
    pt2_model,
    fit_pt2_model,
    update_adaptive_calibration,
    generate_smart_tuning_report,
)

import aerotune.core.bode_sag
importlib.reload(aerotune.core.bode_sag)
from aerotune.core.bode_sag import calculate_bode_margins, analyze_vbat_gain_degradation

import aerotune.core.maneuver_quality
importlib.reload(aerotune.core.maneuver_quality)
from aerotune.core.maneuver_quality import (
    detect_propwash_severity_index,
    auto_detect_tpa_breakpoint,
    analyze_rc_jitter_spikes,
)

import aerotune.core.diagnostics_compare
importlib.reload(aerotune.core.diagnostics_compare)
from aerotune.core.diagnostics_compare import (
    calculate_esc_slip_ratio,
    generate_differential_setup_info,
)

import aerotune.core.noise_analysis
importlib.reload(aerotune.core.noise_analysis)
from aerotune.core.noise_analysis import (
    robust_welch, estimate_frf, stft_spectrogram, order_track,
    detect_spectral_peaks, nmf_unmix, bootstrap_psd_ci, bootstrap_metric_ci,
)

import aerotune.core.filter_design
importlib.reload(aerotune.core.filter_design)
from aerotune.core.filter_design import (
    bf_ptn_gain, bf_ptn_response, group_delay_ms,
    noise_delay_tradeoff, recommend_from_pareto, recommend_notches,
)

# Initialize custom session_state transient cache parameters for Virtual Tuner
if "calibrated_plant" not in st.session_state:
    st.session_state.calibrated_plant = None
if "pt2_calibration" not in st.session_state:
    st.session_state.pt2_calibration = None
if "active_craft_name" not in st.session_state:
    st.session_state.active_craft_name = None
if "saved_target_trace" not in st.session_state:
    st.session_state.saved_target_trace = None
if "current_firmware" not in st.session_state:
    st.session_state.current_firmware = "BETAFLIGHT"
if "current_platform" not in st.session_state:
    st.session_state.current_platform = "MULTIROTOR"

st.set_page_config(
    page_title="AeroTune Dashboard",
    layout="wide"
)

st.title("AeroTune")
st.caption("FPV/UAV flight-tuning analysis — step response, spectral & filter tuning, safety diagnostics.")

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

# If DB doesn't exist or is stale, generate clean simulation with FF=0
from aerotune.core.simulate import generate_telemetry_log
if not os.path.exists(sim_db):
    st.info("Generating simulated flight database...")
    generate_telemetry_log(sim_db)

if "loaded_logs" not in st.session_state:
    # Ensure fresh simulated DB with zero FF
    generate_telemetry_log(sim_db)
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

col_load_btn, col_clear_btn = st.sidebar.columns(2)

with col_clear_btn:
    if st.button("🗑️ Clear Logs", width='stretch', help="Remove all user uploaded logs and reset session"):
        st.session_state["loaded_logs"] = {}
        st.session_state["loaded_headers"] = {}
        st.session_state.calibrated_plant = None
        st.session_state.pt2_calibration = None
        st.session_state.saved_target_trace = None
        
        # Restore pure simulated flight baseline
        sim_db_instance = BlackboxDB(sim_db)
        st.session_state["loaded_logs"]["Simulated Flight"] = sim_db_instance.get_telemetry_arrays()
        st.session_state["loaded_headers"]["Simulated Flight"] = sim_db_instance.get_headers()
        st.rerun()

with col_load_btn:
    parse_clicked = st.button("🚀 Load Logs", width='stretch', disabled=(not uploaded_files))

if uploaded_files and parse_clicked:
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
                    segments = db_instance.get_available_segments()
                    
                    if len(segments) > 1:
                        status.write(f"Detected {len(segments)} flight runs in {log_name}.")
                        for seg in segments:
                            seg_id = seg["id"]
                            seg_label = f"{log_name} [{seg['label']}]"
                            st.session_state["loaded_logs"][seg_label] = db_instance.get_telemetry_arrays(segment_id=seg_id)
                            st.session_state["loaded_headers"][seg_label] = db_instance.get_headers(segment_id=seg_id)
                        status.write(f"Successfully loaded {len(segments)} runs from {log_name}!")
                    else:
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

# Aircraft Class & Safety Selection (Configures Global Swarm Optimizer Space & Safety Envelopes)
from aerotune.core.optimizer import CLASS_PROFILES, guess_aircraft_class

first_log_name_init = selected_log_names[0]
first_log_headers_init = st.session_state["loaded_headers"].get(first_log_name_init, {})
inferred_class = guess_aircraft_class(first_log_headers_init)
class_options = ["MICRO_1S", "TOOTHPICK_3IN", "MIDSIZED_5IN", "CINEMATIC_7IN", "CINELIFTER_10IN"]
default_class_idx = class_options.index(inferred_class) if inferred_class in class_options else 2

selected_class = st.sidebar.selectbox(
    "Verify Aircraft Class (Configures Safety Ratios and Space)",
    options=class_options,
    index=default_class_idx,
    help="Confines optimizer search boundaries to safe, physical limits derived from Betaflight presets."
)
st.sidebar.caption(f"🛡️ Safety: Enforcing P:D ratio `{CLASS_PROFILES[selected_class]['pd_ratio']}` and P:I ratio `{CLASS_PROFILES[selected_class]['pi_ratio']}` to protect flight hardware.")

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

# Polymorphic Firmware Router Hook
first_log_name = selected_log_names[0]
first_log_headers = st.session_state["loaded_headers"].get(first_log_name, {})
first_log_raw_props = first_log_headers.get("raw_properties", {}) if first_log_headers else {}

# Use FirmwareRouter to detect firmware and platform
router = FirmwareRouter(db_path=sim_db)
try:
    detected_fw, detected_plat = router.detect_firmware_and_platform(log_id=1)
except Exception:
    detected_fw = "INAV" if "INAV" in (first_log_headers.get("firmware") or "").upper() else "BETAFLIGHT"
    detected_plat = "MULTIROTOR"

# Also check header strings for explicit platform
raw_vehicle_config = (first_log_headers.get("Vehicle Config") or first_log_raw_props.get("Vehicle Config") or detected_plat).upper()
if "WING" in raw_vehicle_config or "FIXED_WING" in raw_vehicle_config:
    detected_plat = "FIXED_WING"
elif "ROVER" in raw_vehicle_config:
    detected_plat = "ROVER"
elif "BOAT" in raw_vehicle_config:
    detected_plat = "BOAT"

# Also check header firmware string
firmware_header = (first_log_headers.get("firmware") or detected_fw).upper()
if "INAV" in firmware_header:
    detected_fw = "INAV"
else:
    detected_fw = "BETAFLIGHT"

st.session_state.current_firmware = detected_fw
st.session_state.current_platform = detected_plat

# Automated craft-mismatch detection hook
current_craft_name = first_log_headers.get("craft_name") or first_log_raw_props.get("Craft name") or first_log_raw_props.get("craft_name") or "Unknown_Craft"

if st.session_state.active_craft_name is not None and st.session_state.active_craft_name != current_craft_name:
    st.session_state.calibrated_plant = None
    st.session_state.pt2_calibration = None
    st.session_state.saved_target_trace = None
    st.warning(f"Switched craft from {st.session_state.active_craft_name} to {current_craft_name}. Session calibration wiped!")

st.session_state.active_craft_name = current_craft_name

# Firmware state defaults
is_inav = (st.session_state.current_firmware == "INAV")
sim_inav_fixed_wing = (st.session_state.current_platform in ["FIXED_WING", "ROVER", "BOAT"])

# Sidebar Presets Database Maintenance
with st.sidebar.expander("⚙️ Presets Database", expanded=False):
    presets_db_path = "presets_persistent.db"
    has_presets_db = os.path.exists(presets_db_path)
    if has_presets_db:
        st.caption("Presets Cache: `presets_persistent.db` detected (Loaded)")
    else:
        st.caption("Presets Cache: Not yet downloaded.")
        
    if st.button("Sync Presets from GitHub", width='stretch', help="Download & cache latest community presets"):
        with st.spinner("Downloading and ingesting Betaflight presets..."):
            try:
                scraper = OnlinePresetScraper(db_path=presets_db_path)
                scraper.fetch_and_ingest_all_presets()
                st.success("Successfully synchronized and cached presets!")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to sync presets: {e}")

# Compute baseline sampling rate from first selected log (for theoretical filter graphs)
first_log_data = st.session_state["loaded_logs"][first_log_name]
diff_t = np.diff(first_log_data["microseconds"])
median_dt = np.median(diff_t)
fs_baseline = calculate_fs(median_dt)

# Check for feedforward across any of the selected logs and axes
# A warning is triggered ONLY if configured header FF-gain > 0.0
logs_with_ff = []
for log_name in selected_log_names:
    headers = st.session_state["loaded_headers"].get(log_name, {})
    props = headers.get("raw_properties", headers) if isinstance(headers, dict) else {}
    
    def extract_ff(props_dict, target_axis):
        target_axis = target_axis.lower()
        candidates = [
            f"f_{target_axis}",
            f"ff_{target_axis}",
            f"feedforward_{target_axis}",
            f"{target_axis}_f",
            f"f {target_axis}",
            f"{target_axis} f",
            f"f[{target_axis}]",
            f"pid_f_{target_axis}"
        ]
        for k, v in props_dict.items():
            k_clean = k.lower().replace("-", "_").strip()
            if k_clean in candidates:
                try:
                    return float(v)
                except Exception:
                    pass
        combined_key = f"{target_axis}pid"
        for k, v in props_dict.items():
            if k.lower().replace("_", "").replace("-", "").strip() == combined_key:
                try:
                    parts = [float(x.strip()) for x in str(v).split(",") if x.strip()]
                    if len(parts) >= 4:
                        return parts[3]
                except Exception:
                    pass
        return 0.0

    has_configured_ff = False
    for ax in ["roll", "pitch", "yaw"]:
        if extract_ff(props, ax) > 0.0:
            has_configured_ff = True
            break
            
    # Check simplified feedforward
    for k, v in props.items():
        if "simplified_feedforward" in k.lower():
            try:
                if float(v) > 0.0:
                    has_configured_ff = True
                    break
            except Exception:
                pass

    if has_configured_ff:
        logs_with_ff.append(log_name)

if logs_with_ff:
    log_list_str = ", ".join([f"`{l}`" for l in logs_with_ff])
    st.warning(
        f"⚠️ **Feedforward (FF > 0) detected in log(s): {log_list_str}**  \n"
        "The presence of feedforward stick-command shaping bypasses the feedback error loop. "
        "This open-loop contribution corrupts Wiener deconvolution, invalidating the calculated "
        "step response, rise-time, and overshoot metrics. For pure PID deconvolution, disable FF (set to 0) in the flight controller."
    )

# BOAT / ROVER ADAPTIVE WORKSPACE CROP
is_ground_or_water = st.session_state.current_platform in ["ROVER", "BOAT"]
if is_ground_or_water:
    st.info("Rover/Boat platform detected. Axis plots cropped to Yaw and Throttle.")
    active_axes = [PIDAxis.YAW]
else:
    active_axes = [PIDAxis.ROLL, PIDAxis.PITCH, PIDAxis.YAW]


# ----------------- Shared step-response / PID helpers -----------------
# Default per-axis PID gains used when a log header omits them.
_DEFAULT_AXIS_GAINS = {
    "roll":  {"P": 45.0, "I": 50.0, "D": 40.0, "FF": 0.0},
    "pitch": {"P": 47.0, "I": 52.0, "D": 42.0, "FF": 0.0},
    "yaw":   {"P": 50.0, "I": 45.0, "D": 20.0, "FF": 0.0},
}


def extract_axis_gain(props_dict, target_axis, gain_type, default_val):
    """Robustly extract one P/I/D/FF gain across Betaflight / INAV header formats.

    Handles ``p_roll`` / ``roll_p`` / ``P roll`` / ``p[roll]`` / ``pid_p_roll``
    single keys and the combined ``rollPID`` = ``"45,50,40[,ff]"`` CSV form.
    """
    target_axis = target_axis.lower()
    gain_type = gain_type.lower()
    candidates = [
        f"{gain_type}_{target_axis}",
        f"{target_axis}_{gain_type}",
        f"{gain_type} {target_axis}",
        f"{target_axis} {gain_type}",
        f"{gain_type}[{target_axis}]",
        f"pid_{gain_type}_{target_axis}",
    ]
    for k, v in props_dict.items():
        k_clean = k.lower().replace("-", "_").strip()
        if k_clean in candidates:
            try:
                return float(v)
            except Exception:
                pass
    combined_key = f"{target_axis}pid"
    for k, v in props_dict.items():
        if k.lower().replace("_", "").replace("-", "").strip() == combined_key:
            try:
                parts = [float(x.strip()) for x in str(v).split(",") if x.strip()]
                idx = {"p": 0, "i": 1, "d": 2, "f": 3}.get(gain_type)
                if idx is not None and len(parts) > idx:
                    return parts[idx]
            except Exception:
                pass
    return default_val


def parse_axis_pids(props_dict, axis_str):
    """Return ``{"P","I","D","FF"}`` for one axis, falling back to class defaults."""
    axis_str = axis_str.lower()
    defaults = _DEFAULT_AXIS_GAINS.get(axis_str, _DEFAULT_AXIS_GAINS["roll"])
    return {
        "P": extract_axis_gain(props_dict, axis_str, "p", defaults["P"]),
        "I": extract_axis_gain(props_dict, axis_str, "i", defaults["I"]),
        "D": extract_axis_gain(props_dict, axis_str, "d", defaults["D"]),
        "FF": extract_axis_gain(props_dict, axis_str, "f", defaults["FF"]),
    }


def log_raw_properties(log_name):
    """``raw_properties`` dict for a loaded log name (empty dict if absent)."""
    headers = st.session_state["loaded_headers"].get(log_name, {})
    return headers.get("raw_properties", {}) if headers else {}


def header_lookup(props, keys, default=None, as_str=False):
    """Case-/separator-insensitive lookup of the first matching key in a header dict.

    Replaces the per-tab ``get_hdr_float`` / ``get_prop_str`` / ``get_hdr_opt_*``
    closures. ``keys`` is tried in order; ``-`` and ``_`` are treated alike.
    With ``as_str`` the raw value is returned upper-cased and stripped, otherwise
    it is coerced to ``float``. ``default`` is returned when nothing matches.
    """
    norm = lambda s: str(s).lower().replace("-", "_").strip()
    wanted = {norm(k) for k in keys}
    for pk, pv in props.items():
        if norm(pk) in wanted:
            if as_str:
                return str(pv).upper().strip()
            try:
                return float(pv)
            except (TypeError, ValueError):
                continue
    return default


# --- Cached heavy compute -------------------------------------------------------
# These wrap the expensive signal-processing calls so repeated reruns (a slider
# nudge in any tab) reuse results instead of recomputing FFTs. Keyed on the raw
# arrays, which are static for a loaded log.

@st.cache_data(show_spinner=False)
def _cached_wiener_step(setpoint, gyro, micros, snr_ratio):
    fs = int(calculate_fs(np.median(np.diff(micros))))
    step, t_ms = estimate_step_response_wiener(setpoint, gyro, fs=fs, snr_ratio=float(snr_ratio))
    return step, t_ms, fs


@st.cache_data(show_spinner=False)
def _cached_physical_plant(setpoint, gyro, fs, firmware, p, i, d, ff):
    return extract_physical_plant(
        setpoint=setpoint, gyro=gyro,
        current_pids={"P": p, "I": i, "D": d, "FF": ff},
        fs=fs, firmware=firmware,
    )


@st.cache_data(show_spinner=False)
def _cached_spectrogram_100(throttle, gyro, fs, max_freq):
    return compute_spectrogram_100_bins(throttle, gyro, fs=fs, max_freq=max_freq)


@st.cache_data(show_spinner=False)
def _cached_welch(sig, fs, nperseg):
    return welch(sig, fs=fs, nperseg=nperseg)


@st.cache_data(show_spinner=False)
def _cached_robust_welch(sig, fs, multitaper=False, nperseg=None):
    return robust_welch(sig, fs, nperseg=nperseg, multitaper=multitaper)


@st.cache_data(show_spinner=False)
def _cached_frf(u, y, fs):
    return estimate_frf(u, y, fs)


@st.cache_data(show_spinner=False)
def _cached_stft(sig, fs, win_sec, max_freq):
    return stft_spectrogram(sig, fs, win_sec=win_sec, max_freq=max_freq)


@st.cache_data(show_spinner=False)
def _cached_order_track(gyro, erpm, fs, poles):
    return order_track(gyro, erpm, fs, poles=poles)


@st.cache_data(show_spinner=False)
def _cached_peaks(freqs, psd, fs, prominence_db, mean_motor_hz):
    return detect_spectral_peaks(freqs, psd, fs, prominence_db=prominence_db,
                                 mean_motor_hz=mean_motor_hz)


@st.cache_data(show_spinner=False)
def _cached_nmf(psd_matrix, throttle_bins, freqs, n_components):
    return nmf_unmix(psd_matrix, throttle_bins, freqs, n_components=n_components)


@st.cache_data(show_spinner=False)
def _cached_bootstrap_psd(sig, fs, n_boot):
    return bootstrap_psd_ci(sig, fs, n_boot=n_boot)


@st.cache_data(show_spinner=False)
def _cached_step_metric_ci(setpoint, gyro, micros, snr_ratio, n_boot=64):
    fs = int(calculate_fs(np.median(np.diff(micros))))

    def _os(sp, gy):
        s, t = estimate_step_response_wiener(sp, gy, fs=fs, snr_ratio=snr_ratio)
        return compute_metrics(s, t).overshoot_pct

    def _rise(sp, gy):
        s, t = estimate_step_response_wiener(sp, gy, fs=fs, snr_ratio=snr_ratio)
        r = compute_metrics(s, t).rise_time_ms
        return r if r else float("nan")

    return {
        "os": bootstrap_metric_ci(_os, setpoint, gyro, n_boot=n_boot),
        "rise": bootstrap_metric_ci(_rise, setpoint, gyro, n_boot=n_boot),
    }


@st.cache_data(show_spinner=False)
def _cached_noise_pareto(G_plant, freqs, noise_psd, p, i, d, ff, fs, firmware, peak_freqs):
    return noise_delay_tradeoff(
        G_plant, freqs, noise_psd, {"P": p, "I": i, "D": d, "FF": ff}, fs,
        firmware=firmware, peak_freqs=tuple(peak_freqs),
    )


class _BFLpf:
    """Filter-stack element using Betaflight-faithful PTn math (cutoff correction).

    Duck-types the ``aerotune.core.filters`` classes: only ``response_discrete`` is
    needed by the filter-stack diagnostics.
    """

    def __init__(self, fc: float, order: int):
        self.fc = float(fc)
        self.order = int(order)

    def response_discrete(self, freqs, fs):
        return bf_ptn_response(self.fc, fs, np.asarray(freqs, dtype=float), self.order)

    def response(self, freqs):  # analog fallback (unused by the discrete path)
        return bf_ptn_response(self.fc, 96000.0, np.asarray(freqs, dtype=float), self.order)


def _log_erpm(log_data):
    """Best-effort mean motor eRPM array from a log dict (empty if unavailable)."""
    cols = [
        c for c in log_data
        if c.lower().replace("[", "").replace("]", "").replace("_", "").startswith(("erpm", "motorrpm"))
        and hasattr(log_data[c], "__len__") and len(log_data[c]) > 100
    ]
    if not cols:
        return np.zeros(0)
    n = min(len(log_data[c]) for c in cols)
    stack = np.vstack([np.asarray(log_data[c][:n], dtype=float) for c in cols])
    return np.mean(stack, axis=0)


def compute_log_step_response(log_data, axis_str, snr_ratio):
    """Wiener step-response estimate + metrics for one log/axis.

    Returns ``(step, t_ms, metrics, fs)``.
    """
    step, t_ms, fs = _cached_wiener_step(
        log_data[f"setpoint_{axis_str}"], log_data[f"gyro_{axis_str}"],
        log_data["microseconds"], snr_ratio,
    )
    return step, t_ms, compute_metrics(step, t_ms), fs


def axis_signals(log_data, axis_str):
    """``(setpoint, gyro, fs)`` for one log/axis."""
    fs = int(calculate_fs(np.median(np.diff(log_data["microseconds"]))))
    return log_data[f"setpoint_{axis_str}"], log_data[f"gyro_{axis_str}"], fs


def numeric_diff_table(pairs, col_param, col_a, col_b, delta_label="Delta"):
    """Comparison DataFrame for ``(name, a, b)`` triples: signed delta + status badge.

    Numeric values get a ``b - a`` delta and a magnitude badge; non-numeric values
    (raw CLI strings) fall back to a string-equality "Changed" flag.
    """
    rows = []
    for name, va, vb in pairs:
        try:
            d = float(vb) - float(va)
            badge = "🟢 Identical" if abs(d) < 1e-4 else ("🔴 Large Delta" if abs(d) > 10.0 else "🟡 Moderate Delta")
            rows.append({
                col_param: name,
                col_a: f"{float(va):.2f}",
                col_b: f"{float(vb):.2f}",
                delta_label: f"+{d:.2f}" if d > 0 else f"{d:.2f}",
                "Status": badge,
            })
        except (TypeError, ValueError):
            same = str(va).strip() == str(vb).strip()
            rows.append({
                col_param: name,
                col_a: str(va),
                col_b: str(vb),
                delta_label: "—",
                "Status": "🟢 Identical" if same else "🟡 Changed",
            })
    return pd.DataFrame(rows)


def multi_log_columns(n, max_cols=3):
    """Column layout for per-log small multiples, capped so charts stay readable.

    Returns a flat list of ``n`` column containers (wrapping onto multiple rows
    when ``n > max_cols``).
    """
    cols = []
    remaining = n
    while remaining > 0:
        row = st.columns(min(remaining, max_cols))
        cols.extend(row)
        remaining -= len(row)
    return cols


def render_smart_tune_report(recs):
    """Render a SmartTune recommendation list (status glyph + message + action)."""
    for rec in recs:
        status_color = "🔴" if rec["status"] == "CRITICAL" else ("🟡" if rec["status"] == "WARNING" else "🟢")
        st.markdown(f"**{status_color} {rec['axis_label']}**")
        st.write(rec["msg"])
        st.info(f"👉 **Suggested Action:** {rec['action']}")
        st.markdown("---")


# Active layout tabs at the top of the page. Each tab body is an st.fragment
# (defined below and called here) so a widget interaction reruns only its own
# tab instead of the whole script. 3D Topography lives as a sub-tab of Time
# Domain; Step Response & Tuning holds the Log Analysis / Simulator sub-tabs.
tab_time, tab_spectral, tab_tuning, tab_filter, tab_advanced, tab_presets = st.tabs([
    "Time Domain & Topography",
    "Spectral & Noise Analysis",
    "Step Response & Tuning",
    "Filter Tuning",
    "Advanced Diagnostics",
    "Preset Advisor"
])

def _axis_subtabs():
    """Nested one-tab-per-axis container list, replacing the old expander stacks."""
    labels = [a.value.capitalize() for a in active_axes]
    return list(zip(active_axes, st.tabs(labels)))


def _snr():
    """Current Wiener SNR value (session-state backed, safe on fragment reruns)."""
    return st.session_state.get("wiener_snr", 30)


# ----------------- TAB 1: Time Domain & Topography -----------------
@st.fragment
def _render_time_domain():
    sub_series, sub_topo = st.tabs(["Time Series", "3D Topography"])

    with sub_series:
        for axis, axtab in _axis_subtabs():
            axis_str = axis.value
            with axtab:
                cols_td = multi_log_columns(len(selected_log_names))
                for idx, log_name in enumerate(selected_log_names):
                    with cols_td[idx]:
                        st.markdown(f"**{log_name}**")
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
                        fig_td.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Rate (deg/s)", height=320, title="Setpoint vs Gyro")
                        st.plotly_chart(fig_td, width='stretch', key=f"chart_td_{axis_str}_{idx}")

                        fig_pid = go.Figure()
                        fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[p_col], name="P", line=dict(color="#e91e63")))
                        fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[i_col], name="I", line=dict(color="#9c27b0")))
                        fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[d_col], name="D", line=dict(color="#4caf50")))
                        if f_col in log_data:
                            fig_pid.add_trace(go.Scatter(x=t_sec, y=log_data[f_col], name="FF", line=dict(color="#2196f3")))
                        fig_pid.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="PID Sum", height=250, title="PID Term Contributions")
                        st.plotly_chart(fig_pid, width='stretch', key=f"chart_pid_{axis_str}_{idx}")

    with sub_topo:
        st.caption("WebGL scatter mapping stick command deflections against gyro response.")
        for axis, axtab in _axis_subtabs():
            axis_str = axis.value
            with axtab:
                cols_3d = multi_log_columns(len(selected_log_names))
                for idx, log_name in enumerate(selected_log_names):
                    with cols_3d[idx]:
                        st.markdown(f"**{log_name}**")
                        log_data = st.session_state["loaded_logs"][log_name]
                        step = max(1, len(log_data["throttle"]) // 1500)
                        df_3d = pd.DataFrame({
                            "Roll Stick": log_data["setpoint_roll"][::step],
                            "Pitch Stick": log_data["setpoint_pitch"][::step],
                            "Throttle": log_data["throttle"][::step] * 100,
                            "Gyro Rate": log_data[f"gyro_{axis_str}"][::step],
                        })
                        fig_3d = px.scatter_3d(
                            df_3d, x="Roll Stick", y="Pitch Stick", z="Throttle", color="Gyro Rate",
                            color_continuous_scale="RdBu", title=f"Stick Input vs Response - {log_name}",
                        )
                        fig_3d.update_layout(template="plotly_dark", height=400)
                        st.plotly_chart(fig_3d, width='stretch', key=f"chart_3d_{axis_str}_{idx}")

# ----------------- TAB 2: Spectral & Noise Analysis -----------------
@st.fragment
def _render_spectral():
    # 1. Main Spectral Analyzer & Aliasing Check Panel
    with st.expander("Main Spectral Analyzer & Aliasing Check", expanded=True):
        st.subheader("Raw (gyroADC) vs. Filtered (gyroData) PSD Comparison")

        zoom_sub_100hz = st.checkbox("Sub-100Hz Zoom (0-100Hz)", value=False, key="sub_100hz_zoom")

        # Load simulated or session-state active filter settings for Roll axis as reference
        lpf1_type_ref = st.session_state.get("ft_lpf1_type_roll", "PT1")
        lpf1_cut_ref = st.session_state.get("ft_lpf1_cut_roll", st.session_state.get("ft_lpf1_min_roll", 150.0))
        lpf2_type_ref = st.session_state.get("ft_lpf2_type_roll", "Biquad")
        lpf2_cut_ref = st.session_state.get("ft_lpf2_cut_roll", 100.0)

        cols_specs_global = multi_log_columns(len(selected_log_names), max_cols=2)
        for idx, log_name in enumerate(selected_log_names):
            with cols_specs_global[idx]:
                st.markdown(f"### {log_name}")
                log_data = st.session_state["loaded_logs"][log_name]
                log_headers = st.session_state["loaded_headers"].get(log_name, {})
                fs = calculate_fs(np.median(np.diff(log_data["microseconds"])))
                log_props = log_headers.get("raw_properties", log_headers) if isinstance(log_headers, dict) else {}

                # Read actual filter parameters from this specific log's headers
                log_lpf1_cut = header_lookup(log_props, ["gyro_lpf1_static_hz", "gyro_lowpass_hz", "gyro_lpf1_min_hz", "gyro_roll_lowpass_hz"], lpf1_cut_ref)
                log_lpf1_type = header_lookup(log_props, ["gyro_lpf1_type", "gyro_lowpass_type", "gyro_roll_lpf1_type"], lpf1_type_ref, as_str=True)
                log_lpf2_cut = header_lookup(log_props, ["gyro_lpf2_static_hz", "gyro_lowpass2_hz", "gyro_roll_lowpass2_hz"], lpf2_cut_ref)
                log_lpf2_type = header_lookup(log_props, ["gyro_lpf2_type", "gyro_lowpass2_type", "gyro_roll_lpf2_type"], lpf2_type_ref, as_str=True)

                run_aliasing_and_latency_diagnostics(
                    log_headers,
                    0.0,  # Do not force simulated static notch over real flight data
                    log_lpf1_cut, log_lpf2_cut,
                    log_lpf1_type, log_lpf2_type,
                )

                dataset = get_gyro_dataset(log_data, fs, lpf1_cut_ref, lpf2_cut_ref, lpf1_type_ref, lpf2_type_ref)
                fig_psd = render_matplotlib_psd_grid(dataset, fs, zoom_sub_100hz)
                st.pyplot(fig_psd)

    # 2. Spectrograms & Motor Vibration, one sub-tab per axis
    for axis, axtab in _axis_subtabs():
        axis_str = axis.value
        with axtab:
            _views = ["Throttle Map", "Time Map (STFT)", "Noise Sources (NMF)", "Order Domain", "Peak Fit"]
            view = st.radio("Analysis view", _views, horizontal=True,
                            key=f"spec_view_{axis_str}", label_visibility="collapsed")

            # shared inputs for the analysis views (first selected log)
            _sl = st.session_state["loaded_logs"][first_log_name]
            _gy = np.asarray(_sl[f"gyro_{axis_str}"], dtype=float)
            _thr = np.asarray(_sl.get("throttle", np.zeros_like(_gy)), dtype=float)
            _fs = calculate_fs(np.median(np.diff(_sl["microseconds"])))
            _erpm = _log_erpm(_sl)
            if view == "Throttle Map":
                cc1, cc2, cc3, cc4, cc5 = st.columns(5)
                with cc1:
                    max_freq_spec = st.slider("Max Frequency (Hz)", 100, 1000, 500, step=50, key=f"max_freq_spec_{axis_str}")
                with cc2:
                    spec_signal = st.selectbox(
                        "Signal", ["Both (raw + filtered)", "Filtered only", "Raw only", "Δ Attenuation (raw − filtered)"],
                        index=0, key=f"spec_signal_{axis_str}",
                    )
                with cc3:
                    heatmap_palette = st.selectbox(
                        "Palette", ["Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Hot", "Jet", "Rainbow"],
                        index=5, key=f"colorscale_{axis_str}",
                    )
                with cc4:
                    trace_contrast_mode = st.selectbox(
                        "Overlay Traces", ["Dark Traces", "Light Traces"], index=1, key=f"trace_mode_{axis_str}",
                    )
                with cc5:
                    z_contrast_max = st.slider("Contrast (dB Max)", -50, 50, 25, step=5, key=f"z_contrast_{axis_str}")

                sdft_res = calculate_sdft_resolution(max_freq_spec)
                st.caption(f"SDFT bin resolution ≈ `{sdft_res:.1f} Hz`.")

                # Per-axis reference filter for the raw -> filtered simulation
                _rt1 = st.session_state.get(f"ft_lpf1_type_{axis_str}", "PT1")
                _rc1 = float(st.session_state.get(f"ft_lpf1_cut_{axis_str}", st.session_state.get(f"ft_lpf1_min_{axis_str}", 150.0)))
                _rt2 = st.session_state.get(f"ft_lpf2_type_{axis_str}", "Biquad")
                _rc2 = float(st.session_state.get(f"ft_lpf2_cut_{axis_str}", 100.0))
                _axi = {"roll": 0, "pitch": 1, "yaw": 2}.get(axis_str, 0)

                if trace_contrast_mode == "Dark Traces":
                    _oc = ("#000000", "#0d47a1", "#b71c1c", "#1b5e20")
                else:
                    _oc = ("#ffffff", "#ffeb3b", "#ff1744", "#00e676")

                def _add_overlays(fig, log_data, props_entry, tbins):
                    if st.session_state.current_firmware == "INAV":
                        n1 = float(props_entry.get("gyro_notch1_hz", props_entry.get("gyro_matrix_notch1_hz", 180.0)))
                        n2 = float(props_entry.get("gyro_notch2_hz", props_entry.get("gyro_matrix_notch2_hz", 260.0)))
                        n3 = float(props_entry.get("gyro_notch3_hz", props_entry.get("gyro_matrix_notch3_hz", 340.0)))
                        ad_min = float(props_entry.get("gyro_adaptive_lpf_min_hz", 100.0))
                        ad_max = float(props_entry.get("gyro_adaptive_lpf_max_hz", 300.0))
                        for ni, (nf, nl) in enumerate([(n1, "Matrix Notch 1"), (n2, "Matrix Notch 2"), (n3, "Matrix Notch 3")]):
                            if nf > 0:
                                fig.add_trace(go.Scatter(x=[nf, nf], y=[0, 100], mode="lines", name=f"{nl} ({nf:.0f}Hz)",
                                                         line=dict(color=_oc[ni % 3], width=2.0, dash="dash")))
                        ad_curve = ad_min + (ad_max - ad_min) * (tbins ** 0.5)
                        fig.add_trace(go.Scatter(x=ad_curve, y=tbins * 100, mode="lines",
                                                 name=f"Adaptive LPF ({ad_min:.0f}-{ad_max:.0f}Hz)",
                                                 line=dict(color="#00bcd4", width=3)))
                    else:
                        ov = compute_rpm_harmonics_and_notch(log_data)
                        for hk, hn, hd, hc in [("harmonic_1", "1x RPM", "dot", _oc[0]),
                                               ("harmonic_2", "2x RPM", "dash", _oc[1]),
                                               ("harmonic_3", "3x RPM", "dashdot", _oc[2])]:
                            fig.add_trace(go.Scatter(x=ov[hk], y=ov["throttle_pct"], mode="lines", name=hn,
                                                     line=dict(color=hc, dash=hd)))
                        fig.add_trace(go.Scatter(x=ov["dynamic_notch"], y=ov["throttle_pct"], mode="lines",
                                                 name="Dynamic Notch", line=dict(color=_oc[3], width=2.5)))

                def _spec_fig(z, freqs, tbins, title, height, delta=False):
                    if delta:
                        hm = go.Heatmap(z=z, x=freqs, y=tbins * 100, colorscale="RdBu", zmid=0.0,
                                        zmin=-24, zmax=24, colorbar=dict(title="dB removed"))
                    else:
                        hm = go.Heatmap(z=z, x=freqs, y=tbins * 100, colorscale=heatmap_palette,
                                        zmin=z_contrast_max - 45, zmax=z_contrast_max)
                    fig = go.Figure(data=hm)
                    fig.update_layout(template="plotly_dark", title=title, xaxis_title="Frequency (Hz)",
                                      yaxis_title="Throttle (%)", height=height,
                                      margin=dict(t=40, b=40, l=55, r=20), xaxis_range=[10, max_freq_spec],
                                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
                    return fig

                cols_spec = multi_log_columns(len(selected_log_names), max_cols=2)
                for idx, log_name in enumerate(selected_log_names):
                    with cols_spec[idx]:
                        st.markdown(f"**{log_name}**")
                        log_data = st.session_state["loaded_logs"][log_name]
                        log_headers_entry = st.session_state["loaded_headers"].get(log_name, {})
                        raw_props_entry = log_headers_entry.get("raw_properties", {}) if log_headers_entry else {}
                        fs = calculate_fs(np.median(np.diff(log_data["microseconds"])))
                        gyro_col = f"gyro_{axis_str}"
                        if len(log_data.get(gyro_col, [])) <= 100:
                            st.info("Insufficient data to compute spectrogram.")
                            continue
                        thr_arr = (log_data["throttle"] if "throttle" in log_data and len(log_data["throttle"]) > 0
                                   else np.zeros_like(log_data[gyro_col]))
                        thr_c = np.ascontiguousarray(thr_arr, dtype=float)

                        # Resolve the raw (pre-filter) and filtered (post-filter) channels.
                        _dbgmode = str(raw_props_entry.get("debug_mode", "")).upper()
                        _dbgcol = next((c for c in (f"debug[{_axi}]", f"debug_{_axi}", f"debug{_axi}") if c in log_data), None)
                        _gdcol = next((c for c in (f"gyroData[{_axi}]", f"gyroData_{axis_str}", "gyroData") if c in log_data), None)

                        if _gdcol is not None:
                            raw_sig = np.ascontiguousarray(log_data[gyro_col], dtype=float)
                            filt_sig = np.ascontiguousarray(log_data[_gdcol], dtype=float)
                            _srcnote = "**Raw** = logged `gyroADC` · **Filtered** = logged `gyroData` (both from the FC)."
                        elif _dbgcol is not None and any(g in _dbgmode for g in ("GYRO_SCALED", "GYRO_RAW", "GYRO ")):
                            raw_sig = np.ascontiguousarray(log_data[_dbgcol], dtype=float)
                            filt_sig = np.ascontiguousarray(log_data[gyro_col], dtype=float)
                            _srcnote = f"**Raw** = logged `{_dbgcol}` (pre-filter, `debug_mode={_dbgmode}`) · **Filtered** = logged `gyroADC`."
                        else:
                            ds = get_gyro_dataset(log_data, fs, _rc1, _rc2, _rt1, _rt2)
                            raw_sig = np.ascontiguousarray(np.asarray(getattr(ds.gyroADC, axis_str), dtype=float))
                            filt_sig = np.ascontiguousarray(np.asarray(getattr(ds.gyroData, axis_str), dtype=float))
                            _srcnote = (
                                f"**Raw** = the logged gyro (on a real FC this is already the FC-filtered signal); "
                                f"**Filtered** = that with a *simulated* extra stack "
                                f"({_rt1} {_rc1:.0f}Hz → {_rt2} {_rc2:.0f}Hz, from the Filter Tuning tab). "
                                f"For a true pre-vs-post comparison on a real log, set blackbox `debug_mode = GYRO_SCALED`."
                            )
                        st.caption(_srcnote)

                        freqs_r, tbins_r, psd_r = _cached_spectrogram_100(thr_c, raw_sig, fs, max_freq_spec)
                        psd_r_db = 10 * np.log10(psd_r + 1e-12)
                        both = spec_signal.startswith("Both")
                        h_each = 500 if both else 780

                        if spec_signal.startswith("Δ"):
                            _, _, psd_f = _cached_spectrogram_100(thr_c, filt_sig, fs, max_freq_spec)
                            z_delta = psd_r_db - 10 * np.log10(psd_f + 1e-12)
                            fg = _spec_fig(z_delta, freqs_r, tbins_r, "Filter attenuation (raw − filtered)", 780, delta=True)
                            _add_overlays(fg, log_data, raw_props_entry, tbins_r)
                            st.plotly_chart(fg, width='stretch', key=f"chart_spec_delta_{axis_str}_{idx}")
                        else:
                            if spec_signal != "Filtered only":
                                fg = _spec_fig(psd_r_db, freqs_r, tbins_r, "Raw (pre-filter)", h_each)
                                _add_overlays(fg, log_data, raw_props_entry, tbins_r)
                                st.plotly_chart(fg, width='stretch', key=f"chart_spec_raw_{axis_str}_{idx}")
                            if spec_signal != "Raw only":
                                freqs_f, tbins_f, psd_f = _cached_spectrogram_100(thr_c, filt_sig, fs, max_freq_spec)
                                fg = _spec_fig(10 * np.log10(psd_f + 1e-12), freqs_f, tbins_f, "Filtered (post-filter)", h_each)
                                _add_overlays(fg, log_data, raw_props_entry, tbins_f)
                                st.plotly_chart(fg, width='stretch', key=f"chart_spec_filt_{axis_str}_{idx}")

                        avg_psd = np.mean(psd_r, axis=0)
                        fc, q_val, bw = calculate_q_factor_at_3db(freqs_r, avg_psd)
                        st.caption(
                            f"Raw resonance peak: fc `{fc:.0f} Hz` · -3 dB BW `{bw:.0f} Hz` · "
                            f"Betaflight Q (100x) `{q_val * 100:.0f}`"
                        )


                st.markdown("---")
                st.subheader("Motor Noise & Mechanical Diagnostics")
                cols_noise = multi_log_columns(len(selected_log_names), max_cols=2)
                for idx, log_name in enumerate(selected_log_names):
                    with cols_noise[idx]:
                        st.markdown(f"**{log_name}**")
                        log_data = st.session_state["loaded_logs"][log_name]
                        fs = calculate_fs(np.median(np.diff(log_data["microseconds"])))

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


            elif view == "Time Map (STFT)":
                st.caption(f"True time/frequency map for `{first_log_name}` — reveals transient bursts and drift the throttle-binned view averages away.")
                cW, cF = st.columns(2)
                with cW:
                    win_ms = st.slider("STFT window (ms)", 40, 250, 100, 10, key=f"stft_win_{axis_str}")
                with cF:
                    stft_fmax = st.slider("Max frequency (Hz)", 100, 1000, 500, 50, key=f"stft_fmax_{axis_str}")
                t_s, f_hz, sdb = _cached_stft(_gy, float(_fs), win_ms / 1000.0, float(stft_fmax))
                fig_stft = go.Figure(data=go.Heatmap(z=sdb, x=t_s, y=f_hz, colorscale="Inferno",
                                                     colorbar=dict(title="dB")))
                fig_stft.update_layout(template="plotly_dark", height=620,
                                       xaxis_title="Time (s)", yaxis_title="Frequency (Hz)")
                st.plotly_chart(fig_stft, width='stretch', key=f"chart_stft_{axis_str}")

            elif view == "Noise Sources (NMF)":
                st.caption("NMF factorisation of the throttle x frequency PSD grid into a few additive noise sources, each auto-labelled.")
                k_src = st.slider("Sources", 2, 5, 3, key=f"nmf_k_{axis_str}")
                if len(_gy) > 200:
                    _f_grid, _thr_bins, _psd_mat = _cached_spectrogram_100(_thr, _gy, _fs, 500.0)
                    sources = _cached_nmf(_psd_mat, _thr_bins, _f_grid, k_src)
                    if sources:
                        fig_src = go.Figure()
                        pal = ["#00e676", "#ff9800", "#2196f3", "#e91e63", "#9c27b0"]
                        for si, s in enumerate(sources):
                            fig_src.add_trace(go.Scatter(
                                x=_f_grid, y=s.spectrum / (s.spectrum.max() + 1e-12),
                                name=s.label, line=dict(color=pal[si % len(pal)], width=2),
                            ))
                        fig_src.update_layout(template="plotly_dark", height=300,
                                              xaxis_title="Frequency (Hz)", yaxis_title="Norm. basis PSD",
                                              legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0.5, xanchor="center"))
                        st.plotly_chart(fig_src, width='stretch', key=f"chart_nmf_spec_{axis_str}")
                        fig_act = go.Figure()
                        for si, s in enumerate(sources):
                            fig_act.add_trace(go.Scatter(
                                x=_thr_bins * 100.0, y=s.activation / (s.activation.max() + 1e-12),
                                name=s.label, line=dict(color=pal[si % len(pal)], width=2),
                            ))
                        fig_act.update_layout(template="plotly_dark", height=260,
                                              xaxis_title="Throttle (%)", yaxis_title="Norm. activation",
                                              showlegend=False)
                        st.plotly_chart(fig_act, width='stretch', key=f"chart_nmf_act_{axis_str}")
                    else:
                        st.info("Not enough spectral structure to factorise.")
                else:
                    st.info("Insufficient data.")

            elif view == "Order Domain":
                if _erpm.size:
                    os_r = _cached_order_track(_gy, _erpm, float(_fs), 14)
                    st.caption(f"Angular-domain resampling (mean motor freq ≈ {os_r.mean_motor_hz:.0f} Hz). Motor harmonics become stationary orders regardless of throttle.")
                    fig_ord = go.Figure()
                    fig_ord.add_trace(go.Scatter(x=os_r.orders, y=os_r.amplitude, line=dict(color="#00bcd4", width=2)))
                    for k in os_r.order_rms:
                        fig_ord.add_vline(x=k, line_dash="dot", line_color="#888",
                                          annotation_text=f"{k}x", annotation_position="top")
                    fig_ord.update_layout(template="plotly_dark", height=320,
                                          xaxis_title="Motor order (x fundamental)", yaxis_title="Gyro amplitude")
                    st.plotly_chart(fig_ord, width='stretch', key=f"chart_order_{axis_str}")
                    if os_r.order_rms:
                        st.dataframe(pd.DataFrame([
                            {"Order": f"{k}x", "Freq (Hz)": f"{k * os_r.mean_motor_hz:.0f}", "RMS": f"{v:.3f}"}
                            for k, v in sorted(os_r.order_rms.items())
                        ]), width='stretch', hide_index=True)
                else:
                    st.info("No eRPM / motor-RPM telemetry in this log — order tracking needs bidirectional DSHOT.")

            elif view == "Peak Fit":
                st.caption("`find_peaks` + Lorentzian fit on the median-Welch PSD, with a 90% bootstrap confidence band.")
                mm_hz = 0.0
                if _erpm.size:
                    mm_hz = _cached_order_track(_gy, _erpm, float(_fs), 14).mean_motor_hz
                f_w, p_w = _cached_robust_welch(_gy, float(_fs))
                pk_list = _cached_peaks(f_w, p_w, float(_fs), 6.0, mm_hz)
                show_ci = st.checkbox("Bootstrap 90% CI band (slower)", value=False, key=f"pk_ci_{axis_str}")
                fig_pk = go.Figure()
                if show_ci:
                    fb, med, lo, hi = _cached_bootstrap_psd(_gy, float(_fs), 120)
                    fig_pk.add_trace(go.Scatter(x=np.concatenate([fb, fb[::-1]]),
                                                y=np.concatenate([hi, lo[::-1]]),
                                                fill="toself", fillcolor="rgba(0,188,212,0.15)",
                                                line=dict(width=0), name="90% CI", hoverinfo="skip"))
                    fig_pk.add_trace(go.Scatter(x=fb, y=med, line=dict(color="#00bcd4", width=1.5), name="median PSD"))
                else:
                    fig_pk.add_trace(go.Scatter(x=f_w, y=10 * np.log10(p_w + 1e-12),
                                                line=dict(color="#00bcd4", width=1.5), name="PSD"))
                for pk in pk_list:
                    fig_pk.add_vline(x=pk.f0, line_dash="dot", line_color="#ff9800")
                fig_pk.update_layout(template="plotly_dark", height=330, xaxis_title="Frequency (Hz)",
                                     yaxis_title="PSD (dB)", xaxis_range=[0, min(600, _fs / 2)])
                st.plotly_chart(fig_pk, width='stretch', key=f"chart_peakfit_{axis_str}")
                if pk_list:
                    st.dataframe(pd.DataFrame([{
                        "f0 (Hz)": f"{p.f0:.0f}", "Q": f"{p.q:.1f}", "FWHM (Hz)": f"{p.fwhm:.0f}",
                        "Level (dB)": f"{p.power_db:.1f}", "Prominence (dB)": f"{p.prominence_db:.1f}",
                        "Classification": p.classification, "Fit": "ok" if p.fit_ok else "coarse",
                    } for p in pk_list]), width='stretch', hide_index=True)
                else:
                    st.info("No peaks above the 6 dB prominence floor.")

# ----------------- TAB 3: Step Response & Tuning -> "Log Analysis" sub-tab -----------------
@st.fragment
def _render_log_analysis():
    for axis, axtab in _axis_subtabs():
        axis_str = axis.value
        axis_title = axis_str.capitalize()

        with axtab:
            col_step_left, col_step_right = st.columns([2, 1])

            comparison_metrics = []

            with col_step_left:
                fig_step = go.Figure()

                colors = ["#4caf50", "#2196f3", "#ff9800", "#e91e63", "#9c27b0"]
                for idx, log_name in enumerate(selected_log_names):
                    log_data = st.session_state["loaded_logs"][log_name]

                    step_resp, t_resp_ms, metrics, _fs = compute_log_step_response(
                        log_data, axis_str, _snr()
                    )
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
                want_ci = st.checkbox(
                    "90% confidence intervals (bootstrap)", value=False,
                    key=f"step_ci_{axis_str}",
                    help="Circular block bootstrap of the setpoint/gyro pair — shows how "
                         "much of each number is real vs. estimation noise.",
                )
                rows = []
                rise_threshold_warn = 250.0 if (st.session_state.current_firmware == "INAV" and sim_inav_fixed_wing) else 30.0
                for log_name, metrics in comparison_metrics:
                    rise_str = f"{metrics.rise_time_ms:.2f} ms" if metrics.rise_time_ms else "N/A"
                    if metrics.rise_time_ms and metrics.rise_time_ms > rise_threshold_warn:
                        rise_str += " ⚠️ (Slow)"
                    row = {
                        "Log": log_name,
                        "Overshoot": f"{metrics.overshoot_pct:.1f}%",
                        "Rise Time": rise_str,
                        "Settling Time": f"{metrics.settling_time_ms:.2f} ms" if metrics.settling_time_ms else "N/A",
                    }
                    if want_ci:
                        ld = st.session_state["loaded_logs"][log_name]
                        ci = _cached_step_metric_ci(
                            ld[f"setpoint_{axis_str}"], ld[f"gyro_{axis_str}"],
                            ld["microseconds"], float(_snr()),
                        )
                        row["Overshoot"] = f"{ci['os'][0]:.1f}%  [{ci['os'][1]:.1f}, {ci['os'][2]:.1f}]"
                        if ci["rise"][0] == ci["rise"][0]:  # not nan
                            row["Rise Time"] = f"{ci['rise'][0]:.1f} ms  [{ci['rise'][1]:.1f}, {ci['rise'][2]:.1f}]"
                    rows.append(row)
                st.table(pd.DataFrame(rows))
                
            st.markdown("---")
            st.subheader("PID Configurations & Gain Ratios Report")
            
            rows_pid = []
            for log_name in selected_log_names:
                pids = parse_axis_pids(log_raw_properties(log_name), axis_str)
                p_val, i_val, d_val, ff_val = pids["P"], pids["I"], pids["D"], pids["FF"]

                pi_ratio = p_val / i_val if i_val != 0 else 0.0
                pd_ratio = p_val / d_val if d_val != 0 else 0.0
                id_ratio = i_val / d_val if d_val != 0 else 0.0

                rows_pid.append({
                    "Log Name": log_name,
                    "P-Gain": p_val,
                    "I-Gain": i_val,
                    "D-Gain": d_val,
                    "FF-Gain": ff_val,
                    "P:I Ratio": f"{pi_ratio:.2f}",
                    "P:D Ratio": f"{pd_ratio:.2f}",
                    "I:D Ratio": f"{id_ratio:.2f}"
                })
                
            st.table(pd.DataFrame(rows_pid))

            # SmartTune Automated Diagnostic Engine per loaded flight log
            st.markdown("---")
            st.subheader(f"🤖 SmartTune Automated Diagnostics ({axis_title} Axis)")
            for log_name, metrics in comparison_metrics:
                active_pids = parse_axis_pids(log_raw_properties(log_name), axis_str)

                recs = generate_smart_tuning_report(
                    metrics=metrics,
                    current_pids=active_pids,
                    firmware=st.session_state.current_firmware,
                    platform=st.session_state.current_platform
                )

                st.markdown(f"#### 📄 Flight Log: `{log_name}`")
                render_smart_tune_report(recs)

# ----------------- TAB 4: Filter Tuning -----------------
def _lpf_ba(kind, fc, fs, bf_accurate):
    """(b, a) tuple list for one LPF stage. PT2 => two PT1 stages; with
    ``bf_accurate`` each PT1 stage uses Betaflight's corrected cutoff."""
    if fc <= 0 or fc >= fs / 2:
        return []
    if kind == "Biquad":
        return [get_biquad_lpf_coefficients(fc, fs)]
    order = 2 if kind == "PT2" else 1
    if bf_accurate:
        k = bf_ptn_gain(fc, fs, order)
        return [(np.array([k, 0.0]), np.array([1.0, -(1.0 - k)]))] * order
    return [get_pt1_coefficients(fc, fs)] * order


def _norm_ftype(s):
    s = str(s).upper()
    return "PT2" if "PT2" in s else ("Biquad" if ("BIQUAD" in s or "BQ" in s) else "PT1")


@st.fragment
def _render_filter_tuning():
    st.caption(
        "Advise → design → response → diagnostics → validate, one axis at a time. "
        "The gyro-filter reference shown in the Spectral tab follows the LPF1/LPF2 set here."
    )
    bf_accurate = st.toggle(
        "Betaflight-accurate filter model",
        value=False, key="filter_bf_accurate",
        help="Betaflight PT2/PT3 cutoff-correction math so the cascade -3 dB point stays "
             "at the set cutoff. Makes the latency / attenuation numbers accurate.",
    )
    freqs_full = np.linspace(1.0, 1000.0, 1000)

    for axis, axtab in _axis_subtabs():
        axis_str = axis.value
        with axtab:
            props = log_raw_properties(first_log_name)
            log = st.session_state["loaded_logs"][first_log_name]
            gy = np.asarray(log[f"gyro_{axis_str}"], dtype=float)
            sp = np.asarray(log[f"setpoint_{axis_str}"], dtype=float)
            thr = np.asarray(log.get("throttle", np.zeros_like(gy)), dtype=float)
            erpm = _log_erpm(log)
            fw = "INAV" if is_inav else "BETAFLIGHT"

            # --- header-parsed initial values (union of the old two filter tabs) ---
            h_lpf1_type = header_lookup(props, ["gyro_lpf1_type", "gyro_lowpass_type", f"gyro_{axis_str}_lpf1_type"], "PT1", as_str=True)
            h_lpf1_hz = header_lookup(props, ["gyro_lpf1_static_hz", "gyro_lowpass_hz", "gyro_lpf1_min_hz", f"gyro_{axis_str}_lowpass_hz"], 150.0)
            h_lpf1_min = header_lookup(props, ["gyro_lpf1_min_hz", f"gyro_{axis_str}_lpf1_min_hz"], h_lpf1_hz)
            h_lpf1_max = header_lookup(props, ["gyro_lpf1_max_hz", f"gyro_{axis_str}_lpf1_max_hz"], max(h_lpf1_hz * 2.0, 500.0))
            h_lpf1_expo = header_lookup(props, ["gyro_lpf1_expo", "gyro_dyn_lpf1_curve_expo"], 5.0)
            h_lpf1_dyn = h_lpf1_max > h_lpf1_min + 1.0
            h_lpf2_type = header_lookup(props, ["gyro_lpf2_type", "gyro_lowpass2_type", f"gyro_{axis_str}_lpf2_type"], "BIQUAD", as_str=True)
            h_lpf2_hz = header_lookup(props, ["gyro_lpf2_static_hz", "gyro_lowpass2_hz", f"gyro_{axis_str}_lowpass2_hz"], 250.0)
            h_dyn_q = header_lookup(props, ["dyn_notch_q", "gyro_dyn_notch_q"], 150.0)
            h_dyn_f = header_lookup(props, ["dyn_notch_min_hz", "gyro_dyn_notch_min_hz"], 200.0)
            h_snotch_hz = header_lookup(props, [f"gyro_{axis_str}_notch_hz", "gyro_soft_notch_hz"], 0.0)
            h_snotch_bw = header_lookup(props, ["gyro_soft_notch_cutoff", f"gyro_{axis_str}_notch_cutoff"], 40.0)
            rpm_harmonics = int(header_lookup(props, ["gyro_rpm_notch_harmonics", "dshot_rpm_telemetry"], 0.0) or 0)

            # --- measured noise + peaks (shared: advisor, F_osc default, diagnostics) ---
            f_noise, psd_noise = _cached_robust_welch(gy, float(fs_baseline))
            mm_hz = _cached_order_track(gy, erpm, float(fs_baseline), 14).mean_motor_hz if erpm.size else 0.0
            peaks = _cached_peaks(f_noise, psd_noise, float(fs_baseline), 6.0, mm_hz)
            if peaks:
                _top = max(peaks, key=lambda p: p.prominence_db)
                fosc_default = float(np.clip(round(_top.f0 / 5.0) * 5.0, 20.0, 500.0))
                fosc_note = (f"F_osc default **{fosc_default:.0f} Hz** = measured {axis_str} resonance "
                             f"(fit {_top.f0:.0f} Hz, Q≈{_top.q:.0f}). Drag to override.")
            else:
                fosc_default, fosc_note = 230.0, "No clear resonance above the 6 dB floor — F_osc default 230 Hz."

            # --- seed all ft_* widget keys once per (axis, log) ---
            _fseed = f"ft_seed_{axis_str}"
            if st.session_state.get(_fseed) != first_log_name:
                st.session_state[_fseed] = first_log_name
                st.session_state[f"ft_lpf1_type_{axis_str}"] = _norm_ftype(h_lpf1_type)
                st.session_state[f"ft_lpf1_dyn_{axis_str}"] = bool(h_lpf1_dyn)
                st.session_state[f"ft_lpf1_cut_{axis_str}"] = int(np.clip(h_lpf1_hz, 20, 700))
                st.session_state[f"ft_lpf1_min_{axis_str}"] = int(np.clip(h_lpf1_min, 40, 500))
                st.session_state[f"ft_lpf1_max_{axis_str}"] = int(np.clip(h_lpf1_max, 40, 700))
                st.session_state[f"ft_lpf1_expo_{axis_str}"] = float(np.clip(h_lpf1_expo, 1.0, 10.0))
                st.session_state[f"ft_lpf2_en_{axis_str}"] = True
                st.session_state[f"ft_lpf2_type_{axis_str}"] = _norm_ftype(h_lpf2_type)
                st.session_state[f"ft_lpf2_cut_{axis_str}"] = int(np.clip(h_lpf2_hz, 20, 1000))
                st.session_state[f"ft_dyn_f_{axis_str}"] = int(np.clip(h_dyn_f, 50, 600))
                st.session_state[f"ft_dyn_q_{axis_str}"] = int(np.clip(h_dyn_q, 50, 800))
                st.session_state[f"ft_snotch_en_{axis_str}"] = bool(h_snotch_hz > 0)
                st.session_state[f"ft_snotch_f_{axis_str}"] = int(np.clip(h_snotch_hz if h_snotch_hz > 0 else 230.0, 50, 500))
                st.session_state[f"ft_snotch_bw_{axis_str}"] = int(np.clip(h_snotch_bw, 10, 150))
                st.session_state[f"ft_fosc_{axis_str}"] = fosc_default

            # ============ 1. ADVISOR ============
            with st.expander("🧮 Data-Driven Filter Advisor", expanded=True):
                st.caption(
                    "Fits the measured gyro noise, then searches the closed-loop noise-vs-delay "
                    "trade-off for this airframe (predicted motor-command noise, not bare filter gain)."
                )
                adv_notches = recommend_notches(peaks, float(fs_baseline))
                _bp = parse_axis_pids(props, axis_str)
                _G, _F = _cached_physical_plant(sp, gy, int(fs_baseline), fw,
                                                _bp["P"], _bp["I"], _bp["D"], _bp["FF"])
                _Glin = np.interp(freqs_full, _F, _G.real) + 1j * np.interp(freqs_full, _F, _G.imag)
                _psdlin = np.interp(freqs_full, f_noise, psd_noise)
                pareto = _cached_noise_pareto(
                    _Glin, freqs_full, _psdlin, _bp["P"], _bp["I"], _bp["D"], _bp["FF"],
                    float(fs_baseline), fw, tuple(round(p.f0, 1) for p in peaks[:3]),
                )
                a1, a2 = st.columns([1, 1])
                with a1:
                    st.markdown("**Detected resonances (Lorentzian fit)**")
                    if peaks:
                        st.dataframe(pd.DataFrame([{
                            "f0 (Hz)": f"{p.f0:.0f}", "Q": f"{p.q:.1f}", "BW (Hz)": f"{p.fwhm:.0f}",
                            "Prom (dB)": f"{p.prominence_db:.1f}", "Type": p.classification,
                        } for p in peaks]), width='stretch', hide_index=True)
                    else:
                        st.info("No narrowband resonances above the 6 dB prominence floor.")
                    if adv_notches:
                        st.markdown("**Recommended static notches**")
                        st.dataframe(pd.DataFrame([{
                            "Center (Hz)": f"{r.center_hz:.0f}", "Q": f"{r.q:.1f}",
                            "BW (Hz)": f"{r.bandwidth_hz:.0f}", "Rationale": r.reason,
                        } for r in adv_notches]), width='stretch', hide_index=True)
                with a2:
                    adv_budget = st.slider("Delay budget @ crossover (ms)", 0.5, 4.0, 1.5, 0.1,
                                           key=f"ft_adv_budget_{axis_str}")
                    adv_rec = recommend_from_pareto(pareto, delay_budget_ms=adv_budget)
                    _fp = go.Figure()
                    _poff = [p for p in pareto if not p.on_front]
                    _fp.add_trace(go.Scatter(x=[p.delay_ms for p in _poff], y=[p.noise_rms for p in _poff],
                                             mode="markers", name="candidates", marker=dict(color="#555", size=6)))
                    _pfr = sorted((p for p in pareto if p.on_front), key=lambda p: p.delay_ms)
                    _fp.add_trace(go.Scatter(x=[p.delay_ms for p in _pfr], y=[p.noise_rms for p in _pfr],
                                             mode="lines+markers", name="Pareto front", line=dict(color="#00e676", width=2)))
                    if adv_rec is not None:
                        _fp.add_trace(go.Scatter(x=[adv_rec.delay_ms], y=[adv_rec.noise_rms], mode="markers",
                                                 name="recommended", marker=dict(color="#ff9800", size=15, symbol="star")))
                    _fp.update_layout(template="plotly_dark", height=320,
                                      xaxis_title="Added group delay @ crossover (ms)",
                                      yaxis_title="Predicted motor-command noise (RMS)",
                                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
                    st.plotly_chart(_fp, width='stretch', key=f"chart_ft_pareto_{axis_str}")

                if adv_rec is not None:
                    _m = f"**Recommended gyro stack:** LPF1 ≈ `{adv_rec.lpf1_hz:.0f} Hz`"
                    _m += f", LPF2 ≈ `{adv_rec.lpf2_hz:.0f} Hz`" if adv_rec.lpf2_hz > 0 else ", LPF2 `off`"
                    _m += f"  → +{adv_rec.delay_ms:.2f} ms at crossover"
                    if adv_notches:
                        _m += "; notch(es): " + ", ".join(f"{r.center_hz:.0f} Hz (Q{r.q:.0f})" for r in adv_notches)
                    st.info(_m)
                    if st.button(f"✅ Apply recommendation to the {axis_str.capitalize()} design below",
                                 key=f"ft_apply_rec_{axis_str}", width='stretch'):
                        st.session_state[f"ft_lpf1_dyn_{axis_str}"] = False
                        st.session_state[f"ft_lpf1_type_{axis_str}"] = "PT1"
                        st.session_state[f"ft_lpf1_cut_{axis_str}"] = int(np.clip(adv_rec.lpf1_hz, 20, 700))
                        st.session_state[f"ft_lpf2_en_{axis_str}"] = bool(adv_rec.lpf2_hz > 0)
                        if adv_rec.lpf2_hz > 0:
                            st.session_state[f"ft_lpf2_cut_{axis_str}"] = int(np.clip(adv_rec.lpf2_hz, 20, 1000))
                        if adv_notches:
                            _r0 = adv_notches[0]
                            st.session_state[f"ft_snotch_en_{axis_str}"] = True
                            st.session_state[f"ft_snotch_f_{axis_str}"] = int(np.clip(_r0.center_hz, 50, 500))
                            st.session_state[f"ft_snotch_bw_{axis_str}"] = int(np.clip(_r0.bandwidth_hz, 10, 150))
                        st.toast(f"Applied to the {axis_str.capitalize()} filter design below.")

            # ============ 2. DESIGN ============
            st.subheader("Filter Design")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown("**Gyro LPF1**")
                lpf1_dyn = st.toggle("Dynamic", key=f"ft_lpf1_dyn_{axis_str}",
                                     help="Throttle-tracking cutoff (Betaflight dynamic lowpass).")
                lpf1_type = st.selectbox("Type", ["PT1", "PT2", "Biquad"], key=f"ft_lpf1_type_{axis_str}")
                if lpf1_dyn:
                    lpf1_min = st.slider("Min cutoff (Hz)", 40, 500, step=10, key=f"ft_lpf1_min_{axis_str}")
                    lpf1_max = st.slider("Max cutoff (Hz)", 40, 700, step=10, key=f"ft_lpf1_max_{axis_str}")
                    lpf1_expo = st.slider("Dynamic expo", 1.0, 10.0, step=0.5, key=f"ft_lpf1_expo_{axis_str}")
                    lpf1_fc = 0.5 * (lpf1_min + lpf1_max)
                    st.caption(f"Response evaluated at the {lpf1_fc:.0f} Hz midpoint.")
                else:
                    lpf1_cut = st.slider("Cutoff (Hz)", 20, 700, step=5, key=f"ft_lpf1_cut_{axis_str}")
                    lpf1_min = lpf1_max = float(lpf1_cut)
                    lpf1_expo = 1.0
                    lpf1_fc = float(lpf1_cut)
            with c2:
                st.markdown("**Gyro LPF2**")
                lpf2_en = st.toggle("Enabled", key=f"ft_lpf2_en_{axis_str}")
                lpf2_type = st.selectbox("Type", ["PT1", "PT2", "Biquad"], key=f"ft_lpf2_type_{axis_str}")
                lpf2_cut = st.slider("Cutoff (Hz)", 20, 1000, step=10, key=f"ft_lpf2_cut_{axis_str}")
            with c3:
                st.markdown("**Dynamic Notch**")
                dyn_f = st.slider("Center (Hz)", 50, 600, step=5, key=f"ft_dyn_f_{axis_str}")
                dyn_q = st.slider("Q ×100", 50, 800, step=5, key=f"ft_dyn_q_{axis_str}")
            with c4:
                st.markdown("**Static Notch**")
                snotch_en = st.toggle("Enabled", key=f"ft_snotch_en_{axis_str}")
                snotch_f = st.slider("Center (Hz)", 50, 500, step=5, key=f"ft_snotch_f_{axis_str}")
                snotch_bw = st.slider("Bandwidth (Hz)", 10, 150, step=5, key=f"ft_snotch_bw_{axis_str}")

            f_osc = st.slider("Target frequency F_osc (Hz)", 20.0, 500.0, step=5.0,
                              key=f"ft_fosc_{axis_str}",
                              help="Frequency at which the diagnostics below are read.")
            st.caption(fosc_note)

            # --- build (b, a) cascades ---
            ba = list(_lpf_ba(lpf1_type, lpf1_fc, fs_baseline, bf_accurate))
            if lpf2_en:
                ba += _lpf_ba(lpf2_type, float(lpf2_cut), fs_baseline, bf_accurate)
            if dyn_q > 0:
                ba.append(get_notch_coefficients(dyn_f, dyn_f / max(0.1, dyn_q / 100.0), fs_baseline))
            if snotch_en and snotch_bw > 0:
                ba.append(get_notch_coefficients(snotch_f, snotch_bw, fs_baseline))
            if rpm_harmonics > 0 and mm_hz > 0:
                for _hn in range(1, min(rpm_harmonics, 3) + 1):
                    ba.append(get_notch_coefficients(mm_hz * _hn, mm_hz * _hn / 3.5, fs_baseline))

            att_db, phase_deg, delay_ms = compute_cumulative_phase_and_delay(ba, freqs_full, fs_baseline)

            ba_base = list(_lpf_ba(_norm_ftype(h_lpf1_type),
                                   0.5 * (h_lpf1_min + h_lpf1_max) if h_lpf1_dyn else h_lpf1_hz,
                                   fs_baseline, bf_accurate))
            ba_base += _lpf_ba(_norm_ftype(h_lpf2_type), h_lpf2_hz, fs_baseline, bf_accurate)
            if h_dyn_q > 0:
                ba_base.append(get_notch_coefficients(h_dyn_f, h_dyn_f / max(0.1, h_dyn_q / 100.0), fs_baseline))
            if h_snotch_hz > 0:
                ba_base.append(get_notch_coefficients(h_snotch_hz, h_snotch_bw, fs_baseline))
            att_base, _pb, _db = compute_cumulative_phase_and_delay(ba_base, freqs_full, fs_baseline)

            d_fosc = float(np.interp(f_osc, freqs_full, delay_ms))
            a_fosc = float(np.interp(f_osc, freqs_full, att_db))
            p_fosc = float(np.interp(f_osc, freqs_full, phase_deg))

            # ============ 3. RESPONSE ============
            st.subheader(f"Filter Response  ·  F_osc {f_osc:.0f} Hz → {a_fosc:.1f} dB, {d_fosc:.2f} ms, {p_fosc:.0f}°")
            fig = go.Figure()
            _fmax = min(1000.0, fs_baseline / 2.0)
            fig.add_shape(type="rect", x0=200, x1=min(500.0, _fmax), y0=-10, y1=0,
                          fillcolor="rgba(255,0,0,0.10)", line=dict(width=0), yref="y1")
            fig.add_annotation(x=min(350.0, _fmax * 0.7), y=-5, text="HF noise risk zone",
                               showarrow=False, font=dict(color="#ff5252", size=10), yref="y1")
            fig.add_trace(go.Scatter(x=freqs_full, y=att_base, name="Log baseline (dB)", yaxis="y1",
                                     line=dict(color="#2196f3", width=1.5, dash="dash")))
            fig.add_trace(go.Scatter(x=freqs_full, y=att_db, name="Attenuation (dB)", yaxis="y1",
                                     line=dict(color="#ff9800", width=3)))
            fig.add_trace(go.Scatter(x=freqs_full, y=delay_ms, name="Group delay (ms)", yaxis="y2",
                                     line=dict(color="#00e676", width=2.5, dash="dot")))
            fig.add_vline(x=f_osc, line_width=2, line_dash="dot", line_color="#00bcd4",
                          annotation_text=f"F_osc {f_osc:.0f}Hz", annotation_position="top left")
            fig.update_layout(
                template="plotly_dark", height=440,
                xaxis=dict(title="Frequency (Hz)", range=[1, _fmax]),
                yaxis=dict(title=dict(text="Attenuation (dB)", font=dict(color="#ff9800")),
                           range=[-60, 3], tickfont=dict(color="#ff9800")),
                yaxis2=dict(title=dict(text="Group delay (ms)", font=dict(color="#00e676")),
                            range=[0, max(8.0, float(np.max(delay_ms)) * 1.2)],
                            tickfont=dict(color="#00e676"), overlaying="y", side="right"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig, width='stretch', key=f"chart_ft_response_{axis_str}")

            # ============ 4. DIAGNOSTICS ============
            dcol1, dcol2 = st.columns([1, 1])
            with dcol1:
                st.markdown("**Gyro latency @ F_osc**")
                if d_fosc < 1.5:
                    st.success(f"🟢 Ultra-responsive ({d_fosc:.2f} ms) — suits stiff frames.")
                elif d_fosc <= 2.5:
                    st.warning(f"🟡 Standard ({d_fosc:.2f} ms) — balanced noise / delay.")
                else:
                    st.error(f"🔴 High latency ({d_fosc:.2f} ms) — reduced phase margin, propwash / heat risk.")

                st.markdown("**Rejection at the measured noise peak**")
                _nm = f_noise >= 100.0
                if np.any(_nm):
                    _pkf = float(f_noise[_nm][np.argmax(psd_noise[_nm])])
                    _apk = float(np.interp(_pkf, freqs_full, att_db))
                    (st.warning if _apk > -10.0 else st.info)(
                        f"{'⚠️' if _apk > -10.0 else '✅'} {_pkf:.0f} Hz peak attenuated **{_apk:.1f} dB** "
                        f"({'short of' if _apk > -10.0 else 'meets'} the -10 dB target)."
                    )
            with dcol2:
                st.markdown(f"**PT1 vs Biquad @ {f_osc:.0f} Hz**  (LPF2 cutoff {lpf2_cut:.0f} Hz)")
                _rows = []
                for _lbl, _cba in (("PT1", _lpf_ba("PT1", float(lpf2_cut), fs_baseline, bf_accurate)),
                                   ("Biquad", _lpf_ba("Biquad", float(lpf2_cut), fs_baseline, bf_accurate))):
                    _ca, _cp, _cd = compute_cumulative_phase_and_delay(_cba, freqs_full, fs_baseline)
                    _rows.append({
                        "Filter": _lbl,
                        "Attenuation": f"{np.interp(f_osc, freqs_full, _ca):.1f} dB",
                        "Phase": f"{np.interp(f_osc, freqs_full, _cp):.0f}°",
                        "Group delay": f"{np.interp(f_osc, freqs_full, _cd):.2f} ms",
                    })
                st.table(pd.DataFrame(_rows))
                st.caption(
                    f"Full stack @ {f_osc:.0f} Hz: **{a_fosc:.1f} dB** · **{d_fosc:.2f} ms** · **{p_fosc:.0f}°**."
                    + ("  ·  Betaflight-accurate model." if bf_accurate else "")
                )

            # ============ 5. VALIDATE ============
            with st.expander("🔬 Validate on the recorded signal", expanded=False):
                st.caption(
                    "Applies the stack to the recorded gyro (dynamic LPF1 sample-by-sample) and shows "
                    "the real before/after PSD. PT2 LPF1 is approximated as PT1 in this preview."
                )
                if st.button(f"Apply to the recorded {axis_str} gyro", key=f"ft_validate_{axis_str}", width='stretch'):
                    _filt = run_offline_filter_sandbox(
                        raw_gyro_signal=gy, throttle_signal=thr, fs=fs_baseline,
                        gyro_lpf1_enabled=True, gyro_lpf1_min=lpf1_min, gyro_lpf1_max=lpf1_max,
                        gyro_lpf1_expo=lpf1_expo,
                        gyro_lpf1_type="Biquad" if lpf1_type == "Biquad" else "PT1",
                        gyro_lpf2_enabled=lpf2_en, gyro_lpf2_static=float(lpf2_cut),
                        gyro_lpf2_type="Biquad" if lpf2_type == "Biquad" else "PT1",
                        rpm_enabled=False, rpm_q=100.0,
                        static_notch_enabled=snotch_en, static_notch_freq=snotch_f, static_notch_bw=snotch_bw,
                    )
                    _fr, _pr = _cached_welch(gy, fs_baseline, min(len(gy), 2048))
                    _ff, _pf = _cached_welch(np.ascontiguousarray(_filt), fs_baseline, min(len(_filt), 2048))
                    _ft = go.Figure()
                    _ft.add_trace(go.Scatter(x=_fr, y=10 * np.log10(_pr + 1e-12), name="Raw gyro",
                                             line=dict(color="#ff5252", width=2, dash="dot")))
                    _ft.add_trace(go.Scatter(x=_ff, y=10 * np.log10(_pf + 1e-12), name="Filtered",
                                             line=dict(color="#00e676", width=2.5)))
                    _ft.update_layout(template="plotly_dark", height=380,
                                      xaxis=dict(title="Frequency (Hz)", range=[10, min(500, fs_baseline / 2)]),
                                      yaxis=dict(title="PSD (dB/Hz)"),
                                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
                    st.plotly_chart(_ft, width='stretch', key=f"chart_ft_validate_{axis_str}")
                    _rms0 = float(np.sqrt(np.mean((gy - np.mean(gy)) ** 2)))
                    _rms1 = float(np.sqrt(np.mean((_filt - np.mean(_filt)) ** 2)))
                    st.caption(f"Broadband RMS: `{_rms0:.1f}` → `{_rms1:.1f}` deg/s "
                               f"({100.0 * (1 - _rms1 / max(_rms0, 1e-6)):.0f}% reduction).")


# ----------------- TAB 3: Step Response & Tuning -> "Simulator" sub-tab -----------------
@st.fragment
def _render_simulator():
    st.subheader("Virtual Tuning Simulator & Digital Twin Engine")
    st.caption("Interactive closed-loop PID tuning sandbox with multi-log step response comparison, PID diffs, and algorithmic suggestions.")

    col_tuner_top1, col_tuner_top2 = st.columns([1, 2])
    with col_tuner_top1:
        tuner_options = ["Yaw"] if is_ground_or_water else ["Roll", "Pitch", "Yaw"]
        sim_axis = st.selectbox("Tuning Axis", tuner_options, index=0, key="sim_tuning_axis")
        axis_key = sim_axis.lower()

    # 1. Multi-Log PID Settings and Recommendations Header
    first_log_data = st.session_state["loaded_logs"][first_log_name]

    # Parse PIDs across all selected logs
    log_pids_map = {
        l_name: parse_axis_pids(log_raw_properties(l_name), axis_key)
        for l_name in selected_log_names
    }

    base_pids = log_pids_map[first_log_name]
    base_p = base_pids["P"]
    base_i = base_pids["I"]
    base_d = base_pids["D"]
    base_ff = base_pids["FF"]

    # Compute baseline step response to assess real overshoot & rise time
    step_base, t_base_ms, base_metrics, fs_base = compute_log_step_response(
        first_log_data, axis_key, _snr()
    )

    # Dynamic Suggestion Engine based on measured control loop performance:
    # If overshoot > 15%, increase D-term damping or scale down P
    # If rise time is slow and overshoot < 5%, recommend slightly higher P
    rec_p = base_p
    rec_d = base_d
    if base_metrics.overshoot_pct > 20.0:
        # High overshoot: Damping deficit
        rec_d = min(100.0, base_d * 1.25)
        rec_p = max(20.0, base_p * 0.90)
    elif base_metrics.overshoot_pct > 10.0:
        rec_d = min(90.0, base_d * 1.12)
        rec_p = max(25.0, base_p * 0.95)
    elif base_metrics.overshoot_pct < 3.0 and base_metrics.rise_time_ms and base_metrics.rise_time_ms > 25.0:
        # Over-damped or sluggish: boost P for snappier tracking
        rec_p = min(120.0, base_p * 1.15)
        rec_d = base_d * 1.05

    # Pass through safety report cap
    tuning_rep = generate_tuning_report(
        PIDAxis(axis_key),
        base_p, base_d, rec_d
    )
    rec_p = float(np.round(tuning_rep.suggested_p, 1))
    rec_d = float(np.round(tuning_rep.suggested_d, 1))
    rec_i = float(np.round(base_i * (rec_p / base_p) if base_p > 0 else base_i, 1))
    # 2. Current PIDs vs Recommended PIDs Cards
    st.markdown("### 📊 Active PIDs & Recommendations")
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    with col_p1:
        st.metric(
            f"Current {sim_axis} P-Gain",
            f"{base_p:.1f}",
            delta=f"Rec: {rec_p:.1f}"
        )
    with col_p2:
        st.metric(
            f"Current {sim_axis} I-Gain",
            f"{base_i:.1f}",
            delta=f"Rec: {rec_i:.1f}"
        )
    with col_p3:
        st.metric(
            f"Current {sim_axis} D-Gain",
            f"{base_d:.1f}",
            delta=f"Rec: {rec_d:.1f}" if not (sim_inav_fixed_wing and st.session_state.current_firmware == "INAV") else "Locked 0 (PIFF)"
        )
    with col_p4:
        if st.session_state.current_firmware == "INAV":
            st.metric(f"Current {sim_axis} FF-Gain", f"{base_ff:.1f}", delta="Feedforward")
        else:
            p_to_d = base_p / base_d if base_d > 0 else 0.0
            st.metric("Current P:D Ratio", f"{p_to_d:.2f}", delta="Target: 1.05 - 1.25")

    # If multiple logs are selected, show comparative PID Diffs Table
    if len(selected_log_names) > 1:
        st.markdown("#### 🔍 Multi-Log Configuration & Response Differences")
        diff_rows = []
        for l_name in selected_log_names:
            p_info = log_pids_map[l_name]
            l_data = st.session_state["loaded_logs"][l_name]
            l_step, l_t_ms, l_metrics, _l_fs = compute_log_step_response(
                l_data, axis_key, _snr()
            )

            p_val = p_info["P"]
            i_val = p_info["I"]
            d_val = p_info["D"]
            ff_val = p_info["FF"]
            
            diff_rows.append({
                "Log Name": l_name,
                "P-Gain": f"{p_val:.1f} (Δ {p_val - base_p:+.1f})",
                "I-Gain": f"{i_val:.1f} (Δ {i_val - base_i:+.1f})",
                "D-Gain": f"{d_val:.1f} (Δ {d_val - base_d:+.1f})",
                "FF-Gain": f"{ff_val:.1f} (Δ {ff_val - base_ff:+.1f})",
                "Overshoot": f"{l_metrics.overshoot_pct:.1f}%",
                "Rise Time": f"{l_metrics.rise_time_ms:.2f} ms" if l_metrics.rise_time_ms else "N/A",
                "Settling Time": f"{l_metrics.settling_time_ms:.2f} ms" if l_metrics.settling_time_ms else "N/A"
            })
        st.dataframe(pd.DataFrame(diff_rows), width='stretch')

    # 3. Interactive Virtual Tuning Simulator Controls & Swarm Auto-Tuner
    st.markdown("---")
    with st.expander("🤖 Swarm-Based PID Auto-Tuner (Mealpy Global Optimizer)", expanded=True):
        st.markdown(f"**Aircraft Class Constrained Space:** `{selected_class}` | **Enforced P:D Ratio:** `{CLASS_PROFILES[selected_class]['pd_ratio']}`")
        col_opt_alg, col_opt_pop, col_opt_epoch, col_opt_btn = st.columns([2, 1, 1, 1.5])
        with col_opt_alg:
            opt_algorithm = st.selectbox(
                "Optimization Algorithm",
                options=[
                    "Whale Optimization Algorithm (WOA)",
                    "Grey Wolf Optimizer (GWO)",
                    "Particle Swarm Optimization (PSO)",
                    "Simulated Annealing (SA)"
                ],
                index=0,
                key=f"swarm_alg_{axis_key}"
            )
        with col_opt_pop:
            opt_pop = st.number_input("Swarm Size", min_value=10, max_value=60, value=25, step=5, key=f"swarm_pop_{axis_key}")
        with col_opt_epoch:
            opt_epochs = st.number_input("Epochs", min_value=5, max_value=50, value=20, step=5, key=f"swarm_epoch_{axis_key}")
        with col_opt_btn:
            st.write("")
            st.write("")
            run_swarm_btn = st.button("🚀 Run Swarm Optimization", key=f"run_swarm_btn_{axis_key}", width='stretch')

        # Session state key for storing optimizer proposal
        prop_key = f"proposed_swarm_pids_{axis_key}"
        if prop_key not in st.session_state:
            st.session_state[prop_key] = None

        if run_swarm_btn:
            with st.spinner(f"Running {opt_algorithm} over {selected_class} flight envelope..."):
                from aerotune.core.optimizer import run_pid_swarm_optimization
                # Extract physical plant
                diff_t_opt = np.diff(first_log_data["microseconds"])
                fs_opt = int(calculate_fs(np.median(diff_t_opt)))
                G_plant_opt, freqs_opt = extract_physical_plant(
                    setpoint=first_log_data[f"setpoint_{axis_key}"],
                    gyro=first_log_data[f"gyro_{axis_key}"],
                    current_pids=base_pids,
                    fs=fs_opt,
                    firmware="INAV" if is_inav else "BETAFLIGHT"
                )
                
                opt_res = run_pid_swarm_optimization(
                    g_plant=G_plant_opt,
                    freqs=freqs_opt,
                    selected_class=selected_class,
                    algorithm_name=opt_algorithm,
                    epoch=int(opt_epochs),
                    pop_size=int(opt_pop),
                    fs=float(fs_opt)
                )
                st.session_state[prop_key] = opt_res

        # If a proposal exists, display Propose & Confirm interface
        if st.session_state[prop_key] is not None:
            prop = st.session_state[prop_key]
            st.success(f"✨ **Optimal {axis_key.capitalize()} Gains Discovered by {prop['algorithm']}!** (Fitness / ITAE: `{prop['fitness']}`)")
            
            # Comparative Table: Baseline vs Proposed Swarm Tune
            prop_df = pd.DataFrame([
                {
                    "Metric / Gain": "P-Gain",
                    "Current Log": f"{base_p:.1f}",
                    "Swarm Proposed": f"{prop['P']:.1f}",
                    "Delta": f"{prop['P'] - base_p:+.1f}"
                },
                {
                    "Metric / Gain": "I-Gain",
                    "Current Log": f"{base_i:.1f}",
                    "Swarm Proposed": f"{prop['I']:.1f}",
                    "Delta": f"{prop['I'] - base_i:+.1f}"
                },
                {
                    "Metric / Gain": "D-Gain",
                    "Current Log": f"{base_d:.1f}",
                    "Swarm Proposed": f"{prop['D']:.1f}",
                    "Delta": f"{prop['D'] - base_d:+.1f}"
                },
                {
                    "Metric / Gain": "P:D Ratio",
                    "Current Log": f"{base_p / max(0.1, base_d):.2f}",
                    "Swarm Proposed": f"{prop['pd_ratio']:.2f}",
                    "Delta": f"{prop['pd_ratio'] - (base_p / max(0.1, base_d)):+.2f}"
                },
                {
                    "Metric / Gain": "P:I Ratio",
                    "Current Log": f"{base_p / max(0.1, base_i):.2f}",
                    "Swarm Proposed": f"{prop['pi_ratio']:.2f}",
                    "Delta": f"{prop['pi_ratio'] - (base_p / max(0.1, base_i)):+.2f}"
                }
            ])
            st.dataframe(prop_df, width='stretch')

            col_apply, col_discard = st.columns([1, 1])
            with col_apply:
                if st.button(f"✅ Apply Proposed PIDs to {axis_key.capitalize()} Sliders", key=f"apply_swarm_{axis_key}", width='stretch'):
                    # Write the slider widget keys directly — this handler runs before
                    # the sliders below are instantiated on this same rerun, so they
                    # pick the values up. No st.rerun(): it would reset the active tab.
                    st.session_state[f"tuner_mode_{axis_key}"] = "Direct PID Gains"
                    st.session_state[f"tuner_p_slider_{axis_key}"] = float(np.clip(prop["P"], 5.0, 150.0))
                    st.session_state[f"tuner_i_slider_{axis_key}"] = float(np.clip(prop["I"], 5.0, 150.0))
                    st.session_state[f"tuner_d_slider_{axis_key}"] = float(np.clip(prop["D"], 0.0, 120.0))
                    st.session_state[f"tuner_slider_seed_{axis_key}"] = first_log_name
                    st.session_state[prop_key] = None
                    st.toast(f"Applied swarm proposal to the {axis_key.capitalize()} sliders.")
            with col_discard:
                if st.button("❌ Dismiss Proposal", key=f"dismiss_swarm_{axis_key}", width='stretch'):
                    st.session_state[prop_key] = None

    with st.expander("🎛️ Virtual Tuning Simulator & Multiplier Studio", expanded=True):
        st.session_state.setdefault(f"tuner_mode_{axis_key}", "Direct PID Gains")
        tuner_mode = st.radio(
            "Tuning Mode",
            ["Direct PID Gains", "Simplified Firmware Multipliers (Betaflight/INAV)"],
            horizontal=True,
            key=f"tuner_mode_{axis_key}",
        )

        if tuner_mode == "Simplified Firmware Multipliers (Betaflight/INAV)":
            if is_inav:
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    sim_inav_response = st.slider("Response Multiplier (%)", 50, 200, 100, step=5, key=f"sim_inav_resp_{axis_key}", help="Scales P & FF gains")
                with col_m2:
                    if sim_inav_fixed_wing:
                        sim_inav_damping = 100
                        st.caption("Fixed-Wing (PIFF) Mode: D-gain locked to 0.")
                    else:
                        sim_inav_damping = st.slider("Damping Multiplier (%)", 50, 200, 100, step=5, key=f"sim_inav_damp_{axis_key}", help="Scales D gain")
                with col_m3:
                    sim_inav_stability = st.slider("Stability Multiplier (%)", 50, 200, 100, step=5, key=f"sim_inav_stab_{axis_key}", help="Scales I gain")
                
                sim_auto_pids = calculate_inav_gains(
                    base_p=base_p, base_i=base_i, base_d=base_d, base_ff=base_ff,
                    response=sim_inav_response, damping=sim_inav_damping, stability=sim_inav_stability
                )
                calc_p = float(sim_auto_pids["P"])
                calc_i = float(sim_auto_pids["I"])
                calc_d = 0.0 if sim_inav_fixed_wing else float(sim_auto_pids["D"])
                calc_ff = float(sim_auto_pids.get("FF", base_ff))
            else:
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    sim_bf_master = st.slider("Master Multiplier (%)", 50, 200, 100, step=5, key=f"sim_bf_master_{axis_key}")
                with col_m2:
                    sim_bf_damping = st.slider("Damping Multiplier (%)", 50, 200, 100, step=5, key=f"sim_bf_damping_{axis_key}")
                with col_m3:
                    sim_bf_tracking = st.slider("Tracking Multiplier (%)", 50, 200, 100, step=5, key=f"sim_bf_tracking_{axis_key}")
                with col_m4:
                    sim_bf_rpr = st.slider("Pitch:Roll Ratio (%)", 50, 150, 100, step=5, key=f"sim_bf_rpr_{axis_key}")

                gains_slider_calc = calculate_betaflight_gains(
                    base_p=base_p, base_i=base_i, base_d=base_d,
                    master=sim_bf_master, damping=sim_bf_damping, tracking=sim_bf_tracking, rpr=sim_bf_rpr
                )
                sim_auto_pids = gains_slider_calc.get(axis_key, {"P": base_p, "I": base_i, "D": base_d})
                calc_p = float(sim_auto_pids["P"])
                calc_i = float(sim_auto_pids["I"])
                calc_d = float(sim_auto_pids["D"])
                calc_ff = float(base_ff)

            slider_p = calc_p
            slider_i = calc_i
            slider_d = calc_d
            slider_ff = calc_ff
            st.info(f"**Calculated PID for {axis_key.capitalize()} Axis:** `P: {slider_p:.1f}` | `I: {slider_i:.1f}` | `D: {slider_d:.1f}` | `FF: {slider_ff:.1f}`")
        else:
            col_sl_p, col_sl_i, col_sl_d, col_sl_ff = st.columns(4)
            # Seed the slider widget state from the active log's gains. Re-seed only
            # when the selected log changes, so pilot edits and applied optimizer
            # proposals (which write these keys directly) persist in between.
            _seed_key = f"tuner_slider_seed_{axis_key}"
            if st.session_state.get(_seed_key) != first_log_name:
                st.session_state[_seed_key] = first_log_name
                st.session_state[f"tuner_p_slider_{axis_key}"] = float(np.clip(base_p, 5.0, 150.0))
                st.session_state[f"tuner_i_slider_{axis_key}"] = float(np.clip(base_i, 5.0, 150.0))
                st.session_state[f"tuner_d_slider_{axis_key}"] = float(np.clip(base_d, 0.0, 120.0))
                st.session_state[f"tuner_ff_slider_{axis_key}"] = float(np.clip(base_ff, 0.0, 250.0))

            with col_sl_p:
                slider_p = st.slider("Proportional (P-Gain)", 5.0, 150.0, step=1.0, key=f"tuner_p_slider_{axis_key}")
            with col_sl_i:
                slider_i = st.slider("Integral (I-Gain)", 5.0, 150.0, step=1.0, key=f"tuner_i_slider_{axis_key}")
            with col_sl_d:
                if is_inav and sim_inav_fixed_wing:
                    slider_d = 0.0
                    st.slider("Derivative (D-Gain) [Locked]", 0.0, 1.0, value=0.0, disabled=True, key=f"tuner_d_locked_{axis_key}")
                else:
                    slider_d = st.slider("Derivative (D-Gain)", 0.0, 120.0, step=1.0, key=f"tuner_d_slider_{axis_key}")
            with col_sl_ff:
                slider_ff = st.slider("Feedforward (FF-Gain)", 0.0, 250.0, step=2.0, key=f"tuner_ff_slider_{axis_key}")

    simulated_pids = {"P": slider_p, "I": slider_i, "D": slider_d, "FF": slider_ff}
    firmware_str = "INAV" if is_inav else "BETAFLIGHT"

    # 4. Simulation Engine & Multi-Log Step Response Traces
    fs_sim = fs_base
    setpoint_sig = first_log_data[f"setpoint_{axis_key}"]
    gyro_sig = first_log_data[f"gyro_{axis_key}"]

    # Extract physical plant
    G_plant, freqs = extract_physical_plant(
        setpoint=setpoint_sig,
        gyro=gyro_sig,
        current_pids=base_pids,
        fs=fs_sim,
        firmware=firmware_str
    )

    # Baseline Wiener step response for the first log (already computed above)
    step_orig, t_orig_ms = step_base, t_base_ms
    t_orig_sec = t_orig_ms / 1000.0

    # Fit PT2 parametric model (Ideal LTI) on the baseline ground-truth curve
    if st.session_state.pt2_calibration is None:
        pt2_params = fit_pt2_model(t_orig_sec, step_orig)
        st.session_state.pt2_calibration = pt2_params
    else:
        pt2_params = st.session_state.pt2_calibration

    step_pt2 = pt2_model(t_orig_sec, *pt2_params)

    # Simulate dynamic physical step response prediction for new slider values
    pids_unchanged = (
        abs(simulated_pids["P"] - base_pids["P"]) < 0.1 and
        abs(simulated_pids["I"] - base_pids["I"]) < 0.1 and
        abs(simulated_pids["D"] - base_pids["D"]) < 0.1 and
        abs(simulated_pids["FF"] - base_pids["FF"]) < 0.1
    )

    if pids_unchanged and st.session_state.calibrated_plant is None:
        # Initial baseline: exactly overlay ground truth line
        step_pred = step_orig.copy()
    else:
        step_pred_raw = simulate_non_parametric_response(
            G_plant=G_plant,
            new_pids=simulated_pids,
            freqs=freqs,
            firmware=firmware_str,
            correction_filter=st.session_state.calibrated_plant,
            base_pids=base_pids,
            baseline_step=step_orig,
            pt2_params=pt2_params
        )
        t_sim_ms = np.linspace(0, t_orig_ms[-1] if len(t_orig_ms) > 0 else 200.0, len(step_pred_raw))
        step_pred = np.interp(t_orig_ms, t_sim_ms, step_pred_raw)

    # 5. Multi-Trace Plotly Chart with all selected logs
    st.markdown("### 📈 Step Response Simulation & Multi-Log Overlay")
    fig_sim = go.Figure()

    # Trace: Baseline Ground Truth for First Log
    fig_sim.add_trace(go.Scatter(
        x=t_orig_ms, y=step_orig,
        mode="lines",
        name=f"Ground Truth ({first_log_name})",
        line=dict(color="#2196f3", width=2.5, dash="solid")
    ))

    # If additional logs are selected, plot their step response curves as well
    extra_colors = ["#9c27b0", "#00bcd4", "#e91e63", "#cddc39"]
    for idx_extra, extra_log_name in enumerate(selected_log_names[1:]):
        extra_data = st.session_state["loaded_logs"][extra_log_name]
        extra_step, extra_t_ms, _extra_metrics, _extra_fs = compute_log_step_response(
            extra_data, axis_key, _snr()
        )
        c_idx = idx_extra % len(extra_colors)
        fig_sim.add_trace(go.Scatter(
            x=extra_t_ms, y=extra_step,
            mode="lines",
            name=f"Log: {extra_log_name}",
            line=dict(color=extra_colors[c_idx], width=2.0, dash="dashdot")
        ))

    # Trace: Live Calibrated Prediction (Twin)
    fig_sim.add_trace(go.Scatter(
        x=t_orig_ms, y=step_pred,
        mode="lines",
        name="Live Slider Prediction (Digital Twin)",
        line=dict(color="#ff9800", width=3.2, dash="dash")
    ))

    # Trace: Parametric Prediction (Ideal LTI)
    fig_sim.add_trace(go.Scatter(
        x=t_orig_ms, y=step_pt2,
        mode="lines",
        name="Parametric Prediction (Ideal LTI)",
        line=dict(color="#4caf50", width=2.0, dash="solid")
    ))

    # Trace: Run N+1 Target (if saved)
    if st.session_state.saved_target_trace is not None:
        target_y = st.session_state.saved_target_trace
        if len(target_y) != len(t_orig_ms):
            target_y = np.interp(t_orig_ms, np.linspace(t_orig_ms[0], t_orig_ms[-1], len(target_y)), target_y)
        fig_sim.add_trace(go.Scatter(
            x=t_orig_ms, y=target_y,
            mode="lines",
            name="Run N+1 Target",
            line=dict(color="#f44336", width=2.5, dash="dot")
        ))

    # Steady State Reference Line
    fig_sim.add_trace(go.Scatter(
        x=t_orig_ms, y=np.ones_like(t_orig_ms),
        mode="lines",
        name="Steady State (1.0)",
        line=dict(color="#888888", dash="dash", width=1.0)
    ))

    fig_sim.update_layout(
        template="plotly_dark",
        title=f"Step Response Simulation & Comparative Traces ({sim_axis} Axis)",
        xaxis=dict(title="Time (ms)"),
        yaxis=dict(title="Normalized Step Response"),
        height=480,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        )
    )
    st.plotly_chart(fig_sim, width='stretch', key=f"chart_virtual_tuner_{axis_key}")

    # Metrics & Diagnostic Envelope
    pred_metrics = compute_metrics(step_pred, t_orig_ms)
    rise_target_ms = 250.0 if (is_inav and sim_inav_fixed_wing) else 30.0
    envelope_label = "Aerodynamic Control Surfaces (< 250ms)" if (is_inav and sim_inav_fixed_wing) else "Multirotor Envelope (< 30ms)"

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Simulated Overshoot", f"{pred_metrics.overshoot_pct:.1f}%")
    with col_m2:
        st.metric("Simulated Rise Time", f"{pred_metrics.rise_time_ms:.2f} ms" if pred_metrics.rise_time_ms else "N/A")
    with col_m3:
        st.metric("Simulated Settling Time", f"{pred_metrics.settling_time_ms:.2f} ms" if pred_metrics.settling_time_ms else "N/A")
    with col_m4:
        st.metric("Rise Time Target", f"< {rise_target_ms:.0f} ms", help=envelope_label)

    # 6. SmartTune Automated Diagnostics Engine
    st.markdown("---")
    with st.container():
        st.markdown("### 🤖 SmartTune Automated Diagnostics")
        tuning_recommendations = generate_smart_tuning_report(
            metrics=pred_metrics,
            current_pids=simulated_pids,
            firmware=st.session_state.current_firmware,
            platform=st.session_state.current_platform
        )
        render_smart_tune_report(tuning_recommendations)

    # Interactive Action Buttons
    col_btn1, col_btn2, col_btn3 = st.columns(3)

    with col_btn1:
        if st.button("💾 Save Current Prediction as Run N+1 Target", width='stretch'):
            st.session_state.saved_target_trace = step_pred.copy()
            st.success("Saved current prediction as persistent Run N+1 Target!")
            st.rerun()

    with col_btn2:
        if st.button("🧠 Train Digital Twin (RLS Error Calibration)", width='stretch'):
            scale_p = aerotune.core.simulator.BF_P_SCALE if not is_inav else aerotune.core.simulator.INAV_P_SCALE
            scale_i = aerotune.core.simulator.BF_I_SCALE if not is_inav else aerotune.core.simulator.INAV_I_SCALE
            scale_d = aerotune.core.simulator.BF_D_SCALE if not is_inav else aerotune.core.simulator.INAV_D_SCALE
            
            C_base = (base_pids["P"] * scale_p) + \
                     (base_pids["I"] * scale_i / (1j * 2 * np.pi * freqs + 1e-6)) + \
                     (base_pids["D"] * scale_d * 1j * 2 * np.pi * freqs)
            G_pred_raw = (C_base * G_plant) / (1.0 + C_base * G_plant)
            
            U_fft = np.fft.rfft(setpoint_sig)
            Y_fft = np.fft.rfft(gyro_sig)
            G_actual = Y_fft / (U_fft + 1e-12)

            st.session_state.calibrated_plant = update_adaptive_calibration(
                G_predicted=G_pred_raw,
                G_actual=G_actual,
                prev_E=st.session_state.calibrated_plant,
                forgetting_factor=0.90
            )
            st.session_state.pt2_calibration = fit_pt2_model(t_orig_sec, step_orig)
            st.success("Digital twin trained successfully using recursive RLS adaptive calibration!")
            st.rerun()

    with col_btn3:
        if st.button("🔄 Reset Simulator Calibration & Target", width='stretch'):
            st.session_state.calibrated_plant = None
            st.session_state.pt2_calibration = None
            st.session_state.saved_target_trace = None
            st.info("Simulator session state reset.")
            st.rerun()

# ----------------- TAB 7: Advanced Diagnostics -----------------
@st.fragment
def _render_advanced():
    st.subheader("Advanced Control & Hardware Diagnostics")
    st.caption(
        "Stability margins, battery sag, propwash / TPA, RC & ESC health, and config diffs — "
        "all evaluated against the **first selected log's configured PID gains**."
    )

    # --- Shared signal context (formerly leaked from the Simulator tab) --------
    axis_opts = [a.value.capitalize() for a in active_axes]
    sim_axis = st.segmented_control(
        "Analysis axis", axis_opts, default=axis_opts[0], key="adv_axis",
    ) or axis_opts[0]
    axis_key = sim_axis.lower()

    setpoint_sig, gyro_sig, fs_sim = axis_signals(first_log_data, axis_key)
    simulated_pids = parse_axis_pids(log_raw_properties(first_log_name), axis_key)
    firmware_str = "INAV" if is_inav else "BETAFLIGHT"
    G_plant, freqs = _cached_physical_plant(
        setpoint_sig, gyro_sig, fs_sim, firmware_str,
        simulated_pids["P"], simulated_pids["I"], simulated_pids["D"], simulated_pids["FF"],
    )
    _step_orig, t_orig_ms, _m, _fs = compute_log_step_response(first_log_data, axis_key, _snr())

    scale_p = aerotune.core.simulator.BF_P_SCALE if not is_inav else aerotune.core.simulator.INAV_P_SCALE
    scale_i = aerotune.core.simulator.BF_I_SCALE if not is_inav else aerotune.core.simulator.INAV_I_SCALE
    scale_d = aerotune.core.simulator.BF_D_SCALE if not is_inav else aerotune.core.simulator.INAV_D_SCALE

    # Throttle % and D-term signal (shared by the Propwash/TPA and RC/ESC tabs)
    throttle_sig = np.array(first_log_data.get("throttle", np.zeros_like(gyro_sig)), dtype=float)
    if np.max(throttle_sig) > 1100.0:
        throttle_pct = ((throttle_sig - 1000.0) / 1000.0) * 100.0
    elif np.max(throttle_sig) > 1.5:
        throttle_pct = throttle_sig
    else:
        throttle_pct = throttle_sig * 100.0
    throttle_pct = np.clip(throttle_pct, 0.0, 100.0)

    d_col_name = f"axisD[{0 if axis_key == 'roll' else (1 if axis_key == 'pitch' else 2)}]"
    if d_col_name in first_log_data:
        d_term_sig = np.array(first_log_data[d_col_name], dtype=float)
    elif f"d_{axis_key}" in first_log_data:
        d_term_sig = np.array(first_log_data[f"d_{axis_key}"], dtype=float)
    else:
        d_term_sig = np.gradient(gyro_sig) * (simulated_pids["D"] * scale_d)

    t_bode, t_vbat, t_pw, t_rc, t_diff = st.tabs([
        "Stability (Bode)", "Battery Sag", "Propwash & TPA", "RC & ESC", "Config Diff",
    ])

    # ================= Bode Stability Margin Analyzer =================
    with t_bode:
        col_bode_chart, col_bode_metrics = st.columns([2, 1])

        bode_margins = calculate_bode_margins(
            G_plant=G_plant, freqs=freqs, current_pids=simulated_pids, fs=fs_sim,
        )

        w_bode = 2 * np.pi * freqs
        s_bode = 1j * w_bode
        C_bode = (simulated_pids["P"] * scale_p) + \
                 (simulated_pids["I"] * scale_i / (s_bode + 1e-6)) + \
                 (simulated_pids["D"] * scale_d * s_bode)
        L_bode = C_bode * G_plant

        bode_mag_db = 20.0 * np.log10(np.abs(L_bode) + 1e-12)
        bode_phase_deg = np.unwrap(np.angle(L_bode)) * (180.0 / np.pi)
        bode_phase_deg = ((bode_phase_deg + 180.0) % 360.0) - 180.0

        # Plant-estimate quality: setpoint<->gyro coherence. The plant inversion
        # (and therefore these margins) is only trustworthy where gamma^2 is high.
        frf = _cached_frf(setpoint_sig, gyro_sig, float(fs_sim))
        rel_lo, rel_hi = frf.reliable_band

        with col_bode_chart:
            from plotly.subplots import make_subplots
            fig_bode = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                subplot_titles=("Open-Loop Gain |L(f)| (dB)", "Open-Loop Phase ∠L(f) (deg)")
            )

            # Magnitude plot
            fig_bode.add_trace(
                go.Scatter(x=freqs, y=bode_mag_db, name="Magnitude (dB)", line=dict(color="#00e676", width=2.0)),
                row=1, col=1
            )
            fig_bode.add_hline(y=0.0, line_dash="dash", line_color="#888888", row=1, col=1)

            if bode_margins["crossover_hz"] is not None:
                fig_bode.add_vline(
                    x=bode_margins["crossover_hz"], line_dash="dot", line_color="#ff9800",
                    annotation_text=f"0dB Crossover: {bode_margins['crossover_hz']:.1f}Hz",
                    annotation_position="top right", row=1, col=1
                )

            # Phase plot
            fig_bode.add_trace(
                go.Scatter(x=freqs, y=bode_phase_deg, name="Phase (deg)", line=dict(color="#2196f3", width=2.0)),
                row=2, col=1
            )
            fig_bode.add_hline(y=-180.0, line_dash="dash", line_color="#f44336", row=2, col=1)

            if bode_margins["phase_crossing_hz"] is not None:
                fig_bode.add_vline(
                    x=bode_margins["phase_crossing_hz"], line_dash="dot", line_color="#f44336",
                    annotation_text=f"-180° Crossing: {bode_margins['phase_crossing_hz']:.1f}Hz",
                    annotation_position="bottom right", row=2, col=1
                )

            # Shade the frequency range where the plant estimate is unreliable
            # (setpoint<->gyro coherence below threshold).
            if rel_hi > rel_lo:
                for _row in (1, 2):
                    if rel_lo > 1.0:
                        fig_bode.add_vrect(x0=1.0, x1=rel_lo, fillcolor="rgba(244,67,54,0.10)",
                                           line_width=0, row=_row, col=1)
                    fig_bode.add_vrect(x0=rel_hi, x1=1000.0, fillcolor="rgba(244,67,54,0.10)",
                                       line_width=0, row=_row, col=1)

            fig_bode.update_xaxes(type="log", title_text="Frequency (Hz)", row=2, col=1, range=[0, 3])
            fig_bode.update_xaxes(type="log", row=1, col=1, range=[0, 3])
            fig_bode.update_yaxes(title_text="Gain (dB)", row=1, col=1)
            fig_bode.update_yaxes(title_text="Phase (°)", row=2, col=1)
            fig_bode.update_layout(template="plotly_dark", height=450, showlegend=False)
            st.plotly_chart(fig_bode, width='stretch', key=f"chart_bode_{axis_key}")
            if rel_hi > rel_lo:
                st.caption(
                    f"Shaded = low setpoint↔gyro coherence (γ² < 0.6). Plant estimate — and "
                    f"the margins — are trustworthy roughly **{rel_lo:.0f}–{rel_hi:.0f} Hz**."
                )
            else:
                st.caption("⚠️ Coherence is low across the band — little stick excitation in this log; treat the margins as indicative only.")

        with col_bode_metrics:
            st.markdown("#### 🎯 Stability Margin Card")
            pm_val = bode_margins["PM_deg"]
            gm_val = bode_margins["GM_db"]

            # Phase Margin Metric
            if pm_val is not None:
                pm_color = "🟢" if pm_val >= 45.0 else ("🟡" if pm_val >= 30.0 else "🔴")
                st.metric(
                    label=f"{pm_color} Phase Margin (PM)",
                    value=f"{pm_val:.1f}°",
                    help="Recommended: > 45° for robust damping without ringing."
                )
            else:
                st.metric(label="Phase Margin (PM)", value="N/A")

            # Gain Margin Metric
            if gm_val is not None:
                gm_color = "🟢" if gm_val >= 6.0 else ("🟡" if gm_val >= 3.0 else "🔴")
                st.metric(
                    label=f"{gm_color} Gain Margin (GM)",
                    value=f"{gm_val:.1f} dB",
                    help="Recommended: > 6.0 dB to prevent motor heat and self-excited oscillations."
                )
            else:
                st.metric(label="Gain Margin (GM)", value="N/A")

            st.markdown(f"**Gain Crossover:** `{bode_margins['crossover_hz']:.1f} Hz`")
            st.markdown(f"**Phase Crossover:** `{bode_margins['phase_crossing_hz']:.1f} Hz`")

            if pm_val is not None and pm_val < 30.0:
                st.error("⚠️ Critical Phase Margin! High risk of self-excited resonance. Reduce P-term multipliers.")
            elif pm_val is not None and pm_val < 45.0:
                st.warning("Marginal Phase Margin. Vehicle may exhibit slight overshoot or low damping.")
            else:
                st.success("Stable phase margin. Control loop satisfies classical Nyquist stability criteria.")

    with t_vbat:
        st.caption("Isolated step responses across high (>4.0V/cell), mid (3.7-4.0V/cell), and low (<3.7V/cell) battery epochs — detects thrust loss and sag-induced sluggishness.")

        col_vbat_plot, col_vbat_info = st.columns([2, 1])

        # Fetch vbat from first log
        vbat_col = "vbat" if "vbat" in first_log_data else ("vbatLatest" if "vbatLatest" in first_log_data else None)
        if vbat_col is not None and len(first_log_data[vbat_col]) > 0:
            vbat_sig = np.array(first_log_data[vbat_col], dtype=float)
            # If in millivolts or scaled, normalize to volts
            if np.max(vbat_sig) > 100.0:
                vbat_sig = vbat_sig / 100.0 if np.max(vbat_sig) < 3000.0 else vbat_sig / 1000.0

            vbat_epochs = analyze_vbat_gain_degradation(
                setpoint=setpoint_sig,
                gyro=gyro_sig,
                vbat=vbat_sig,
                fs=fs_sim
            )

            with col_vbat_plot:
                fig_vbat = go.Figure()
                colors_vbat = {
                    "high": ("#4caf50", "High Cell (> 4.0V/cell)"),
                    "mid": ("#ffeb3b", "Mid Cell (3.7V - 4.0V/cell)"),
                    "low": ("#f44336", "Low Cell (< 3.7V/cell)")
                }

                has_valid_epoch = False
                for ep_key, (c_color, ep_label) in colors_vbat.items():
                    t_ep, step_ep = vbat_epochs[ep_key]
                    if t_ep is not None and step_ep is not None:
                        has_valid_epoch = True
                        fig_vbat.add_trace(go.Scatter(
                            x=t_ep, y=step_ep,
                            mode="lines",
                            name=ep_label,
                            line=dict(color=c_color, width=2.5)
                        ))

                fig_vbat.add_trace(go.Scatter(
                    x=t_orig_ms, y=np.ones_like(t_orig_ms),
                    mode="lines", name="Steady State (1.0)",
                    line=dict(color="#888888", dash="dash", width=1.0)
                ))

                fig_vbat.update_layout(
                    template="plotly_dark",
                    title=f"Step Response Voltage Epoch Overlay ({sim_axis} Axis)",
                    xaxis=dict(title="Time (ms)"),
                    yaxis=dict(title="Normalized Step Response"),
                    height=380,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
                )
                st.plotly_chart(fig_vbat, width='stretch', key=f"chart_vbat_sag_{axis_key}")

            with col_vbat_info:
                st.markdown("#### 🔋 Battery Epoch Insights")
                max_volts = float(np.max(vbat_sig))
                min_volts = float(np.min(vbat_sig))
                cells_est = 6 if max_volts > 18.0 else 4
                st.markdown(f"- **Estimated Cell Count:** `{cells_est}S LiPo`")
                st.markdown(f"- **Max Pack Voltage:** `{max_volts:.2f} V` ({max_volts / cells_est:.2f}V/cell)")
                st.markdown(f"- **Min Pack Voltage:** `{min_volts:.2f} V` ({min_volts / cells_est:.2f}V/cell)")

                t_high, step_high = vbat_epochs.get("high", (None, None))
                t_low, step_low = vbat_epochs.get("low", (None, None))
                if t_high is not None and t_low is not None and step_high is not None and step_low is not None:
                    m_high = compute_metrics(step_high, t_high)
                    m_low = compute_metrics(step_low, t_low)
                    if m_high.rise_time_ms and m_low.rise_time_ms:
                        rise_delta = m_low.rise_time_ms - m_high.rise_time_ms
                        st.metric(
                            "Sag Rise-Time Penalty",
                            f"+{rise_delta:.1f} ms" if rise_delta > 0 else f"{rise_delta:.1f} ms",
                            delta=f"High: {m_high.rise_time_ms:.1f}ms → Low: {m_low.rise_time_ms:.1f}ms",
                            delta_color="inverse"
                        )
                        if rise_delta > 5.0:
                            st.info("💡 High voltage sag degradation detected. Enabling vbat_sag_compensation or raising TPA breakpoint can recover end-of-pack responsiveness.")
                else:
                    st.caption("Flight duration in specific voltage bands was brief (< 0.5s). Showing available epoch traces.")
        else:
            st.info("Battery voltage sensor data (`vbat`) not present or not recorded in this blackbox log.")

    with t_pw:
        st.caption("Propwash turbulence energy and an auto-detected TPA breakpoint / rate for the selected axis.")

        col_psi, col_tpa = st.columns(2)

        with col_psi:
            st.markdown("#### 🌪️ Propwash Severity Index (PSI)")
            psi_score = detect_propwash_severity_index(gyro=gyro_sig, throttle=throttle_pct, fs=fs_sim)
        
            psi_status = "🟢 Excellent (< 5.0)" if psi_score < 5.0 else ("🟡 Moderate (5.0 - 15.0)" if psi_score < 15.0 else "🔴 High (> 15.0)")
            st.metric(
                label="PSI Score (20 - 80 Hz RMS)",
                value=f"{psi_score:.2f} amp-units",
                delta=psi_status,
                delta_color="off"
            )
            st.caption("Measures integrated turbulent kinetic energy during fast throttle dip-and-punch recovery maneuvers.")
            if psi_score > 15.0:
                st.warning("⚠️ High propwash oscillations detected. Consider increasing D-term damping or tuning low-end feedforward transition.")

        with col_tpa:
            st.markdown("#### ⚡ Dynamic TPA Breakpoint Detector")
            tpa_diag = auto_detect_tpa_breakpoint(gyro=gyro_sig, d_term=d_term_sig, throttle=throttle_pct, fs=fs_sim)
        
            # Plot D-term noise per throttle bracket
            bracket_labels = [f"{i*10}-{(i+1)*10}%" for i in range(10)]
            fig_tpa = go.Figure(data=[
                go.Bar(x=bracket_labels, y=tpa_diag["noise_curve"], marker_color="#ff9800")
            ])
            fig_tpa.update_layout(
                template="plotly_dark",
                title="D-Term RMS Noise (30-80 Hz) vs Throttle Bracket",
                xaxis=dict(title="Throttle Bracket"),
                yaxis=dict(title="RMS Noise (amp-units)"),
                height=250,
                margin=dict(l=20, r=20, t=35, b=20)
            )
            st.plotly_chart(fig_tpa, width='stretch', key=f"chart_tpa_bar_{axis_key}")

            st.info(
                f"**Recommended TPA Breakpoint:** `{tpa_diag['breakpoint_us']} µs` | "
                f"**Suggested TPA Rate:** `{tpa_diag['suggested_rate']:.2f}`"
            )

    with t_rc:
        st.caption("RC-link packet jitter bleeding into the control loop, and ESC command-vs-eRPM slip / desync risk.")

        col_rc_jitter, col_esc_slip = st.columns(2)

        with col_rc_jitter:
            st.markdown("#### 📡 RC Link Jitter & Motor Heat Bleed")
            jitter_results = analyze_rc_jitter_spikes(setpoint=setpoint_sig, d_term=d_term_sig, fs=fs_sim)
            heat_idx = jitter_results["jitter_to_heat_pct"]

            st.metric(
                label="Jitter-to-Heat Index",
                value=f"{heat_idx:.1f}%",
                delta="Normal (< 15%)" if heat_idx <= 15.0 else "High Jitter Bleed (> 15%)",
                delta_color="off" if heat_idx <= 15.0 else "inverse"
            )

            if heat_idx > 15.0:
                st.warning("⚠️ High RC packet jitter bleeding into your FF control loop. We recommend raising your RC Smoothing filter interpolation cutoff!")
            else:
                st.success("Clean RC packet smoothing. No significant packet stepping bleed detected.")

        with col_esc_slip:
            st.markdown("#### ⚙️ ESC Slip Ratio & Desync Risk")
            # Check if motor and erpm columns exist
            motor_col = "motor[0]" if "motor[0]" in first_log_data else ("motor_0" if "motor_0" in first_log_data else None)
            erpm_col = "erpm[0]" if "erpm[0]" in first_log_data else ("erpm_0" if "erpm_0" in first_log_data else None)

            if motor_col is not None and erpm_col is not None:
                motor_sig = np.array(first_log_data[motor_col], dtype=float)
                erpm_sig = np.array(first_log_data[erpm_col], dtype=float)
                slip_diag = calculate_esc_slip_ratio(commanded_motor=motor_sig, actual_erpm=erpm_sig, fs=fs_sim)

                st.metric(
                    label="ESC Dynamic Slip Ratio",
                    value=f"{slip_diag['slip_ratio']:.2f}x",
                    delta="Safe" if not slip_diag["is_at_desync_risk"] else "Desync Risk (> 1.45)",
                    delta_color="off" if not slip_diag["is_at_desync_risk"] else "inverse"
                )
                if slip_diag["is_at_desync_risk"]:
                    st.error("⚠️ High ESC slip ratio detected during throttle transients! Motor RPM is severely lagging commanded torque (potential motor demag or loose prop).")
                else:
                    st.success("ESC transient response within optimal physical slip envelope.")
            else:
                st.info("Bidirectional DSHOT telemetry (`erpm`) not enabled or recorded in this flight log.")

    with t_diff:
        st.caption("Inspect and isolate modified Betaflight / INAV parameters between two loaded flight sessions.")

        loaded_logs_list = list(st.session_state["loaded_logs"].keys())
        if len(loaded_logs_list) >= 2:
            col_sel_a, col_sel_b = st.columns(2)
            with col_sel_a:
                comp_log_a = st.selectbox(
                    "Log A (Baseline)",
                    loaded_logs_list,
                    index=0,
                    key="diff_comp_log_a"
                )
            with col_sel_b:
                default_b_idx = 1 if len(loaded_logs_list) > 1 else 0
                comp_log_b = st.selectbox(
                    "Log B (Comparison)",
                    loaded_logs_list,
                    index=default_b_idx,
                    key="diff_comp_log_b"
                )

            headers_a = st.session_state["loaded_headers"].get(comp_log_a, {})
            headers_b = st.session_state["loaded_headers"].get(comp_log_b, {})

            raw_a = headers_a.get("raw_properties", headers_a) if isinstance(headers_a, dict) else {}
            raw_b = headers_b.get("raw_properties", headers_b) if isinstance(headers_b, dict) else {}

            diff_data = []
            all_keys = set(raw_a.keys()).union(set(raw_b.keys()))
            for key in sorted(all_keys):
                val_a = raw_a.get(key, "N/A")
                val_b = raw_b.get(key, "N/A")
                if str(val_a).strip() != str(val_b).strip():
                    diff_data.append({
                        "Parameter": str(key),
                        f"Log A ({comp_log_a})": str(val_a),
                        f"Log B ({comp_log_b})": str(val_b)
                    })

            diff_df = pd.DataFrame(diff_data)

            if not diff_df.empty:
                st.markdown(f"**Found `{len(diff_df)}` parameter difference(s) between `{comp_log_a}` and `{comp_log_b}`:**")
                st.dataframe(diff_df, width='stretch', key=f"diff_df_{comp_log_a}_{comp_log_b}")
            else:
                st.info(f"Configurations between `{comp_log_a}` and `{comp_log_b}` are identical.")
        else:
            st.info("Load at least two flight logs into the session to run differential setup comparison.")

# ----------------- TAB 8: Preset Advisor -----------------
@st.fragment
def _render_presets():
    st.subheader("Community Preset Advisor & Multi-DB Matching")
    st.caption("Matches your active flight PID ratios and filter multipliers against Betaflight's community tune database (`presets_persistent.db`).")

    presets_db_path = "presets_persistent.db"

    # 1. Extract Pilot Vector from active flight log (blackbox_all.db / session state)
    first_props = log_raw_properties(first_log_name)

    # Same robust header-gain parsing as the tuning tabs.
    extract_val = extract_axis_gain

    log_rp = extract_val(first_props, "roll", "p", 45.0)
    log_ri = extract_val(first_props, "roll", "i", 50.0)
    log_rd = extract_val(first_props, "roll", "d", 40.0)

    log_pp = extract_val(first_props, "pitch", "p", 47.0)
    log_pi = extract_val(first_props, "pitch", "i", 52.0)
    log_pd = extract_val(first_props, "pitch", "d", 42.0)

    # Extract Filter Multipliers from headers if present
    def get_hdr_mult(keys, default_v=1.0):
        val = header_lookup(first_props, keys, None)
        if val is None:
            return default_v
        return val / 100.0 if val > 10.0 else val

    pilot_gyro = get_hdr_mult(["simplified_gyro_filter_multiplier", "gyro_filter_multiplier"], 1.0)
    pilot_dterm = get_hdr_mult(["simplified_dterm_filter_multiplier", "dterm_filter_multiplier"], 1.0)

    # Compute Pilot Vector
    pilot_rpd = log_rp / log_rd if log_rd != 0 else 1.125
    pilot_ppd = log_pp / log_pd if log_pd != 0 else 1.119
    pilot_rpi = log_rp / log_ri if log_ri != 0 else 0.900
    pilot_prp = log_pp / log_rp if log_rp != 0 else 1.044

    col_vec1, col_vec2, col_vec3, col_vec4 = st.columns(4)
    with col_vec1:
        st.metric(f"Active Log: Roll P / I / D", f"{log_rp:.0f} / {log_ri:.0f} / {log_rd:.0f}")
    with col_vec2:
        st.metric(f"Active Log: Pitch P / I / D", f"{log_pp:.0f} / {log_pi:.0f} / {log_pd:.0f}")
    with col_vec3:
        st.metric(f"Active Log: Roll P:D / P:I", f"{pilot_rpd:.2f} / {pilot_rpi:.2f}")
    with col_vec4:
        st.metric(f"Active Log: Gyro / D-Term Mult", f"{pilot_gyro:.2f}x / {pilot_dterm:.2f}x")

    st.markdown("---")

    # 2. Check if presets database exists
    if not os.path.exists(presets_db_path):
        st.info("Persistent presets database not found. Open the sidebar **⚙️ Presets Database** expander and click **Sync Presets from GitHub** to download community presets.")
    else:
        import sqlite3
        conn = sqlite3.connect(presets_db_path)
        cursor = conn.cursor()

        # Query all presets and their settings
        cursor.execute("SELECT preset_id, title, author, category, firmware_version FROM community_presets")
        presets_rows = cursor.fetchall()

        if not presets_rows:
            st.info("No presets found in database. Please click 'Sync Presets from GitHub' in the sidebar.")
            conn.close()
        else:
            preset_matches = []
            
            for p_id, p_title, p_author, p_category, p_fw in presets_rows:
                cursor.execute("SELECT setting_name, setting_value FROM preset_settings WHERE preset_id = ?", (p_id,))
                settings_map = dict(cursor.fetchall())

                # Extract preset gains directly or from simplified master/sliders
                p_rp = settings_map.get("p_roll", settings_map.get("roll_p", None))
                p_ri = settings_map.get("i_roll", settings_map.get("roll_i", None))
                p_rd = settings_map.get("d_roll", settings_map.get("roll_d", None))

                p_pp = settings_map.get("p_pitch", settings_map.get("pitch_p", None))
                p_pi = settings_map.get("i_pitch", settings_map.get("pitch_i", None))
                p_pd = settings_map.get("d_pitch", settings_map.get("pitch_d", None))

                # Handle simplified tuning sliders if explicit PIDs are not written
                master_mult = settings_map.get("simplified_master_multiplier", 100.0) / 100.0 if "simplified_master_multiplier" in settings_map else 1.0
                p_rp = p_rp if p_rp is not None else 45.0 * master_mult
                p_ri = p_ri if p_ri is not None else 50.0 * master_mult
                p_rd = p_rd if p_rd is not None else 40.0 * master_mult
                p_pp = p_pp if p_pp is not None else 47.0 * master_mult
                p_pi = p_pi if p_pi is not None else 52.0 * master_mult
                p_pd = p_pd if p_pd is not None else 42.0 * master_mult

                preset_rpd = p_rp / p_rd if p_rd != 0 else 1.0
                preset_ppd = p_pp / p_pd if p_pd != 0 else 1.0
                preset_rpi = p_rp / p_ri if p_ri != 0 else 1.0
                preset_prp = p_pp / p_rp if p_rp != 0 else 1.0
                
                preset_gyro = settings_map.get("simplified_gyro_filter_multiplier", 100.0) / 100.0 if "simplified_gyro_filter_multiplier" in settings_map else 1.0
                preset_dterm = settings_map.get("simplified_dterm_filter_multiplier", 100.0) / 100.0 if "simplified_dterm_filter_multiplier" in settings_map else 1.0

                # Multi-Factor Normalized Distance:
                # 1. Gain Level Deltas (normalized by active log magnitude)
                diff_gains = np.array([
                    (p_rp - log_rp) / max(10.0, log_rp),
                    (p_rd - log_rd) / max(10.0, log_rd),
                    (p_pp - log_pp) / max(10.0, log_pp),
                    (p_pd - log_pd) / max(10.0, log_pd),
                    (p_ri - log_ri) / max(10.0, log_ri),
                    (p_pi - log_pi) / max(10.0, log_pi)
                ])
                gain_err = np.sqrt(np.mean(diff_gains ** 2))

                # 2. Ratio Deltas (P:D, P:I, Pitch:Roll)
                diff_ratios = np.array([
                    (preset_rpd - pilot_rpd) / max(0.1, pilot_rpd),
                    (preset_ppd - pilot_ppd) / max(0.1, pilot_ppd),
                    (preset_rpi - pilot_rpi) / max(0.1, pilot_rpi),
                    (preset_prp - pilot_prp) / max(0.1, pilot_prp)
                ])
                ratio_err = np.sqrt(np.mean(diff_ratios ** 2))

                # 3. Filter Multiplier Deltas
                diff_filters = np.array([
                    (preset_gyro - pilot_gyro) / max(0.1, pilot_gyro),
                    (preset_dterm - pilot_dterm) / max(0.1, pilot_dterm)
                ])
                filter_err = np.sqrt(np.mean(diff_filters ** 2))

                # Category-aware weighting (Filter presets match on filters, Tune presets on gains & ratios)
                if p_category == "FILTERS":
                    total_composite_err = (0.2 * gain_err) + (0.2 * ratio_err) + (0.6 * filter_err)
                else:
                    total_composite_err = (0.45 * gain_err) + (0.45 * ratio_err) + (0.10 * filter_err)

                similarity = max(0.0, min(100.0, 100.0 * np.exp(-1.8 * total_composite_err)))

                preset_matches.append({
                    "id": p_id,
                    "title": p_title,
                    "author": p_author,
                    "category": p_category,
                    "similarity": similarity,
                    "rpd": preset_rpd,
                    "ppd": preset_ppd,
                    "rpi": preset_rpi,
                    "prp": preset_prp,
                    "gyro": preset_gyro,
                    "dterm": preset_dterm,
                    "p_roll": p_rp,
                    "i_roll": p_ri,
                    "d_roll": p_rd,
                    "p_pitch": p_pp,
                    "i_pitch": p_pi,
                    "d_pitch": p_pd
                })

            conn.close()

            # Sort descending by similarity
            preset_matches.sort(key=lambda x: x["similarity"], reverse=True)
            top_matches = preset_matches[:5]

            st.markdown("### 🏆 Top 5 Matching Community Presets")
            table_rows = []
            for rank, pm in enumerate(top_matches, start=1):
                table_rows.append({
                    "Rank": f"#{rank}",
                    "Similarity": f"{pm['similarity']:.1f}%",
                    "Preset Title": pm["title"],
                    "Author": pm["author"],
                    "Category": pm["category"],
                    "Roll P:D": f"{pm['rpd']:.2f}",
                    "Pitch P:D": f"{pm['ppd']:.2f}",
                    "Pitch:Roll P": f"{pm['prp']:.2f}"
                })
            st.dataframe(pd.DataFrame(table_rows), width='stretch')

            # 3. Side-by-Side Ratio Comparison Bar Chart
            st.markdown("---")
            st.markdown("### 📊 Side-by-Side Ratio Comparison Bar Chart")
            
            # Allow selecting from all available presets in database with top matches sorted first
            all_preset_labels = [f"{m['title']} ({m['author']}) - {m['similarity']:.1f}% Match" for m in preset_matches]
            selected_preset_label = st.selectbox(
                "Select Preset Tune to Compare (Search by Name/Author/Frame):",
                all_preset_labels,
                index=0,
                key="preset_advisor_selected_tune"
            )
            selected_preset_idx = all_preset_labels.index(selected_preset_label)
            selected_pm = preset_matches[selected_preset_idx]

            categories = ["Roll P:D Ratio", "Pitch P:D Ratio", "Roll P:I Ratio", "Pitch:Roll P Ratio"]
            log_ratios = [pilot_rpd, pilot_ppd, pilot_rpi, pilot_prp]
            preset_ratios = [selected_pm["rpd"], selected_pm["ppd"], selected_pm["rpi"], selected_pm["prp"]]

            fig_compare = go.Figure()
            fig_compare.add_trace(go.Bar(
                y=categories,
                x=log_ratios,
                name=f"Active Log ({first_log_name})",
                orientation='h',
                marker=dict(color='#2196f3')
            ))
            fig_compare.add_trace(go.Bar(
                y=categories,
                x=preset_ratios,
                name=f"Preset: {selected_pm['title']}",
                orientation='h',
                marker=dict(color='#ff9800')
            ))

            fig_compare.update_layout(
                template="plotly_dark",
                title=f"Ratio Alignment: Active Log vs. {selected_pm['title']}",
                barmode='group',
                xaxis=dict(title="Gain Ratio Value"),
                yaxis=dict(title="Control Ratio Metric"),
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_compare, width='stretch', key="chart_preset_advisor_compare")

            # 4. Detailed Side-by-Side Parameter Diff Table
            st.markdown("---")
            st.subheader(f"⚙️ Parameter Comparison: `{first_log_name}` vs. `{selected_pm['title']}`")

            # Fetch all stored CLI settings for the chosen preset using a fresh connection
            conn_detail = sqlite3.connect(presets_db_path)
            cursor_detail = conn_detail.cursor()
            cursor_detail.execute("SELECT setting_name, setting_value FROM preset_settings WHERE preset_id = ?", (selected_pm["id"],))
            preset_cli_dict = dict(cursor_detail.fetchall())
            conn_detail.close()

            # Core PID, Ratio, and Filter parameters to compare
            params_to_compare = [
                ("Roll P-Gain", log_rp, selected_pm["p_roll"]),
                ("Roll I-Gain", log_ri, selected_pm.get("i_roll", 50.0)),
                ("Roll D-Gain", log_rd, selected_pm["d_roll"]),
                ("Pitch P-Gain", log_pp, selected_pm["p_pitch"]),
                ("Pitch I-Gain", log_pi, selected_pm.get("i_pitch", 52.0)),
                ("Pitch D-Gain", log_pd, selected_pm["d_pitch"]),
                ("Roll P:D Ratio", pilot_rpd, selected_pm["rpd"]),
                ("Pitch P:D Ratio", pilot_ppd, selected_pm["ppd"]),
                ("Roll P:I Ratio", pilot_rpi, selected_pm["rpi"]),
                ("Pitch:Roll P Ratio", pilot_prp, selected_pm["prp"]),
                ("Gyro Filter Multiplier", pilot_gyro, selected_pm["gyro"]),
                ("D-Term Filter Multiplier", pilot_dterm, selected_pm["dterm"])
            ]

            # Add any additional individual CLI variables present in preset
            for p_key, p_val in sorted(preset_cli_dict.items()):
                if p_key not in ["p_roll", "i_roll", "d_roll", "p_pitch", "i_pitch", "d_pitch"]:
                    # Try to find corresponding value in BBL header properties
                    bbl_val = None
                    for bk, bv in first_props.items():
                        if bk.lower().replace("-", "_").strip() == p_key.lower().replace("-", "_").strip():
                            try:
                                bbl_val = float(bv)
                                break
                            except Exception:
                                pass
                    if bbl_val is not None:
                        params_to_compare.append((f"CLI: {p_key}", bbl_val, p_val))

            st.dataframe(
                numeric_diff_table(
                    params_to_compare, "Parameter",
                    f"Active BBL Log ({first_log_name})",
                    f"Selected Preset ({selected_pm['title']})",
                    delta_label="Difference (Preset - BBL)",
                ),
                width='stretch', key=f"table_preset_diff_{selected_pm['id']}",
            )

            # 5. Preset-to-Preset Direct Comparator (Compare Any 2 Presets)
            st.markdown("---")
            with st.expander("🔬 Community Preset vs. Preset Comparator (Direct Tune Benchmark)", expanded=True):
                st.markdown("Compare any two community presets head-to-head to examine differences in filtering philosophies, master multipliers, and PID curves.")
                
                col_p1, col_p2 = st.columns(2)
                
                # Full list of available preset labels
                preset_select_options = [f"{p['title']} ({p['author']}) [{p['category']}]" for p in preset_matches]
                
                with col_p1:
                    preset_a_label = st.selectbox(
                        "Baseline Preset (Preset A):",
                        preset_select_options,
                        index=0,
                        key="comp_preset_a_sel"
                    )
                with col_p2:
                    default_b_idx = min(1, len(preset_select_options) - 1)
                    preset_b_label = st.selectbox(
                        "Comparison Preset (Preset B):",
                        preset_select_options,
                        index=default_b_idx,
                        key="comp_preset_b_sel"
                    )

                idx_a = preset_select_options.index(preset_a_label)
                idx_b = preset_select_options.index(preset_b_label)
                pa = preset_matches[idx_a]
                pb = preset_matches[idx_b]

                # Fetch full CLI settings for both presets
                conn_cmp = sqlite3.connect(presets_db_path)
                c_cmp = conn_cmp.cursor()
                c_cmp.execute("SELECT setting_name, setting_value FROM preset_settings WHERE preset_id = ?", (pa["id"],))
                cli_a = dict(c_cmp.fetchall())
                c_cmp.execute("SELECT setting_name, setting_value FROM preset_settings WHERE preset_id = ?", (pb["id"],))
                cli_b = dict(c_cmp.fetchall())
                conn_cmp.close()

                # Visual Horizontal Ratio Comparison between Preset A and Preset B
                categories_p2p = [
                    "Roll P-Gain", "Roll D-Gain", "Pitch P-Gain", "Pitch D-Gain",
                    "Roll P:D Ratio", "Pitch P:D Ratio", "Roll P:I Ratio", "Pitch:Roll P Ratio",
                    "Gyro Filter Mult", "D-Term Filter Mult"
                ]
                vals_a = [
                    pa["p_roll"], pa["d_roll"], pa["p_pitch"], pa["d_pitch"],
                    pa["rpd"], pa["ppd"], pa["rpi"], pa["prp"],
                    pa["gyro"], pa["dterm"]
                ]
                vals_b = [
                    pb["p_roll"], pb["d_roll"], pb["p_pitch"], pb["d_pitch"],
                    pb["rpd"], pb["ppd"], pb["rpi"], pb["prp"],
                    pb["gyro"], pb["dterm"]
                ]

                fig_p2p = go.Figure()
                fig_p2p.add_trace(go.Bar(
                    y=categories_p2p,
                    x=vals_a,
                    name=f"Preset A: {pa['title']}",
                    orientation='h',
                    marker=dict(color='#00bcd4')
                ))
                fig_p2p.add_trace(go.Bar(
                    y=categories_p2p,
                    x=vals_b,
                    name=f"Preset B: {pb['title']}",
                    orientation='h',
                    marker=dict(color='#e91e63')
                ))

                fig_p2p.update_layout(
                    template="plotly_dark",
                    title=f"Head-to-Head Comparison: {pa['title']} vs. {pb['title']}",
                    barmode='group',
                    xaxis=dict(title="Parameter / Ratio Value"),
                    height=420,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
                )
                st.plotly_chart(fig_p2p, width='stretch', key=f"chart_p2p_{pa['id']}_{pb['id']}")

                # Detailed Head-to-Head Diff Table
                all_keys = set(cli_a.keys()).union(set(cli_b.keys()))
                
                p2p_table_data = [
                    ("Roll P-Gain", pa["p_roll"], pb["p_roll"]),
                    ("Roll I-Gain", pa.get("i_roll", 50.0), pb.get("i_roll", 50.0)),
                    ("Roll D-Gain", pa["d_roll"], pb["d_roll"]),
                    ("Pitch P-Gain", pa["p_pitch"], pb["p_pitch"]),
                    ("Pitch I-Gain", pa.get("i_pitch", 52.0), pb.get("i_pitch", 52.0)),
                    ("Pitch D-Gain", pa["d_pitch"], pb["d_pitch"]),
                    ("Roll P:D Ratio", pa["rpd"], pb["rpd"]),
                    ("Pitch P:D Ratio", pa["ppd"], pb["ppd"]),
                    ("Roll P:I Ratio", pa["rpi"], pb["rpi"]),
                    ("Pitch:Roll P Ratio", pa["prp"], pb["prp"]),
                    ("Gyro Filter Multiplier", pa["gyro"], pb["gyro"]),
                    ("D-Term Filter Multiplier", pa["dterm"], pb["dterm"])
                ]

                # Append any remaining individual CLI settings
                for k in sorted(all_keys):
                    if k not in ["p_roll", "i_roll", "d_roll", "p_pitch", "i_pitch", "d_pitch"]:
                        va = cli_a.get(k, 0.0)
                        vb = cli_b.get(k, 0.0)
                        p2p_table_data.append((f"CLI: {k}", va, vb))

                st.dataframe(
                    numeric_diff_table(
                        p2p_table_data, "Parameter / Setting",
                        f"Preset A ({pa['title']})", f"Preset B ({pb['title']})",
                        delta_label="Delta (B - A)",
                    ),
                    width='stretch', key=f"table_p2p_diff_{pa['id']}_{pb['id']}",
                )


# ============================================================================
# Tab wiring — each fragment renders into its tab; a widget inside one reruns
# only that fragment, not the whole script.
# ============================================================================
with tab_time:
    _render_time_domain()

with tab_spectral:
    _render_spectral()

with tab_tuning:
    snr_slider = st.slider(
        "Wiener Deconvolution SNR (dB)", 5, 50, 30, key="wiener_snr",
        help=(
            "Noise regularization for the setpoint-tracking deconvolution that "
            "estimates the step response. Higher = less smoothing: a sharper "
            "step estimate that also tracks more measurement noise. Lower = "
            "heavier smoothing: cleaner curve, softened edges."
        ),
    )
    _sub_step, _sub_sim = st.tabs(["Log Analysis", "Simulator"])
    with _sub_step:
        _render_log_analysis()
    with _sub_sim:
        _render_simulator()

with tab_filter:
    _render_filter_tuning()

with tab_advanced:
    _render_advanced()

with tab_presets:
    _render_presets()

