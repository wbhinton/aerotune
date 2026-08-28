import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from typing import Dict, Any
from aerotune.core.telemetry import compute_band_noise

def run_mechanical_health_analysis(
    motor_signals: np.ndarray,
    throttle: np.ndarray,
    fs: float,
    key_suffix: str
):
    """
    Analyzes motor noise in the 80-200Hz mechanical band, checks for arm asymmetry,
    and correlates mechanical vibration with throttle saturation risk.
    """
    # 1. Band Power Calculation
    noise_results = compute_band_noise(motor_signals, fs)
    
    # 2. Mechanical Alerting (80-200Hz band)
    low_motor_noises = [ch["low_motor"] for ch in noise_results["channels"].values()]
    max_low = max(low_motor_noises)
    min_low = min(low_motor_noises)
    spread_low = max_low - min_low
    
    st.markdown(f"**Mechanical Health Band (80-200Hz) Noise Spread:** `{spread_low:.1f} dB`")
    if spread_low > 6.0:
        st.error("MECHANICAL WARNING: Excessive Noise Inconsistency.")
    else:
        st.success("Mechanical noise consistency is within safe tolerances (<6dB spread).")
        
    # 3. Saturation Correlation
    low_mask = throttle < 0.4
    high_mask = throttle > 0.7
    
    if np.sum(low_mask) > 20 and np.sum(high_mask) > 20:
        low_noise = compute_band_noise(motor_signals[:, low_mask], fs)
        high_noise = compute_band_noise(motor_signals[:, high_mask], fs)
        
        avg_low = np.mean([ch["low_motor"] for ch in low_noise["channels"].values()])
        avg_high = np.mean([ch["low_motor"] for ch in high_noise["channels"].values()])
        
        delta_noise = avg_high - avg_low
        st.markdown(f"**Vibration Acceleration Trend (Low vs High Throttle):** `{delta_noise:+.1f} dB` (Low: `{avg_low:.1f} dB` | High: `{avg_high:.1f} dB`)")
        
        if delta_noise > 12.0:
            st.warning("Mechanical Saturation Risk: Frame resonance increases exponentially with throttle. Check for loose stack mounts or motor screws.")
            
    # 4. Visualization: Grouped Bar Chart
    noise_records = []
    for motor_idx in range(4):
        for band, db_val in noise_results["channels"][motor_idx].items():
            band_name = band.replace("_", " ").capitalize()
            if band == "low_motor":
                band_name = "Mechanical Health (80-200Hz)"
            elif band == "propwash":
                band_name = "Propwash (20-80Hz)"
            elif band == "primary_motor":
                band_name = "Primary Motor (200-500Hz)"
            elif band == "high_freq":
                band_name = "High Freq (500Hz+)"
                
            noise_records.append({
                "Motor": f"Motor {motor_idx + 1}",
                "Band": band_name,
                "Noise (dB)": db_val
            })
    df_noise = pd.DataFrame(noise_records)
    
    fig_noise = px.bar(
        df_noise, x="Motor", y="Noise (dB)", color="Band",
        barmode="group", title="Per-Motor Noise Spectrum & Diagnostics",
        template="plotly_dark", height=350
    )
    st.plotly_chart(fig_noise, width='stretch', key=f"mech_health_bar_{key_suffix}")
