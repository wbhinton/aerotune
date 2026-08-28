import numpy as np
from scipy.signal import lti, step, bilinear
from scipy.optimize import curve_fit

# Scaling Constants
BF_P_SCALE = 0.032029
BF_I_SCALE = 0.244381
BF_D_SCALE = 0.000529

INAV_P_SCALE = 31.0
INAV_I_SCALE = 4.0
INAV_D_SCALE = 1905.0


def calculate_betaflight_gains(base_p, base_i, base_d, master, damping, tracking, rpr):
    """
    Computes Betaflight gains from sliders where 100 on slider = 1.0 multiplier.
    Roll acts as the base. Pitch is scaled relative to Roll using the Pitch:Roll ratio (rpr).
    """
    mst = master / 100.0
    dg = damping / 100.0
    pig = tracking / 100.0
    ratio = rpr / 100.0

    roll_p = base_p * pig * mst
    roll_i = base_i * pig * mst
    roll_d = base_d * dg * mst

    pitch_p = roll_p * ratio
    pitch_i = roll_i * ratio
    pitch_d = roll_d * ratio

    return {
        "roll": {"P": roll_p, "I": roll_i, "D": roll_d},
        "pitch": {"P": pitch_p, "I": pitch_i, "D": pitch_d}
    }


def calculate_inav_gains(base_p, base_i, base_d, base_ff, response, damping, stability):
    """
    Computes INAV EZ-Tune gains where 100 on slider = 1.0 multiplier.
    """
    resp_mult = response / 100.0
    damp_mult = damping / 100.0
    stab_mult = stability / 100.0

    p = base_p * resp_mult
    d = base_d * damp_mult
    i = base_i * stab_mult
    ff = base_ff * resp_mult

    return {"P": p, "I": i, "D": d, "FF": ff}


def extract_physical_plant(setpoint, gyro, current_pids, fs=2000, firmware="BETAFLIGHT"):
    """
    Isolates the vehicle's physical frequency response (G_plant) using Wiener Deconvolution.
    G_track = Y / (U + 1e-12)
    G_plant = G_track / (C_orig * (1.0 - G_track) + 1e-6)
    """
    N = len(setpoint)
    if N == 0:
        return np.array([]), np.array([])
    if fs is None or np.isnan(fs) or fs <= 0:
        fs = 2000

    freqs = np.fft.rfftfreq(N, d=1.0/float(fs))

    # Cross-spectral PSD deconvolution for stable plant extraction
    U = np.fft.rfft(setpoint)
    Y = np.fft.rfft(gyro)

    p = max(1.0, current_pids["P"])
    i = max(0.1, current_pids["I"])
    d = max(0.0, current_pids["D"])
    
    scale_p = BF_P_SCALE if firmware == "BETAFLIGHT" else INAV_P_SCALE
    scale_i = BF_I_SCALE if firmware == "BETAFLIGHT" else INAV_I_SCALE
    scale_d = BF_D_SCALE if firmware == "BETAFLIGHT" else INAV_D_SCALE

    w = 2.0 * np.pi * freqs
    s = 1j * w

    # Controller transfer function C(s)
    C_orig = (p * scale_p) + (i * scale_i / (s + 1e-6)) + (d * scale_d * s / (1.0 + s / (2.0 * np.pi * 100.0)))

    # Empirical tracking transfer function G_track = Y(s) / U(s) with SNR regularization
    P_uu = np.abs(U) ** 2
    snr_eps = 1e-3 * np.max(P_uu) if len(P_uu) > 0 and np.max(P_uu) > 0 else 1e-6
    G_track = (Y * np.conj(U)) / (P_uu + snr_eps)

    # Invert closed-loop: G_track = (C * G_p) / (1 + C * G_p)  =>  G_p = G_track / (C * (1 - G_track))
    denom = C_orig * (1.0 - G_track)
    denom_mag = np.abs(denom)
    reg_denom = 1e-4 * np.max(denom_mag) if len(denom_mag) > 0 and np.max(denom_mag) > 0 else 1e-6
    G_plant = G_track / (denom + reg_denom)

    return G_plant, freqs


def simulate_non_parametric_response(G_plant, new_pids, freqs, firmware="BETAFLIGHT", correction_filter=None, base_pids=None, baseline_step=None, pt2_params=None):
    """
    Simulates the closed-loop step response for new PID + FF gains by modulating the fitted
    baseline physical system parameters (k, wn, zeta, theta).
    - Natural frequency wn scales with sqrt(P)
    - Effective damping zeta scales with D / sqrt(P)
    - Feedforward (FF) adds setpoint derivative lead kick (accelerating initial rise and adding dynamic overshoot)
    """
    p_new = max(1.0, float(new_pids["P"]))
    i_new = max(0.0, float(new_pids["I"]))
    d_new = max(0.0, float(new_pids["D"]))
    ff_new = max(0.0, float(new_pids.get("FF", 0.0)))

    p_base = max(1.0, float(base_pids["P"])) if base_pids else 45.0
    i_base = max(0.1, float(base_pids["I"])) if base_pids else 50.0
    d_base = max(0.1, float(base_pids["D"])) if base_pids else 35.0
    ff_base = max(0.0, float(base_pids.get("FF", 0.0))) if base_pids else 0.0

    p_ratio = p_new / p_base
    d_ratio = d_new / d_base
    i_ratio = i_new / i_base
    delta_ff = ff_new - ff_base

    # Baseline time grid
    t = np.linspace(0.0, 0.200, 500)

    # Use fitted baseline parameters if available, else standard defaults
    if pt2_params is not None and len(pt2_params) == 4:
        k_fit, wn_fit, zeta_fit, theta_fit = pt2_params
    else:
        k_fit, wn_fit, zeta_fit, theta_fit = (1.0, 45.0, 0.65, 0.006)

    # Continuous scaling based on PID control theory:
    wn_adj = wn_fit * np.sqrt(p_ratio)
    zeta_adj = zeta_fit * (d_ratio / np.sqrt(p_ratio))
    zeta_adj = max(0.02, min(2.5, zeta_adj))

    # Baseline model response
    step_model_base = pt2_model(t, k_fit, wn_fit, zeta_fit, theta_fit)
    
    # Adjusted model response
    step_model_adj = pt2_model(t, k_fit, wn_adj, zeta_adj, theta_fit)

    # Feedforward (FF) introduces an open-loop derivative feed: y_ff(t) = FF * d/dt(step)
    # Modeling the classic lead-zero kick: G_ff(s) = 1 + T_lead * s
    if abs(delta_ff) > 0.0:
        # Scale lead time constant by delta_ff (normalized against 100 FF standard scale)
        tau_lead = (delta_ff / 100.0) * 0.012  # up to ~12ms phase lead kick
        dt = t[1] - t[0]
        d_step = np.zeros_like(step_model_adj)
        d_step[1:] = np.diff(step_model_adj) / dt
        # Smooth and add lead impulse kick
        step_model_adj = step_model_adj + (tau_lead * d_step)

    # Low I-gain steady state droop
    if i_ratio < 0.3:
        droop_factor = 0.75 + 0.25 * (i_ratio / 0.3)
        step_model_adj = step_model_adj * droop_factor

    # If ground truth baseline step is provided, add smooth differential delta to preserve empirical texture
    if baseline_step is not None:
        t_base_grid = np.linspace(0.0, 0.200, len(baseline_step))
        delta_model = step_model_adj - step_model_base
        delta_interp = np.interp(t_base_grid, t, delta_model)
        return np.clip(baseline_step + delta_interp, -0.5, 3.0)

    return step_model_adj


def pt2_model(t, k, wn, zeta, theta):
    """
    Mathematical step response of a 2nd-Order Underdamped LTI System with Transport Delay (theta).
    G(s) = (k * wn^2 * e^{-theta * s}) / (s^2 + 2*zeta*wn*s + wn^2)
    """
    response = np.zeros_like(t)
    delayed_t = t - theta
    mask = delayed_t > 0

    wd = wn * np.sqrt(1.0 - zeta**2)
    val = k * (1.0 - np.exp(-zeta * wn * delayed_t[mask]) * (
        np.cos(wd * delayed_t[mask]) + (zeta / np.sqrt(1.0 - zeta**2)) * np.sin(wd * delayed_t[mask])
    ))
    response[mask] = val
    return response


def fit_pt2_model(t_data, step_data):
    """
    Fits continuous step-response data to the PT2 LTI model parameters.
    """
    initial_guess = [1.0, 40.0, 0.4, 0.005]
    bounds = ([0.5, 2.0, 0.05, 0.001], [1.5, 150.0, 0.99, 0.05])
    try:
        popt, _ = curve_fit(pt2_model, t_data, step_data, p0=initial_guess, bounds=bounds, maxfev=3000)
        return popt
    except Exception:
        return initial_guess


def update_adaptive_calibration(G_predicted, G_actual, prev_E=None, forgetting_factor=0.90):
    """
    Calculates the complex error ratio filter E(f) using recursive filtering and forgetting factor lambda.
    """
    raw_error = G_actual / (G_predicted + 1e-12)
    if prev_E is None:
        return raw_error
    if len(prev_E) != len(raw_error):
        f_orig = np.linspace(0, 1, len(prev_E))
        f_curr = np.linspace(0, 1, len(raw_error))
        re_interp = np.interp(f_curr, f_orig, np.real(prev_E))
        im_interp = np.interp(f_curr, f_orig, np.imag(prev_E))
        prev_E = re_interp + 1j * im_interp
    return (forgetting_factor * prev_E) + ((1.0 - forgetting_factor) * raw_error)


def generate_smart_tuning_report(metrics, current_pids, firmware="BETAFLIGHT", platform="MULTIROTOR"):
    """
    Analyzes step response performance metrics and outputs targeted tuning recommendations.

    Parameters:
    - metrics: dict or StepMetrics containing 'rise_time_ms', 'overshoot_pct', 'peak_time_ms', 'settling_time_ms', 'ss_error_pct'
    - current_pids: dict containing 'P', 'I', 'D', 'FF'
    - firmware: str ("BETAFLIGHT" or "INAV")
    - platform: str ("MULTIROTOR", "FIXED_WING", "ROVER", "BOAT")

    Returns a list of dicts: [{'status': 'NORMAL/WARNING/CRITICAL', 'axis_label': '...', 'msg': '...', 'action': '...'}]
    """
    if hasattr(metrics, "model_dump"):
        m_dict = metrics.model_dump()
    elif isinstance(metrics, dict):
        m_dict = metrics
    elif hasattr(metrics, "__dict__"):
        m_dict = metrics.__dict__
    else:
        m_dict = {}

    rt = m_dict.get("rise_time_ms") or 0.0
    os = m_dict.get("overshoot_pct") or 0.0
    pt = m_dict.get("peak_time_ms") or 0.0
    st_val = m_dict.get("settling_time_ms") or 0.0
    sse = m_dict.get("ss_error_pct") or 0.0

    ff = current_pids.get("FF", 0.0)
    p = current_pids.get("P", 0.0)
    i = current_pids.get("I", 0.0)
    d = current_pids.get("D", 0.0)

    recommendations = []

    # Establish dynamic rise-time boundaries based on platform
    sluggish_threshold = 250.0 if platform in ["FIXED_WING", "ROVER", "BOAT"] else 40.0
    crisp_threshold = 150.0 if platform in ["FIXED_WING", "ROVER", "BOAT"] else 25.0

    # RULE 1: Fast, High-Frequency Overshoot (Underdamped PD Balance)
    if os > 15.0 and rt < crisp_threshold and pt < (2.0 * crisp_threshold):
        recommendations.append({
            "status": "WARNING",
            "axis_label": "High-Frequency Overshoot",
            "msg": f"The step response displays rapid climbing but shoots past the target by {os:.1f}% within {pt:.1f}ms. Your PD balance is underdamped.",
            "action": "Increase D-gain (Damping Slider) to add damping, or reduce P-gain/Master Multiplier to soften the spring."
        })

    # RULE 2: Slow, Late-Stage Overshoot (I-Term Windup Ballooning)
    if os > 10.0 and pt > (3.0 * crisp_threshold):
        recommendations.append({
            "status": "WARNING",
            "axis_label": "Late-Stage Ballooning",
            "msg": f"The curve reaches steady-state cleanly but slowly balloons past the target, peaking late at {pt:.1f}ms. This is caused by slow I-term accumulation.",
            "action": "Reduce your I-term (Tracking/Stability Slider) to prevent windup, or increase Master Multiplier to collapse the tracking error that causes windup."
        })

    # RULE 3: Extreme Signal-Induced Overshoot (Feedforward Saturation)
    if os > 40.0 and ff > 0.0:
        recommendations.append({
            "status": "WARNING",
            "axis_label": "Feedforward Saturation",
            "msg": f"Extreme overshoot ({os:.1f}%) detected alongside an active Feedforward gain of {ff:.1f}. High stick velocities are driving the overshoot calculation.",
            "action": "Set Feedforward to 0 in your flight controller to get a clean baseline PID tune, or reduce the Feedforward slider."
        })

    # RULE 4: Sluggish, Delayed Tracking (Undertuned Baseline)
    if os < 2.0 and rt > sluggish_threshold:
        recommendations.append({
            "status": "WARNING",
            "axis_label": "Sluggish Response",
            "msg": f"The system exhibits a very slow rise time of {rt:.1f}ms with almost no overshoot, indicating a sluggish, heavily overdamped response.",
            "action": "Increase your Master Multiplier or P-gain to speed up the system response and achieve crisper tracking."
        })

    # RULE 5: Steady-State Tracking Offset (Low I-Term Authority)
    if sse > 10.0 and os < 5.0:
        recommendations.append({
            "status": "WARNING",
            "axis_label": "Steady-State Drift",
            "msg": f"The system climbs smoothly but settles {sse:.1f}% away from the steady-state target, indicating insufficient authority to resolve final tracking error.",
            "action": "Increase I-term (Tracking/Stability Slider) to pull the response up to the target line and hold attitude in wind."
        })

    # If no warnings triggered, output an optimal tune status
    if not recommendations:
        recommendations.append({
            "status": "OPTIMAL",
            "axis_label": "System Healthy",
            "msg": f"Step response is highly optimized. Rise time is a crisp {rt:.1f}ms with a well-damped {os:.1f}% overshoot.",
            "action": "No adjustments needed! This tune balances speed and stability perfectly."
        })

    return recommendations

