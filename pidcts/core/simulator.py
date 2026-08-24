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
    G_plant = G_track / (C_orig * (1.0 - G_track))
    """
    N = len(setpoint)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    if N == 0:
        return np.array([]), np.array([])
    if fs is None or np.isnan(fs) or fs <= 0:
        fs = 2000

    freqs = np.fft.rfftfreq(N, d=1.0/float(fs))

    U = np.fft.rfft(setpoint)
    Y = np.fft.rfft(gyro)

    p, i, d = current_pids["P"], current_pids["I"], current_pids["D"]
    scale_p = BF_P_SCALE if firmware == "BETAFLIGHT" else INAV_P_SCALE
    scale_i = BF_I_SCALE if firmware == "BETAFLIGHT" else INAV_I_SCALE
    scale_d = BF_D_SCALE if firmware == "BETAFLIGHT" else INAV_D_SCALE

    w = 2 * np.pi * freqs
    s = 1j * w

    C_orig = (p * scale_p) + (i * scale_i / (s + 1e-6)) + (d * scale_d * s)

    G_track = Y / (U + 1e-12)

    reg = 1e-5
    G_plant = G_track / (C_orig * (1.0 - G_track) + reg)

    return G_plant, freqs


def simulate_non_parametric_response(G_plant, new_pids, freqs, firmware="BETAFLIGHT", correction_filter=None):
    """
    Plugs the updated PIDs into the plant (applying correction filter if calibrated).
    Uses Inverse FFT and cumulative integration to return a time-domain step response.
    """
    if len(G_plant) == 0 or len(freqs) == 0:
        return np.array([0.0, 1.0])

    p, i, d = new_pids["P"], new_pids["I"], new_pids["D"]
    scale_p = BF_P_SCALE if firmware == "BETAFLIGHT" else INAV_P_SCALE
    scale_i = BF_I_SCALE if firmware == "BETAFLIGHT" else INAV_I_SCALE
    scale_d = BF_D_SCALE if firmware == "BETAFLIGHT" else INAV_D_SCALE

    w = 2 * np.pi * freqs
    s = 1j * w
    C_new = (p * scale_p) + (i * scale_i / (s + 1e-6)) + (d * scale_d * s)

    active_plant = G_plant
    if correction_filter is not None:
        if len(correction_filter) == len(G_plant):
            active_plant = G_plant * correction_filter
        else:
            # Interpolate correction filter to current frequency grid if log length changes
            f_orig = np.linspace(0, 1, len(correction_filter))
            f_curr = np.linspace(0, 1, len(G_plant))
            re_interp = np.interp(f_curr, f_orig, np.real(correction_filter))
            im_interp = np.interp(f_curr, f_orig, np.imag(correction_filter))
            active_plant = G_plant * (re_interp + 1j * im_interp)

    G_new = (C_new * active_plant) / (1.0 + C_new * active_plant)

    impulse_response = np.fft.irfft(G_new)
    step_response = np.cumsum(impulse_response)

    if len(step_response) > 0:
        step_response = step_response / (step_response[-1] + 1e-12)

    return step_response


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

