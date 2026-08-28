import numpy as np
import os
from scipy.signal import lfilter, butter, bilinear, sosfilt
from aerotune.core.database import BlackboxDB

def generate_telemetry_log(db_path: str = "blackbox_all.db", duration_seconds: float = 10.0, fs: int = 2000):
    num_samples = int(duration_seconds * fs)
    dt = 1.0 / fs
    
    t = np.arange(num_samples) * dt
    microseconds = (t * 1e6).astype(np.int64)
    
    throttle = 0.15 + 0.65 * np.sin(np.pi * t / duration_seconds) ** 2
    
    setpoint_pitch = np.zeros(num_samples)
    setpoint_roll = np.zeros(num_samples)
    setpoint_yaw = np.zeros(num_samples)
    
    for t_step, val in [(2.0, 100.0), (4.0, -150.0), (6.0, 200.0), (8.0, -100.0)]:
        idx = int(t_step * fs)
        setpoint_pitch[idx:idx+250] += val * np.exp(-4.0 * np.arange(250) * dt)
        
    for t_step, val in [(1.5, 120.0), (3.5, -100.0), (5.5, 180.0), (7.5, -120.0)]:
        idx = int(t_step * fs)
        setpoint_roll[idx:idx+250] += val * np.exp(-4.0 * np.arange(250) * dt)
        
    setpoint_pitch += 20.0 * np.sin(2.0 * np.pi * 0.7 * t)
    setpoint_roll += 15.0 * np.cos(2.0 * np.pi * 0.9 * t)
    setpoint_yaw += 10.0 * np.sin(2.0 * np.pi * 0.4 * t)
    
    fn = 18.0
    zeta = 0.55
    w0 = 2.0 * np.pi * fn
    b_s = [w0**2]
    a_s = [1.0, 2.0 * zeta * w0, w0**2]
    
    b_d, a_d = bilinear(b_s, a_s, fs=fs)
    
    true_gyro_pitch = lfilter(b_d, a_d, setpoint_pitch)
    true_gyro_roll = lfilter(b_d, a_d, setpoint_roll)
    
    b_y, a_y = bilinear([w0**2], [1.0, 2.0 * 0.8 * w0, w0**2], fs=fs)
    true_gyro_yaw = lfilter(b_y, a_y, setpoint_yaw)
    
    gains = {
        "pitch": {"P": 45.0, "I": 80.0, "D": 1.2, "F": 0.0},
        "roll": {"P": 40.0, "I": 70.0, "D": 1.0, "F": 0.0},
        "yaw": {"P": 60.0, "I": 90.0, "D": 0.0, "F": 0.0}
    }
    
    pid_p = {}
    pid_i = {}
    pid_d = {}
    pid_f = {}
    
    for axis, true_gyro, setpoint in [
        ("pitch", true_gyro_pitch, setpoint_pitch),
        ("roll", true_gyro_roll, setpoint_roll),
        ("yaw", true_gyro_yaw, setpoint_yaw)
    ]:
        err = setpoint - true_gyro
        pid_p[axis] = gains[axis]["P"] * err
        pid_i[axis] = gains[axis]["I"] * np.cumsum(err) * dt
        pid_i[axis] = np.clip(pid_i[axis], -100, 100)
        
        b_lp, a_lp = butter(1, 80.0 / (fs/2), btype='low')
        gyro_filtered = lfilter(b_lp, a_lp, true_gyro)
        
        gyro_dot = np.zeros_like(gyro_filtered)
        gyro_dot[1:] = np.diff(gyro_filtered) / dt
        pid_d[axis] = -gains[axis]["D"] * gyro_dot
        
        sp_dot = np.zeros_like(setpoint)
        sp_dot[1:] = np.diff(setpoint) / dt
        pid_f[axis] = gains[axis]["F"] * sp_dot
        
    mix_pitch = pid_p["pitch"] + pid_d["pitch"]
    mix_roll = pid_p["roll"] + pid_d["roll"]
    mix_yaw = pid_p["yaw"]
    
    motor_0 = np.clip(throttle + 0.001 * (mix_pitch + mix_roll - mix_yaw), 0.0, 1.0)
    motor_1 = np.clip(throttle + 0.001 * (-mix_pitch + mix_roll + mix_yaw), 0.0, 1.0)
    motor_2 = np.clip(throttle + 0.001 * (mix_pitch - mix_roll + mix_yaw), 0.0, 1.0)
    motor_3 = np.clip(throttle + 0.001 * (-mix_pitch - mix_roll - mix_yaw), 0.0, 1.0)
    
    battery_voltage = 25.2 - 2.5 * (throttle ** 2) - 0.1 * t
    
    gyro = {}
    for axis, true_gyro in [("pitch", true_gyro_pitch), ("roll", true_gyro_roll), ("yaw", true_gyro_yaw)]:
        rpm = 2000.0 + throttle * 23000.0
        freq_1x = rpm / 60.0
        
        vib = 1.0 * np.sin(2.0 * np.pi * freq_1x * t) + \
              0.5 * np.sin(2.0 * np.pi * (2.0 * freq_1x) * t) + \
              0.25 * np.sin(2.0 * np.pi * (3.0 * freq_1x) * t)
              
        sos_bp = butter(2, [225.0, 235.0], btype='bandpass', fs=fs, output='sos')
        white_noise = np.random.normal(0, 5.0, num_samples)
        frame_resonance = sosfilt(sos_bp, white_noise) * 5.0
        
        sensor_noise = np.random.normal(0, 0.8, num_samples)
        gyro[axis] = true_gyro + vib + frame_resonance + sensor_noise

    db = BlackboxDB(db_path)
    
    with sqlite3_connect_clean(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM telemetry")
        cursor.execute("DELETE FROM headers")
        conn.commit()
    
    db.write_header(
        firmware="Betaflight 2026.06",
        logging_rate=fs,
        hardware="F7_CUSTOM_OSD",
        gyro_rate=fs
    )
    
    rows = []
    for i in range(num_samples):
        rows.append((
            int(microseconds[i]),
            float(gyro["pitch"][i]), float(gyro["roll"][i]), float(gyro["yaw"][i]),
            float(setpoint_pitch[i]), float(setpoint_roll[i]), float(setpoint_yaw[i]),
            float(pid_p["pitch"][i]), float(pid_d["pitch"][i]), float(pid_i["pitch"][i]), float(pid_f["pitch"][i]),
            float(pid_p["roll"][i]), float(pid_d["roll"][i]), float(pid_i["roll"][i]), float(pid_f["roll"][i]),
            float(pid_p["yaw"][i]), float(pid_d["yaw"][i]), float(pid_i["yaw"][i]), float(pid_f["yaw"][i]),
            float(motor_0[i]), float(motor_1[i]), float(motor_2[i]), float(motor_3[i]),
            float(battery_voltage[i]), float(throttle[i])
        ))
        
    chunk_size = 5000
    for idx in range(0, len(rows), chunk_size):
        db.write_telemetry_batch(rows[idx:idx+chunk_size])
        
    print(f"Simulation completed. Wrote {num_samples} samples (2kHz) to {db_path}.")

def sqlite3_connect_clean(db_path):
    import sqlite3
    return sqlite3.connect(db_path)


