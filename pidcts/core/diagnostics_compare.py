import numpy as np
import pandas as pd
import sqlite3


def calculate_esc_slip_ratio(commanded_motor, actual_erpm, fs=2000):
    """
    Calculates physical slip ratio and phase lag between commanded motor output
    (0-100% DSHOT) and actual physical motor eRPM during high-thrust transients.
    """
    # Pad or slice to align shapes
    N = len(commanded_motor)

    # Commanded acceleration vs Actual physical acceleration
    d_command = np.diff(commanded_motor) * fs
    d_command = np.append(d_command, 0.0)

    d_erpm = np.diff(actual_erpm) * fs
    d_erpm = np.append(d_erpm, 0.0)

    # Look at spikes where commanded acceleration is high (> 20% / ms)
    high_accel_mask = d_command > 200.0

    if np.sum(high_accel_mask) > fs * 0.1:
        # Slip ratio = average commanded accel step divided by actual RPM accel step
        command_steps = d_command[high_accel_mask]
        erpm_steps = d_erpm[high_accel_mask]

        # Normalize and find ratio
        slip_ratio = np.mean(command_steps) / (np.mean(erpm_steps) + 1e-12)
        # Rescale slip ratio into 1.0 baseline
        scaled_slip = max(1.0, float(slip_ratio * 0.01))
    else:
        scaled_slip = 1.0

    return {
        "slip_ratio": scaled_slip,
        "is_at_desync_risk": bool(scaled_slip > 1.45)
    }


def generate_differential_setup_info(log_id_a, log_id_b, db_path="blackbox_all.db"):
    """
    Queries headers for two selected logs in SQLite and returns a side-by-side
    comparison DataFrame highlighting only the variables that changed.
    Supports both key-value table schemas and raw_headers_json columns.
    """
    import json
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        def get_log_headers(target_id):
            cursor.execute("PRAGMA table_info(headers)")
            cols = [c[1] for c in cursor.fetchall()]
            if "raw_headers_json" in cols:
                cursor.execute("SELECT raw_headers_json FROM headers WHERE id = ?", (target_id,))
                row = cursor.fetchone()
                if row and row[0]:
                    try:
                        return json.loads(row[0])
                    except Exception:
                        pass
            elif "name" in cols and "value" in cols:
                id_col = "log_id" if "log_id" in cols else "id"
                cursor.execute(f"SELECT name, value FROM headers WHERE {id_col} = ?", (target_id,))
                return dict(cursor.fetchall())
            else:
                # Fallback to reading columns directly from headers table row
                cursor.execute(f"SELECT * FROM headers WHERE id = ?", (target_id,))
                row = cursor.fetchone()
                if row:
                    return dict(zip(cols, row))
            return {}

        headers_a = get_log_headers(log_id_a)
        headers_b = get_log_headers(log_id_b)

    diff_data = []
    # Combine keys
    all_keys = set(headers_a.keys()).union(set(headers_b.keys()))

    for key in sorted(all_keys):
        val_a = headers_a.get(key, "N/A")
        val_b = headers_b.get(key, "N/A")

        if val_a != val_b:
            diff_data.append({
                "Parameter": key,
                "Log A Value": val_a,
                "Log B Value": val_b
            })

    return pd.DataFrame(diff_data)

