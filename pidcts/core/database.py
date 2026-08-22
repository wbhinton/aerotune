import sqlite3
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

class BlackboxDB:
    """
    SQLite interface to ingest and retrieve high-frequency (2kHz) telemetry logs.
    Expected buffer format for 2kHz telemetry:
    Columns are loaded as contiguous float64 or float32 arrays in memory to optimize DSP throughput.
    """
    def __init__(self, db_path: str = "blackbox_all.db"):
        self.db_path = db_path
        self._init_schema()

    def _init_schema(self):
        # We only create these tables if they don't exist and are not conflictual
        if not self._table_exists("headers") or self._has_column("headers", "firmware"):
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS headers (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        firmware TEXT,
                        logging_rate INTEGER,
                        hardware TEXT,
                        gyro_rate INTEGER
                    )
                """)
                conn.commit()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS telemetry (
                    microseconds INTEGER PRIMARY KEY,
                    gyro_pitch REAL,
                    gyro_roll REAL,
                    gyro_yaw REAL,
                    setpoint_pitch REAL,
                    setpoint_roll REAL,
                    setpoint_yaw REAL,
                    pid_p_pitch REAL,
                    pid_d_pitch REAL,
                    pid_i_pitch REAL,
                    pid_f_pitch REAL,
                    pid_p_roll REAL,
                    pid_d_roll REAL,
                    pid_i_roll REAL,
                    pid_f_roll REAL,
                    pid_p_yaw REAL,
                    pid_d_yaw REAL,
                    pid_i_yaw REAL,
                    pid_f_yaw REAL,
                    motor_0 REAL,
                    motor_1 REAL,
                    motor_2 REAL,
                    motor_3 REAL,
                    battery_voltage REAL,
                    throttle REAL
                )
            """)
            conn.commit()

    def _table_exists(self, table_name: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
            return cursor.fetchone() is not None

    def _has_column(self, table_name: str, column_name: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(f"PRAGMA table_info({table_name})")
            cols = [c[1] for c in cursor.fetchall()]
            return column_name in cols

    def get_headers(self) -> Optional[Dict[str, Any]]:
        if not self._table_exists("headers"):
            return None

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if self._has_column("headers", "raw_headers_json"):
                cursor.execute("SELECT raw_headers_json FROM headers ORDER BY id DESC LIMIT 1")
                row = cursor.fetchone()
                if row:
                    import json
                    properties = json.loads(row[0])
                    fw = properties.get("Firmware revision", properties.get("Firmware type", "Betaflight"))
                    
                    looptime = properties.get("looptime")
                    logging_rate = 2000
                    if looptime:
                        try:
                            logging_rate = 1_000_000 // int(looptime)
                        except Exception:
                            pass
                            
                    hardware = properties.get("boardIdentifier", properties.get("Craft name", "F7_CUSTOM_OSD"))
                    return {
                        "firmware": fw,
                        "logging_rate": logging_rate,
                        "hardware": hardware,
                        "gyro_rate": logging_rate,
                        "raw_properties": properties
                    }
                return None
            else:
                cursor.execute("SELECT firmware, logging_rate, hardware, gyro_rate FROM headers ORDER BY id DESC LIMIT 1")
                row = cursor.fetchone()
                if row:
                    return {
                        "firmware": row[0],
                        "logging_rate": row[1],
                        "hardware": row[2],
                        "gyro_rate": row[3],
                        "raw_properties": {}
                    }
                return None

    def get_telemetry_arrays(self) -> Dict[str, np.ndarray]:
        """
        Retrieves telemetry records from SQLite and converts them into contiguous, 
        aligned NumPy ndarray memory blocks for vectorized digital signal processing.
        """
        is_parsed_bbl = self._table_exists("headers") and self._has_column("headers", "raw_headers_json")
        
        if is_parsed_bbl and self._table_exists("log_data"):
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(log_data)")
                db_cols = [c[1] for c in cursor.fetchall()]
                cols_set = set(db_cols)
                
                # Helper to find dynamic columns matching axis patterns
                def find_cols(prefixes):
                    for prefix in prefixes:
                        if f"{prefix}[0]" in cols_set:
                            return [f"{prefix}[0]", f"{prefix}[1]", f"{prefix}[2]"]
                    return None
                    
                gyro_mapped = find_cols(["gyroADC", "gyroRaw", "axisRate"])
                setpoint_mapped = find_cols(["setpoint", "rcCommand"])
                pid_p_mapped = find_cols(["axisP"])
                pid_i_mapped = find_cols(["axisI"])
                pid_d_mapped = find_cols(["axisD"])
                pid_f_mapped = find_cols(["axisF"])
                
                def get_or_zeros(mapped_list, index):
                    if mapped_list and index < len(mapped_list):
                        col_name = mapped_list[index]
                        if col_name in cols_set:
                            return f'"{col_name}"'
                    return "0.0"
                    
                time_col = "time" if "time" in cols_set else ("time (us)" if "time (us)" in cols_set else None)
                
                vbat_col = None
                for col in db_cols:
                    if "vbat" in col.lower():
                        vbat_col = col
                        break
                        
                throttle_col = None
                if "rcCommand[3]" in cols_set:
                    throttle_col = "rcCommand[3]"
                elif "throttle" in cols_set:
                    throttle_col = "throttle"
                else:
                    for col in db_cols:
                        if "throttle" in col.lower():
                            throttle_col = col
                            break
                            
                select_parts = []
                select_parts.append(f'"{time_col}" AS microseconds' if time_col else "0 AS microseconds")
                
                # BBL axes typically: 0=Roll, 1=Pitch, 2=Yaw
                select_parts.append(f'{get_or_zeros(gyro_mapped, 0)} AS gyro_roll')
                select_parts.append(f'{get_or_zeros(gyro_mapped, 1)} AS gyro_pitch')
                select_parts.append(f'{get_or_zeros(gyro_mapped, 2)} AS gyro_yaw')
                
                select_parts.append(f'{get_or_zeros(setpoint_mapped, 0)} AS setpoint_roll')
                select_parts.append(f'{get_or_zeros(setpoint_mapped, 1)} AS setpoint_pitch')
                select_parts.append(f'{get_or_zeros(setpoint_mapped, 2)} AS setpoint_yaw')
                
                select_parts.append(f'{get_or_zeros(pid_p_mapped, 0)} AS pid_p_roll')
                select_parts.append(f'{get_or_zeros(pid_p_mapped, 1)} AS pid_p_pitch')
                select_parts.append(f'{get_or_zeros(pid_p_mapped, 2)} AS pid_p_yaw')
                
                select_parts.append(f'{get_or_zeros(pid_d_mapped, 0)} AS pid_d_roll')
                select_parts.append(f'{get_or_zeros(pid_d_mapped, 1)} AS pid_d_pitch')
                select_parts.append(f'{get_or_zeros(pid_d_mapped, 2)} AS pid_d_yaw')
                
                select_parts.append(f'{get_or_zeros(pid_i_mapped, 0)} AS pid_i_roll')
                select_parts.append(f'{get_or_zeros(pid_i_mapped, 1)} AS pid_i_pitch')
                select_parts.append(f'{get_or_zeros(pid_i_mapped, 2)} AS pid_i_yaw')
                
                select_parts.append(f'{get_or_zeros(pid_f_mapped, 0)} AS pid_f_roll')
                select_parts.append(f'{get_or_zeros(pid_f_mapped, 1)} AS pid_f_pitch')
                select_parts.append(f'{get_or_zeros(pid_f_mapped, 2)} AS pid_f_yaw')
                
                select_parts.append('"motor[0]" AS motor_0' if "motor[0]" in cols_set else "0.0 AS motor_0")
                select_parts.append('"motor[1]" AS motor_1' if "motor[1]" in cols_set else "0.0 AS motor_1")
                select_parts.append('"motor[2]" AS motor_2' if "motor[2]" in cols_set else "0.0 AS motor_2")
                select_parts.append('"motor[3]" AS motor_3' if "motor[3]" in cols_set else "0.0 AS motor_3")
                
                select_parts.append(f'"{vbat_col}" AS battery_voltage' if vbat_col else "22.2 AS battery_voltage")
                select_parts.append(f'"{throttle_col}" AS throttle' if throttle_col else "0.0 AS throttle")
                
                # Dynamically include any motorRpm, erpm, rpm, debug, gyroADC, or gyroData columns
                for col in db_cols:
                    col_lower = col.lower()
                    if any(x in col_lower for x in ["rpm", "erpm", "debug", "gyroadc", "gyrodata"]) and col not in [vbat_col, throttle_col]:
                        select_parts.append(f'"{col}" AS "{col}"')
                
                query = f"SELECT {', '.join(select_parts)} FROM log_data ORDER BY id ASC"
                df = pd.read_sql_query(query, conn)
                
            result = {}
            for col in df.columns:
                arr = df[col].to_numpy(dtype=np.float64)
                result[col] = np.ascontiguousarray(arr)
                
            # Clean outlier spikes (corrupted frames or delta anomalies)
            for col in ["gyro_roll", "gyro_pitch", "gyro_yaw", "setpoint_roll", "setpoint_pitch", "setpoint_yaw"]:
                if col in result:
                    arr = result[col]
                    spike_indices = np.where(np.abs(arr) > 5000.0)[0]
                    if len(spike_indices) > 0:
                        for idx in spike_indices:
                            if idx > 0:
                                arr[idx] = arr[idx - 1]
                            else:
                                arr[idx] = 0.0
                                
            # Normalize motor and throttle from [1000, 2000] to [0.0, 1.0] range
            for key in ["motor_0", "motor_1", "motor_2", "motor_3", "throttle"]:
                if key in result:
                    arr = result[key]
                    if len(arr) > 0 and np.max(arr) > 2.0:
                        normalized = (arr - 1000.0) / 1000.0
                        result[key] = np.ascontiguousarray(np.clip(normalized, 0.0, 1.0))
                        
            # Normalize battery voltage if it is in centivolts
            if "battery_voltage" in result:
                arr = result["battery_voltage"]
                if len(arr) > 0 and np.max(arr) > 100.0:
                    result["battery_voltage"] = np.ascontiguousarray(arr / 100.0)
                    
            return result

        elif self._table_exists("telemetry"):
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query("SELECT * FROM telemetry ORDER BY microseconds ASC", conn)
            return {
                col: np.ascontiguousarray(df[col].to_numpy(dtype=np.float64))
                for col in df.columns
            }
        
        raise ValueError("No telemetry data or log_data table found in SQLite database.")

    def write_header(self, firmware: str, logging_rate: int, hardware: str, gyro_rate: int) -> int:
        if self._table_exists("headers") and not self._has_column("headers", "firmware"):
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DROP TABLE headers")
            self._init_schema()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO headers (firmware, logging_rate, hardware, gyro_rate)
                VALUES (?, ?, ?, ?)
            """, (firmware, logging_rate, hardware, gyro_rate))
            conn.commit()
            return cursor.lastrowid

    def write_telemetry_batch(self, rows: list):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.executemany("""
                INSERT OR REPLACE INTO telemetry (
                    microseconds, gyro_pitch, gyro_roll, gyro_yaw,
                    setpoint_pitch, setpoint_roll, setpoint_yaw,
                    pid_p_pitch, pid_d_pitch, pid_i_pitch, pid_f_pitch,
                    pid_p_roll, pid_d_roll, pid_i_roll, pid_f_roll,
                    pid_p_yaw, pid_d_yaw, pid_i_yaw, pid_f_yaw,
                    motor_0, motor_1, motor_2, motor_3,
                    battery_voltage, throttle
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)
            conn.commit()
