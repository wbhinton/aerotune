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

    def get_headers(self) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT firmware, logging_rate, hardware, gyro_rate FROM headers ORDER BY id DESC LIMIT 1")
            row = cursor.fetchone()
            if row:
                return {
                    "firmware": row[0],
                    "logging_rate": row[1],
                    "hardware": row[2],
                    "gyro_rate": row[3]
                }
            return None

    def get_telemetry_arrays(self) -> Dict[str, np.ndarray]:
        """
        Retrieves telemetry records from SQLite and converts them into contiguous, 
        aligned NumPy ndarray memory blocks for vectorized digital signal processing.
        """
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query("SELECT * FROM telemetry ORDER BY microseconds ASC", conn)
        
        # Ensure contiguous array structure
        return {
            col: np.ascontiguousarray(df[col].to_numpy(dtype=np.float64))
            for col in df.columns
        }

    def write_header(self, firmware: str, logging_rate: int, hardware: str, gyro_rate: int) -> int:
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
