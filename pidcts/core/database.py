import sqlite3
from contextlib import closing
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
            with closing(sqlite3.connect(self.db_path)) as conn:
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

        with closing(sqlite3.connect(self.db_path)) as conn:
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
        with closing(sqlite3.connect(self.db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
            return cursor.fetchone() is not None

    def _has_column(self, table_name: str, column_name: str) -> bool:
        with closing(sqlite3.connect(self.db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute(f"PRAGMA table_info({table_name})")
            cols = [c[1] for c in cursor.fetchall()]
            return column_name in cols

    def get_available_segments(self) -> list:
        """
        Returns a list of dicts for all available flight log runs/segments in this database.
        [{'id': segment_id, 'segment_index': 0, 'label': 'Log 1/3 (Flight Run #1)'}, ...]
        """
        if not self._table_exists("headers"):
            return []

        with closing(sqlite3.connect(self.db_path)) as conn:
            cursor = conn.cursor()
            if self._has_column("headers", "raw_headers_json"):
                cursor.execute("SELECT id, segment_index, raw_headers_json FROM headers ORDER BY id ASC")
                rows = cursor.fetchall()
                segments = []
                import json
                for seg_id, seg_idx, raw_json in rows:
                    craft_name = "Craft"
                    try:
                        props = json.loads(raw_json)
                        craft_name = props.get("Craft name", props.get("craft_name", "Craft"))
                    except Exception:
                        pass
                    segments.append({
                        "id": seg_id,
                        "segment_index": seg_idx,
                        "craft_name": craft_name,
                        "label": f"Log Run #{seg_idx + 1 if seg_idx is not None else seg_id} ({craft_name})"
                    })
                return segments
            else:
                cursor.execute("SELECT id, firmware FROM headers ORDER BY id ASC")
                rows = cursor.fetchall()
                return [{"id": r[0], "segment_index": 0, "craft_name": "Simulated", "label": "Simulated Flight"}]

    def get_headers(self, segment_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
        if not self._table_exists("headers"):
            return None

        with closing(sqlite3.connect(self.db_path)) as conn:
            cursor = conn.cursor()
            
            if self._has_column("headers", "raw_headers_json"):
                if segment_id is not None:
                    cursor.execute("SELECT raw_headers_json FROM headers WHERE id = ?", (segment_id,))
                else:
                    cursor.execute("SELECT raw_headers_json FROM headers ORDER BY id ASC LIMIT 1")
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
                        "raw_properties": properties,
                        "craft_name": properties.get("Craft name", properties.get("craft_name", "Unknown_Craft"))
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
                        "raw_properties": {},
                        "craft_name": "Unknown_Craft"
                    }
                return None

    def get_telemetry_arrays(self, segment_id: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Retrieves telemetry records from SQLite and converts them into contiguous, 
        aligned NumPy ndarray memory blocks for vectorized digital signal processing.
        Filters by segment_id if provided.
        """
        is_parsed_bbl = self._table_exists("headers") and self._has_column("headers", "raw_headers_json")
        
        if is_parsed_bbl and self._table_exists("log_data"):
            with closing(sqlite3.connect(self.db_path)) as conn:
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
                
                if segment_id is not None and "segment_id" in cols_set:
                    query = f"SELECT {', '.join(select_parts)} FROM log_data WHERE segment_id = {int(segment_id)} ORDER BY id ASC"
                else:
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
            with closing(sqlite3.connect(self.db_path)) as conn:
                df = pd.read_sql_query("SELECT * FROM telemetry ORDER BY microseconds ASC", conn)
            return {
                col: np.ascontiguousarray(df[col].to_numpy(dtype=np.float64))
                for col in df.columns
            }
        
        raise ValueError("No telemetry data or log_data table found in SQLite database.")

    def write_header(self, firmware: str, logging_rate: int, hardware: str, gyro_rate: int) -> int:
        if self._table_exists("headers") and not self._has_column("headers", "firmware"):
            with closing(sqlite3.connect(self.db_path)) as conn:
                conn.execute("DROP TABLE headers")
            self._init_schema()

        with closing(sqlite3.connect(self.db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO headers (firmware, logging_rate, hardware, gyro_rate)
                VALUES (?, ?, ?, ?)
            """, (firmware, logging_rate, hardware, gyro_rate))
            conn.commit()
            return cursor.lastrowid

    def write_telemetry_batch(self, rows: list):
        with closing(sqlite3.connect(self.db_path)) as conn:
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


class BetaflightPresetParser:
    """
    Handles initialization of our dedicated, persistent community presets database.
    Provides utility methods to parse and isolate individual numeric CLI 'set' parameters.
    """
    def __init__(self, db_path="presets_persistent.db"):
        self.db_path = db_path
        self._init_tables()

    def _init_tables(self):
        """Initializes tables inside our dedicated, persistent database cache."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Primary metadata table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS community_presets (
                    preset_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    author TEXT,
                    category TEXT,
                    firmware_version TEXT,
                    description TEXT,
                    file_path TEXT UNIQUE
                )
            ''')
            
            # Associated parameter settings table (only numeric settings)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS preset_settings (
                    preset_id INTEGER,
                    setting_name TEXT,
                    setting_value REAL,
                    PRIMARY KEY (preset_id, setting_name),
                    FOREIGN KEY (preset_id) REFERENCES community_presets(preset_id)
                )
            ''')
            conn.commit()

    @staticmethod
    def parse_cli_parameters(cli_payload):
        """
        Parses raw CLI text payload. Extracts and returns a dictionary 
        of only numeric 'set' parameter assignments.
        """
        import re
        settings = {}
        # Match 'set setting_name = setting_value'
        set_re = re.compile(r'^\s*set\s+([a-zA-Z0-9_]+)\s*=\s*([a-zA-Z0-9_,\-]+)')

        for line in cli_payload.splitlines():
            line_str = line.strip()
            if line_str.startswith("set "):
                match = set_re.match(line_str)
                if match:
                    name = match.group(1).strip()
                    val_raw = match.group(2).strip()
                    try:
                        # Only preserve float representations (gains, frequencies, multipliers)
                        settings[name] = float(val_raw)
                    except ValueError:
                        # Skip string profiles, arrays, or VTX channels
                        pass
        return settings


class OnlinePresetScraper:
    """
    Surgically ingests Betaflight presets by parsing the pre-compiled
    official 'index.json' and downloading only the relevant CLI files on-demand.
    """
    INDEX_URL = "https://raw.githubusercontent.com/betaflight/firmware-presets/master/index.json"
    RAW_BASE_URL = "https://raw.githubusercontent.com/betaflight/firmware-presets/master/"

    def __init__(self, db_path="presets_persistent.db"):
        self.db_path = db_path
        self.parser = BetaflightPresetParser(db_path=self.db_path)

    def fetch_and_ingest_all_presets(self):
        """
        Fetches the pre-compiled index, filters for TUNE & FILTERS presets,
        downloads their CLI payloads, and populates the persistent database.
        """
        import requests
        print("Fetching official Betaflight Presets Index...")
        response = requests.get(self.INDEX_URL)
        if response.status_code != 200:
            raise RuntimeError(f"Failed to fetch index.json: HTTP {response.status_code}")

        index_data = response.json()
        presets_list = index_data.get("presets", [])
        print(f"Index loaded. Scanning {len(presets_list)} total community presets...")

        # Step 1: Filter for TUNE and FILTERS categories
        target_presets = [
            p for p in presets_list 
            if p.get("category") in ["TUNE", "FILTERS"]
        ]
        print(f"Filtered down to {len(target_presets)} target tuning and filtering presets.")

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Step 2: Surgically download CLI scripts and ingest
            for idx, preset in enumerate(target_presets):
                file_path = preset.get("fullPath") or preset.get("filePath")
                if not file_path:
                    continue

                raw_url = f"{self.RAW_BASE_URL}{file_path}"
                title = preset.get("title") or "Unknown Preset"
                author = preset.get("author") or "Unknown Author"
                category = preset.get("category") or "TUNE"
                
                # Handle firmware_version if array or string
                fw_val = preset.get("firmware_version") or preset.get("firmwareVersion") or "4.5"
                if isinstance(fw_val, list):
                    fw_str = ", ".join(str(x) for x in fw_val)
                else:
                    fw_str = str(fw_val)

                # Handle description if array or string
                desc_val = preset.get("description") or ""
                if isinstance(desc_val, list):
                    desc_str = "\n".join(str(x) for x in desc_val)
                else:
                    desc_str = str(desc_val)

                print(f"[{idx+1}/{len(target_presets)}] Fetching raw script: {title}")
                
                try:
                    raw_response = requests.get(raw_url)
                    if raw_response.status_code != 200:
                        print(f"⚠️ Warning: Failed to fetch CLI text for {title}")
                        continue

                    cli_payload = raw_response.text

                    # Insert metadata directly from pre-parsed index.json
                    cursor.execute('''
                        INSERT OR REPLACE INTO community_presets 
                        (title, author, category, firmware_version, description, file_path)
                        VALUES (?, ?, ?, ?, ?, ?)
                    ''', (
                        title,
                        author,
                        category,
                        fw_str,
                        desc_str,
                        file_path
                    ))
                    preset_id = cursor.lastrowid

                    # Parse and save individual CLI parameters
                    settings = self.parser.parse_cli_parameters(cli_payload)
                    for name, val in settings.items():
                        cursor.execute('''
                            INSERT OR REPLACE INTO preset_settings (preset_id, setting_name, setting_value)
                            VALUES (?, ?, ?)
                        ''', (preset_id, name, val))
                except Exception as e:
                    print(f"⚠️ Error ingesting {title}: {e}")

            conn.commit()
        print("Persistent Community Presets Database Synchronization Complete!")
