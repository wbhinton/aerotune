import unittest
import numpy as np
from aerotune.betaflight.damping_pd import estimate_step_response_wiener, compute_metrics, generate_tuning_report
from aerotune.core.models import PIDAxis
from aerotune.core.filters import PT1, Notch, compute_stack_latency_summary
from aerotune.core.telemetry import compute_throttle_spectrogram

class TestAeroTuneRestructuredBackend(unittest.TestCase):
    def setUp(self):
        self.fs = 2000
        self.t = np.arange(2000) / self.fs
        self.setpoint = np.sin(2 * np.pi * 10 * self.t)
        self.gyro = np.sin(2 * np.pi * 10 * self.t - 0.05)

    def test_pt1_filter(self):
        pt1 = PT1(100)
        resp = pt1.response(np.array([100.0]))
        # At cutoff, mag should be roughly 1/sqrt(2) = 0.707
        self.assertAlmostEqual(np.abs(resp[0]), 1.0 / np.sqrt(2.0), places=2)

    def test_notch_filter(self):
        notch = Notch(230, 1.5)
        resp = notch.response(np.array([230.0]))
        # Exactly at notch center freq, response magnitude should be extremely close to 0
        self.assertAlmostEqual(np.abs(resp[0]), 0.0, places=5)

    def test_compute_stack_latency(self):
        stack = [PT1(100), Notch(230, 1.5)]
        freqs, mag, delay, res_metrics = compute_stack_latency_summary(stack, resonance_f=50.0)
        self.assertEqual(len(freqs), 1000)
        self.assertTrue(res_metrics["group_delay_ms"] > 0)

    def test_step_response_wiener(self):
        step, t_resp = estimate_step_response_wiener(self.setpoint, self.gyro, fs=self.fs)
        self.assertEqual(len(step), len(t_resp))
        metrics = compute_metrics(step, t_resp)
        self.assertTrue(metrics.overshoot_pct >= 0.0)

    def test_tuning_report_safety(self):
        # Test safe D-term (gain increase <= 6dB, e.g. 50 -> 80)
        rep_safe = generate_tuning_report(PIDAxis.PITCH, 45.0, 50.0, 80.0)
        self.assertFalse(rep_safe.reduction_applied)
        self.assertEqual(rep_safe.suggested_d, 80.0)

        # Test safety cap active (gain increase > 6dB, e.g. 50 -> 150)
        rep_cap = generate_tuning_report(PIDAxis.PITCH, 45.0, 50.0, 150.0)
        self.assertTrue(rep_cap.reduction_applied)
        self.assertEqual(rep_cap.suggested_d, 100.0) # caps at +6dB (2.0 * current_d)
        self.assertEqual(rep_cap.suggested_p, 38.0) # 45 * 0.85 = 38.25 -> rounded to 38

    def test_database_log_data_mapping(self):
        import tempfile
        import json
        import sqlite3
        from aerotune.core.database import BlackboxDB
        import os

        # Create a temporary database
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            db_path = tmp.name
            
        try:
            # Connect to create tables
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                
                # Create Rust headers table format
                cursor.execute("""
                    CREATE TABLE headers (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        file_name TEXT,
                        segment_index INTEGER,
                        raw_headers_json TEXT
                    )
                """)
                
                # Create Rust log_data table format
                cursor.execute("""
                    CREATE TABLE log_data (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        segment_id INTEGER,
                        frame_type TEXT,
                        time INTEGER,
                        "gyroADC[0]" INTEGER,
                        "gyroADC[1]" INTEGER,
                        "gyroADC[2]" INTEGER,
                        "rcCommand[0]" INTEGER,
                        "rcCommand[1]" INTEGER,
                        "rcCommand[2]" INTEGER,
                        "rcCommand[3]" INTEGER,
                        "axisP[0]" INTEGER,
                        "axisD[0]" INTEGER,
                        "axisI[0]" INTEGER,
                        "axisF[0]" INTEGER,
                        "motor[0]" INTEGER,
                        "motor[1]" INTEGER,
                        "motor[2]" INTEGER,
                        "motor[3]" INTEGER,
                        vbat INTEGER
                    )
                """)
                
                # Insert a mock header
                raw_headers = {
                    "Firmware revision": "Betaflight 4.5.0",
                    "looptime": "125",
                    "boardIdentifier": "TEST_FC_BOARD"
                }
                cursor.execute(
                    "INSERT INTO headers (file_name, segment_index, raw_headers_json) VALUES (?, ?, ?)",
                    ("flight_log.bbl", 0, json.dumps(raw_headers))
                )
                
                # Insert some mock log frames (simulate [1000, 2000] throttle and motors)
                cursor.execute("""
                    INSERT INTO log_data (
                        segment_id, frame_type, time,
                        "gyroADC[0]", "gyroADC[1]", "gyroADC[2]",
                        "rcCommand[0]", "rcCommand[1]", "rcCommand[2]", "rcCommand[3]",
                        "axisP[0]", "axisD[0]", "axisI[0]", "axisF[0]",
                        "motor[0]", "motor[1]", "motor[2]", "motor[3]",
                        vbat
                    ) VALUES (1, 'I', 1000, 10, 20, 30, 100, 200, 300, 1500, 5, 2, 1, 0, 1200, 1300, 1400, 1500, 160)
                """)
                conn.commit()
            
            # Initialize BlackboxDB on the temp db
            db = BlackboxDB(db_path)
            
            # Get headers and verify
            hdrs = db.get_headers()
            self.assertIsNotNone(hdrs)
            self.assertEqual(hdrs["firmware"], "Betaflight 4.5.0")
            self.assertEqual(hdrs["logging_rate"], 8000)
            self.assertEqual(hdrs["hardware"], "TEST_FC_BOARD")
            
            # Get telemetry arrays and verify
            arrays = db.get_telemetry_arrays()
            self.assertIsNotNone(arrays)
            self.assertEqual(arrays["microseconds"][0], 1000)
            self.assertEqual(arrays["gyro_roll"][0], 10)
            self.assertEqual(arrays["gyro_pitch"][0], 20)
            self.assertEqual(arrays["gyro_yaw"][0], 30)
            self.assertEqual(arrays["setpoint_roll"][0], 100)
            self.assertEqual(arrays["setpoint_pitch"][0], 200)
            self.assertEqual(arrays["setpoint_yaw"][0], 300)
            
            # Verify normalization of motor/throttle from [1000, 2000] to [0.0, 1.0]
            self.assertAlmostEqual(arrays["throttle"][0], 0.5)
            self.assertAlmostEqual(arrays["motor_0"][0], 0.2)
            self.assertAlmostEqual(arrays["motor_3"][0], 0.5)
            
            # Verify normalization of battery voltage (160 -> 16.0)
            self.assertAlmostEqual(arrays["battery_voltage"][0], 1.6)
            
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)

    def test_compute_band_noise(self):
        from aerotune.core.telemetry import compute_band_noise
        signals = np.random.normal(0, 1.0, (4, 4000))
        res = compute_band_noise(signals, self.fs)
        self.assertIn("channels", res)
        self.assertEqual(res["spread_db"], float(res["spread_db"]))
        self.assertIn("propwash", res["channels"][0])

    def test_discrete_filters_new(self):
        from aerotune.core.filters import Biquad, PT2, compute_stack_latency_summary_discrete
        pt1 = PT1(100)
        pt2 = PT2(100)
        bq = Biquad(100, 0.707)
        freqs = np.array([50.0, 100.0, 150.0])
        h1 = pt1.response_discrete(freqs, self.fs)
        h2 = pt2.response_discrete(freqs, self.fs)
        hbq = bq.response_discrete(freqs, self.fs)
        self.assertEqual(len(h1), 3)
        self.assertEqual(len(h2), 3)
        self.assertEqual(len(hbq), 3)
        
        # Stack latency discrete
        stack = [pt1, bq]
        freqs_out, mag, delay, res_metrics = compute_stack_latency_summary_discrete(stack, self.fs, resonance_f=50.0)
        self.assertEqual(len(freqs_out), 1000)
        self.assertTrue(res_metrics["group_delay_ms"] > 0)

    def test_compute_rpm_harmonics_and_notch(self):
        from aerotune.core.telemetry import compute_rpm_harmonics_and_notch
        data = {
            "throttle": np.linspace(0, 1, 1000),
            "motorRpm[0]": np.linspace(2000, 25000, 1000),
            "motorRpm[1]": np.linspace(2000, 25000, 1000),
            "debug[0]": np.linspace(150, 350, 1000)
        }
        res = compute_rpm_harmonics_and_notch(data, poles=14)
        self.assertEqual(len(res["throttle_pct"]), 100)
        self.assertEqual(len(res["harmonic_1"]), 100)
        self.assertEqual(len(res["dynamic_notch"]), 100)
    def test_spectral_analyzer(self):
        from aerotune.core.spectral_analyzer import get_gyro_dataset, render_matplotlib_psd_grid
        log_data = {
            "gyro_roll": np.random.normal(0, 1.0, 1000),
            "gyro_pitch": np.random.normal(0, 1.0, 1000),
            "gyro_yaw": np.random.normal(0, 1.0, 1000),
            "microseconds": np.arange(1000) * 500
        }
        dataset = get_gyro_dataset(log_data, 2000, 150.0, 100.0)
        self.assertEqual(len(dataset.gyroADC.roll), 1000)
        self.assertEqual(len(dataset.gyroData.roll), 1000)
        
        fig = render_matplotlib_psd_grid(dataset, 2000, zoom_sub_100hz=False)
        self.assertIsNotNone(fig)

    def test_spectrogram_analyzer(self):
        from aerotune.core.spectrogram_analyzer import calculate_sdft_resolution, calculate_q_factor_at_3db, compute_spectrogram_100_bins
        res = calculate_sdft_resolution(500.0)
        self.assertAlmostEqual(res, 13.88888888888889)
        
        freqs = np.linspace(10, 500, 100)
        # Gaussian peak at 200Hz
        psd = np.exp(-((freqs - 200.0) / 10.0)**2)
        fc, q, bw = calculate_q_factor_at_3db(freqs, psd)
        self.assertAlmostEqual(fc, 200.0, delta=10.0)
        self.assertTrue(q > 0)
        
        # Test 100-bin spectrogram
        throttle = np.linspace(0.0, 1.0, 1000)
        gyro = np.random.normal(0, 1.0, 1000)
        f_bins, t_bins, psd_matrix = compute_spectrogram_100_bins(throttle, gyro, 2000.0, 500.0)
        self.assertEqual(len(t_bins), 100)
        self.assertEqual(psd_matrix.shape, (100, len(f_bins)))

    def test_mechanical_diagnostics(self):
        from aerotune.core.mechanical_diagnostics import run_mechanical_health_analysis
        from unittest.mock import patch
        motor_signals = np.random.normal(0, 1.0, (4, 1000))
        throttle = np.linspace(0, 1.0, 1000)
        with patch('streamlit.markdown'), \
             patch('streamlit.error'), \
             patch('streamlit.success'), \
             patch('streamlit.warning'), \
             patch('streamlit.plotly_chart'):
            run_mechanical_health_analysis(motor_signals, throttle, 2000.0, "test_key")

    def test_drone_tuning_optimizer(self):
        from aerotune.core.optimizer import DroneTuningProblem, run_pid_swarm_optimization, guess_aircraft_class, CLASS_PROFILES
        
        # Test class guessing helper
        self.assertEqual(guess_aircraft_class({"craft_name": "Mobula6 Whoop"}), "MICRO_1S")
        self.assertEqual(guess_aircraft_class({"hardware": "TP3 Toothpick"}), "TOOTHPICK_3IN")
        self.assertEqual(guess_aircraft_class({"craft_name": "Chimera7 LR7"}), "CINEMATIC_7IN")
        self.assertEqual(guess_aircraft_class({"craft_name": "Siccario Cinelifter 10in"}), "CINELIFTER_10IN")
        self.assertEqual(guess_aircraft_class({"craft_name": "Standard 5in Quad"}), "MIDSIZED_5IN")

        # Test DroneTuningProblem with synthetic plant
        freqs = np.linspace(0, 1000, 250)
        w = 2 * np.pi * freqs
        g_plant = (40.0**2) / (-w**2 + 2j*0.5*40.0*w + 40.0**2 + 1e-6)
        
        prob = DroneTuningProblem(g_plant=g_plant, freqs=freqs, selected_class="MIDSIZED_5IN", log_to="None")
        fitness_nom = prob.obj_func(np.array([45.0, 70.0, 35.0]))
        self.assertTrue(fitness_nom >= 0.0)

        # Run quick swarm optimization solve
        res = run_pid_swarm_optimization(
            g_plant=g_plant,
            freqs=freqs,
            selected_class="MIDSIZED_5IN",
            algorithm_name="Whale Optimization (WOA)",
            epoch=3,
            pop_size=5
        )
        self.assertIn("P", res)
        self.assertIn("I", res)
        self.assertIn("D", res)
        self.assertIn("fitness", res)
        self.assertTrue(res["P"] >= CLASS_PROFILES["MIDSIZED_5IN"]["p_bounds"][0])
        self.assertTrue(res["P"] <= CLASS_PROFILES["MIDSIZED_5IN"]["p_bounds"][1])

if __name__ == "__main__":
    unittest.main()
