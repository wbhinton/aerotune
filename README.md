# AeroTune: FPV Telemetry Tuning Suite

AeroTune is a modern, high-performance, open-source FPV telemetry analysis and digital signal processing suite. Designed as a Python-based alternative to bloated MATLAB/Octave environments, AeroTune leverages the NumPy/SciPy stack and Streamlit to provide real-time, interactive insights for tuning high-frequency flight controllers (e.g. Betaflight 2026.06).

---

## Key Features

- **High-Throughput SQLite Ingestion**: Seamless, contiguous memory alignment for time-series telemetry querying.
- **Wiener Deconvolution**: Extracts clean airframe step-responses from pilot stick inputs, providing rise-time, overshoot, and settling time metrics.
- **Tuning Safety Reports**: Enforces Betaflight safety guidelines including a 250-cap on D-term to prevent motor thermal runaway.
- **Spectral Density Spectrogram**: 2D Throttle vs. Frequency spectrogram with harmonic motor vibration overlays.
- **Modeled Filter Stack**: Model Phase/Group Delay across multiple filters (PT1, PT2, Biquad, Notch, RPMNotch, YawLP).
- **WebGL 3D Flight Topography**: Plotly-powered 3D command space maps.
- **Command Line Interface**: Lightweight CLI to generate simulated flight logs and launch the local Streamlit dashboard.

---

## Directory Structure

```
├── aerotune/
│   ├── core/
│   │   ├── database.py     # SQLite database interface & memory mapping
│   │   ├── models.py       # Pydantic schemas for type safety
│   │   ├── telemetry.py    # Frequency calculation & Welch heatmaps
│   │   ├── filters.py      # Transfer functions & latency summaries
│   │   └── simulate.py     # High-fidelity 2kHz flight log generator
│   └── betaflight/
│       └── damping_pd.py   # Deconvolution & safety tuning logic
├── tests/
│   └── test_backend.py     # Unit test suite
├── cli.py                  # CLI Entry point
├── streamlit_app.py        # Streamlit dashboard
├── requirements.txt        # Package dependencies
└── LICENSE                 # MIT License
```

---

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone git@github.com:wbhinton/aerotune.git
   cd aerotune
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate a simulated flight log**:
   ```bash
   python3 cli.py simulate
   ```

4. **Launch the Streamlit dashboard**:
   ```bash
   python3 cli.py run
   ```

---

## Verification

To run unit tests verifying mathematical correctness of filters, deconvolution, and safety capping:
```bash
python3 -m unittest discover -s tests
```

---

## License

This project is licensed under the GNU General Public License v3.0 (GPL-3.0) - see the [LICENSE](LICENSE) file for details.
