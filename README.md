# AeroTune

**FPV / UAV flight‑tuning analysis suite.** A modern, Python‑based alternative to the
MATLAB/Octave tools (PIDToolbox, PIDScope) for tuning Betaflight and INAV flight
controllers from blackbox logs. A compiled Rust parser decodes raw logs into SQLite
for fast ingestion; a Streamlit + Plotly dashboard turns the telemetry into
step‑response analysis, spectral / filter tuning, and safety diagnostics.

> Formerly *PIDCTS* ("PID CLI Tuning Suite"). The Python package is `aerotune/`.

---

## What it does

Load one or more blackbox logs (or a synthetic one) and work through six tabs:

| Tab | Purpose |
|---|---|
| **Time Domain & Topography** | Setpoint‑vs‑gyro and per‑term PID contribution traces; a 3D stick‑input‑vs‑response topography map. Per‑axis sub‑tabs. |
| **Spectral & Noise Analysis** | Raw‑vs‑filtered PSD grid + aliasing/latency check. A per‑axis analysis view selector: **Throttle Map** (throttle‑binned spectrogram, raw + filtered + Δ‑attenuation, with RPM/notch overlays), **Time Map** (true STFT spectrogram), **Noise Sources** (NMF source separation of the throttle×frequency grid), **Order Domain** (eRPM angular‑domain resampling → motor‑order spectrum), **Peak Fit** (`find_peaks` + Lorentzian fits with a bootstrap PSD confidence band). Plus per‑motor mechanical‑health diagnostics. |
| **Step Response & Tuning** | *Log Analysis* — Wiener‑deconvolution step response (rise / overshoot / settling), PID & gain‑ratio report, SmartTune advice, optional bootstrap confidence intervals. *Simulator* — closed‑loop digital‑twin sandbox with a mealpy swarm PID auto‑tuner (WOA / GWO / PSO / SA), PT2 parametric + non‑parametric prediction, RLS adaptive calibration, and Run‑N+1 target overlay. |
| **Filter Tuning** | One place to design and evaluate the gyro filter stack, per axis. **Advisor** — fits the measured noise, recommends notches, and plots the closed‑loop **noise‑vs‑delay Pareto front** with a recommended operating point + one‑click apply. **Design** — unified LPF1 (static ↔ dynamic/throttle‑tracking toggle), LPF2, dynamic + static notch. **Response** — merged attenuation / group‑delay curve with the log baseline, HF‑noise risk zone, and an F_osc marker that defaults to the measured airframe resonance. **Diagnostics** — latency traffic light, rejection at the noise peak, PT1‑vs‑Biquad table. **Validate** — apply the stack to the recorded gyro and show the real before/after PSD. Optional Betaflight‑accurate PT2/PT3 cutoff‑correction model. |
| **Advanced Diagnostics** | Nested tabs: Bode stability margins (with a plant‑estimate coherence quality band), battery‑sag step‑response degradation, propwash severity + TPA breakpoint, RC‑link jitter + ESC slip, and a two‑log config diff. |
| **Preset Advisor** | Matches your active PID ratios and filter multipliers against Betaflight's community preset database; side‑by‑side ratio charts and parameter diffs, plus a preset‑vs‑preset comparator. |

Firmware‑aware throughout: a router reads the log headers to switch between
Betaflight and INAV scaling / control‑loop structure (PID vs. PIFF), and the
workspace adapts for multirotor, fixed‑wing, rover, and boat platforms.

---

## Analysis engine

Pure NumPy / SciPy / scikit‑learn / numba, unit‑tested independently of the UI:

- **`aerotune/core/noise_analysis.py`** — robust median / multitaper (DPSS) Welch,
  coherence‑weighted FRF estimation (`estimate_frf`), STFT spectrograms, eRPM
  order tracking, spectral‑peak detection with Lorentzian fitting, NMF source
  separation, and circular‑block bootstrap confidence intervals.
- **`aerotune/core/filter_design.py`** — Betaflight‑faithful PTn lowpass math
  (`bf_ptn_response`), analytic group delay, the closed‑loop gyro‑noise → motor
  transfer `T_n = C·H / (1 + C·H·G)`, the noise/delay Pareto sweep, and
  peak‑driven notch recommendation.
- **`aerotune/core/simulator.py` / `optimizer.py`** — non‑parametric plant
  extraction, PT2 fitting, RLS calibration, and the constrained mealpy swarm PID
  optimizer (ITAE + phase‑margin + HF‑noise ceiling + class‑ratio penalties).
- **`aerotune/betaflight/` , `aerotune/inav/`** — firmware‑specific scaling
  constants, slider‑to‑gain formulas, and filter models.

---

## Architecture

```
raw .bbl/.bfl  ──►  blackbox-parser (Rust)  ──►  SQLite  ──►  aerotune.core.database
                                                                     │
                                                                     ▼
                                       NumPy telemetry arrays ──► DSP / analysis modules
                                                                     │
                                                                     ▼
                                                            streamlit_app.py (dashboard)
```

```
├── aerotune/
│   ├── core/
│   │   ├── database.py            # SQLite ingest + NumPy array normalization
│   │   ├── models.py              # Pydantic schemas (PIDConfig, metrics, reports)
│   │   ├── router.py              # firmware / platform detection
│   │   ├── telemetry.py           # sample-rate, band noise, throttle spectrograms
│   │   ├── spectral_analyzer.py   # raw-vs-filtered PSD grid, aliasing/latency check
│   │   ├── spectrogram_analyzer.py# 100-bin throttle spectrogram, Q-factor
│   │   ├── noise_analysis.py      # FRF, STFT, order tracking, peak fit, NMF, bootstrap
│   │   ├── filters.py             # PT1/PT2/Biquad/Notch/RPMNotch transfer functions
│   │   ├── filter_design.py       # BF-accurate PTn, group delay, noise/delay Pareto
│   │   ├── test_signal.py         # numba-JIT offline filter sandbox
│   │   ├── simulator.py           # digital-twin step-response prediction
│   │   ├── optimizer.py           # mealpy swarm PID auto-tuner
│   │   ├── bode_sag.py            # Bode margins, vbat gain degradation
│   │   ├── maneuver_quality.py    # propwash / TPA / RC jitter
│   │   ├── mechanical_diagnostics.py
│   │   ├── diagnostics_compare.py # ESC slip, config diff
│   │   └── simulate.py            # synthetic 2 kHz flight-log generator
│   ├── betaflight/damping_pd.py   # Wiener deconvolution + D-term safety cap
│   └── inav/                      # PIFF controller, INAV filter pipeline, EZ-Tune
├── blackbox-parser/              # Rust log decoder (cargo)
├── tests/                        # unittest suite (backend + noise/filter engine)
├── cli.py                        # CLI entry point
├── streamlit_app.py              # dashboard
└── pixi.toml                     # environment & tasks
```

---

## Setup

The project uses [pixi](https://pixi.sh) (conda‑forge) for a reproducible environment.

```bash
git clone git@github.com:wbhinton/aerotune.git
cd aerotune
pixi install          # creates the env from pixi.toml (numpy, scipy, streamlit,
                      # plotly, pydantic, scikit-learn, numba, mealpy, …)
pixi run build-parser # compile the Rust blackbox-parser (needs cargo)
```

<details>
<summary>pip fallback</summary>

```bash
pip install -r requirements.txt
```
(pixi is preferred — `requirements.txt` is kept roughly in sync but the Rust
parser still needs `cargo`.)
</details>

---

## Usage

```bash
pixi run simulate                       # generate a synthetic 2 kHz flight log
pixi run run                            # launch the dashboard (http://localhost:8501)
pixi run parse -i flight.bbl -o log.db   # decode a real log into SQLite
pixi run python cli.py sync-presets     # pull the community preset database
```

Or directly: `python cli.py {simulate|run|parse|sync-presets}`.

In the dashboard, upload one or more `.bbl` / `.txt` logs from the sidebar (or use
the bundled *Simulated Flight*), pick which logs to compare, confirm the aircraft
class, and work through the tabs.

No flight logs or databases ship with the repo. Use the simulator, or keep your own
logs in a local `logs/` folder (git‑ignored); parsed SQLite databases (`*.db`) are
git‑ignored too.

---

## Tests

```bash
pixi run test
# or: python -m unittest discover -s tests
```

Covers filter transfer functions, Wiener deconvolution, the D‑term safety cap, and
the noise‑analysis / filter‑design engine (peak fitting, coherence FRF, order
tracking, NMF, bootstrap CIs, Betaflight PTn math, the noise/delay Pareto).

---

## License

GNU General Public License v3.0 (GPL‑3.0) — see [LICENSE](LICENSE).
