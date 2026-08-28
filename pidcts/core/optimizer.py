import numpy as np
from mealpy import Problem, FloatVar
from mealpy.swarm_based import WOA, GWO, PSO
from mealpy.physics_based import SA
from typing import Dict, Any, Tuple, Optional

# Core Betaflight gain scaling constants
BF_P_SCALE = 0.032029
BF_I_SCALE = 0.244381
BF_D_SCALE = 0.000529

CLASS_PROFILES: Dict[str, Dict[str, Any]] = {
    "MICRO_1S": {
        "p_bounds": (30.0, 80.0),
        "i_bounds": (40.0, 110.0),
        "d_bounds": (25.0, 75.0),
        "pd_ratio": (0.90, 1.25),
        "pi_ratio": (0.40, 1.25)
    },
    "TOOTHPICK_3IN": {
        "p_bounds": (30.0, 75.0),
        "i_bounds": (50.0, 110.0),
        "d_bounds": (25.0, 55.0),
        "pd_ratio": (0.95, 1.45),
        "pi_ratio": (0.45, 0.85)
    },
    "MIDSIZED_5IN": {
        "p_bounds": (30.0, 80.0),
        "i_bounds": (60.0, 135.0),
        "d_bounds": (25.0, 70.0),
        "pd_ratio": (1.00, 1.50),
        "pi_ratio": (0.35, 0.80)
    },
    "CINEMATIC_7IN": {
        "p_bounds": (25.0, 90.0),
        "i_bounds": (50.0, 140.0),
        "d_bounds": (20.0, 65.0),
        "pd_ratio": (0.80, 1.70),
        "pi_ratio": (0.30, 0.75)
    },
    "CINELIFTER_10IN": {
        "p_bounds": (20.0, 100.0),
        "i_bounds": (40.0, 160.0),
        "d_bounds": (15.0, 90.0),
        "pd_ratio": (0.70, 1.90),
        "pi_ratio": (0.25, 0.70)
    }
}


def guess_aircraft_class(headers: Optional[Dict[str, Any]]) -> str:
    """
    Infers the most likely aircraft classification from log metadata and craft name.
    """
    if not headers or not isinstance(headers, dict):
        return "MIDSIZED_5IN"

    raw_props = headers.get("raw_properties", {}) if isinstance(headers.get("raw_properties"), dict) else {}
    craft_name = str(headers.get("craft_name", headers.get("hardware", raw_props.get("Craft name", "")))).lower()

    if any(k in craft_name for k in ["whoop", "65mm", "75mm", "a65", "mobula", "meteor", "1s"]):
        return "MICRO_1S"
    if any(k in craft_name for k in ["toothpick", "tp3", "3inch", "3in", "babyhawk", "crux"]):
        return "TOOTHPICK_3IN"
    if any(k in craft_name for k in ["cinelifter", "10inch", "10in", "8inch", "8in", "macro", "shendrones", "siccario"]):
        return "CINELIFTER_10IN"
    if any(k in craft_name for k in ["7inch", "7in", "longrange", "lr7", "chimera7", "rekon7"]):
        return "CINEMATIC_7IN"

    return "MIDSIZED_5IN"


class DroneTuningProblem(Problem):
    """
    Multi-objective constrained global optimization problem for drone PID tuning.
    Evaluates closed-loop step response (ITAE), Bode phase margin stability,
    high-frequency noise amplification ceiling (M_un), empirical heuristic ratios,
    and robustness across +/- 5% perturbed airframe dynamics.
    """
    def __init__(
        self,
        g_plant: np.ndarray,
        freqs: np.ndarray,
        target_amplitude: float = 1.0,
        selected_class: str = "MIDSIZED_5IN",
        fs: float = 2000.0,
        **kwargs
    ):
        self.selected_class = selected_class if selected_class in CLASS_PROFILES else "MIDSIZED_5IN"
        self.profile = CLASS_PROFILES[self.selected_class]
        self.g_plant = np.ascontiguousarray(g_plant, dtype=np.complex128)
        self.freqs = np.ascontiguousarray(freqs, dtype=np.float64)
        self.target = float(target_amplitude)
        self.fs = float(fs) if fs and fs > 0 else 2000.0

        # Frequency domain pre-computations (vectorized)
        self.w = 2.0 * np.pi * self.freqs
        self.s = 1j * self.w
        self.jw = self.s + 1e-6

        # D-term filter pole at 100Hz
        self.d_pole = 1.0 + self.s / (2.0 * np.pi * 100.0)

        # High frequency band mask (200Hz to Nyquist)
        self.hf_mask = (self.freqs >= 200.0) & (self.freqs <= (self.fs / 2.0))

        # Time grid for IFFT step evaluation (500ms window)
        self.eval_duration = 0.500
        self.n_time = max(100, int(self.eval_duration * self.fs))
        self.t_eval = np.linspace(0.0, self.eval_duration, self.n_time)
        self.dt = self.t_eval[1] - self.t_eval[0] if len(self.t_eval) > 1 else 0.001

        # Configure the 3-Dimensional Search Space
        bounds = [
            FloatVar(lb=self.profile["p_bounds"][0], ub=self.profile["p_bounds"][1], name="P"),
            FloatVar(lb=self.profile["i_bounds"][0], ub=self.profile["i_bounds"][1], name="I"),
            FloatVar(lb=self.profile["d_bounds"][0], ub=self.profile["d_bounds"][1], name="D")
        ]
        super().__init__(bounds=bounds, minmax="min", name=f"Drone Tuning - {self.selected_class}", **kwargs)

    def _evaluate_candidate_on_plant(self, P: float, I: float, D: float, plant: np.ndarray) -> Tuple[float, float, float]:
        """
        Evaluates controller C(s) with candidate gains on a given physical plant transfer function.
        Returns: (itae_cost, phase_margin_deg, peak_noise_gain_db)
        """
        # Scale to Betaflight floating-point equivalents
        P_scaled = P * BF_P_SCALE
        I_scaled = I * BF_I_SCALE
        D_scaled = D * BF_D_SCALE

        # Controller transfer function: C(s) = P + I/s + D*s / (1 + s/w_pole)
        C = P_scaled + (I_scaled / self.jw) + (D_scaled * self.s / self.d_pole)

        # Open-loop transfer function: L(s) = C(s) * G(s)
        L = C * plant

        # Closed-loop tracking transfer function: G_cl(s) = L(s) / (1 + L(s))
        denom_cl = 1.0 + L
        G_cl = L / (denom_cl + 1e-9)

        # Time-domain step response via inverse FFT
        impulse = np.fft.irfft(G_cl)
        step_sim = np.cumsum(impulse)
        if len(step_sim) > 0 and abs(step_sim[-1]) > 1e-9:
            step_sim = step_sim / step_sim[-1]

        # Extract step response over 500ms evaluation window
        if len(step_sim) >= self.n_time:
            y_sim = step_sim[:self.n_time]
        else:
            y_sim = np.pad(step_sim, (0, self.n_time - len(step_sim)), mode="edge")

        # 1. ITAE (Integral Time Absolute Error): \int_0^{0.5} t * |target - y(t)| dt
        error = np.abs(self.target - y_sim)
        itae = np.sum(self.t_eval * error * self.dt)

        # 2. Phase Margin Calculation
        # Crossover frequency where |L(jw)| crosses 1.0 (0dB)
        mag_L = np.abs(L)
        cross_idx = np.where(mag_L <= 1.0)[0]
        if len(cross_idx) > 0 and cross_idx[0] > 0:
            crossover_idx = cross_idx[0]
            phase_rad = np.angle(L[crossover_idx])
            phase_deg = np.rad2deg(phase_rad)
            # Phase Margin PM = 180 + Phase(L(w_c))
            pm = 180.0 + phase_deg
            # Normalize to [-180, 180]
            pm = (pm + 180.0) % 360.0 - 180.0
        else:
            pm = 45.0  # Default safe assumption if crossover is beyond Nyquist

        # 3. High-Frequency Noise Amplification Peak: M_un = max | C(jw) / (1 + L(jw)) |
        sens_noise = np.abs(C / (denom_cl + 1e-9))
        if np.any(self.hf_mask):
            peak_noise = np.max(sens_noise[self.hf_mask])
        else:
            peak_noise = np.max(sens_noise)
        m_un_db = 20.0 * np.log10(max(1e-6, peak_noise))

        return float(itae), float(pm), float(m_un_db)

    def obj_func(self, x: np.ndarray) -> float:
        P, I, D = float(x[0]), float(x[1]), float(x[2])

        # Guard against zero/negative division
        if P <= 0 or D <= 0 or I <= 0:
            return 1e6

        # --- A. Robustness Sweeping (+/- 5% Pole Perturbation) ---
        # 1. Nominal Plant
        itae_nom, pm_nom, mun_nom = self._evaluate_candidate_on_plant(P, I, D, self.g_plant)

        # 2. Plant perturbed +5% frequency
        plant_shift_freq = self.g_plant * np.exp(-1j * 0.05 * self.w / (2.0 * np.pi * 100.0 + 1e-6))
        itae_p5, pm_p5, mun_p5 = self._evaluate_candidate_on_plant(P, I, D, plant_shift_freq)

        # 3. Plant perturbed -5% damping / magnitude resonance
        plant_shift_damp = self.g_plant * 1.05
        itae_m5, pm_m5, mun_m5 = self._evaluate_candidate_on_plant(P, I, D, plant_shift_damp)

        # Weighted performance across perturbation envelope
        j_total = (0.50 * itae_nom) + (0.25 * itae_p5) + (0.25 * itae_m5)

        # --- B. Bode Phase Margin Penalty ---
        min_pm = min(pm_nom, pm_p5, pm_m5)
        if min_pm < 35.0:
            j_total += 1000.0 * ((35.0 - min_pm) ** 2)

        # --- C. High-Frequency Peak Noise Ceiling (M_un > 45dB) ---
        max_mun = max(mun_nom, mun_p5, mun_m5)
        if max_mun > 45.0:
            j_total += 500.0 * ((max_mun - 45.0) ** 2)

        # --- D. Heuristic Empirical Ratio Penalties ---
        pd_ratio = P / D
        pi_ratio = P / I

        min_pd, max_pd = self.profile["pd_ratio"]
        if pd_ratio < min_pd:
            j_total += 200.0 * ((min_pd - pd_ratio) ** 2)
        elif pd_ratio > max_pd:
            j_total += 200.0 * ((pd_ratio - max_pd) ** 2)

        min_pi, max_pi = self.profile["pi_ratio"]
        if pi_ratio < min_pi:
            j_total += 150.0 * ((min_pi - pi_ratio) ** 2)
        elif pi_ratio > max_pi:
            j_total += 150.0 * ((pi_ratio - max_pi) ** 2)

        return float(j_total)


def run_pid_swarm_optimization(
    g_plant: np.ndarray,
    freqs: np.ndarray,
    selected_class: str = "MIDSIZED_5IN",
    algorithm_name: str = "Whale Optimization (WOA)",
    epoch: int = 25,
    pop_size: int = 30,
    fs: float = 2000.0
) -> Dict[str, Any]:
    """
    Executes the configured global metaheuristic optimization to discover optimal PIDs.
    """
    problem = DroneTuningProblem(
        g_plant=g_plant,
        freqs=freqs,
        selected_class=selected_class,
        fs=fs,
        log_to="None"
    )

    # Select Solver
    if "Grey Wolf" in algorithm_name or "GWO" in algorithm_name:
        model = GWO.OriginalGWO(epoch=epoch, pop_size=pop_size)
    elif "Particle Swarm" in algorithm_name or "PSO" in algorithm_name:
        model = PSO.OriginalPSO(epoch=epoch, pop_size=pop_size)
    elif "Simulated Annealing" in algorithm_name or "SA" in algorithm_name:
        model = SA.OriginalSA(epoch=epoch, pop_size=pop_size)
    else:
        # Default: Whale Optimization Algorithm (WOA)
        model = WOA.OriginalWOA(epoch=epoch, pop_size=pop_size)

    g_best = model.solve(problem)
    best_sol = g_best.solution
    best_fitness = float(g_best.target.fitness)

    best_p = float(best_sol[0])
    best_i = float(best_sol[1])
    best_d = float(best_sol[2])

    return {
        "P": round(best_p, 1),
        "I": round(best_i, 1),
        "D": round(best_d, 1),
        "fitness": round(best_fitness, 4),
        "selected_class": selected_class,
        "algorithm": algorithm_name,
        "pd_ratio": round(best_p / max(0.1, best_d), 2),
        "pi_ratio": round(best_p / max(0.1, best_i), 2)
    }
