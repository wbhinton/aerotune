import numpy as np

# INAV 2026 Native FP-PID Multipliers (LuxFloat Cleanflight legacy parameters)
FP_PID_RATE_P_MULTIPLIER = 31.0
FP_PID_RATE_I_MULTIPLIER = 4.0
FP_PID_RATE_D_MULTIPLIER = 1905.0
FP_PID_RATE_FF_MULTIPLIER = 31.0
FP_PID_RATE_D_FF_MULTIPLIER = 7270.0


class INAVPiffController:
    """
    Calculates the step response for INAV craft. Supports PIFF (Proportional,
    Integral, Feedforward) control loops for fixed-wing structures where D = 0.
    """

    @staticmethod
    def scale_inav_pids(raw_p, raw_i, raw_d, raw_ff, platform="MULTIROTOR"):
        """
        Translates raw integer gains from the log into scaled coefficients.
        If platform is FIXED_WING, ROVER, or BOAT: D is hardlocked to 0.0.
        """
        scaled_p = raw_p * FP_PID_RATE_P_MULTIPLIER
        scaled_i = raw_i * FP_PID_RATE_I_MULTIPLIER
        scaled_ff = raw_ff * FP_PID_RATE_FF_MULTIPLIER

        if platform in ["FIXED_WING", "ROVER", "BOAT"]:
            scaled_d = 0.0
        else:
            scaled_d = raw_d * FP_PID_RATE_D_MULTIPLIER

        return scaled_p, scaled_i, scaled_d, scaled_ff

    @staticmethod
    def piff_wiener_deconvolution(setpoint, gyro, scaled_pids, fs=2000, platform="MULTIROTOR"):
        """
        Modified Wiener Deconvolution. If fixed-wing is active, solves
        for control surface tracking using P and FF terms while setting D to 0.
        """
        N = len(setpoint)
        freqs = np.fft.rfftfreq(N, d=1/fs)

        U = np.fft.rfft(setpoint)
        Y = np.fft.rfft(gyro)

        p, i, d, ff = scaled_pids
        w = 2 * np.pi * freqs
        s = 1j * w

        # Controller Transfer Function (excluding D-term if fixed-wing)
        if platform in ["FIXED_WING", "ROVER", "BOAT"]:
            # PI-FF structure
            C = p + (i / (s + 1e-6)) + (ff * s)
        else:
            # Full PID-FF structure
            C = p + (i / (s + 1e-6)) + (d * s) + (ff * s)

        G_track = Y / (U + 1e-12)
        reg = 1e-5
        G_plant = G_track / (C * (1.0 - G_track) + reg)

        return G_plant, freqs

