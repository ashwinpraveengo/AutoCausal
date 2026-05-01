"""
signal_builder.py
Converts user-provided diagnostic parameters into model-ready sequences.
The LSTM expects input shape: (1, WINDOW_SIZE, NUM_FEATURES)
"""

import numpy as np
import config

NUM_FEATURES = 4  # voltage, current, noise_level, stability


def build_sequence(voltage: float, current: float, noise_level: float, stability: float) -> np.ndarray:
    """
    Construct a synthetic CAN signal window from scalar diagnostic parameters.

    Strategy:
      - Each parameter becomes one feature channel across the window.
      - A slight temporal drift is added to voltage/current to mimic real sensor dynamics.
      - Noise is injected proportional to noise_level.
      - Instability is simulated as random amplitude jitter scaled by (1 - stability).

    Args:
        voltage      : Normalised voltage reading  [0, 1]
        current      : Normalised current reading  [0, 1]
        noise_level  : Sensor noise level          [0, 1]
        stability    : Signal stability            [0, 1]

    Returns:
        np.ndarray of shape (1, WINDOW_SIZE, NUM_FEATURES) — ready for model.predict()
    """
    T = config.WINDOW_SIZE
    t = np.linspace(0, 1, T)

    # ── Feature 0: Voltage ─────────────────────────────────────────────
    # Slight sinusoidal oscillation around the set point, modulated by instability
    v_osc = voltage + 0.05 * (1.0 - stability) * np.sin(2 * np.pi * 3 * t)
    v_drift = v_osc + np.random.normal(0, noise_level * 0.05, T)

    # ── Feature 1: Current ─────────────────────────────────────────────
    # Mirror voltage trend with independent noise
    c_osc = current + 0.04 * (1.0 - stability) * np.sin(2 * np.pi * 2.5 * t + 0.5)
    c_drift = c_osc + np.random.normal(0, noise_level * 0.04, T)

    # ── Feature 2: Noise channel ───────────────────────────────────────
    # Pure Gaussian noise scaled by noise_level; high noise → fault indicator
    noise_chan = noise_level + np.random.normal(0, 0.02, T)

    # ── Feature 3: Stability channel ──────────────────────────────────
    # Inverted instability: rapid fluctuations when stability is low
    instability = (1.0 - stability) * np.random.uniform(-0.3, 0.3, T)
    stab_chan = stability + instability

    # ── Clip to [0, 1] to match MinMaxScaler range ────────────────────
    seq = np.stack([v_drift, c_drift, noise_chan, stab_chan], axis=-1)
    seq = np.clip(seq, 0.0, 1.0)

    return seq[np.newaxis, :, :]          # (1, WINDOW_SIZE, 4)


def build_signal_summary(voltage: float, current: float,
                         noise_level: float, stability: float) -> dict:
    """
    Produce a human-readable summary dict for the LLM explanation prompt.
    """
    seq = build_sequence(voltage, current, noise_level, stability)[0]  # (T, 4)

    return {
        "voltage":    {"mean": float(np.mean(seq[:, 0])),
                       "std":  float(np.std(seq[:, 0])),
                       "min":  float(np.min(seq[:, 0])),
                       "max":  float(np.max(seq[:, 0]))},
        "current":    {"mean": float(np.mean(seq[:, 1])),
                       "std":  float(np.std(seq[:, 1])),
                       "min":  float(np.min(seq[:, 1])),
                       "max":  float(np.max(seq[:, 1]))},
        "noise_level": round(noise_level, 3),
        "stability":   round(stability, 3),
        "anomaly_flags": _detect_anomalies(seq),
    }


def _detect_anomalies(seq: np.ndarray) -> list[str]:
    """Flag simple rule-based anomalies for richer LLM context."""
    flags = []
    v_mean = np.mean(seq[:, 0])
    c_mean = np.mean(seq[:, 1])
    n_mean = np.mean(seq[:, 2])
    s_mean = np.mean(seq[:, 3])

    if v_mean < 0.2:
        flags.append("Under-voltage condition detected")
    if v_mean > 0.85:
        flags.append("Over-voltage condition detected")
    if c_mean > 0.80:
        flags.append("High current draw — possible short circuit")
    if n_mean > 0.6:
        flags.append("Elevated sensor noise — possible EMI interference")
    if s_mean < 0.3:
        flags.append("Low signal stability — intermittent connection suspected")
    if not flags:
        flags.append("No rule-based anomalies detected")
    return flags
