"""
demo_mode.py
============
Generates a fully-synthetic but HIGHLY DYNAMIC model bundle + telemetry
DataFrame so the dashboard runs as a live demo WITHOUT any real ESA data.

Dynamics built in:
  - Orbital periodicity (power / temperature follow realistic eclipse cycles)
  - Correlated channels (battery SOC drops when solar current drops, etc.)
  - Slow random-walk drift on each channel
  - Spontaneous anomaly bursts (multi-channel, realistic ramp-in/out)
  - High-frequency noise + occasional sensor glitches
  - Reaction-wheel speed variations correlated with attitude manoeuvres

SCIENTIFIC HONESTY:
  - Every UI element produced in demo mode is labeled
    "⚠ DEMO MODE — No real ESA data available".
  - No synthetic data is ever passed off as real ESA telemetry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# ---------------------------------------------------------------------------
# Channel configuration
# ---------------------------------------------------------------------------
DEMO_CHANNELS = [
    "PWR_BUS_VOLTAGE",
    "PWR_SOLAR_CURRENT",
    "PWR_BATTERY_SOC",
    "TCS_PANEL_TEMP_1",
    "TCS_PANEL_TEMP_2",
    "TCS_BATTERY_TEMP",
    "ADCS_WHEEL_RPM_X",
    "ADCS_WHEEL_RPM_Y",
    "ADCS_WHEEL_RPM_Z",
    "ADCS_SUN_ANGLE",
    "COM_DOWNLINK_RSSI",
    "COM_UPLINK_SNR",
    "OBC_CPU_LOAD",
    "OBC_MEM_FREE",
    "PROP_TANK_PRESSURE",
    "PROP_THRUSTER_TEMP",
    "PAY_INST_TEMP",
    "PAY_DATA_RATE",
    "EPS_CHARGE_RATE",
    "EPS_DISCHARGE_RATE",
]

DEMO_WINDOW = 5
DEMO_SCORE_MIN = 0.05
DEMO_SCORE_MAX = 0.95
DEMO_BANNER = "⚠ DEMO MODE — No real ESA data available"

# Orbital period in samples (10-second samples → 96-min LEO orbit = 576 steps)
ORBIT_PERIOD = 576
# Eclipse fraction: ~35 min of 96-min orbit ≈ 0.36
ECLIPSE_FRACTION = 0.36


# ---------------------------------------------------------------------------
# DatasetSchema-compatible stand-in
# ---------------------------------------------------------------------------
@dataclass
class DemoSchema:
    """Mirrors the fields of DatasetSchema used by the dashboard."""
    train_path: Path = field(default_factory=lambda: Path("DEMO — no real file"))
    test_path: Optional[Path] = None
    timestamp_col: str = "timestamp"
    label_cols: list = field(default_factory=list)
    channel_cols: list = field(default_factory=lambda: list(DEMO_CHANNELS))
    n_rows_train: int = 50_000
    n_rows_test: Optional[int] = 50_000
    channel_meta: Optional[pd.DataFrame] = None
    label_events: Optional[pd.DataFrame] = None
    is_demo: bool = True  # sentinel used by the patched dashboard


# ---------------------------------------------------------------------------
# Core signal builders
# ---------------------------------------------------------------------------

def _eclipse_mask(t: np.ndarray, period: int = ORBIT_PERIOD,
                  fraction: float = ECLIPSE_FRACTION) -> np.ndarray:
    """True during the eclipse portion of each orbit."""
    phase = (t % period) / period
    return phase < fraction


def _orbital_phase(t: np.ndarray, period: int = ORBIT_PERIOD) -> np.ndarray:
    """0 → 2π over one orbit."""
    return 2 * np.pi * (t % period) / period


def _random_walk(n: int, sigma: float, rng: np.random.Generator,
                 mean_revert: float = 0.02) -> np.ndarray:
    """Mean-reverting random walk (Ornstein-Uhlenbeck-ish)."""
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = x[i - 1] * (1 - mean_revert) + rng.normal(0, sigma)
    return x


def _anomaly_burst(n: int, rng: np.random.Generator,
                   n_bursts: int = 6,
                   duration_range: tuple = (30, 80),
                   magnitude_range: tuple = (3.0, 7.0)) -> np.ndarray:
    """
    Returns a 1-D signal of length n that is 0 normally and forms a smooth
    trapezoidal pulse during each anomaly burst.
    Multiply by (channel_std * magnitude) to get channel deviations.
    """
    signal = np.zeros(n)
    for _ in range(n_bursts):
        dur   = int(rng.integers(duration_range[0], duration_range[1]))
        start = int(rng.integers(0, max(1, n - dur)))
        mag   = float(rng.uniform(*magnitude_range))
        r     = max(dur // 4, 1)
        pulse = np.array([
            mag * min(j / r, 1.0, (dur - 1 - j) / r)
            for j in range(dur)
        ], dtype=np.float64)
        end = min(start + dur, n)
        signal[start:end] += pulse[:end - start]
    return signal


# ---------------------------------------------------------------------------
# Main telemetry generator
# ---------------------------------------------------------------------------

def make_demo_telemetry(n_rows: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate highly dynamic, physically-correlated multivariate telemetry.

    Dynamics:
      - Power channels follow eclipse/sunlight cycle (solar current drops to
        ~0.4 A in eclipse; battery SOC integrates charge/discharge)
      - Temperatures track sunlight/eclipse with thermal lag
      - Reaction wheels have slow speed variations during attitude manoeuvres
      - OBC CPU spikes during downlink passes
      - Several spontaneous multi-channel anomaly bursts
      - Each channel has its own coloured random-walk drift
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows, dtype=float)

    phase   = _orbital_phase(t)
    eclipse = _eclipse_mask(t)
    sun     = (~eclipse).astype(float)  # 1 in sunlight, 0 in eclipse

    rows: dict = {
        "timestamp": pd.date_range("2024-01-01", periods=n_rows, freq="10s")
    }

    # --- Power ---
    solar_base  = sun * 4.1 + eclipse * 0.35   # drops in eclipse
    solar_noise = rng.normal(0, 0.12, n_rows)
    rows["PWR_SOLAR_CURRENT"] = (solar_base + solar_noise).astype(np.float32)

    bus_base    = 28.2 + 0.2 * np.sin(phase) + rng.normal(0, 0.08, n_rows)
    rows["PWR_BUS_VOLTAGE"]   = bus_base.astype(np.float32)

    # Battery SOC: charges in sun, drains in eclipse (integrate, clamp 20–100 %)
    charge_rate = np.where(sun > 0.5, 0.015, -0.025)   # %/sample
    soc = np.empty(n_rows)
    soc[0] = 78.0
    for i in range(1, n_rows):
        soc[i] = np.clip(soc[i - 1] + charge_rate[i] + rng.normal(0, 0.05), 20.0, 100.0)
    rows["PWR_BATTERY_SOC"] = soc.astype(np.float32)

    # --- Thermal ---
    # Panels: heat in sun, cool in eclipse, slow thermal lag via EMA
    panel_target = sun * 35.0 + eclipse * 8.0
    panel1 = np.zeros(n_rows)
    panel1[0] = 22.0
    for i in range(1, n_rows):
        panel1[i] = panel1[i - 1] * 0.97 + panel_target[i] * 0.03 + rng.normal(0, 0.5)
    rows["TCS_PANEL_TEMP_1"] = panel1.astype(np.float32)
    rows["TCS_PANEL_TEMP_2"] = (panel1 + rng.normal(0, 0.8, n_rows) - 0.7).astype(np.float32)

    batt_temp = 18.0 + 0.4 * (soc - 80.0) / 20.0 + rng.normal(0, 0.4, n_rows)
    rows["TCS_BATTERY_TEMP"] = batt_temp.astype(np.float32)

    # --- ADCS: reaction wheels with attitude manoeuvres ---
    manoeuvre = 200 * np.sin(2 * np.pi * t / (ORBIT_PERIOD * 3))  # slow speed variation
    for ax, base, drift_seed in [("X", 3500, 1), ("Y", 3480, 2), ("Z", 3520, 3)]:
        drift = _random_walk(n_rows, 15, rng)
        noise = rng.normal(0, 30, n_rows)
        rows[f"ADCS_WHEEL_RPM_{ax}"] = (base + manoeuvre + drift + noise).astype(np.float32)

    sun_angle_base = 0.5 * np.sin(phase + 0.3) + _random_walk(n_rows, 0.05, rng)
    rows["ADCS_SUN_ANGLE"] = (sun_angle_base + rng.normal(0, 0.06, n_rows)).astype(np.float32)

    # --- Comms: good during sunlit ascending pass ---
    downlink_open = (np.sin(phase) > 0.6).astype(float)
    rssi_base = -85.0 + downlink_open * 8.0 + rng.normal(0, 1.2, n_rows)
    rows["COM_DOWNLINK_RSSI"] = rssi_base.astype(np.float32)
    snr_base  = 12.5 + downlink_open * 4.0 + rng.normal(0, 0.6, n_rows)
    rows["COM_UPLINK_SNR"]    = snr_base.astype(np.float32)

    # --- OBC: CPU spikes during downlink ---
    cpu = 35.0 + downlink_open * 20.0 + _random_walk(n_rows, 2.0, rng) + rng.normal(0, 3, n_rows)
    rows["OBC_CPU_LOAD"]  = np.clip(cpu, 5, 99).astype(np.float32)
    mem = 512.0 - 0.005 * cpu * 4 + rng.normal(0, 5, n_rows)
    rows["OBC_MEM_FREE"]  = np.clip(mem, 100, 600).astype(np.float32)

    # --- Propulsion: slow tank bleed-down ---
    tank_bleed = np.linspace(220.0, 195.0, n_rows)
    rows["PROP_TANK_PRESSURE"]  = (tank_bleed + rng.normal(0, 1.2, n_rows)).astype(np.float32)
    rows["PROP_THRUSTER_TEMP"]  = (15.0 + rng.normal(0, 0.8, n_rows)).astype(np.float32)

    # --- Payload ---
    rows["PAY_INST_TEMP"]  = (20.0 + 0.3 * panel1 / 35.0 + rng.normal(0, 0.6, n_rows)).astype(np.float32)
    data_rate = 128.0 + downlink_open * 256.0 + rng.normal(0, 8, n_rows)
    rows["PAY_DATA_RATE"]  = np.clip(data_rate, 10, 512).astype(np.float32)

    # --- EPS ---
    rows["EPS_CHARGE_RATE"]    = (rows["PWR_SOLAR_CURRENT"] * 0.55 + rng.normal(0, 0.05, n_rows)).astype(np.float32)
    rows["EPS_DISCHARGE_RATE"] = (1.8 + 0.2 * cpu / 99.0 + rng.normal(0, 0.06, n_rows)).astype(np.float32)

    # --- Inject spontaneous multi-channel anomaly bursts ---
    burst_signal = _anomaly_burst(n_rows, rng, n_bursts=8, duration_range=(40, 100))
    stds = {ch: float(np.std(rows[ch])) for ch in DEMO_CHANNELS}
    for ch in ["PWR_BUS_VOLTAGE", "ADCS_WHEEL_RPM_X", "TCS_PANEL_TEMP_1",
               "OBC_CPU_LOAD", "COM_DOWNLINK_RSSI", "PROP_TANK_PRESSURE"]:
        rows[ch] = (np.array(rows[ch]) + burst_signal * stds[ch] * rng.uniform(1.5, 3.0)).astype(np.float32)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fake Isolation Forest bundle
# ---------------------------------------------------------------------------

def make_demo_model_bundle() -> dict:
    """
    Train a tiny Isolation Forest on the synthetic telemetry so it runs
    through the same code path as a real model (predict / score_samples).
    """
    df = make_demo_telemetry(n_rows=6000)
    X = df[DEMO_CHANNELS].to_numpy(dtype=np.float64)
    mean = pd.Series({ch: float(X[:, i].mean()) for i, ch in enumerate(DEMO_CHANNELS)})
    std  = pd.Series({ch: float(X[:, i].std()) + 1e-9 for i, ch in enumerate(DEMO_CHANNELS)})

    Xn = (X - mean.values) / std.values

    from train_model import make_windows
    Xw = make_windows(Xn, DEMO_WINDOW)

    model = IsolationForest(n_estimators=150, contamination=0.06, random_state=0, n_jobs=1)
    model.fit(Xw)

    # Compute score range from a fresh batch for normalisation
    raw_scores = -model.score_samples(Xw)
    smin, smax = float(raw_scores.min()), float(raw_scores.max())

    prep = {
        "channels":   DEMO_CHANNELS,
        "mean":       mean.to_dict(),
        "std":        std.to_dict(),
        "window":     DEMO_WINDOW,
        "score_min":  smin,
        "score_max":  smax,
    }

    metrics = {
        "note": (
            "DEMO MODE — model trained on synthetic data only. "
            "No real ESA evaluation metrics available."
        ),
    }

    return {"model": model, "prep": prep, "metrics": metrics}


# ---------------------------------------------------------------------------
# Save artifacts to models/ so app.py's cached loaders work unchanged
# ---------------------------------------------------------------------------

def ensure_demo_artifacts() -> None:
    """Write demo model artifacts to models/ if real ones aren't there."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path   = MODELS_DIR / "isolation_forest.joblib"
    prep_path    = MODELS_DIR / "preprocessing.joblib"
    metrics_path = MODELS_DIR / "metrics.json"

    if not model_path.exists():
        print("[demo_mode] Generating demo model artifacts (first run, ~5s) ...")
        bundle = make_demo_model_bundle()
        joblib.dump(bundle["model"], model_path)
        joblib.dump(bundle["prep"],  prep_path)
        with open(metrics_path, "w") as fh:
            json.dump(bundle["metrics"], fh, indent=2)
        print("[demo_mode] Done — artifacts written to models/")
    else:
        print("[demo_mode] Demo artifacts already present.")


# ---------------------------------------------------------------------------
# ChannelMapping-compatible object for demo mode
# ---------------------------------------------------------------------------

def make_demo_mapping():
    """Prototype grouping by channel prefix — clearly labeled as demo."""
    from subsystem_mapping import ChannelMapping, PROTOTYPE_LABEL

    prefix_map = {
        "PWR":  "Power Subsystem (demo)",
        "TCS":  "Thermal Control (demo)",
        "ADCS": "ADCS (demo)",
        "COM":  "Communications (demo)",
        "OBC":  "On-Board Computer (demo)",
        "PROP": "Propulsion (demo)",
        "PAY":  "Payload (demo)",
        "EPS":  "Electrical Power (demo)",
    }

    c2s = {ch: prefix_map.get(ch.split("_")[0], "Other (demo)") for ch in DEMO_CHANNELS}
    c2g = {ch: "N/A (demo)" for ch in DEMO_CHANNELS}

    return ChannelMapping(
        is_real=False,
        channel_to_subsystem=c2s,
        channel_to_group=c2g,
        source_label=f"{PROTOTYPE_LABEL} — DEMO MODE (synthetic channels)",
    )
