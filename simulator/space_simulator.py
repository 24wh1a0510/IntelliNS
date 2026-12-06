"""
space_simulator.py
==================
Standalone simulator for the IntelliNS Space dashboard demo.

Generates four telemetry channels that match the screenshot exactly:
  - Temperature (°C)  — thermal subsystem
  - Battery (%)       — power subsystem
  - Power (W)         — bus power draw
  - Vibration (mm/s)  — structural / ADCS

Supports:
  - start / stop / reset
  - inject_fault(subsystem)  — spikes one or more channels
  - step()                   — advance one sample, returns current row
  - history_df()             — returns DataFrame of the rolling buffer

No ESA data required — runs entirely on synthetic physics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# ── channel names (must match what the dashboard expects) ────────────────────
CHANNELS = ["Temperature", "Battery", "Power", "Vibration"]

# ── subsystem definitions ────────────────────────────────────────────────────
SUBSYSTEMS = {
    "Power System":     {"channels": ["Battery", "Power"],       "base_health": 92},
    "Thermal Control":  {"channels": ["Temperature"],            "base_health": 68},
    "Communication":    {"channels": [],                          "base_health": 91},
    "Attitude Control": {"channels": ["Vibration"],              "base_health": 42},
    "Data Handling":    {"channels": [],                          "base_health": 88},
    "Propulsion":       {"channels": [],                          "base_health": 95},
}

# Orbital / physics constants
ORBIT_PERIOD   = 576   # samples (10-s cadence → 96-min LEO orbit)
ECLIPSE_FRAC   = 0.36  # ~35 min of eclipse per orbit
BUFFER_SIZE    = 300   # rolling history length


@dataclass
class FaultState:
    subsystem: str
    channels: list
    start: int
    duration: int
    magnitude: float
    active: bool = True


@dataclass
class SimState:
    position: int = 0
    running: bool = False
    fault: Optional[FaultState] = None
    history: list = field(default_factory=list)


class SpaceSimulator:
    """
    Pure-Python telemetry simulator for the IntelliNS Space dashboard.
    All signals are physically motivated (eclipse cycles, battery integration,
    thermal lag) with mean-reverting noise.
    """

    def __init__(self, n_preload: int = 576, seed: int = 42, buffer_size: int = BUFFER_SIZE):
        self._rng = np.random.default_rng(seed)
        self._buffer_size = buffer_size
        self._state = SimState()

        # Pre-generate a long base signal to draw from (loops seamlessly)
        self._base = self._generate_base(n_preload * 8)

    # ── public API ────────────────────────────────────────────────────────────

    def start(self):
        self._state.running = True

    def stop(self):
        self._state.running = False

    def reset(self):
        self._state = SimState()

    def inject_fault(self, subsystem: str, magnitude: float = 5.0, duration: int = 40):
        """
        Inject a fault into all channels belonging to *subsystem*.
        magnitude: deviation in units of each channel's own std.
        """
        info = SUBSYSTEMS.get(subsystem)
        if info is None:
            raise ValueError(f"Unknown subsystem: {subsystem!r}. "
                             f"Valid: {list(SUBSYSTEMS)}")
        chans = info["channels"] if info["channels"] else ["Vibration"]
        direction = 1 if self._rng.random() > 0.5 else -1
        self._state.fault = FaultState(
            subsystem=subsystem,
            channels=chans,
            start=self._state.position,
            duration=duration,
            magnitude=direction * magnitude,
        )

    def step(self) -> dict:
        """Advance one sample and return the row dict."""
        pos = self._state.position
        base_idx = pos % len(self._base["Temperature"])

        row: dict = {
            "timestamp": _now_str(),
            "_pos": pos,
            "_fault_active": False,
            "_fault_subsystem": None,
        }

        for ch in CHANNELS:
            row[ch] = float(self._base[ch][base_idx])

        # Apply noise each step (so repeated loops still look live)
        noise_scale = {"Temperature": 0.4, "Battery": 0.05,
                       "Power": 0.8,       "Vibration": 0.03}
        for ch in CHANNELS:
            row[ch] += float(self._rng.normal(0, noise_scale[ch]))

        # Apply fault overlay
        fault = self._state.fault
        if fault is not None and fault.active:
            offset = pos - fault.start
            if 0 <= offset < fault.duration:
                ramp = min(offset / 5.0, 1.0, (fault.duration - offset) / 5.0 + 0.001)
                stds = {"Temperature": 3.0, "Battery": 3.0,
                        "Power": 8.0,       "Vibration": 0.15}
                for ch in fault.channels:
                    row[ch] += fault.magnitude * ramp * stds[ch]
                row["_fault_active"] = True
                row["_fault_subsystem"] = fault.subsystem
            elif offset >= fault.duration:
                fault.active = False
                self._state.fault = None

        # Clamp to physical bounds
        row["Temperature"] = float(np.clip(row["Temperature"], -20.0, 120.0))
        row["Battery"]     = float(np.clip(row["Battery"],       0.0, 100.0))
        row["Power"]       = float(np.clip(row["Power"],         0.0, 500.0))
        row["Vibration"]   = float(np.clip(row["Vibration"],     0.0,   5.0))

        self._state.position += 1
        self._state.history.append(row)
        if len(self._state.history) > self._buffer_size:
            self._state.history.pop(0)

        return row

    def history_df(self) -> pd.DataFrame:
        if not self._state.history:
            return pd.DataFrame(columns=["timestamp"] + CHANNELS)
        return pd.DataFrame(self._state.history)

    @property
    def is_running(self) -> bool:
        return self._state.running

    @property
    def active_fault(self) -> Optional[FaultState]:
        return self._state.fault if (self._state.fault and self._state.fault.active) else None

    def subsystem_health(self) -> dict:
        """
        Returns a dict: subsystem_name -> {"status": str, "health": int}.
        Degrades health when a fault is active on that subsystem's channels.
        """
        fault = self.active_fault
        hist = self.history_df()
        result = {}

        for name, info in SUBSYSTEMS.items():
            base = info["base_health"]
            status = _health_to_status(base)

            if fault and fault.subsystem == name:
                # Degrade health proportionally to fault progress
                offset = self._state.position - fault.start
                pct    = min(offset / max(fault.duration, 1), 1.0)
                degraded = int(base * (1 - 0.5 * pct))
                status = "Critical" if degraded < 50 else "Warning"
                result[name] = {"status": status, "health": degraded}
            else:
                result[name] = {"status": status, "health": base}

        return result

    def overall_health(self) -> int:
        sh = self.subsystem_health()
        return int(np.mean([v["health"] for v in sh.values()]))

    def active_alerts(self) -> int:
        sh = self.subsystem_health()
        return sum(1 for v in sh.values() if v["status"] in ("Warning", "Critical"))

    # ── private ───────────────────────────────────────────────────────────────

    def _generate_base(self, n: int) -> dict:
        """
        Pre-generate smooth base signals. Noise is added live in step() so
        the loop never looks static.
        """
        rng  = self._rng
        t    = np.arange(n, dtype=float)
        phase = 2 * np.pi * (t % ORBIT_PERIOD) / ORBIT_PERIOD
        eclipse = (t % ORBIT_PERIOD) / ORBIT_PERIOD < ECLIPSE_FRAC
        sun = (~eclipse).astype(float)

        # Temperature: heats in sunlight, cools in eclipse, slow thermal lag
        temp_target = sun * 38.0 + eclipse * 5.0
        temp = np.zeros(n)
        temp[0] = 22.0
        for i in range(1, n):
            temp[i] = temp[i - 1] * 0.97 + temp_target[i] * 0.03

        # Battery: integrates charge/discharge
        charge_rate = np.where(sun > 0.5, 0.02, -0.03)
        batt = np.zeros(n)
        batt[0] = 78.0
        for i in range(1, n):
            batt[i] = np.clip(batt[i - 1] + charge_rate[i], 20.0, 100.0)

        # Power: higher during downlink passes
        downlink = (np.sin(phase) > 0.5).astype(float)
        power = 85.0 + downlink * 35.0 + 8.0 * np.sin(phase * 3)

        # Vibration: reaction-wheel induced, low amplitude
        vibration = 0.35 + 0.15 * np.abs(np.sin(phase * 2)) + \
                    0.05 * np.sin(phase * 7)

        return {
            "Temperature": temp.astype(np.float32),
            "Battery":     batt.astype(np.float32),
            "Power":       power.astype(np.float32),
            "Vibration":   vibration.astype(np.float32),
        }


def _now_str() -> str:
    return time.strftime("%I:%M:%S %p")


def _health_to_status(h: int) -> str:
    if h >= 80:
        return "Normal"
    if h >= 60:
        return "Warning"
    return "Critical"
