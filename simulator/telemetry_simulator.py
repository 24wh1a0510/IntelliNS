"""
telemetry_simulator.py
=======================
Drives the live dashboard demo.

IMPORTANT — scientific honesty:
  - Normal playback REPLAYS/RESAMPLES REAL ESA telemetry rows from the
    Mission1 test file (or train file as fallback), row by row. This is
    real spacecraft telemetry, not synthetic data.
  - "Inject Anomaly" creates a CONTROLLED, LABELED deviation on top of the
    currently-playing real channel (e.g. a magnitude shift or spike sized
    from that channel's own real standard deviation). It is always tagged
    "Simulated Fault Injection for Demonstration" and is never presented as
    an actual ESA mission anomaly event.
"""
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REAL_TELEMETRY_LABEL = "REAL ESA TELEMETRY"
SIMULATED_FAULT_LABEL = "SIMULATED FAULT INJECTION FOR DEMONSTRATION"


@dataclass
class SimulatorState:
    position: int = 0
    running: bool = False
    injected_anomaly: Optional[dict] = None  # {'channel':.., 'start':.., 'duration':.., 'magnitude':..}
    history: list = field(default_factory=list)  # rolling buffer of recent rows for charting


class TelemetrySimulator:
    """
    Wraps a real telemetry DataFrame + per-channel statistics (mean/std,
    computed from real data) and replays it row-by-row, optionally
    overlaying a controlled synthetic fault.
    """

    def __init__(self, df: pd.DataFrame, channels: list, timestamp_col: str,
                 real_std: dict, buffer_size: int = 300):
        self.df = df.reset_index(drop=True)
        self.channels = channels
        self.timestamp_col = timestamp_col
        self.real_std = real_std  # dict channel -> real std dev (for sizing injected faults)
        self.buffer_size = buffer_size
        self.state = SimulatorState()

    def reset(self):
        self.state = SimulatorState()

    def start(self):
        self.state.running = True

    def stop(self):
        self.state.running = False

    def inject_anomaly(self, channel: str, magnitude_sigma: float = 6.0, duration: int = 25):
        """Schedule a controlled deviation on `channel` starting at the current position."""
        if channel not in self.channels:
            raise ValueError(f"Unknown channel: {channel}")
        sigma = self.real_std.get(channel, 1.0) or 1.0
        direction = 1 if np.random.rand() > 0.5 else -1
        self.state.injected_anomaly = {
            "channel": channel,
            "start": self.state.position,
            "duration": duration,
            "magnitude": direction * magnitude_sigma * sigma,
            "label": SIMULATED_FAULT_LABEL,
        }

    def _apply_injection(self, row: dict, pos: int) -> dict:
        inj = self.state.injected_anomaly
        if inj is None:
            return row
        offset = pos - inj["start"]
        if 0 <= offset < inj["duration"]:
            # Smooth ramp-in/out so it reads as a plausible fault, not a single-sample glitch.
            ramp = min(offset / 5.0, 1.0, (inj["duration"] - offset) / 5.0 + 0.001)
            row = dict(row)
            row[inj["channel"]] = row[inj["channel"]] + inj["magnitude"] * ramp
            row["_fault_active"] = True
            row["_fault_channel"] = inj["channel"]
        elif offset >= inj["duration"]:
            self.state.injected_anomaly = None
        return row

    def step(self) -> dict:
        """Advance one real-telemetry sample and return it (with injection applied if active)."""
        if len(self.df) == 0:
            raise RuntimeError("No telemetry loaded.")
        pos = self.state.position % len(self.df)
        raw = self.df.iloc[pos].to_dict()
        row = {c: raw[c] for c in self.channels}
        row[self.timestamp_col] = raw.get(self.timestamp_col, pos)
        row["_source"] = REAL_TELEMETRY_LABEL
        row["_fault_active"] = False
        row["_fault_channel"] = None
        row = self._apply_injection(row, pos)
        if row["_fault_active"]:
            row["_source"] = SIMULATED_FAULT_LABEL

        self.state.position += 1
        self.state.history.append(row)
        if len(self.state.history) > self.buffer_size:
            self.state.history.pop(0)
        return row

    def history_df(self) -> pd.DataFrame:
        if not self.state.history:
            return pd.DataFrame(columns=self.channels)
        return pd.DataFrame(self.state.history)
