"""
prioritization.py
==================
Our PROTOTYPE decision mechanism for turning a raw anomaly score into an
actionable priority and an overall satellite health readout. This is not
claimed to be a novel algorithm — it's a transparent, tunable heuristic
combining:

  - anomaly_score      : model output in [0, 1] (from the Isolation Forest)
  - deviation_sigma     : how many std-devs the current real value is from
                          the channel's real training-set mean (severity)
  - persistence         : fraction of the last N steps that were flagged as
                          anomalous for this channel (trend/persistence)
  - subsystem_weight    : importance multiplier for the affected channel's
                          subsystem/group (from subsystem_mapping.py); if no
                          real subsystem data exists, this defaults to 1.0
                          for all channels (no invented importance ranking).
"""
from dataclasses import dataclass
from collections import deque

LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# Default importance weights for known ESA "Group" values when real metadata
# is available. Anything not listed defaults to 1.0. This is explicitly a
# prototype weighting, tunable, not derived from ESA operational doctrine.
DEFAULT_SUBSYSTEM_WEIGHTS = {}


def priority_score(anomaly_score: float, deviation_sigma: float,
                    persistence: float, subsystem_weight: float = 1.0) -> float:
    """Combine signals into a single 0-1+ priority score (prototype heuristic)."""
    dev_term = min(deviation_sigma / 8.0, 1.0)  # cap contribution beyond 8-sigma
    score = (
        0.45 * anomaly_score +
        0.30 * dev_term +
        0.15 * persistence +
        0.10 * min(subsystem_weight / 2.0, 1.0)
    )
    return max(0.0, min(score, 1.0))


def priority_level(score: float) -> str:
    if score >= 0.75:
        return "CRITICAL"
    if score >= 0.55:
        return "HIGH"
    if score >= 0.30:
        return "MEDIUM"
    return "LOW"


class PersistenceTracker:
    """Tracks how often (last N steps) each channel was flagged, for the
    'persistence/trend' term above."""

    def __init__(self, window: int = 20):
        self.window = window
        self._buffers = {}

    def update(self, channel: str, is_anomalous: bool) -> float:
        buf = self._buffers.setdefault(channel, deque(maxlen=self.window))
        buf.append(1 if is_anomalous else 0)
        return sum(buf) / len(buf)


def satellite_health(active_priorities: list) -> dict:
    """
    active_priorities: list of priority levels ("LOW".."CRITICAL") for
    currently active anomalies (empty list => nominal / healthy).

    Returns a 0-100 health score + status label. Prototype scoring:
    each active anomaly deducts points scaled by its severity level,
    with diminishing floor at 0.
    """
    deductions = {"LOW": 3, "MEDIUM": 8, "HIGH": 18, "CRITICAL": 35}
    score = 100
    for lvl in active_priorities:
        score -= deductions.get(lvl, 0)
    score = max(0, min(100, score))

    if score >= 85:
        status = "Normal"
    elif score >= 55:
        status = "Warning"
    else:
        status = "Critical"

    return {
        "health_score": score,
        "status": status,
        "active_anomalies": len(active_priorities),
        "high_priority_count": sum(1 for p in active_priorities if p in ("HIGH", "CRITICAL")),
    }
