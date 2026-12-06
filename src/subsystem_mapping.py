"""
subsystem_mapping.py
=====================
Maps telemetry channels to spacecraft subsystems.

Two modes, and the dashboard ALWAYS shows the user which one is active:

1. REAL MAPPING: if the official ESA `channels.csv` (Channel, Subsystem,
   Physical Unit, Group, Target, Categorical) is present alongside the
   dataset, we use its real, ESA-provided Subsystem/Group values directly.

2. PROTOTYPE MAPPING: if channels.csv is not available, we do NOT invent a
   physical subsystem for a channel. Instead we group unmapped channels
   under a single, clearly-labeled bucket: "Prototype subsystem mapping"
   ("Unmapped telemetry group"), and the UI must say so explicitly.
"""
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

PROTOTYPE_LABEL = "Prototype subsystem mapping"
UNMAPPED_GROUP = "Unmapped telemetry (no official subsystem data)"


@dataclass
class ChannelMapping:
    is_real: bool
    channel_to_subsystem: Dict[str, str]
    channel_to_group: Dict[str, str]
    source_label: str  # what to display in the UI


def build_mapping(channel_cols, channel_meta: Optional[pd.DataFrame]) -> ChannelMapping:
    """
    channel_meta: the DataFrame loaded from ESA's real channels.csv, or None.
    channel_cols: the actual telemetry channel names present in the data we're using.
    """
    if channel_meta is not None and {"Channel", "Subsystem"}.issubset(channel_meta.columns):
        meta = channel_meta.set_index("Channel")
        c2s, c2g = {}, {}
        for ch in channel_cols:
            if ch in meta.index:
                row = meta.loc[ch]
                subsystem = row.get("Subsystem", None)
                group = row.get("Group", None) if "Group" in meta.columns else None
                c2s[ch] = str(subsystem) if pd.notna(subsystem) else UNMAPPED_GROUP
                c2g[ch] = str(group) if group is not None and pd.notna(group) else "N/A"
            else:
                c2s[ch] = UNMAPPED_GROUP
                c2g[ch] = "N/A"
        return ChannelMapping(
            is_real=True,
            channel_to_subsystem=c2s,
            channel_to_group=c2g,
            source_label="Official ESA channel metadata (channels.csv)",
        )

    # No real metadata available: be honest about it. We still bucket
    # channels (useful for the UI/digital-twin grouping) but every label
    # makes clear this is a prototype convenience grouping, not ESA truth.
    c2s = {ch: f"{PROTOTYPE_LABEL}: group {i % 4 + 1}" for i, ch in enumerate(sorted(channel_cols))}
    c2g = {ch: "N/A (prototype)" for ch in channel_cols}
    return ChannelMapping(
        is_real=False,
        channel_to_subsystem=c2s,
        channel_to_group=c2g,
        source_label=PROTOTYPE_LABEL,
    )
