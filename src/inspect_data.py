"""
inspect_data.py
================
Inspects whatever real ESA-Mission1 files are actually present under
data/raw/ and reports the true schema: telemetry channel names, label
column(s), dtypes, value ranges, and (if channels.csv is present) the
official ESA Subsystem/Group/Physical-Unit metadata per channel.

This module intentionally does NOT hardcode any channel name. Every name
used downstream (preprocess.py, train_model.py, dashboard) comes from
calling functions in this file.

Run directly for a human-readable report:
    python src/inspect_data.py
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"


@dataclass
class DatasetSchema:
    train_path: Path
    test_path: Optional[Path]
    channels_csv: Optional[Path]
    labels_csv: Optional[Path]
    timestamp_col: str
    label_cols: list
    channel_cols: list
    n_rows_train: int
    n_rows_test: Optional[int]
    channel_meta: Optional[pd.DataFrame] = None  # official ESA channels.csv, if found
    label_events: Optional[pd.DataFrame] = None  # official ESA labels.csv, if found


def _find_first(patterns):
    for pat in patterns:
        hits = sorted(RAW_DIR.rglob(pat))
        if hits:
            return hits[0]
    return None


def locate_files():
    """Search data/raw/ for whatever real dataset files the user has placed."""
    train = _find_first(["*months.train.csv", "*train*.csv"])
    test = _find_first(["*months.test.csv", "*test*.csv"])
    channels_csv = _find_first(["channels.csv"])
    labels_csv = _find_first(["labels.csv"])
    return train, test, channels_csv, labels_csv


def _detect_timestamp_col(df: pd.DataFrame) -> str:
    for cand in ("timestamp", "Timestamp", "time", "Time", "datetime", "index"):
        if cand in df.columns:
            return cand
    # fall back: first column, if it parses as datetime
    first = df.columns[0]
    try:
        pd.to_datetime(df[first].iloc[:5])
        return first
    except Exception:
        return first  # best effort; used only as a hint


def _detect_label_cols(df: pd.DataFrame) -> list:
    # ESA/TimeEval convention: 'is_anomaly' or 'is_anomaly_<channel>' columns
    return [c for c in df.columns if c == "is_anomaly" or c.startswith("is_anomaly")]


def inspect(nrows_preview: int = 5000) -> DatasetSchema:
    """
    Inspect the real dataset on disk and return a DatasetSchema describing
    its ACTUAL structure (real column names, no assumptions).
    """
    train_path, test_path, channels_csv, labels_csv = locate_files()
    if train_path is None:
        raise FileNotFoundError(
            f"No ESA-Mission1 training CSV found under {RAW_DIR}.\n"
            f"Run `python src/download_data.py` first, or place the real files there "
            f"manually (see data/README.md)."
        )

    # Read only a preview for schema discovery (files can be large: e.g. the
    # 84-month test file has ~800k+ rows x 87 channels).
    preview = pd.read_csv(train_path, nrows=nrows_preview)
    ts_col = _detect_timestamp_col(preview)

    # ESA's semi-supervised protocol ships nominal-only (unlabeled) training
    # files -- the real anomaly labels live in the TEST file. So label
    # columns must be detected from test_path when available, falling back
    # to the train preview only if no test file exists.
    label_cols = []
    if test_path is not None:
        test_preview = pd.read_csv(test_path, nrows=nrows_preview)
        label_cols = _detect_label_cols(test_preview)
    if not label_cols:
        label_cols = _detect_label_cols(preview)

    channel_cols = [c for c in preview.columns if c != ts_col and c not in label_cols]

    n_rows_train = sum(1 for _ in open(train_path)) - 1
    n_rows_test = None
    if test_path is not None:
        n_rows_test = sum(1 for _ in open(test_path)) - 1

    channel_meta = None
    if channels_csv is not None:
        channel_meta = pd.read_csv(channels_csv)

    label_events = None
    if labels_csv is not None:
        label_events = pd.read_csv(labels_csv)

    return DatasetSchema(
        train_path=train_path,
        test_path=test_path,
        channels_csv=channels_csv,
        labels_csv=labels_csv,
        timestamp_col=ts_col,
        label_cols=label_cols,
        channel_cols=channel_cols,
        n_rows_train=n_rows_train,
        n_rows_test=n_rows_test,
        channel_meta=channel_meta,
        label_events=label_events,
    )


def select_channels(schema: DatasetSchema, max_channels: int = 20,
                     min_variance: float = 1e-8) -> list:
    """
    Pick a manageable, informative subset of real channels for the
    prototype model: drop near-constant channels, keep numeric channels
    with genuine variance, and cap the count so training stays fast.

    This is a real, data-driven selection (based on variance measured from
    the actual training file) -- not a fixed hand-picked list.
    """
    preview = pd.read_csv(schema.train_path, nrows=20000, usecols=[schema.timestamp_col] + schema.channel_cols)
    numeric = preview[schema.channel_cols].select_dtypes(include="number")
    variances = numeric.var().sort_values(ascending=False)
    keep = [c for c in variances.index if variances[c] > min_variance]
    return keep[:max_channels] if keep else list(numeric.columns[:max_channels])


def print_report():
    schema = inspect()
    print("=" * 70)
    print("ESA-Mission1 — REAL DATASET SCHEMA (auto-detected, not hardcoded)")
    print("=" * 70)
    print(f"Train file : {schema.train_path}  ({schema.n_rows_train:,} rows)")
    print(f"Test file  : {schema.test_path}  ({schema.n_rows_test:,} rows)" if schema.test_path else "Test file  : (not found)")
    print(f"Timestamp column : {schema.timestamp_col}")
    print(f"Label column(s)  : {schema.label_cols or '(none found in this file)'}")
    print(f"Telemetry channel columns found: {len(schema.channel_cols)}")
    print(f"  e.g. {schema.channel_cols[:10]}{' ...' if len(schema.channel_cols) > 10 else ''}")

    if schema.channel_meta is not None:
        print("\nOfficial ESA channel metadata (channels.csv) FOUND — real subsystem mapping available.")
        print(schema.channel_meta.head(10).to_string(index=False))
    else:
        print("\nNo channels.csv found — subsystem mapping will fall back to a clearly-labeled")
        print("'Prototype subsystem mapping' (see subsystem_mapping.py) instead of claiming real ESA subsystems.")

    if schema.label_events is not None:
        print(f"\nOfficial ESA labels.csv FOUND — {len(schema.label_events)} annotated anomaly events.")
        print(schema.label_events.head(5).to_string(index=False))

    chosen = select_channels(schema)
    print(f"\nData-driven channel selection for the prototype model ({len(chosen)} channels, by variance):")
    print(f"  {chosen}")
    print("=" * 70)
    return schema, chosen


if __name__ == "__main__":
    print_report()
