"""
preprocess.py
=============
Loads the real ESA-Mission1 telemetry, selects channels, normalizes, and
produces leakage-safe train/test splits.

Leakage safety:
  - ESA already ships Mission1 as separate train/test CSVs, split
    chronologically (train = earlier months, test = later 84-month window).
    We respect that split as-is: we NEVER shuffle rows across the boundary.
  - Normalization statistics (mean/std) are fit ONLY on the training file,
    then applied to the test file. The test set never influences fitting.
  - The training file is nominal-only (semi-supervised regime: train_is_normal
    per ESA's own manifest), so anomaly labels are used for EVALUATION on the
    test set, not for training the unsupervised/semi-supervised detector.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inspect_data import inspect, select_channels, DatasetSchema


@dataclass
class PreparedData:
    schema: DatasetSchema
    channels: list
    X_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray  # 1 = anomaly, 0 = normal (from real ESA labels where available)
    mean: pd.Series
    std: pd.Series
    timestamps_test: pd.Series


def _load_labels(df: pd.DataFrame, label_cols) -> np.ndarray:
    if not label_cols:
        # No explicit label column in this file (can happen for train files,
        # which ESA provides as nominal-only). Caller should not evaluate
        # against this — it's expected to be all-normal by dataset design.
        return np.zeros(len(df), dtype=int)
    # If multiple per-channel label columns exist, an anomaly at a timestep
    # is any row where at least one channel is flagged.
    sub = df[label_cols].fillna(0)
    return (sub.sum(axis=1) > 0).astype(int).to_numpy()


def prepare(max_channels: int = 20, max_train_rows: int = None, max_test_rows: int = None) -> PreparedData:
    schema = inspect()
    channels = select_channels(schema, max_channels=max_channels)

    usecols_train = [schema.timestamp_col] + channels + [c for c in schema.label_cols]
    train_df = pd.read_csv(schema.train_path, usecols=lambda c: c in usecols_train,
                            nrows=max_train_rows)

    if schema.test_path is None:
        raise FileNotFoundError("No test file found — cannot evaluate without the real ESA test split.")
    usecols_test = usecols_train
    test_df = pd.read_csv(schema.test_path, usecols=lambda c: c in usecols_test,
                           nrows=max_test_rows)

    for c in channels:
        if c not in train_df.columns:
            train_df[c] = np.nan
        if c not in test_df.columns:
            test_df[c] = np.nan

    train_df[channels] = train_df[channels].apply(pd.to_numeric, errors="coerce")
    test_df[channels] = test_df[channels].apply(pd.to_numeric, errors="coerce")

    # Forward/backward fill short gaps (real telemetry has sporadic dropouts),
    # then any remaining NaN -> column median FROM TRAIN ONLY (no leakage).
    train_df[channels] = train_df[channels].ffill().bfill()
    test_df[channels] = test_df[channels].ffill().bfill()
    train_medians = train_df[channels].median()
    train_df[channels] = train_df[channels].fillna(train_medians)
    test_df[channels] = test_df[channels].fillna(train_medians)

    mean = train_df[channels].mean()
    std = train_df[channels].std().replace(0, 1.0)

    X_train = ((train_df[channels] - mean) / std).to_numpy()
    X_test = ((test_df[channels] - mean) / std).to_numpy()

    y_test = _load_labels(test_df, schema.label_cols)
    timestamps_test = test_df[schema.timestamp_col] if schema.timestamp_col in test_df.columns else pd.Series(range(len(test_df)))

    return PreparedData(
        schema=schema, channels=channels,
        X_train=X_train, X_test=X_test, y_test=y_test,
        mean=mean, std=std, timestamps_test=timestamps_test,
    )


if __name__ == "__main__":
    d = prepare(max_channels=15, max_train_rows=50000, max_test_rows=50000)
    print(f"Channels used ({len(d.channels)}): {d.channels}")
    print(f"X_train: {d.X_train.shape}, X_test: {d.X_test.shape}")
    print(f"Anomaly rate in test labels: {d.y_test.mean():.4f}")
