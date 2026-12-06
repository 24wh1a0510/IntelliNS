"""
train_model.py
===============
Trains a semi-supervised anomaly detection model on REAL ESA-Mission1
telemetry (trained only on the nominal training split, per ESA's own
semi-supervised protocol), evaluates it on the real, labeled test split,
and saves the model + preprocessing stats + metrics for the dashboard.

Model: Isolation Forest over a short sliding window of the selected real
telemetry channels. This is a standard, well-understood baseline appropriate
for a prototype — not presented as state-of-the-art or novel.
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              confusion_matrix, roc_auc_score)

from preprocess import prepare

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
WINDOW = 5  # short sliding window to give the detector temporal context


def make_windows(X: np.ndarray, window: int) -> np.ndarray:
    """Turn (T, C) into (T - window + 1, window * C) sliding-window features."""
    if len(X) < window:
        raise ValueError("Not enough rows for the chosen window size.")
    n = len(X) - window + 1
    out = np.empty((n, window * X.shape[1]), dtype=X.dtype)
    for i in range(window):
        out[:, i * X.shape[1]:(i + 1) * X.shape[1]] = X[i:i + n]
    return out


def train_and_evaluate(max_channels=20, max_train_rows=200_000, max_test_rows=200_000,
                        contamination="auto", window=WINDOW, random_state=42):
    data = prepare(max_channels=max_channels, max_train_rows=max_train_rows, max_test_rows=max_test_rows)

    Xtr = make_windows(data.X_train, window)
    Xte = make_windows(data.X_test, window)
    y_te = data.y_test[window - 1:]  # align labels to window-end timestep

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(Xtr)

    raw_scores = -model.score_samples(Xte)  # higher = more anomalous
    # Normalize scores to a 0-1 "anomaly score" for the dashboard.
    smin, smax = raw_scores.min(), raw_scores.max()
    anomaly_score = (raw_scores - smin) / (smax - smin + 1e-9)

    preds = (model.predict(Xte) == -1).astype(int)

    metrics = {}
    if y_te.sum() > 0:
        metrics["precision"] = float(precision_score(y_te, preds, zero_division=0))
        metrics["recall"] = float(recall_score(y_te, preds, zero_division=0))
        metrics["f1"] = float(f1_score(y_te, preds, zero_division=0))
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_te, anomaly_score))
        except ValueError:
            metrics["roc_auc"] = None
        cm = confusion_matrix(y_te, preds, labels=[0, 1]).tolist()
        metrics["confusion_matrix"] = {"labels": [0, 1], "matrix": cm}
    else:
        metrics["note"] = ("No positive (anomaly) labels found in this test slice — "
                            "increase max_test_rows or use a different split to include "
                            "labeled anomaly windows.")
    metrics["n_test_windows"] = int(len(y_te))
    metrics["anomaly_rate_in_test_labels"] = float(y_te.mean()) if len(y_te) else None
    metrics["contamination_used"] = contamination if isinstance(contamination, float) else "auto"

    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, MODELS_DIR / "isolation_forest.joblib")
    joblib.dump({
        "channels": data.channels,
        "mean": data.mean.to_dict(),
        "std": data.std.to_dict(),
        "window": window,
        "score_min": float(smin),
        "score_max": float(smax),
    }, MODELS_DIR / "preprocessing.joblib")
    with open(MODELS_DIR / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    print("Trained on real ESA-Mission1 telemetry.")
    print(f"Channels used: {data.channels}")
    print(json.dumps(metrics, indent=2))
    return model, metrics, data


if __name__ == "__main__":
    train_and_evaluate()
