# Satellite Telemetry Anomaly Detection — Prototype

**Dataset: ESA Anomaly Dataset** (Mission1 subset)
- Data: https://zenodo.org/records/12528696
- Official code / dataset repo: https://github.com/esa/anomaly-dataset
- Benchmark code (ESA-ADB): https://github.com/kplabs-pl/ESA-ADB
- Paper: https://arxiv.org/abs/2406.17826

This is a prototype pipeline that trains a real anomaly-detection model on
real ESA satellite telemetry and demonstrates it in an interactive
Streamlit dashboard with a live telemetry simulator, controlled fault
injection, a prototype priority/health scoring layer, and a simple 3D
digital twin.

## Scientific honesty, by design

- The **ML model is trained and evaluated only on real ESA-Mission1 data**.
  No synthetic data is used for training or reported metrics.
- The dashboard always labels data as either **REAL ESA TELEMETRY** or
  **SIMULATED FAULT INJECTION FOR DEMONSTRATION** — injected faults are
  controlled deviations for the live demo, never presented as real ESA
  mission anomaly events.
- Subsystem mapping uses ESA's own `channels.csv` when available. If it's
  not present, the dashboard falls back to an explicitly labeled
  **"Prototype subsystem mapping"** rather than inventing a physical
  subsystem for a channel.
- The telemetry prioritization and health-scoring logic is presented as
  **our prototype decision mechanism** — a transparent, tunable heuristic,
  not a claim of novelty or of ESA operational doctrine.
- The "data-deluge" funnel (Total → Routine → High-priority → Critical) is
  computed live from the current session's stream. No hardcoded reduction
  percentages.
- No telemetry channel names are hardcoded anywhere in the code. Every
  script inspects the actual files present and works off the real column
  names it finds (`src/inspect_data.py`).

## Project layout

```
data/                 Place/download the real ESA-Mission1 files here (see data/README.md)
src/
  download_data.py    Fetch ESA-Mission1 from Zenodo (or prints manual instructions)
  inspect_data.py      Auto-discovers real channels/labels/metadata — no hardcoding
  subsystem_mapping.py Real ESA channels.csv mapping, or clearly-labeled prototype fallback
  preprocess.py         Leakage-safe normalization + train/test split (real ESA split, respected)
  train_model.py        Trains + evaluates an Isolation Forest on real telemetry, saves artifacts
  prioritization.py     Prototype priority scoring + satellite health scoring
simulator/
  telemetry_simulator.py  Replays real telemetry; supports controlled anomaly injection
dashboard/
  app.py                Streamlit dashboard tying everything together
models/                Saved model + preprocessing stats + metrics (created by train_model.py)
```

## Setup

```bash
pip install -r requirements.txt
```

## 1. Get the real dataset

```bash
python src/download_data.py          # or place files manually — see data/README.md
python src/inspect_data.py           # verify: prints the REAL channels/labels found
```

## 2. Train the model on real ESA telemetry

```bash
python src/train_model.py
```

This trains an Isolation Forest (a standard, well-understood baseline —
not claimed as novel or state-of-the-art) on a sliding window of the
most-informative real channels (selected by measured variance, not a
fixed list), evaluates it against the real, labeled ESA test split, and
saves:

- `models/isolation_forest.joblib` — the trained model
- `models/preprocessing.joblib` — channel list + normalization stats + window size
- `models/metrics.json` — precision, recall, F1, ROC-AUC, confusion matrix

## 3. Run the dashboard

```bash
streamlit run dashboard/app.py
```

Controls:
- **▶ Start Telemetry** — begins replaying real ESA-Mission1 telemetry and
  running the trained model on it live.
- **⚠ Inject Anomaly** — creates a controlled, sized deviation (based on the
  selected channel's own real standard deviation) for demonstration.
  Always labeled "Simulated Fault Injection for Demonstration".
- **↻ Reset** — clears the live session state.

The dashboard shows: live anomaly score, telemetry priority (LOW / MEDIUM /
HIGH / CRITICAL), overall satellite health (0–100), a live telemetry chart,
a prototype telemetry-prioritization funnel, a simple 3D digital twin that
reacts to detected anomalies, and an event log — plus the model's real
evaluation metrics and an explicit banner showing whether subsystem mapping
is real (from ESA's `channels.csv`) or prototype.

## Notes on scale

The full ESA Anomaly Dataset spans three missions and is very large. This
prototype deliberately uses only the ESA-Mission1 semi-supervised subset,
and by default the smallest training split (3 months) plus the shared
84-month test file, so the whole pipeline runs quickly on a laptop. You can
switch to a larger split with `python src/download_data.py --split 10` (or
21/42) and re-run `train_model.py`.
