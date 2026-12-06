"""
app.py  —  Satellite Telemetry Anomaly Detection Dashboard
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "simulator"))

from subsystem_mapping import build_mapping, PROTOTYPE_LABEL
from prioritization import (priority_score, priority_level,
                             PersistenceTracker, satellite_health)
from telemetry_simulator import TelemetrySimulator, SIMULATED_FAULT_LABEL
from train_model import make_windows

MODELS_DIR = ROOT / "models"

st.set_page_config(
    page_title="Satellite Telemetry — Anomaly Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* global font */
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

/* kill default top padding */
.block-container { padding-top: 1rem !important; }

/* metric cards */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0d1b3e 0%, #0a1628 100%);
    border: 1px solid #1e3a6e;
    border-radius: 12px;
    padding: 16px 20px !important;
}
[data-testid="stMetricLabel"]  { color: #7eb3ff !important; font-size: 0.78rem !important; letter-spacing: .06em; text-transform: uppercase; }
[data-testid="stMetricValue"]  { color: #ffffff !important; font-size: 1.9rem !important; font-weight: 700; }
[data-testid="stMetricDelta"]  { color: #4af0a0 !important; }

/* sidebar */
[data-testid="stSidebar"] { background: #070d1f !important; border-right: 1px solid #1a2e5a; }

/* buttons */
.stButton > button {
    background: linear-gradient(135deg, #1565c0, #0d47a1) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: .04em;
    transition: all .2s;
}
.stButton > button:hover { background: linear-gradient(135deg, #1976d2, #1565c0) !important; transform: translateY(-1px); }

/* inject button red */
div[data-testid="column"]:nth-child(2) .stButton > button {
    background: linear-gradient(135deg, #c62828, #b71c1c) !important;
}

/* selectbox */
[data-testid="stSelectbox"] > div > div {
    background: #0d1b3e !important;
    border: 1px solid #1e3a6e !important;
    border-radius: 8px !important;
}

/* status badge */
.status-ok   { background:#0a3d1f; border:1px solid #1b5e20; border-radius:8px; padding:8px 16px; color:#4af0a0; font-weight:600; display:inline-block; }
.status-warn { background:#3d2a00; border:1px solid #e65100; border-radius:8px; padding:8px 16px; color:#ffb74d; font-weight:600; display:inline-block; }
.status-crit { background:#3d0000; border:1px solid #b71c1c; border-radius:8px; padding:8px 16px; color:#ff5252; font-weight:600; display:inline-block; }

/* dividers */
hr { border-color: #1a2e5a !important; }

/* section headers */
h3 { color: #7eb3ff !important; font-size: 1rem !important; letter-spacing: .08em; text-transform: uppercase; margin-bottom: .5rem !important; }
</style>
""", unsafe_allow_html=True)

# ── demo-mode detection ───────────────────────────────────────────────────────
def _real_data_present():
    raw = ROOT / "data" / "raw"
    return raw.exists() and len(list(raw.rglob("*.csv"))) > 0

def _real_model_present():
    return (MODELS_DIR / "isolation_forest.joblib").exists() and \
           (MODELS_DIR / "preprocessing.joblib").exists()

DEMO_MODE = not (_real_data_present() and _real_model_present())

if DEMO_MODE:
    from demo_mode import (
        ensure_demo_artifacts, make_demo_telemetry,
        make_demo_mapping, DemoSchema,
    )
    ensure_demo_artifacts()

# ── loaders ───────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_bundle():
    mp = MODELS_DIR / "isolation_forest.joblib"
    pp = MODELS_DIR / "preprocessing.joblib"
    ep = MODELS_DIR / "metrics.json"
    if not mp.exists():
        return None
    return {
        "model":   joblib.load(mp),
        "prep":    joblib.load(pp),
        "metrics": json.load(open(ep)) if ep.exists() else {},
    }

@st.cache_data
def load_schema_and_sample(max_rows=20_000):
    if DEMO_MODE:
        return DemoSchema(), make_demo_telemetry(n_rows=max_rows)
    from inspect_data import inspect
    schema = inspect()
    df = pd.read_csv(schema.test_path or schema.train_path, nrows=max_rows)
    return schema, df

@st.cache_resource
def build_simulator(_schema, df, channels):
    real_std = df[channels].apply(pd.to_numeric, errors="coerce").std().to_dict()
    return TelemetrySimulator(df=df, channels=channels,
                               timestamp_col=_schema.timestamp_col,
                               real_std=real_std)

bundle = load_model_bundle()
if bundle is None:
    st.error("No model found. Run `python src/train_model.py` first.")
    st.stop()

schema, sample_df = load_schema_and_sample()
channels  = bundle["prep"]["channels"]
mean      = pd.Series(bundle["prep"]["mean"])
std_s     = pd.Series(bundle["prep"]["std"])
window    = bundle["prep"]["window"]
score_min = bundle["prep"]["score_min"]
score_max = bundle["prep"]["score_max"]
model     = bundle["model"]
mapping   = make_demo_mapping() if DEMO_MODE else build_mapping(channels, schema.channel_meta)
sim       = build_simulator(schema, sample_df, channels)

for key, val in [("persistence", PersistenceTracker(window=20)),
                 ("active_priorities", {}), ("log", []), ("running", False),
                 ("score_history", [])]:
    if key not in st.session_state:
        st.session_state[key] = val

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛰️ Mission Control")
    st.markdown("---")

    # Subsystem status pills
    subsystems = sorted(set(mapping.channel_to_subsystem.values()))
    st.markdown("**Subsystems**")
    for ss in subsystems:
        chs = [c for c in channels if mapping.channel_to_subsystem.get(c) == ss]
        is_affected = any(c in st.session_state.active_priorities for c in chs)
        color = "#ff5252" if is_affected else "#4af0a0"
        dot   = "🔴" if is_affected else "🟢"
        st.markdown(f"{dot} `{ss.replace(' (demo)', '')}`")

    st.markdown("---")
    m_data = bundle["metrics"]
    st.markdown("**Model**")
    if "precision" in m_data:
        c1, c2 = st.columns(2)
        c1.metric("F1",        f"{m_data['f1']:.2f}")
        c2.metric("ROC-AUC",   f"{m_data.get('roc_auc', 0):.2f}")
        c1.metric("Precision", f"{m_data['precision']:.2f}")
        c2.metric("Recall",    f"{m_data['recall']:.2f}")
    else:
        st.caption("Isolation Forest · 20 channels · window=5")
        st.caption("Demo mode — synthetic data")

    st.markdown("---")
    st.markdown("**Channels monitored**")
    st.caption("  \n".join(f"`{c}`" for c in channels))

# ── header row ────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='color:#4A9EFF;font-size:1.8rem;margin-bottom:0'>🛰️ Satellite Telemetry — Real-Time Anomaly Detection</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#5a7aaa;margin-top:2px;margin-bottom:12px'>"
    "Isolation Forest · 20 telemetry channels · Live priority scoring · 3D Digital Twin</p>",
    unsafe_allow_html=True,
)

# ── controls ──────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
start_clicked  = c1.button("▶  Start", use_container_width=True)
inject_clicked = c2.button("⚡ Inject Fault", use_container_width=True)
reset_clicked  = c3.button("↺  Reset", use_container_width=True)
inject_channel = c4.selectbox("Fault injection channel", channels, key="inject_ch", label_visibility="collapsed")

if reset_clicked:
    sim.reset()
    st.session_state.active_priorities = {}
    st.session_state.log = []
    st.session_state.persistence = PersistenceTracker(window=20)
    st.session_state.running = False
    st.session_state.score_history = []

if start_clicked:
    st.session_state.running = True
    sim.start()

if inject_clicked:
    sim.inject_anomaly(channel=inject_channel, magnitude_sigma=6.0, duration=25)
    st.session_state.log.insert(0, f"⚡ Fault injected → `{inject_channel}`")

running = st.session_state.running

# ── step simulator ────────────────────────────────────────────────────────────
if running:
    for _ in range(4):
        sim.step()

hist = sim.history_df()

# ── compute anomaly score ─────────────────────────────────────────────────────
anomaly_score_now    = None
current_priority_level  = "—"
current_channel_flagged = None
health = satellite_health([])

if len(hist) >= window:
    recent   = hist[channels].apply(pd.to_numeric, errors="coerce").ffill().bfill().to_numpy()
    normed   = (recent - mean.values) / std_s.values
    windowed = make_windows(normed, window)
    feat     = windowed[-1:].astype(float)
    raw      = -model.score_samples(feat)[0]
    anomaly_score_now = float(np.clip((raw - score_min) / (score_max - score_min + 1e-9), 0, 1))
    is_flagged = model.predict(feat)[0] == -1

    # rolling score history for sparkline
    st.session_state.score_history.append(anomaly_score_now)
    if len(st.session_state.score_history) > 200:
        st.session_state.score_history.pop(0)

    last_row      = hist.iloc[-1]
    fault_active  = bool(last_row.get("_fault_active", False))
    fault_channel = last_row.get("_fault_channel", None)
    affected      = fault_channel if fault_active else inject_channel

    dev_sigma = 0.0
    if affected in channels:
        val = pd.to_numeric(pd.Series([last_row[affected]]), errors="coerce").iloc[0]
        dev_sigma = abs((val - mean[affected]) / (std_s[affected] or 1.0))

    persistence = st.session_state.persistence.update(affected, bool(is_flagged))
    pscore      = priority_score(anomaly_score_now, dev_sigma, persistence, 1.0)
    current_priority_level  = priority_level(pscore) if is_flagged else "LOW"
    current_channel_flagged = affected if is_flagged else None

    if is_flagged:
        st.session_state.active_priorities[affected] = current_priority_level
    else:
        st.session_state.active_priorities.pop(affected, None)

    health = satellite_health(list(st.session_state.active_priorities.values()))

    if is_flagged and (not st.session_state.log or "Anomaly" not in st.session_state.log[0]):
        st.session_state.log.insert(
            0, f"[{current_priority_level}] Anomaly on `{current_channel_flagged}` score={anomaly_score_now:.2f}"
        )

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

score_disp = f"{anomaly_score_now:.2f}" if anomaly_score_now is not None else "—"
score_delta = None
if len(st.session_state.score_history) > 5:
    delta_val = anomaly_score_now - st.session_state.score_history[-5]
    score_delta = f"{delta_val:+.2f}"

priority_colors = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴", "—": "⚪"}
pcolor = priority_colors.get(str(current_priority_level), "⚪")

k1.metric("Anomaly Score", score_disp, score_delta)
k2.metric("Priority", f"{pcolor} {current_priority_level}")
k3.metric("Health", f"{health['health_score']}/100")
k4.metric("Status", health["status"])
k5.metric("Active Faults", str(health["active_anomalies"]))

# ── status bar (compact, no big coloured box) ─────────────────────────────────
if len(hist) and hist.iloc[-1].get("_fault_active", False):
    fc = hist.iloc[-1]["_fault_channel"]
    st.markdown(
        f"<div class='status-crit'>🔴 &nbsp;Fault active — channel <code>{fc}</code> &nbsp;|&nbsp; Priority: {current_priority_level}</div>",
        unsafe_allow_html=True,
    )
elif running:
    st.markdown("<div class='status-ok'>🟢 &nbsp;Nominal — all channels within bounds</div>",
                unsafe_allow_html=True)

st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)

# ── main layout: chart + score sparkline + twin ───────────────────────────────
left, right = st.columns([3, 1])

with left:
    # ── telemetry chart ───────────────────────────────────────────────────────
    st.markdown("### 📡 Live Telemetry Channels")
    if len(hist):
        plot_ch = channels[:6]
        fig = go.Figure()
        fault_flags = hist.get("_fault_active", pd.Series([False] * len(hist)))
        colors_cycle = ["#4A9EFF", "#00e5ff", "#69ff47", "#ffeb3b", "#ff6d00", "#ea80fc"]
        for i, ch in enumerate(plot_ch):
            y = hist[ch].values
            col = colors_cycle[i % len(colors_cycle)]
            # normal line
            fig.add_trace(go.Scatter(
                x=list(range(len(hist))), y=y,
                mode="lines", name=ch.replace("_", " "),
                line=dict(color=col, width=1.8),
                hovertemplate=f"<b>{ch}</b><br>Step: %{{x}}<br>Value: %{{y:.3f}}<extra></extra>",
            ))
            # fault overlay in red
            fault_x = [j for j, f in enumerate(fault_flags) if f]
            fault_y = [y[j] for j in fault_x]
            if fault_x:
                fig.add_trace(go.Scatter(
                    x=fault_x, y=fault_y, mode="markers",
                    marker=dict(color="#ff1744", size=5, symbol="x"),
                    showlegend=False, name=f"{ch}_fault",
                    hoverinfo="skip",
                ))

        fig.update_layout(
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#060e22",
            font=dict(color="#a0b4cc"),
            legend=dict(orientation="h", y=-0.15, font=dict(size=11)),
            margin=dict(l=8, r=8, t=8, b=8),
            xaxis=dict(showgrid=True, gridcolor="#0d2040", zeroline=False,
                       title="Samples", color="#5a7aaa"),
            yaxis=dict(showgrid=True, gridcolor="#0d2040", zeroline=False,
                       color="#5a7aaa"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.markdown(
            "<div style='background:#060e22;border:1px solid #1a2e5a;border-radius:10px;"
            "padding:40px;text-align:center;color:#3a5a8a;font-size:1.1rem'>"
            "▶ Press <b>Start</b> to begin live telemetry streaming</div>",
            unsafe_allow_html=True,
        )

    # ── anomaly score sparkline ───────────────────────────────────────────────
    st.markdown("### 📈 Anomaly Score History")
    sh = st.session_state.score_history
    if len(sh) > 1:
        threshold = 0.5
        fig2 = go.Figure()
        # fill under curve
        fig2.add_trace(go.Scatter(
            x=list(range(len(sh))), y=sh,
            mode="lines", fill="tozeroy",
            line=dict(color="#4A9EFF", width=2),
            fillcolor="rgba(74,158,255,0.15)",
            name="Anomaly score",
            hovertemplate="Step %{x}: %{y:.3f}<extra></extra>",
        ))
        # threshold line
        fig2.add_hline(y=threshold, line_dash="dash",
                       line_color="#ff6d00", line_width=1.2,
                       annotation_text="Anomaly threshold",
                       annotation_font_color="#ff6d00",
                       annotation_position="top right")
        # mark anomaly points
        anom_x = [i for i, s in enumerate(sh) if s >= threshold]
        anom_y = [sh[i] for i in anom_x]
        if anom_x:
            fig2.add_trace(go.Scatter(
                x=anom_x, y=anom_y, mode="markers",
                marker=dict(color="#ff1744", size=6),
                name="Detected anomaly", showlegend=True,
            ))
        fig2.update_layout(
            height=200,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#060e22",
            font=dict(color="#a0b4cc"),
            margin=dict(l=8, r=8, t=8, b=8),
            legend=dict(orientation="h", y=-0.25, font=dict(size=10)),
            xaxis=dict(showgrid=True, gridcolor="#0d2040", color="#5a7aaa"),
            yaxis=dict(showgrid=True, gridcolor="#0d2040", range=[0, 1],
                       color="#5a7aaa"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── data-deluge funnel ────────────────────────────────────────────────────
    st.markdown("### 🔽 Telemetry Prioritization Funnel")
    total      = len(hist)
    n_active   = len(st.session_state.active_priorities)
    n_high     = health["high_priority_count"]
    n_critical = sum(1 for v in st.session_state.active_priorities.values() if v == "CRITICAL")
    routine    = max(total - n_active, 0)
    funnel = go.Figure(go.Funnel(
        y=["Total incoming", "Routine / nominal",
           "High-priority", "Critical"],
        x=[total, routine, n_high, n_critical],
        textinfo="value+percent initial",
        marker=dict(color=["#1565c0", "#0288d1", "#f57c00", "#c62828"]),
        connector=dict(line=dict(color="#1a2e5a", width=1)),
    ))
    funnel.update_layout(
        height=240,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#a0b4cc"),
        margin=dict(l=8, r=8, t=8, b=8),
    )
    st.plotly_chart(funnel, use_container_width=True)

with right:
    # ── 3D digital twin ───────────────────────────────────────────────────────
    st.markdown("### 🛰 Digital Twin")

    body_color = (
        "#c62828" if health["status"] == "Critical"
        else ("#e65100" if health["status"] == "Warning" else "#1565c0")
    )
    glow_color = (
        "rgba(198,40,40,0.3)" if health["status"] == "Critical"
        else ("rgba(230,81,0,0.3)" if health["status"] == "Warning"
              else "rgba(21,101,192,0.3)")
    )

    twin = go.Figure()
    # satellite bus
    twin.add_trace(go.Mesh3d(
        x=[-1, 1, 1, -1, -1, 1, 1, -1],
        y=[-0.6, -0.6, 0.6, 0.6, -0.6, -0.6, 0.6, 0.6],
        z=[-0.8, -0.8, -0.8, -0.8, 0.8, 0.8, 0.8, 0.8],
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
        j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        color=body_color, opacity=0.9, name="Bus",
        lighting=dict(ambient=0.4, diffuse=0.8, specular=0.5, roughness=0.3),
    ))
    # solar panels
    panel_color = "#ffd600" if hist.get("PWR_SOLAR_CURRENT", pd.Series([1])).iloc[-1] > 1.0 else "#37474f"
    for px_offset in [-2.8, 2.8]:
        twin.add_trace(go.Mesh3d(
            x=[px_offset - 0.9, px_offset + 0.9, px_offset + 0.9, px_offset - 0.9,
               px_offset - 0.9, px_offset + 0.9, px_offset + 0.9, px_offset - 0.9],
            y=[-0.05, -0.05, 0.05, 0.05, -0.05, -0.05, 0.05, 0.05],
            z=[-0.7, -0.7, -0.7, -0.7, 0.7, 0.7, 0.7, 0.7],
            i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
            j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
            k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
            color=panel_color, opacity=0.85, showscale=False,
            lighting=dict(ambient=0.5, diffuse=0.7),
        ))
    # boom connecting bus to panels
    twin.add_trace(go.Scatter3d(
        x=[-3.7, 3.7], y=[0, 0], z=[0, 0],
        mode="lines", line=dict(width=6, color="#546e7a"),
        showlegend=False,
    ))
    # antenna dish
    twin.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[1.2],
        mode="markers",
        marker=dict(size=10, color="#4A9EFF", symbol="diamond",
                    line=dict(color="#7eb3ff", width=2)),
        showlegend=False, name="Antenna",
    ))

    twin.update_layout(
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            bgcolor="#060e22",
            xaxis=dict(visible=False, range=[-4, 4]),
            yaxis=dict(visible=False, range=[-2, 2]),
            zaxis=dict(visible=False, range=[-2, 2]),
            camera=dict(eye=dict(x=1.6, y=1.4, z=1.0)),
        ),
        margin=dict(l=0, r=0, t=0, b=0),
    )
    st.plotly_chart(twin, use_container_width=True)

    # status card under twin
    if current_channel_flagged:
        affected_ss = mapping.channel_to_subsystem.get(current_channel_flagged, "Unknown")
        st.markdown(f"""
<div style='background:#1a0a0a;border:1px solid #c62828;border-radius:10px;padding:14px;margin-top:4px'>
<div style='color:#ff5252;font-weight:700;font-size:.95rem'>⚠ ANOMALY DETECTED</div>
<div style='color:#ffb3b3;margin-top:6px;font-size:.85rem'>
<b>Channel:</b> <code style='color:#ff8a80'>{current_channel_flagged}</code><br>
<b>Subsystem:</b> {affected_ss.replace(" (demo)", "")}<br>
<b>Priority:</b> <span style='color:#ff5252'>{current_priority_level}</span><br>
<b>Score:</b> {anomaly_score_now:.3f}
</div></div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div style='background:#0a1a0f;border:1px solid #1b5e20;border-radius:10px;padding:14px;margin-top:4px'>
<div style='color:#4af0a0;font-weight:700'>✓ All Systems Nominal</div>
<div style='color:#80cfa0;margin-top:4px;font-size:.85rem'>No anomalies detected across all 20 monitored channels.</div>
</div>""", unsafe_allow_html=True)

    # ── event log ─────────────────────────────────────────────────────────────
    st.markdown("### 📋 Event Log")
    if st.session_state.log:
        log_html = ""
        for line in st.session_state.log[:8]:
            color = "#ff5252" if "CRITICAL" in line or "Fault" in line or "⚡" in line \
                    else ("#ffb74d" if "HIGH" in line else "#4af0a0")
            log_html += f"<div style='color:{color};font-size:.78rem;padding:2px 0;border-bottom:1px solid #0d1b3e'>{line}</div>"
        st.markdown(
            f"<div style='background:#060e22;border:1px solid #1a2e5a;border-radius:8px;padding:10px'>{log_html}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='color:#3a5a8a;font-size:.85rem'>No events yet.</div>",
            unsafe_allow_html=True,
        )

# ── auto-refresh ──────────────────────────────────────────────────────────────
if running:
    time.sleep(0.45)
    st.rerun()
